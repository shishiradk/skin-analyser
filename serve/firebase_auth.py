"""Firebase federation bridge; scan data stays in the account-owned application database."""
import datetime
import importlib.util
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
from serve import accounts

router = APIRouter(prefix='/account/firebase', tags=['Firebase sign-in'])
_app_lock = threading.Lock()
_app = None
PROVIDERS = {'google': 'google.com', 'apple': 'apple.com'}


def settings():
    project = os.environ.get('FIREBASE_PROJECT_ID', '')
    domain = os.environ.get('FIREBASE_AUTH_DOMAIN', '') or (project + '.firebaseapp.com' if project else '')
    public = {'apiKey': os.environ.get('FIREBASE_API_KEY', ''), 'projectId': project,
              'authDomain': domain, 'appId': os.environ.get('FIREBASE_APP_ID', '')}
    credential = os.environ.get('FIREBASE_ADMIN_CREDENTIALS_FILE', '')
    enabled = os.environ.get('FIREBASE_AUTH_ENABLED') == '1'
    valid = bool(re.fullmatch(r'[a-z][a-z0-9-]{4,62}', project)
                 and re.fullmatch(r'[a-z0-9](?:[a-z0-9.-]{0,250}[a-z0-9])?', domain)
                 and '.' in domain and '..' not in domain
                 and re.fullmatch(r'[A-Za-z0-9_-]{20,200}', public['apiKey'])
                 and re.fullmatch(r'[A-Za-z0-9:_-]{8,200}', public['appId']))
    ready = bool(enabled and valid and not os.environ.get('FIREBASE_AUTH_EMULATOR_HOST')
                 and (credential and Path(credential).is_file() or os.environ.get('FIREBASE_USE_ADC') == '1')
                 and importlib.util.find_spec('firebase_admin'))
    providers = {key: ready and os.environ.get('FIREBASE_'+key.upper()+'_ENABLED') == '1' for key in PROVIDERS}
    return {'ready': ready, 'providers': providers, 'config': public,
            'credential': credential, 'project': project}


def initialize():
    with accounts.connection() as db:
        db.executescript('''
        CREATE TABLE IF NOT EXISTS firebase_accounts (
          firebase_uid TEXT UNIQUE NOT NULL, account_id TEXT UNIQUE NOT NULL
          REFERENCES accounts(id) ON DELETE CASCADE, providers TEXT NOT NULL, linked_at REAL NOT NULL,
          project_id TEXT NOT NULL DEFAULT '');
        CREATE TABLE IF NOT EXISTS firebase_deletions (
          firebase_uid TEXT PRIMARY KEY, requested_at REAL NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
          project_id TEXT NOT NULL DEFAULT '');
        ''')
        migrations = (
            ('PRAGMA table_info(firebase_accounts)', "ALTER TABLE firebase_accounts ADD COLUMN project_id TEXT NOT NULL DEFAULT ''"),
            ('PRAGMA table_info(firebase_deletions)', "ALTER TABLE firebase_deletions ADD COLUMN project_id TEXT NOT NULL DEFAULT ''"),
        )
        for inspect, migrate in migrations:
            if 'project_id' not in {row['name'] for row in db.execute(inspect)}:
                db.execute(migrate)


def auth_app():
    global _app
    cfg = settings()
    if not cfg['ready']:
        raise HTTPException(503, 'Google and Apple sign-in are not configured yet. Use your username and password.')
    with _app_lock:
        if _app is None:
            import firebase_admin
            from firebase_admin import credentials
            try:
                credential = credentials.Certificate(cfg['credential']) if cfg['credential'] else credentials.ApplicationDefault()
                if getattr(credential, 'project_id', None) not in (None, cfg['project']):
                    raise ValueError('Firebase credential project mismatch')
                _app = firebase_admin.initialize_app(credential, {'projectId': cfg['project'], 'httpTimeout': 8},
                                                     name='skin-dashboard')
            except Exception:
                raise HTTPException(503, 'Sign-in configuration needs attention. Try username/password sign-in.') from None
    return _app


def verify_id_token(token, provider):
    cfg = settings()
    if not cfg['providers'].get(provider):
        raise HTTPException(503, 'This sign-in method is not available yet.')
    from firebase_admin import auth
    try:
        decoded = auth.verify_id_token(token, app=auth_app(), check_revoked=True)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(401, 'Sign-in could not be verified. Please sign in again.') from None
    uid = decoded.get('uid')
    authenticated = decoded.get('auth_time')
    firebase = decoded.get('firebase') or {}
    if not isinstance(firebase, dict):
        raise HTTPException(401, 'Sign-in could not be verified. Please sign in again.')
    known = firebase.get('identities') or {}
    if not isinstance(known, dict):
        raise HTTPException(401, 'Sign-in could not be verified. Please sign in again.')
    actual = next((name for name,identifier in PROVIDERS.items() if identifier == firebase.get('sign_in_provider')), None)
    if (not isinstance(uid, str) or not 1 <= len(uid) <= 128
            or not isinstance(authenticated, (int, float)) or not time.time()-300 <= authenticated <= time.time()+60
            or firebase.get('tenant') or not cfg['providers'].get(actual)
            or PROVIDERS[provider] not in known):
        raise HTTPException(401, 'A recent Google or Apple sign-in is required. Please try again.')
    return decoded


def session_cookie(id_token):
    from firebase_admin import auth
    try:
        return auth.create_session_cookie(id_token, expires_in=datetime.timedelta(seconds=accounts.SESSION_SECONDS), app=auth_app())
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503, 'Could not finish sign-in. Please try again.') from None


def verify_session(token, account_id):
    try:
        from firebase_admin import auth
        decoded = auth.verify_session_cookie(token, app=auth_app(), check_revoked=True)
    except Exception:
        raise HTTPException(401, 'Your sign-in has expired or was revoked. Sign in again.') from None
    with accounts.connection() as db:
        linked = db.execute('SELECT firebase_uid,project_id FROM firebase_accounts WHERE account_id=?', (account_id,)).fetchone()
    if not linked or decoded.get('uid') != linked['firebase_uid'] or linked['project_id'] != settings()['project']:
        raise HTTPException(401, 'Sign in again to your dashboard.')


def identity(account_id):
    with accounts.connection() as db:
        row = db.execute('SELECT firebase_uid,providers,linked_at,project_id FROM firebase_accounts WHERE account_id=?', (account_id,)).fetchone()
    return dict(row) if row else None


def account_methods(account_id):
    linked = identity(account_id)
    with accounts.connection() as db:
        row = db.execute('SELECT length(password)>0 FROM accounts WHERE id=?', (account_id,)).fetchone()
    return {'has_password': bool(row and row[0]),
            'providers': json.loads(linked['providers']) if linked else [],
            'firebase_uid': linked['firebase_uid'] if linked else None}


def retry_deletions():
    # A deletion tombstone contains only the provider UID, never photos, scores or tokens.
    if not settings()['ready']:
        return
    with accounts.connection() as db:
        pending = db.execute('SELECT firebase_uid FROM firebase_deletions WHERE project_id=? ORDER BY requested_at LIMIT 10',
                             (settings()['project'],)).fetchall()
    if not pending:
        return
    from firebase_admin import auth
    for row in pending:
        try:
            auth.delete_user(row['firebase_uid'], app=auth_app())
        except auth.UserNotFoundError:
            pass
        except Exception:
            with accounts.connection() as db:
                db.execute('UPDATE firebase_deletions SET attempts=attempts+1 WHERE firebase_uid=?', (row['firebase_uid'],))
            continue
        with accounts.connection() as db:
            db.execute('DELETE FROM firebase_deletions WHERE firebase_uid=?', (row['firebase_uid'],))


class Exchange(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id_token: str = Field(min_length=10, max_length=12000)
    provider: Literal['google', 'apple']
    intent: Literal['signin', 'link'] = 'signin'
    terms_accepted: bool = False


class Deletion(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id_token: str = Field(min_length=10, max_length=12000)
    provider: Literal['google', 'apple']
    confirm_delete: bool


@router.get('/config')
def public_config():
    cfg = settings()
    return {'enabled': cfg['ready'], 'providers': cfg['providers'],
            'firebase': cfg['config'] if cfg['ready'] else None}


@router.post('/session', dependencies=[Depends(accounts.auth_limit)])
def exchange(data: Exchange, request: Request, response: Response):
    accounts.same_origin(request)
    actor = accounts.mutation(request) if data.intent == 'link' else None
    if actor:
        with accounts.connection() as db:
            session = db.execute('SELECT expires_at FROM account_sessions WHERE token_hash=?',
                                 (accounts.token_hash(request.cookies[accounts.COOKIE]),)).fetchone()
        if not session or session['expires_at'] - accounts.SESSION_SECONDS < time.time() - 300:
            raise HTTPException(403, 'Sign out and sign in again with your existing method before linking another provider.')
    decoded = verify_id_token(data.id_token, data.provider)
    uid = decoded['uid']
    providers = [key for key,value in PROVIDERS.items() if value in decoded['firebase']['identities']]
    cookie = session_cookie(data.id_token)
    with accounts.connection() as db:
        db.execute('BEGIN IMMEDIATE')
        if db.execute('SELECT 1 FROM firebase_deletions WHERE firebase_uid=?', (uid,)).fetchone():
            raise HTTPException(409, 'Account deletion is still being completed. Please try again later.')
        existing = db.execute('SELECT account_id,project_id FROM firebase_accounts WHERE firebase_uid=?', (uid,)).fetchone()
        if existing and existing['project_id'] != settings()['project']:
            raise HTTPException(409, 'The configured sign-in project changed. Ask the operator to restore the original configuration.')
        if actor:
            if existing and existing['account_id'] != actor['id']:
                raise HTTPException(409, 'This provider is already linked to another dashboard account.')
            linked = db.execute('SELECT firebase_uid FROM firebase_accounts WHERE account_id=?', (actor['id'],)).fetchone()
            if linked and linked['firebase_uid'] != uid:
                raise HTTPException(409, 'Verify your existing linked sign-in before adding another provider.')
            account_id = actor['id']
        elif existing:
            account_id = existing['account_id']
        else:
            if not data.terms_accepted:
                raise HTTPException(400, 'Agree to the Terms of Service and Privacy Policy before creating an account.')
            account_id = secrets.token_hex(16)
            db.execute('INSERT INTO accounts(id,username,password,created_at) VALUES (?,?,?,?)',
                       (account_id, 'member_'+secrets.token_hex(6), '', time.time()))
        db.execute('''INSERT INTO firebase_accounts(firebase_uid,account_id,providers,linked_at,project_id)
                      VALUES (?,?,?,?,?) ON CONFLICT(firebase_uid) DO UPDATE SET providers=excluded.providers''',
                   (uid, account_id, json.dumps(providers), time.time(), settings()['project']))
        accounts.new_session(db, account_id, response, token=cookie)
    return {'ok': True}


@router.post('/delete', dependencies=[Depends(accounts.auth_limit)])
def delete(data: Deletion, request: Request, response: Response):
    actor = accounts.mutation(request)
    if not data.confirm_delete:
        raise HTTPException(400, 'Confirm account deletion first.')
    decoded = verify_id_token(data.id_token, data.provider)
    linked = identity(actor['id'])
    if not linked or linked['firebase_uid'] != decoded['uid'] or linked['project_id'] != settings()['project']:
        raise HTTPException(403, 'Use the provider account linked to this dashboard.')
    with accounts.connection() as db:
        db.execute('INSERT OR IGNORE INTO firebase_deletions(firebase_uid,requested_at,project_id) VALUES (?,?,?)',
                   (decoded['uid'], time.time(), settings()['project']))
        db.execute('DELETE FROM accounts WHERE id=?', (actor['id'],))
    from serve import store, config
    store.erase_account_jobs(actor['id'])
    response.delete_cookie(accounts.COOKIE, path='/', secure=config.SESSION_COOKIE_SECURE, httponly=True, samesite='strict')
    retry_deletions()
    with accounts.connection() as db:
        pending = db.execute('SELECT 1 FROM firebase_deletions WHERE firebase_uid=?', (decoded['uid'],)).fetchone() is not None
    response.status_code = 202 if pending else 200
    return {'ok': True, 'identity_deletion_pending': pending}
