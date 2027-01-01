"""Same-origin authenticated customer dashboard and aggregate-only admin API."""
import re
import sqlite3
import time
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from serve import accounts, config, store, firebase_auth, usage

router = APIRouter(prefix='/account', tags=['Dashboard'])


class Credentials(BaseModel):
    model_config = ConfigDict(extra='forbid')
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=1, max_length=128)


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra='forbid')
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=12, max_length=128)


class Registration(Credentials):
    terms_accepted: bool


class QuickSignIn(BaseModel):
    model_config = ConfigDict(extra='forbid')
    terms_accepted: bool


class Confirmation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    password: str = Field(min_length=1, max_length=128)


@router.post('/register', dependencies=[Depends(accounts.auth_limit)])
def register(data: Registration, request: Request, response: Response):
    accounts.same_origin(request)
    if data.terms_accepted is not True:
        raise HTTPException(400, 'Agree to the Terms of Service and Privacy Policy to create an account.')
    username = data.username.lower().strip()
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{2,31}', username):
        raise HTTPException(400, 'Use 3–32 letters, numbers, underscores or hyphens for your username.')
    accounts.valid_password(data.password)
    encoded = accounts.password_hash(data.password)
    user_id = accounts.secrets.token_hex(16)
    try:
        with accounts.connection() as db:
            db.execute('INSERT INTO accounts(id,username,password,created_at) VALUES (?,?,?,?)',
                       (user_id, username, encoded, time.time()))
            accounts.new_session(db, user_id, response)
    except sqlite3.IntegrityError:
        raise HTTPException(409, 'That username is unavailable. Try another or sign in.')
    return {'ok': True}


@router.post('/login', dependencies=[Depends(accounts.auth_limit)])
def login(data: Credentials, request: Request, response: Response):
    accounts.same_origin(request)
    with accounts.connection() as db:
        row = db.execute('SELECT id,password FROM accounts WHERE username=?', (data.username.lower().strip(),)).fetchone()
    if not accounts.verify(data.password, row['password'] if row else None):
        raise HTTPException(401, 'Username or password is incorrect.')
    with accounts.connection() as db:
        accounts.new_session(db, row['id'], response)
    return {'ok': True}


@router.post('/quick', dependencies=[Depends(accounts.auth_limit)])
def quick(data: QuickSignIn, request: Request, response: Response):
    accounts.same_origin(request)
    if not config.QUICK_SIGN_IN:
        raise HTTPException(404, 'Sign in with your username and password.')
    if data.terms_accepted is not True:
        raise HTTPException(400, 'Agree to the Terms of Service and Privacy Policy to sign in.')
    accounts.quick_sign_in(request, response)
    return {'ok': True}


@router.get('/me')
def me(request: Request):
    user = accounts.current(request, required=True)
    return {**user, 'csrf_token': accounts.csrf(request.cookies[accounts.COOKIE]),
            'training_consent': False, 'history_mode': 'save_on_request', 'guest': accounts.is_guest(user['id']),
            **firebase_auth.account_methods(user['id'])}


@router.post('/logout')
def logout(request: Request, response: Response):
    accounts.mutation(request)
    with accounts.connection() as db:
        db.execute('DELETE FROM account_sessions WHERE token_hash=?', (accounts.token_hash(request.cookies[accounts.COOKIE]),))
    response.delete_cookie(accounts.COOKIE, path='/', secure=config.SESSION_COOKIE_SECURE, httponly=True, samesite='strict')
    return {'ok': True}


@router.get('/scans')
def history(request: Request):
    return {'scans': accounts.results(accounts.current(request, True)['id'])}


@router.post('/scans/{scan_id}')
def save(scan_id: str, request: Request):
    user = accounts.mutation(request)
    job = store.get_job(scan_id)
    if not job:
        raise HTTPException(404, 'This scan has expired. Start a new scan to save a result.')
    accounts.save_result(user['id'], scan_id, job)
    return {'ok': True}


@router.delete('/scans/{scan_id}')
def delete_scan(scan_id: str, request: Request):
    user = accounts.mutation(request)
    with accounts.connection() as db:
        cursor = db.execute('DELETE FROM account_results WHERE account_id=? AND scan_id=?', (user['id'], scan_id))
        if not cursor.rowcount:
            raise HTTPException(404, 'Saved scan not found.')
    return {'ok': True}


@router.get('/export')
def export(request: Request):
    user = accounts.current(request, True)
    return {'account': user, 'scans': accounts.results(user['id']), 'photos_stored': False,
            'training_consent': False, 'exported_at': time.time(),
            'linked_identity': firebase_auth.identity(user['id'])}


@router.post('/password', dependencies=[Depends(accounts.auth_limit)])
def password(data: PasswordChange, request: Request, response: Response):
    user = accounts.mutation(request)
    with accounts.connection() as db:
        encoded = db.execute('SELECT password FROM accounts WHERE id=?', (user['id'],)).fetchone()['password']
    if not accounts.verify(data.current_password, encoded):
        raise HTTPException(401, 'Current password is incorrect.')
    accounts.valid_password(data.new_password)
    replacement = accounts.password_hash(data.new_password)
    with accounts.connection() as db:
        db.execute('UPDATE accounts SET password=? WHERE id=?', (replacement, user['id']))
        db.execute('DELETE FROM account_sessions WHERE account_id=?', (user['id'],))
        accounts.new_session(db, user['id'], response)
    return {'ok': True}


@router.post('/delete', dependencies=[Depends(accounts.auth_limit)])
def delete_account(data: Confirmation, request: Request, response: Response):
    user = accounts.mutation(request)
    if firebase_auth.identity(user['id']):
        raise HTTPException(409, 'Confirm deletion using your linked Google or Apple sign-in.')
    with accounts.connection() as db:
        encoded = db.execute('SELECT password FROM accounts WHERE id=?', (user['id'],)).fetchone()['password']
    if accounts.is_guest(user['id']):
        # No password to ask for, so the person types a word instead.
        if data.password != 'DELETE':
            raise HTTPException(400, 'Type DELETE to confirm.')
        response.delete_cookie(accounts.DEVICE_COOKIE, path='/account', secure=config.SESSION_COOKIE_SECURE,
                               httponly=True, samesite='strict')
    elif not accounts.verify(data.password, encoded):
        raise HTTPException(401, 'Password is incorrect.')
    with accounts.connection() as db:
        db.execute('DELETE FROM accounts WHERE id=?', (user['id'],))
    store.erase_account_jobs(user['id'])
    response.delete_cookie(accounts.COOKIE, path='/', secure=config.SESSION_COOKIE_SECURE, httponly=True, samesite='strict')
    return {'ok': True}


@router.get('/admin')
def admin(request: Request):
    user = accounts.current(request, True)
    if user['role'] != 'admin':
        raise HTTPException(403, 'Administrator access required.')
    with accounts.connection() as db:
        total = db.execute('SELECT count(*) FROM accounts').fetchone()[0]
        saved = db.execute('SELECT count(*) FROM account_results').fetchone()[0]
        pending_deletions = db.execute('SELECT count(*) FROM firebase_deletions').fetchone()[0]
    analyzer = request.app.state.analyzer
    queue = request.app.state.queue
    from serve.api import _ready
    return {'ready': _ready(request), 'accounts': total, 'saved_scans': saved,
            'queue': queue.stats() if queue else None,
            'models': list(analyzer.loaded) if analyzer else [],
            'model_release': config.MODEL_RELEASE, 'api_version': config.APP_VERSION,
            'training_collection': False, 'photos_stored': False,
            'pending_identity_deletions': pending_deletions,
            'usage': usage.summary(), 'storage_is_ephemeral': store.storage_info()['storage_is_ephemeral']}
