"""Account-owned score records. Passwords and sessions are never stored in plaintext."""
import argparse
import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager

from fastapi import HTTPException, Request
from serve import config, security, store

COOKIE = 'skin_session'
SESSION_SECONDS = 7 * 86400
DEVICE_COOKIE = 'skin_device'
DEVICE_SECONDS = 365 * 86400
_password_slots = threading.BoundedSemaphore(2)
_auth_limiter = security.SlidingWindow(10)


@contextmanager
def connection():
    db = sqlite3.connect(config.DB_PATH, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    try:
        with db:
            yield db
    finally:
        db.close()


def initialize():
    with connection() as db:
        db.executescript('''
        CREATE TABLE IF NOT EXISTS accounts (
          id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, password TEXT NOT NULL,
          role TEXT NOT NULL DEFAULT 'customer', created_at REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS account_sessions (
          token_hash TEXT PRIMARY KEY, account_id TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
          expires_at REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS account_results (
          account_id TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
          scan_id TEXT NOT NULL, created_at REAL NOT NULL, summary TEXT NOT NULL,
          PRIMARY KEY(account_id, scan_id));
        CREATE TABLE IF NOT EXISTS guest_devices (
          token_hash TEXT PRIMARY KEY, account_id TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE);
        CREATE INDEX IF NOT EXISTS account_result_dates ON account_results(account_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS account_session_owner ON account_sessions(account_id);
        ''')
        db.execute('DELETE FROM account_sessions WHERE expires_at < ?', (time.time(),))
    from serve import firebase_auth
    firebase_auth.initialize()


def auth_limit(request: Request):
    retry = _auth_limiter.check(security.client_id(request))
    if retry is not None:
        raise HTTPException(429, 'Too many account attempts. Try again shortly.',
                            headers={'Retry-After': str(int(retry) + 1)})


def password_hash(password, salt=None):
    if not _password_slots.acquire(blocking=False):
        raise HTTPException(503, 'Account service is busy. Try again shortly.', headers={'Retry-After': '5'})
    try:
        salt = salt or secrets.token_hex(16)
        digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=131072,
                                r=8, p=1, maxmem=256 * 1024 * 1024).hex()
        return salt + ':' + digest
    finally:
        _password_slots.release()


def valid_password(password):
    if not 12 <= len(password) <= 128:
        raise HTTPException(400, 'Use a password with 12–128 characters.')


def verify(password, encoded):
    salt = encoded.split(':', 1)[0] if encoded else '0' * 32
    candidate = password_hash(password, salt)
    return bool(encoded and hmac.compare_digest(candidate, encoded))


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def csrf(token):
    return hmac.new(token.encode(), b'skin-dashboard-csrf-v1', hashlib.sha256).hexdigest()


def current(request: Request, required=False):
    token = request.cookies.get(COOKIE, '')
    user = None
    if token and len(token) <= 4096:
        with connection() as db:
            row = db.execute('''SELECT a.id,a.username,a.role,a.created_at FROM accounts a
                JOIN account_sessions s ON a.id=s.account_id WHERE s.token_hash=? AND s.expires_at>?''',
                             (token_hash(token), time.time())).fetchone()
            user = dict(row) if row else None
        if user and token.count('.') == 2:
            from serve import firebase_auth
            firebase_auth.verify_session(token, user['id'])
    if required and user is None:
        raise HTTPException(401, 'Sign in to your dashboard.')
    return user


def same_origin(request: Request):
    expected = str(request.base_url).rstrip('/')
    if request.headers.get('origin') != expected:
        raise HTTPException(403, 'Open this form on the Skin Analyser website and try again.')


def mutation(request: Request):
    same_origin(request)
    user = current(request, required=True)
    supplied = request.headers.get('x-csrf-token', '')
    if not hmac.compare_digest(supplied, csrf(request.cookies.get(COOKIE, ''))):
        raise HTTPException(403, 'Refresh the page and try again.')
    return user


def new_session(db, account_id, response, token=None):
    token = token or secrets.token_urlsafe(32)
    if isinstance(token, bytes):
        token = token.decode('ascii')
    db.execute('DELETE FROM account_sessions WHERE expires_at < ?', (time.time(),))
    # Bound active sessions per account; oldest sessions are revoked first.
    db.execute('''DELETE FROM account_sessions WHERE token_hash IN
        (SELECT token_hash FROM account_sessions WHERE account_id=? ORDER BY expires_at DESC LIMIT -1 OFFSET 4)''',
               (account_id,))
    result = db.execute('''INSERT INTO account_sessions VALUES (?,?,?)
        ON CONFLICT(token_hash) DO UPDATE SET expires_at=excluded.expires_at
        WHERE account_sessions.account_id=excluded.account_id''',
                        (token_hash(token), account_id, time.time() + SESSION_SECONDS))
    if not result.rowcount:
        raise HTTPException(409, 'This sign-in session cannot be used for another account.')
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
                        secure=config.SESSION_COOKIE_SECURE, samesite='strict', path='/')


def is_guest(account_id):
    """True for an account made by the one-button sign-in: no password, one browser."""
    with connection() as db:
        return db.execute('SELECT 1 FROM guest_devices WHERE account_id=?', (account_id,)).fetchone() is not None


def quick_sign_in(request, response):
    """Open this browser's own account, or make one. The browser holds the only key, a random cookie."""
    token = request.cookies.get(DEVICE_COOKIE, '')
    with connection() as db:
        row = db.execute("""SELECT a.id,a.role FROM accounts a JOIN guest_devices d ON a.id=d.account_id
            WHERE d.token_hash=?""", (token_hash(token),)).fetchone() if 0 < len(token) <= 128 else None
        if row and row['role'] != 'customer':
            raise HTTPException(403, 'Administrators sign in with a username and password.')
        if row:
            account_id = row['id']
        else:
            account_id, token = secrets.token_hex(16), secrets.token_urlsafe(32)
            db.execute('INSERT INTO accounts(id,username,password,created_at) VALUES (?,?,?,?)',
                       (account_id, 'guest_' + secrets.token_hex(6), '', time.time()))
            db.execute('INSERT INTO guest_devices VALUES (?,?)', (token_hash(token), account_id))
        new_session(db, account_id, response)
    response.set_cookie(DEVICE_COOKIE, token, max_age=DEVICE_SECONDS, httponly=True,
                        secure=config.SESSION_COOKIE_SECURE, samesite='strict', path='/account')


def save_result(user_id, scan_id, job):
    result = job.get('result') or {}
    if job.get('status') != 'ready' or not result.get('face_detected'):
        raise HTTPException(409, 'Only a completed scan with a detected face can be saved.')
    if job.get('account_id') and job['account_id'] != user_id:
        raise HTTPException(404, 'Scan not found.')
    if not store.claim_account_job(scan_id, user_id):
        raise HTTPException(404, 'Scan not found.')
    summary = store._summary(result)
    for metric in result.get('metrics', []):
        saved = summary['metrics'].get(metric.get('id'))
        if saved is not None:
            for field in ('uncertainty', 'uncertainty_basis', 'basis', 'low_confidence'):
                if field in metric:
                    saved[field] = metric[field]
    summary['model_release'] = config.MODEL_RELEASE
    summary['api_version'] = config.APP_VERSION
    with connection() as db:
        existing = db.execute('SELECT 1 FROM account_results WHERE account_id=? AND scan_id=?',
                              (user_id, scan_id)).fetchone()
        if not existing:
            count = db.execute('SELECT count(*) FROM account_results WHERE account_id=?', (user_id,)).fetchone()[0]
            if count >= 500:
                raise HTTPException(409, 'Your dashboard has 500 saved scans. Export or delete older entries first.')
            db.execute('INSERT INTO account_results VALUES (?,?,?,?)',
                       (user_id, scan_id, job['created_at'], json.dumps(summary, allow_nan=False)))


def results(user_id):
    with connection() as db:
        rows = db.execute('SELECT scan_id,created_at,summary FROM account_results WHERE account_id=? ORDER BY created_at DESC',
                          (user_id,)).fetchall()
    return [{'scan_id': row['scan_id'], 'created_at': row['created_at'],
             'summary': json.loads(row['summary'])} for row in rows]


def main():
    parser = argparse.ArgumentParser(description='Grant or revoke admin access using server-local database access.')
    parser.add_argument('action', choices=['promote', 'demote'])
    parser.add_argument('username')
    args = parser.parse_args()
    initialize()
    with connection() as db:
        if args.action == 'promote' and db.execute('''SELECT 1 FROM guest_devices d JOIN accounts a
                ON a.id=d.account_id WHERE a.username=?''', (args.username.lower(),)).fetchone():
            parser.error('This account has no password. Create one with a username and password for an administrator.')
        cursor = db.execute('UPDATE accounts SET role=? WHERE username=?',
                            ('admin' if args.action == 'promote' else 'customer', args.username.lower()))
        if not cursor.rowcount:
            parser.error('Account not found. Register on the website first.')
    print('Account role updated. No customer results were accessed.')


if __name__ == '__main__':
    main()
