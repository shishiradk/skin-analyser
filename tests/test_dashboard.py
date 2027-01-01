import json
import time
import pytest
from tests.conftest import FakeAnalyzer, png_bytes

ORIGIN = {'Origin': 'http://testserver'}
PASSWORD = 'a long test password 764!'


def register(client, username='first_user'):
    result = client.post('/account/register', headers=ORIGIN,
                         json={'username': username, 'password': PASSWORD, 'terms_accepted': True})
    assert result.status_code == 200, result.text
    return client.get('/account/me').json()


def headers(user):
    return {**ORIGIN, 'X-CSRF-Token': user['csrf_token']}


def completed_job(account_id=None):
    from serve import store, schema
    import numpy as np
    jid = store.create_job(account_id=account_id)
    store.finish_job(jid, schema.normalise(FakeAnalyzer().analyze(np.zeros((64,64,3),dtype=np.uint8))))
    return jid


def test_accounts_use_hashed_passwords_sessions_and_safe_cookies(make_client):
    c=make_client(); user=register(c)
    from serve import accounts
    assert user['role']=='customer' and user['training_consent'] is False
    with accounts.connection() as db:
        stored=db.execute('SELECT password FROM accounts').fetchone()[0]
        token=db.execute('SELECT token_hash FROM account_sessions').fetchone()[0]
    assert PASSWORD not in stored
    assert token != c.cookies.get(accounts.COOKIE)
    response=c.post('/account/login', headers=ORIGIN,json={'username':'first_user','password':PASSWORD})
    assert 'HttpOnly' in response.headers['set-cookie'] and 'SameSite=strict' in response.headers['set-cookie']
    assert 'password' not in c.get('/account/me').json()


def test_registration_requires_terms_and_strong_password(make_client):
    c=make_client()
    data={'username':'person','password':'weak','terms_accepted':True}
    assert c.post('/account/register',headers=ORIGIN,json=data).status_code==400
    data.update(password=PASSWORD,terms_accepted=False)
    assert c.post('/account/register',headers=ORIGIN,json=data).status_code==400
    assert c.get('/account/me').status_code==401


def test_cross_origin_and_missing_csrf_are_rejected(make_client):
    c=make_client()
    data={'username':'person','password':PASSWORD,'terms_accepted':True}
    assert c.post('/account/register',headers={'Origin':'https://evil.example'},json=data).status_code==403
    user=register(c)
    assert c.post('/account/logout',headers=ORIGIN,json={}).status_code==403
    assert c.post('/account/logout',headers={**headers(user),'Origin':'https://evil.example'},json={}).status_code==403
    assert c.get('/account/me').status_code==200


def test_saving_claims_anonymous_result_and_history_is_owner_scoped(make_client):
    c=make_client({'MODEL_RELEASE':'test-model-v1'}); first=register(c)
    jid=completed_job()
    assert c.post('/account/scans/'+jid,headers=headers(first),json={}).status_code==200
    assert c.post('/account/scans/'+jid,headers=headers(first),json={}).status_code==200
    records=c.get('/account/scans').json()['scans']
    assert len(records)==1 and records[0]['summary']['model_release']=='test-model-v1'
    serialized=json.dumps(records)
    assert 'probabilities' not in serialized and 'mask' not in serialized
    c.cookies.clear(); second=register(c,'second_user')
    assert c.get('/account/scans').json()['scans']==[]
    assert c.get('/v2/scans/'+jid).status_code==404
    assert c.post('/account/scans/'+jid,headers=headers(second),json={}).status_code==404
    assert c.delete('/account/scans/'+jid,headers=headers(second)).status_code==404


def test_owned_scan_cannot_be_polled_by_another_user(make_client):
    c=make_client(); first=register(c)
    response=c.post('/v2/scans',files={'file':('face.png',png_bytes(),'image/png')})
    assert response.status_code==202
    jid=response.json()['scan_id']
    assert c.get('/v2/scans/'+jid).status_code==200
    c.cookies.clear(); register(c,'second_user')
    assert c.get('/v2/scans/'+jid).status_code==404


def test_export_deletion_and_session_revocation(make_client):
    c=make_client(); user=register(c)
    jid=completed_job(account_id=user['id'])
    assert c.post('/account/scans/'+jid,headers=headers(user),json={}).status_code==200
    exported=c.get('/account/export').json()
    assert exported['photos_stored'] is False and len(exported['scans'])==1
    assert 'password' not in json.dumps(exported) and 'csrf_token' not in json.dumps(exported)
    assert c.post('/account/delete',headers=headers(user),json={'password':'incorrect'}).status_code==401
    assert c.post('/account/delete',headers=headers(user),json={'password':PASSWORD}).status_code==200
    assert c.get('/account/me').status_code==401
    from serve import accounts,store
    with accounts.connection() as db:
        assert db.execute('SELECT count(*) FROM accounts').fetchone()[0]==0
        assert db.execute('SELECT count(*) FROM account_results').fetchone()[0]==0
        assert db.execute('SELECT count(*) FROM account_sessions').fetchone()[0]==0
    assert store.get_job(jid) is None


def test_password_change_revokes_old_sessions(make_client):
    c=make_client(); user=register(c)
    from serve import accounts
    old=c.cookies.get(accounts.COOKIE)
    assert c.post('/account/password',headers=headers(user),json={'current_password':PASSWORD,'new_password':'a different long password 123!'}).status_code==200
    assert c.get('/account/me').status_code==200
    c.cookies.clear();c.cookies.set(accounts.COOKIE,old)
    assert c.get('/account/me').status_code==401


def test_expired_session_and_logout_cannot_be_reused(make_client):
    c=make_client(); user=register(c)
    from serve import accounts
    old=c.cookies.get(accounts.COOKIE)
    assert c.post('/account/logout',headers=headers(user),json={}).status_code==200
    c.cookies.set(accounts.COOKIE,old)
    assert c.get('/account/me').status_code==401
    register(c,'another_user')
    with accounts.connection() as db:db.execute('UPDATE account_sessions SET expires_at=0')
    assert c.get('/account/me').status_code==401


def test_admin_requires_server_granted_role_and_returns_aggregates(make_client):
    c=make_client(); user=register(c)
    assert c.get('/account/admin').status_code==403
    from serve import accounts
    with accounts.connection() as db:db.execute("UPDATE accounts SET role='admin' WHERE id=?",(user['id'],))
    result=c.get('/account/admin')
    assert result.status_code==200
    assert result.json()['accounts']==1
    assert user['username'] not in result.text and user['id'] not in result.text
    assert 'scans' not in result.json()
    counts=result.json()['usage']
    assert len(counts['days'])==30 and counts['last_7']['total']==0 and counts['last_7']['avg_seconds'] is None


def test_account_body_limit_and_auth_rate_limit(make_client):
    c=make_client()
    assert c.post('/account/register',headers={**ORIGIN,'Content-Type':'application/json'},content=b'x'*17000).status_code==413
    for _ in range(10):
        response=c.post('/account/login',headers={'Origin':'https://wrong.example'},json={'username':'person','password':'bad'})
        assert response.status_code==403
    assert c.post('/account/login',headers=ORIGIN,json={'username':'person','password':'bad'}).status_code==429


def test_dashboard_has_accessible_sections_and_csp(make_client):
    c=make_client()
    response=c.get('/dashboard')
    assert response.status_code==200 and 'dashboard.js' in response.text
    assert 'Your scans.' in response.text and 'Scan history.' in response.text
    assert 'unsafe-inline' not in response.headers['content-security-policy'].split('script-src')[1].split(';')[0]
    assert c.get('/account/scans').status_code==401
    assert c.get('/admin').status_code==200
    assert make_client({'UI_ENABLED':'0'}).get('/dashboard').status_code==404


def test_sign_in_shows_only_what_works_until_firebase_is_set_up(make_client):
    import re
    page = make_client().get('/dashboard').text
    for part in ('provider-signin', 'provider-divider', 'connect-providers', 'link-note'):
        assert re.search(r'<\w+ id="%s"[^>]* hidden[ >]' % part, page), part
    assert 'id="username"' in page and 'id="password"' in page
    # Browsers read this with the "v" flag, where a bare hyphen in the brackets makes the whole rule invalid.
    assert r'pattern="[A-Za-z0-9][A-Za-z0-9_\-]{2,31}"' in page


def quick(client):
    result = client.post('/account/quick', headers=ORIGIN, json={'terms_accepted': True})
    assert result.status_code == 200, result.text
    return client.get('/account/me').json()


def test_one_button_sign_in_gives_each_browser_its_own_account(make_client):
    from fastapi.testclient import TestClient
    c = make_client(); user = quick(c)
    from serve import accounts
    assert user['guest'] is True and user['role'] == 'customer' and user['has_password'] is False
    with accounts.connection() as db:
        assert db.execute('SELECT token_hash FROM guest_devices').fetchone()[0] != c.cookies.get(accounts.DEVICE_COOKIE)
    job = completed_job()
    assert c.post('/account/scans/' + job, headers=headers(user), json={}).status_code == 200
    other = TestClient(c.app); stranger = quick(other)
    assert stranger['id'] != user['id'] and other.get('/account/scans').json()['scans'] == []
    # Signing out and in again in the same browser opens the same account.
    assert c.post('/account/logout', headers=headers(user), json={}).status_code == 200
    assert c.get('/account/me').status_code == 401
    assert quick(c)['id'] == user['id'] and len(c.get('/account/scans').json()['scans']) == 1
    # There is no password that opens it.
    for password in ('', ' ', 'DELETE'):
        assert other.post('/account/login', headers=ORIGIN,
                          json={'username': user['username'], 'password': password}).status_code in (401, 422)


def test_one_button_sign_in_never_opens_the_admin_page(make_client, monkeypatch):
    import sys
    c = make_client(); user = quick(c)
    from serve import accounts
    assert c.get('/account/admin').status_code == 403
    monkeypatch.setattr(sys, 'argv', ['accounts', 'promote', user['username']])
    with pytest.raises(SystemExit):
        accounts.main()
    assert c.get('/account/me').json()['role'] == 'customer'
    with accounts.connection() as db:
        db.execute("UPDATE accounts SET role='admin' WHERE id=?", (user['id'],))
    assert c.post('/account/quick', headers=ORIGIN, json={'terms_accepted': True}).status_code == 403


def test_one_button_account_is_deleted_with_a_typed_word(make_client):
    c = make_client(); user = quick(c)
    assert c.post('/account/delete', headers=headers(user), json={'password': 'no'}).status_code == 400
    assert c.post('/account/delete', headers=headers(user), json={'password': 'DELETE'}).status_code == 200
    assert quick(c)['id'] != user['id']


def test_one_button_sign_in_can_be_off_and_checks_where_it_came_from(make_client):
    c = make_client()
    assert '<div id="password-signin" hidden>' in c.get('/dashboard').text
    assert c.post('/account/quick', headers={'Origin': 'https://evil.example'}, json={'terms_accepted': True}).status_code == 403
    assert c.post('/account/quick', headers=ORIGIN, json={'terms_accepted': False}).status_code == 400
    c = make_client({'QUICK_SIGN_IN': '0'})
    assert '<div id="quick-signin-box" hidden>' in c.get('/dashboard').text
    assert c.post('/account/quick', headers=ORIGIN, json={'terms_accepted': True}).status_code == 404
