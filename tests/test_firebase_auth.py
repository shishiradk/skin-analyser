import json
import time
from unittest.mock import Mock
import pytest
from tests.test_dashboard import register, headers, ORIGIN, PASSWORD


@pytest.fixture
def firebase(make_client, monkeypatch):
    client=make_client()
    from serve import firebase_auth as bridge
    from firebase_admin import auth
    cfg={'ready':True,'providers':{'google':True,'apple':True},'config':{
        'apiKey':'public-config-key-1234567890','authDomain':'skin-test.firebaseapp.com',
        'projectId':'skin-test','appId':'1:123:web:abc123'},'credential':'not-exposed','project':'skin-test'}
    monkeypatch.setattr(bridge,'settings',lambda:cfg)
    monkeypatch.setattr(bridge,'auth_app',lambda:'fake-admin-app')
    verified={'uid':'firebase-person-one','auth_time':int(time.time()),'firebase':{
        'sign_in_provider':'google.com','identities':{'google.com':['provider-id']}}}
    verify=Mock(return_value=verified)
    monkeypatch.setattr(auth,'verify_id_token',verify)
    monkeypatch.setattr(auth,'create_session_cookie',Mock(return_value='firebase.cookie.signature'))
    monkeypatch.setattr(auth,'verify_session_cookie',Mock(return_value={'uid':verified['uid']}))
    monkeypatch.setattr(auth,'delete_user',Mock())
    return client,bridge,verified,verify,auth


def exchange(client, **changes):
    return client.post('/account/firebase/session',headers=ORIGIN,json={
        'id_token':'provider-token-fixture','provider':'google','terms_accepted':True,**changes})


def test_unconfigured_providers_are_disabled_and_do_not_expose_secrets(make_client):
    c=make_client();body=c.get('/account/firebase/config').json()
    assert body=={'enabled':False,'providers':{'google':False,'apple':False},'firebase':None}
    assert exchange(c).status_code==503


def test_verified_identity_creates_customer_with_hashed_http_only_session(firebase):
    c,bridge,decoded,verify,auth=firebase
    response=exchange(c)
    assert response.status_code==200,response.text
    verify.assert_called_once_with('provider-token-fixture',app='fake-admin-app',check_revoked=True)
    user=c.get('/account/me').json()
    assert user['role']=='customer' and user['has_password'] is False and user['providers']==['google']
    assert 'HttpOnly' in response.headers['set-cookie']
    from serve import accounts
    with accounts.connection() as db:
        assert db.execute('SELECT token_hash FROM account_sessions').fetchone()[0] != 'firebase.cookie.signature'
        assert db.execute('SELECT password FROM accounts').fetchone()[0]==''
    auth.verify_session_cookie.assert_called_with('firebase.cookie.signature',app='fake-admin-app',check_revoked=True)
    assert c.get('/account/admin').status_code==403


@pytest.mark.parametrize('change',[
    {'auth_time':0},{'auth_time':time.time()+900},{'uid':''},
    {'firebase':{'sign_in_provider':'anonymous','identities':{'google.com':['x']}}},
    {'firebase':{'sign_in_provider':'google.com','identities':{'apple.com':['x']}}},
])
def test_stale_anonymous_or_wrong_provider_claims_are_rejected(firebase,change):
    c,bridge,decoded,verify,auth=firebase;decoded.update(change)
    assert exchange(c).status_code==401
    assert c.get('/account/me').status_code==401


def test_invalid_signature_or_revoked_token_fails_closed(firebase):
    c,bridge,decoded,verify,auth=firebase
    verify.side_effect=ValueError('private token detail')
    result=exchange(c)
    assert result.status_code==401 and 'private token detail' not in result.text
    assert c.get('/account/me').status_code==401


def test_social_signup_needs_consent_and_cross_origin_login_is_rejected(firebase):
    c,*_=firebase
    assert exchange(c,terms_accepted=False).status_code==400
    assert c.post('/account/firebase/session',headers={'Origin':'https://evil.example'},json={
        'id_token':'provider-token-fixture','provider':'google','terms_accepted':True}).status_code==403


def test_linking_preserves_account_id_and_does_not_match_email(firebase):
    c,bridge,decoded,verify,auth=firebase
    original=register(c)
    response=c.post('/account/firebase/session',headers=headers(original),json={
        'id_token':'provider-token-fixture','provider':'google','intent':'link'})
    assert response.status_code==200,response.text
    user=c.get('/account/me').json()
    assert user['id']==original['id'] and user['has_password']
    c.cookies.clear()
    assert exchange(c,terms_accepted=False).status_code==200
    assert c.get('/account/me').json()['id']==original['id']


def test_linking_a_provider_owned_by_another_account_is_rejected(firebase):
    c,bridge,decoded,verify,auth=firebase
    assert exchange(c).status_code==200
    c.cookies.clear();second=register(c,'second_person')
    response=c.post('/account/firebase/session',headers=headers(second),json={
        'id_token':'provider-token-fixture','provider':'google','intent':'link'})
    assert response.status_code==409
    assert c.get('/account/me').json()['id']==second['id']


def test_revoked_firebase_session_is_rejected_even_when_locally_recorded(firebase):
    c,bridge,decoded,verify,auth=firebase
    assert exchange(c).status_code==200
    auth.verify_session_cookie.side_effect=ValueError('revoked')
    assert c.get('/account/scans').status_code==401


def test_provider_deletion_revokes_local_access_and_retries_remote_failure(firebase):
    c,bridge,decoded,verify,auth=firebase
    assert exchange(c).status_code==200
    user=c.get('/account/me').json()
    auth.delete_user.side_effect=RuntimeError('provider offline')
    response=c.post('/account/firebase/delete',headers=headers(user),json={
        'id_token':'provider-token-fixture','provider':'google','confirm_delete':True})
    assert response.status_code==202 and response.json()['identity_deletion_pending']
    assert c.get('/account/me').status_code==401
    from serve import accounts
    with accounts.connection() as db:
        assert db.execute('SELECT count(*) FROM accounts').fetchone()[0]==0
        assert db.execute('SELECT count(*) FROM firebase_deletions').fetchone()[0]==1
    assert exchange(c).status_code==409
    auth.delete_user.side_effect=None;bridge.retry_deletions()
    with accounts.connection() as db:assert db.execute('SELECT count(*) FROM firebase_deletions').fetchone()[0]==0


def test_social_delete_requires_matching_fresh_identity_and_explicit_confirmation(firebase):
    c,bridge,decoded,verify,auth=firebase
    assert exchange(c).status_code==200
    user=c.get('/account/me').json()
    assert c.post('/account/firebase/delete',headers=headers(user),json={
        'id_token':'provider-token-fixture','provider':'google','confirm_delete':False}).status_code==400
    decoded['uid']='someone-else'
    assert c.post('/account/firebase/delete',headers=headers(user),json={
        'id_token':'provider-token-fixture','provider':'google','confirm_delete':True}).status_code==403


def test_firebase_secret_config_never_reaches_public_response(firebase):
    c,bridge,decoded,verify,auth=firebase
    response=c.get('/account/firebase/config')
    assert 'not-exposed' not in response.text and 'credential' not in response.text
    csp=response.headers['content-security-policy']
    assert 'https://skin-test.firebaseapp.com' in csp
    assert "frame-ancestors 'none'" in csp and 'https://apis.google.com' in csp


def test_link_requires_a_recent_existing_dashboard_session(firebase):
    c,bridge,decoded,verify,auth=firebase
    user=register(c)
    from serve import accounts
    with accounts.connection() as db:
        db.execute('UPDATE account_sessions SET expires_at=expires_at-600')
    response=c.post('/account/firebase/session',headers=headers(user),json={
        'id_token':'provider-token-fixture','provider':'google','intent':'link'})
    assert response.status_code==403


def test_provider_claims_cannot_grant_application_admin(firebase):
    c,bridge,decoded,verify,auth=firebase
    decoded.update(admin=True,role='admin')
    assert exchange(c).status_code==200
    assert c.get('/account/me').json()['role']=='customer'
    assert c.get('/account/admin').status_code==403


def test_project_change_cannot_claim_an_existing_identity_or_its_history(firebase):
    c,bridge,decoded,verify,auth=firebase
    assert exchange(c).status_code==200
    c.cookies.clear()
    old=bridge.settings();old['project']='another-project'
    assert exchange(c).status_code==409


def test_disabled_actual_signin_provider_cannot_be_used_through_another_provider(firebase):
    c,bridge,decoded,verify,auth=firebase
    bridge.settings()['providers']['apple']=False
    decoded['firebase'].update(sign_in_provider='apple.com')
    assert exchange(c).status_code==401


def test_real_sdk_rejects_token_from_another_project_before_network(make_client,monkeypatch,tmp_path):
    make_client()
    from serve import firebase_auth as bridge
    from firebase_admin import delete_app
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives import serialization
    import jwt
    private=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    pem=private.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption()).decode()
    credential=tmp_path/'fake-service-account.json'
    credential.write_text(json.dumps({'type':'service_account','project_id':'skin-test-auth',
        'private_key_id':'test-only','private_key':pem,'client_email':'test@skin-test-auth.iam.gserviceaccount.com',
        'token_uri':'https://oauth2.googleapis.com/token'}))
    for key,value in {'FIREBASE_AUTH_ENABLED':'1','FIREBASE_GOOGLE_ENABLED':'1',
                      'FIREBASE_PROJECT_ID':'skin-test-auth','FIREBASE_API_KEY':'a'*24,
                      'FIREBASE_APP_ID':'1:12345:web:abcdef','FIREBASE_ADMIN_CREDENTIALS_FILE':str(credential)}.items():
        monkeypatch.setenv(key,value)
    import requests
    monkeypatch.setattr(requests.sessions.Session,'request',Mock(side_effect=AssertionError('Unexpected network request')))
    token=jwt.encode({'aud':'wrong-project','iss':'https://securetoken.google.com/wrong-project',
                      'sub':'test-subject','iat':int(time.time()),'exp':int(time.time())+3600,
                      'auth_time':int(time.time()),'firebase':{'sign_in_provider':'google.com',
                      'identities':{'google.com':['test']}}},pem,algorithm='RS256',headers={'kid':'test-only'})
    try:
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as error:bridge.verify_id_token(token,'google')
        assert error.value.status_code==401
    finally:
        if bridge._app is not None:delete_app(bridge._app)
