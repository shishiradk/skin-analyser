// Bundled from pinned Firebase SDK packages. No project keys are built into this file.
import {initializeApp} from 'firebase/app';
import {initializeAuth,inMemoryPersistence,browserPopupRedirectResolver,GoogleAuthProvider,
  OAuthProvider,signInWithPopup,linkWithPopup,reauthenticateWithPopup,revokeAccessToken,signOut} from 'firebase/auth';
let auth;
function instance(config) {
  if(!auth)auth=initializeAuth(initializeApp(config,'skin-dashboard-auth'),{
    persistence:inMemoryPersistence,popupRedirectResolver:browserPopupRedirectResolver});
  return auth;
}
function provider(name) {
  if(name==='google'){const value=new GoogleAuthProvider();value.setCustomParameters({prompt:'select_account'});return value}
  if(name==='apple')return new OAuthProvider('apple.com');
  throw Error('Unsupported sign-in method.');
}
export async function prepare(config) {await instance(config).authStateReady()}
export async function authenticate(config,name,context={}) {
  const session=instance(config);
  let result;
  if(context.intent==='link'&&context.firebase_uid) {
    const first=context.providers[0];
    result=await signInWithPopup(session,provider(first));
    if(result.user.uid!==context.firebase_uid)throw Error('Use the provider account already linked to this dashboard.');
    result=context.providers.includes(name)?await reauthenticateWithPopup(result.user,provider(name)):
      await linkWithPopup(result.user,provider(name));
  } else result=await signInWithPopup(session,provider(name));
  if(context.firebase_uid&&context.firebase_uid!==result.user.uid)throw Error('Use the provider account linked to this dashboard.');
  const id_token=await result.user.getIdToken(true);
  if(context.intent==='delete'&&context.providers.includes('apple')) {
    const credential=OAuthProvider.credentialFromResult(result);
    if(name!=='apple'||!credential?.accessToken)throw Error('Confirm with Apple so its authorization can be revoked.');
    await revokeAccessToken(session,credential.accessToken);
  }
  return {id_token,provider:name};
}
export async function clear() {if(auth)await signOut(auth)}
