import {prepare} from '/assets/firebase-auth.mjs';
const status=document.getElementById('sdk-status');
try {
  await prepare({apiKey:'test-configuration-only-12345678',authDomain:'fixture.firebaseapp.com',
    projectId:'fixture-project',appId:'1:12345:web:fixture1234'});
  status.textContent='PASS: bundled Firebase Auth initialized with memory-only persistence. No Google/Apple sign-in or real project was used.';
} catch {status.textContent='FAIL: Firebase Auth bundle could not initialize.'}
