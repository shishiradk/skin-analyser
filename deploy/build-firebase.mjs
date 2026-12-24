// Run npm ci in .test-tmp/firebase-web using the checked-in build lock first.
import {createRequire} from 'node:module';
import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
const root=fileURLToPath(new URL('../',import.meta.url));
const require=createRequire(path.join(root,'.test-tmp/firebase-web/package.json'));
const {build}=require('esbuild');
const output=path.join(root,'serve/assets/firebase-auth.mjs');
await build({entryPoints:[path.join(root,'serve/firebase-web.mjs')],
  nodePaths:[path.join(root,'.test-tmp/firebase-web/node_modules')],bundle:true,format:'esm',
  platform:'browser',target:['es2020'],minify:true,legalComments:'eof',outfile:output});
const lock=JSON.parse(readFileSync(path.join(root,'deploy/firebase-web-package-lock.json')));
const manifest={firebase:lock.packages['node_modules/firebase'].version,
  auth:lock.packages['node_modules/@firebase/auth'].version,
  esbuild:lock.packages['node_modules/esbuild'].version,
  bytes:readFileSync(output).length,sha256:createHash('sha256').update(readFileSync(output)).digest('hex'),
  source:'https://github.com/firebase/firebase-js-sdk',source_commit:'632df790d004e9ecac3aba8956b887f7b3d2acfb',
  purpose:'Authentication only. No analytics, photo storage or project credentials bundled.'};
writeFileSync(path.join(root,'serve/assets/vendor/firebase-manifest.json'),JSON.stringify(manifest,null,2)+'\n');
console.log('Built self-hosted Firebase Auth bundle:',manifest.bytes,'bytes');
