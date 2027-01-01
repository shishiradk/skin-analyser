(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const state = {user:null,scans:[],selected:new Set(),mode:'login',view:'overview',pendingDelete:null};
  let firebaseConfig={enabled:false,providers:{google:false,apple:false}},firebaseSDK;
  // skin type is left out on purpose, also for older saved scans: see SKIN_TYPE_ENABLED in serve/config.py
  const labels = {acne:'Acne appearance',wrinkle:'Wrinkle appearance',age:'Estimated age',t_zone:'T-zone coverage'};
  const date = timestamp => new Date(timestamp*1000).toLocaleDateString(undefined,{day:'numeric',month:'short',year:'numeric'});
  const shortDate = timestamp => new Date(timestamp*1000).toLocaleDateString(undefined,{day:'numeric',month:'short'});
  function element(tag,text,className) {const el=document.createElement(tag);if(text!==undefined)el.textContent=text;if(className)el.className=className;return el}
  function notice(message) {$('notice').textContent=message;$('notice').hidden=!message}
  const canUse=provider=>!!(firebaseSDK&&firebaseConfig.providers[provider]);
  async function providerSetup() {
    let failed=false;
    try {
      firebaseConfig=await api('/firebase/config');
      if(firebaseConfig.enabled&&Object.values(firebaseConfig.providers).some(Boolean)) {
        firebaseSDK=await import('/assets/firebase-auth.mjs');await firebaseSDK.prepare(firebaseConfig.firebase);
        $('provider-availability').textContent='Use Google or Apple, or sign in with your username below.';
      }
    } catch {failed=true;$('provider-availability').textContent='Google and Apple sign-in could not load. Username sign-in is still available.'}
    /* Google and Apple stay out of sight until Firebase is set up: a button that cannot work is not shown. */
    for(const provider of ['google','apple']) {const button=$(provider+'-signin');button.disabled=!canUse(provider);button.hidden=!canUse(provider)}
    $('provider-signin').hidden=$('provider-divider').hidden=!(canUse('google')||canUse('apple')||(failed&&firebaseConfig.enabled));
    authMode(state.mode);updateMethods();
  }
  function updateMethods() {
    if(!state.user)return;
    const providers=state.user.providers||[];
    $('password-card').hidden=state.user.has_password===false;
    $('connected-methods').textContent=[...(state.user.guest?['This browser, no password']:[]),...(state.user.has_password?['Username and password']:[]),...providers.map(p=>p==='google'?'Google':'Apple')].join(' · ');
    for(const provider of ['google','apple']) {const button=$('link-'+provider);button.textContent=providers.includes(provider)?(provider==='google'?'Google linked':'Apple linked'):'Link '+(provider==='google'?'Google':'Apple');button.disabled=providers.includes(provider)||!canUse(provider);button.hidden=!providers.includes(provider)&&!canUse(provider)}
    $('connect-providers').hidden=$('link-note').hidden=$('link-google').hidden&&$('link-apple').hidden;
  }
  function providerError(error) {
    return ({'auth/popup-blocked':'Allow sign-in popups for this site, then try again.',
      'auth/popup-closed-by-user':'Sign-in was cancelled. You can try again.',
      'auth/cancelled-popup-request':'Another sign-in window is already open.',
      'auth/unauthorized-domain':'This hostname needs to be authorized in Firebase before sign-in can work.',
      'auth/operation-not-allowed':'This provider needs to be enabled in Firebase.',
      'auth/account-exists-with-different-credential':'Use your original sign-in method, then link the other provider from Privacy & account.',
      'auth/credential-already-in-use':'This provider is connected to another account.',
      'auth/network-request-failed':'Could not reach the sign-in provider. Check your connection and try again.'})[error.code] || (error.status?error.message:'Sign-in could not be completed. Please try again.');
  }
  async function social(provider,intent='signin') {
    const target=intent==='signin'?$('auth-error'):$('methods-message');target.textContent='';
    if(!firebaseSDK||!firebaseConfig.providers[provider]){target.textContent='This sign-in method is not configured yet.';return}
    if(intent==='signin'&&!$('account-consent').checked){$('account-consent-row').hidden=false;target.textContent='Agree to the Terms of Service and Privacy Policy before continuing.';$('account-consent').focus();return}
    const button=$(intent==='signin'?provider+'-signin':'link-'+provider);button.disabled=true;
    try {
      const credential=await firebaseSDK.authenticate(firebaseConfig.firebase,provider,{...state.user,intent});
      await api('/firebase/session','POST',{...credential,intent,terms_accepted:$('account-consent').checked});
      await firebaseSDK.clear();await load();view(intent==='link'?'privacy':'overview');
      if(intent==='link')$('methods-message').textContent='Sign-in method linked. Your scan history is unchanged.';
    } catch(error){target.textContent=providerError(error)}
    finally {await firebaseSDK.clear().catch(()=>{});button.disabled=false;updateMethods()}
  }
  async function api(path,method='GET',body) {
    const headers={};
    if(method!=='GET') {headers['Content-Type']='application/json';if(state.user)headers['X-CSRF-Token']=state.user.csrf_token}
    let response;
    try {response=await fetch('/account'+path,{method,headers,credentials:'same-origin',...(method!=='GET'?{body:JSON.stringify(body||{})}:{})})}
    catch {throw Error('Could not reach the server. Check your connection and try again.')}
    const data=await response.json().catch(()=>({}));
    if(!response.ok) {const error=Error(typeof data.detail==='string'?data.detail:'The request could not be completed. Please try again.');error.status=response.status;throw error}
    return data;
  }
  function value(metric) {
    if(!metric)return '—';
    if(metric.label!==undefined)return String(metric.label).replace(/^./,s=>s.toUpperCase());
    if(Number.isFinite(metric.score))return Math.round(metric.score)+' / 100';
    if(Number.isFinite(metric.value))return Math.round(metric.value)+(Number.isFinite(metric.uncertainty)?' ± '+Math.round(metric.uncertainty):'')+' '+(metric.unit||'');
    if(Number.isFinite(metric.t_zone_percent_of_face))return metric.t_zone_percent_of_face.toFixed(1)+'%';
    return '—';
  }
  function quality(scan) {const s=scan.summary;return s.quality_usable===false?'Photo quality needs care':Number.isFinite(s.quality_score)?'Photo quality '+Math.round(s.quality_score*100)+' / 100':'Photo quality not recorded'}
  function metricRows(scan) {const wrap=element('div',undefined,'metric-rows');for(const [key,label] of Object.entries(labels)){const row=element('div',undefined,'metric-row');row.append(element('span',label),element('strong',value(scan.summary.metrics[key])));wrap.append(row)}return wrap}
  function empty(title,description,link=true) {const block=element('div',undefined,'empty-state');block.append(element('span','＋','empty-symbol'),element('h3',title),element('p',description));if(link){const a=element('a','Take your first scan ↗','button button-dark');a.href='/scan';block.append(a)}return block}
  function stat(label,text,note) {const card=element('article',undefined,'stat-card');card.append(element('span',label),element('strong',text),element('small',note));return card}
  function renderOverview() {
    const latest=state.scans[0], metrics=latest?.summary.metrics||{};
    $('scan-total').textContent=state.scans.length+' saved scan'+(state.scans.length===1?'':'s');
    $('overview-stats').replaceChildren(stat('Acne appearance',value(metrics.acne),'Photo-based estimate'),stat('Wrinkle appearance',value(metrics.wrinkle),'Photo-based estimate'),stat('Estimated age',value(metrics.age),'Not your chronological age'));
    $('latest-date').textContent=latest?date(latest.created_at):'NO SCANS YET';
    if(latest){$('latest-content').replaceChildren(metricRows(latest),element('p',quality(latest),'quality-note'));const link=element('button','Open scan history →','text-button');link.onclick=()=>view('history');$('latest-content').append(link)}
    else $('latest-content').replaceChildren(empty('Start with your first scan.','Take a guided selfie, review your results, then choose Save to dashboard.'));
    const trend=state.scans.filter(s=>Number.isFinite(s.summary.metrics.acne?.score)).slice(0,8).reverse();
    const versions=new Set(trend.map(s=>s.summary.model_release)),readers=new Set(trend.map(s=>s.summary.metrics.acne.reader||''));
    if(trend.length<2)$('trend-chart').replaceChildren(element('div','Your trend will appear after two saved scans.','trend-empty'));
    else if(versions.size!==1||readers.size!==1||versions.has('unversioned')||versions.has(undefined))$('trend-chart').replaceChildren(element('div','A trend needs two scans from the same verified model release. Use side-by-side comparison to inspect these results.','trend-empty'));
    else {const chart=element('div',undefined,'trend-bars');chart.setAttribute('role','img');chart.setAttribute('aria-label','Acne appearance scores, oldest to newest: '+trend.map(s=>shortDate(s.created_at)+' '+Math.round(s.summary.metrics.acne.score)).join(', '));for(const scan of trend){const score=Math.max(0,Math.min(100,scan.summary.metrics.acne.score));const bar=element('div',undefined,'trend-bar'),fill=element('i');fill.style.height=(score*1.2)+'px';bar.append(element('strong',Math.round(score)),fill,element('span',shortDate(scan.created_at)));chart.append(bar)}$('trend-chart').replaceChildren(chart)}
  }
  function renderHistory() {
    $('history-count').textContent=String(state.scans.length);
    const days=Number($('history-range').value),threshold=Date.now()/1000-days*86400;
    const shown=state.scans.filter(s=>!days||s.created_at>=threshold);
    const rows=shown.map(scan=>{
      const row=element('article',undefined,'history-row'+(state.selected.has(scan.scan_id)?' selected':''));
      const checkbox=element('input');checkbox.type='checkbox';checkbox.checked=state.selected.has(scan.scan_id);checkbox.setAttribute('aria-label','Select scan from '+date(scan.created_at));
      checkbox.onchange=()=>{if(checkbox.checked&&state.selected.size>=2){checkbox.checked=false;notice('Select up to two scans. Unselect one to choose another.');return}if(checkbox.checked)state.selected.add(scan.scan_id);else state.selected.delete(scan.scan_id);notice('');renderHistory()};
      const title=element('div');title.append(element('h3',date(scan.created_at)),element('small',quality(scan)));
      const summary=element('p','Acne: '+value(scan.summary.metrics.acne)+' · Wrinkles: '+value(scan.summary.metrics.wrinkle));
      const remove=element('button','Delete','text-button');remove.setAttribute('aria-label','Delete saved scan from '+date(scan.created_at));remove.onclick=()=>confirmDelete(scan.scan_id);
      row.append(checkbox,title,summary,remove);return row;
    });
    $('history-list').replaceChildren(...(rows.length?rows:[empty(state.scans.length?'No scans in this date range.':'No saved scans yet.',state.scans.length?'Choose a wider date range to see your earlier scans.':'Your results will appear here when you choose Save to dashboard.',!state.scans.length)]));
    $('selected-count').textContent=state.selected.size+'/2';$('compare-button').disabled=state.selected.size!==2;
  }
  function compare() {
    const scans=state.scans.filter(s=>state.selected.has(s.scan_id)).sort((a,b)=>a.created_at-b.created_at);
    if(scans.length!==2)return;
    const table=element('table',undefined,'compare-table'),head=element('thead'),heading=element('tr');
    heading.append(element('th','Result'),...scans.map(s=>element('th',date(s.created_at))));head.append(heading);table.append(head);
    const body=element('tbody');
    for(const [key,label] of Object.entries(labels)){const row=element('tr');row.append(element('th',label),...scans.map(s=>element('td',value(s.summary.metrics[key]))));body.append(row)}
    for(const [label,fn] of [['Photo quality',quality],['Model release',s=>s.summary.model_release||'unversioned']]){const row=element('tr');row.append(element('th',label),...scans.map(s=>element('td',fn(s))));body.append(row)}
    table.append(body);$('comparison-content').replaceChildren(table);
    if(scans.some(s=>s.summary.model_release==='unversioned'||s.summary.quality_usable===false)||scans[0].summary.model_release!==scans[1].summary.model_release)$('comparison-content').append(element('p','These scans have unverified/different model versions or a photo-quality concern. Do not treat differences as measured improvement.','compare-warning'));
    $('comparison').hidden=false;$('comparison').scrollIntoView({behavior:'smooth',block:'start'});
  }
  async function admin() {
    $('admin-content').replaceChildren(element('p','Loading service status…','field-note'));
    try {
      const data=await api('/admin');
      const status=element('div',undefined,'admin-status');status.append(element('i',undefined,'status-light'+(data.ready?' ready':'')),element('span',data.ready?'Analysis service ready':'Analysis service warming up or unavailable'));
      const grid=element('div',undefined,'overview-stats');grid.append(stat('Accounts',String(data.accounts),'Aggregate count'),stat('Saved results',String(data.saved_scans),'No photos retained'),stat('Queue',data.queue?String(data.queue.pending):'—','Waiting scans'));
      const card=element('article',undefined,'dash-card'),heading=element('div',undefined,'card-heading');heading.append(element('h2','Loaded models'),element('span','API '+data.api_version));card.append(heading);
      const list=element('div',undefined,'admin-models');for(const model of data.models){const row=element('div',undefined,'admin-model');row.append(element('span',model.replaceAll('_',' ')),element('span','Loaded'));list.append(row)}if(!data.models.length)list.append(element('p','No models loaded yet.','field-note'));card.append(list,element('p','Model release: '+data.model_release+'. Customer results, identities and photos are not exposed in this view. Training-data collection is disabled.','admin-note'));
      if(data.queue)card.append(element('p','Running: '+data.queue.running+' · Average processing time: '+Math.round(data.queue.avg_seconds)+' s. This is an operational average, not a latency guarantee.','admin-note'));
      card.append(element('p','Pending provider identity deletions: '+(data.pending_identity_deletions||0)+'. Failed provider deletions retry automatically.','admin-note'));
      $('admin-content').replaceChildren(status,grid,renderUsage(data.usage,data.storage_is_ephemeral),card);
    } catch(error){$('admin-content').replaceChildren(element('p',error.message,'form-message'))}
  }
  function view(name) {
    if(name==='admin'&&state.user?.role!=='admin'){notice('Administrator access is required.');return}
    state.view=name;for(const section of document.querySelectorAll('.dash-view'))section.hidden=section.id!=='view-'+name;
    for(const button of document.querySelectorAll('.dash-sidebar [data-view]'))button.classList.toggle('active',button.dataset.view===name);
    $('breadcrumb').textContent='MY DASHBOARD / '+({overview:'OVERVIEW',history:'SCAN HISTORY',privacy:'PRIVACY & ACCOUNT',admin:'SERVICE ADMIN'}[name]);
    if(name==='admin')admin();
  }
  async function load() {
    state.user=await api('/me');
    state.scans=(await api('/scans')).scans;
    $('account-gate').hidden=true;$('workspace').hidden=false;$('page-status').hidden=true;
    $('account-name').textContent='@'+state.user.username;$('admin-nav').hidden=state.user.role!=='admin';
    updateMethods();
    renderOverview();renderHistory();
    const pending=sessionStorage.getItem('skin_pending_save');
    if(pending&&/^[a-f0-9]{32}$/.test(pending)) {
      const message=element('span','Your recent scan is ready to save. '),save=element('button','Save this result','text-button');
      save.onclick=async()=>{save.disabled=true;try{await api('/scans/'+pending,'POST');sessionStorage.removeItem('skin_pending_save');await refresh();notice('Result saved. Your photo was not stored.')}catch(error){notice(error.message)}};
      $('notice').replaceChildren(message,save);$('notice').hidden=false;
    }
  }
  async function refresh() {state.scans=(await api('/scans')).scans;for(const id of state.selected)if(!state.scans.some(s=>s.scan_id===id))state.selected.delete(id);renderOverview();renderHistory()}
  function gate() {state.user=null;state.scans=[];state.selected.clear();$('workspace').hidden=true;$('account-gate').hidden=false;$('page-status').hidden=true;$('password').value='';$('password-form').reset();$('overview-stats').replaceChildren();$('trend-chart').replaceChildren();$('latest-content').replaceChildren();$('history-list').replaceChildren();$('comparison-content').replaceChildren();$('comparison').hidden=true;$('admin-content').replaceChildren();notice('')}
  function authMode(mode) {state.mode=mode;const register=mode==='register';$('login-tab').classList.toggle('selected',!register);$('register-tab').classList.toggle('selected',register);$('auth-title').textContent=register?'Create your workspace.':'Welcome back.';$('auth-description').textContent=register?'Choose a sign-in method or create a username and password.':'Sign in to open your saved results.';$('auth-submit').textContent=register?'Create account →':'Sign in →';$('password').autocomplete=register?'new-password':'current-password';$('password').minLength=register?12:1;$('register-note').hidden=!register;$('account-consent-row').hidden=!(register||firebaseSDK);$('account-consent').required=register;$('auth-error').textContent=''}
  function authMessage(text) {$('auth-error').textContent=$('quick-message').textContent=text}
  function confirmDelete(id) {state.pendingDelete=id;const linked=(state.user?.providers||[]).length>0,socialAccount=linked||!!state.user?.guest;$('confirm-title').textContent=id==='account'?'Delete your account?':'Delete this saved result?';$('confirm-description').textContent=id==='account'?'Your account, saved results and sessions will be permanently deleted. This cannot be undone.'+(linked?' Your linked provider will ask you to confirm your identity.':''):'This result will be permanently removed from your dashboard. This cannot be undone.';$('delete-password-row').hidden=id!=='account';$('delete-password').required=id==='account';$('delete-password').type=socialAccount?'text':'password';$('delete-password').autocomplete=socialAccount?'off':'current-password';$('delete-password-label').textContent=socialAccount?'Type DELETE to confirm':'Your password';$('delete-password').value='';$('confirm-error').textContent='';$('confirm-dialog').showModal()}
  async function removeAccount() {
    const providers=state.user.providers||[];
    if(!providers.length)return api('/delete','POST',{password:$('delete-password').value});
    if($('delete-password').value!=='DELETE')throw Error('Type DELETE to confirm.');
    if(!firebaseSDK)throw Error('Provider sign-in is unavailable. Please try again shortly.');
    const provider=providers.includes('apple')?'apple':providers[0];
    try {const credential=await firebaseSDK.authenticate(firebaseConfig.firebase,provider,{...state.user,intent:'delete'});return await api('/firebase/delete','POST',{...credential,confirm_delete:true})}
    catch(error){if(error.code)throw Error(providerError(error));throw error}
    finally{await firebaseSDK.clear().catch(()=>{})}
  }
  $('login-tab').onclick=()=>authMode('login');$('register-tab').onclick=()=>authMode('register');
  $('auth-form').onsubmit=async event=>{event.preventDefault();const button=$('auth-submit');button.disabled=true;$('auth-error').textContent='';try{const data={username:$('username').value,password:$('password').value};if(state.mode==='register')data.terms_accepted=$('account-consent').checked;await api('/'+state.mode,'POST',data);$('password').value='';await load();view(location.pathname==='/admin'&&state.user.role==='admin'?'admin':'overview')}catch(error){$('auth-error').textContent=error.message}finally{button.disabled=false}};
  $('quick-signin').onclick=async()=>{const button=$('quick-signin');button.disabled=true;authMessage('');try{await api('/quick','POST',{terms_accepted:true});await load();view('overview')}catch(error){authMessage(error.message)}finally{button.disabled=false}};
  $('show-password-signin').onclick=()=>{$('quick-signin-box').hidden=true;$('password-signin').hidden=false;$('username').focus()};
  document.querySelectorAll('[data-view]').forEach(button=>button.onclick=()=>view(button.dataset.view));
  $('history-range').onchange=()=>{state.selected.clear();$('comparison').hidden=true;renderHistory()};$('compare-button').onclick=compare;$('close-comparison').onclick=()=>{$('comparison').hidden=true};
  $('logout').onclick=async()=>{try{await api('/logout','POST');gate()}catch(error){notice(error.message)}};
  $('export-data').onclick=async()=>{try{const data=await api('/export'),url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'})),link=element('a');link.href=url;link.download='skin-analyser-export.json';document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);notice('Your account data export has been downloaded. It contains no photos.')}catch(error){notice(error.message)}};
  $('password-form').onsubmit=async event=>{event.preventDefault();const button=event.target.querySelector('button');button.disabled=true;try{await api('/password','POST',{current_password:$('current-password').value,new_password:$('new-password').value});state.user=await api('/me');$('password-form').reset();$('password-message').textContent='Password updated. Other sessions have been signed out.'}catch(error){$('password-message').textContent=error.message}finally{button.disabled=false}};
  $('delete-account').onclick=()=>confirmDelete('account');$('cancel-confirm').onclick=()=>{$('confirm-dialog').close();$('delete-password').value=''};
  $('confirm-form').onsubmit=async event=>{event.preventDefault();const button=$('confirm-submit');button.disabled=true;try{if(state.pendingDelete==='account'){const result=await removeAccount();sessionStorage.removeItem('skin_pending_save');$('confirm-dialog').close();gate();authMessage(result.identity_deletion_pending?'Your saved data and sessions were deleted. Provider identity deletion is queued and will retry automatically.':'Your account and saved results have been deleted.')}else{await api('/scans/'+state.pendingDelete,'DELETE');$('confirm-dialog').close();$('comparison').hidden=true;await refresh();notice('Saved result deleted.')}}catch(error){$('confirm-error').textContent=error.message}finally{$('delete-password').value='';button.disabled=false}};
  $('refresh-admin').onclick=admin;
  for(const provider of ['google','apple']) {$(provider+'-signin').onclick=()=>social(provider);$('link-'+provider).onclick=()=>social(provider,'link')}
  providerSetup();
  load().then(()=>{if(location.pathname==='/admin')view(state.user.role==='admin'?'admin':'overview')}).catch(error=>{if(error.status===401)gate();else{$('page-status').textContent=error.message+' Reload to try again.'}});
})();
