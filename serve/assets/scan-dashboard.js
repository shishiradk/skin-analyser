(() => {
  let scanId=null;
  const button=document.getElementById('save-dashboard'),message=document.getElementById('save-dashboard-status');
  if(!button)return;
  window.addEventListener('skin:scan-ready',event=>{scanId=event.detail.scan_id;button.hidden=false;button.disabled=false;button.textContent='Save to dashboard';message.textContent='Save scores to your account. Your photo will not be retained.'});
  window.addEventListener('skin:scan-reset',()=>{scanId=null;button.hidden=true;message.textContent=''});
  button.addEventListener('click',async()=>{
    if(!scanId)return;
    const currentId=scanId;button.disabled=true;
    try {
      const response=await fetch('/account/me',{credentials:'same-origin'});
      if(response.status===401){sessionStorage.setItem('skin_pending_save',currentId);location.href='/dashboard';return}
      if(!response.ok)throw Error('Could not check your account. Try again.');
      const user=await response.json();
      const saved=await fetch('/account/scans/'+encodeURIComponent(currentId),{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json','X-CSRF-Token':user.csrf_token},body:'{}'});
      const data=await saved.json();if(!saved.ok)throw Error(typeof data.detail==='string'?data.detail:'Could not save this scan.');
      if(currentId!==scanId)return;
      button.textContent='Saved';message.replaceChildren(document.createTextNode('Result saved. '));
      const link=document.createElement('a');link.href='/dashboard';link.textContent='Open dashboard →';message.append(link);
    }catch(error){if(currentId===scanId){message.textContent=error.message;button.disabled=false}}
  });
})();
