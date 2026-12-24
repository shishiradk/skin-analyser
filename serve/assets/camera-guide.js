export function attachGuide({video,stage,shutter,svg,message,checks,progress}) {
  let worker=null, stopped=true, busy=false, initialized=false, timer=null, initTimeout=null, stable=0, lastResult=0, frameSentAt=0;
  const names={face:'One face',distance:'Distance',position:'Framing',pose:'Head position',light:'Even light',sharpness:'Clear detail'};
  const oval=svg.querySelector('[data-oval]'), eyes=svg.querySelector('[data-eyes]'), box=svg.querySelector('[data-box]');
  let lastAnnounced='';
  function say(text) { if(text!==lastAnnounced){message.textContent=text;lastAnnounced=text;} }
  function status(tone,text) {
    stage.dataset.capture=tone;
    say(text);
  }
  function stop() {
    stopped=true;initialized=false;busy=false;stable=0;lastResult=0;
    clearInterval(timer);timer=null;clearTimeout(initTimeout);
    if(worker)worker.terminate();worker=null;
    shutter.disabled=true;progress.value=0;box.style.display='none';
    status('waiting','Camera stopped');
  }
  function failure(text) {
    if(stopped)return;
    status('waiting',text);shutter.disabled=true;stable=0;progress.value=0;
    clearInterval(timer);clearTimeout(initTimeout);
    if(worker)worker.terminate();worker=null;
    checks.textContent='Use Upload if live checks are unavailable. No camera frames have been uploaded.';
  }
  function start(mirrored) {
    stop();stopped=false;
    status('waiting','Loading private, on-device camera checks...');
    checks.textContent='Preparing face, distance, lighting and clarity checks';
    if(!window.Worker || !window.createImageBitmap || !window.OffscreenCanvas){failure('Live checks need a supported browser. Please use Upload.');return;}
    svg.style.transform=mirrored?'scaleX(-1)':'';
    initTimeout=setTimeout(()=>{if(!stopped&&!initialized)failure('Live checks took too long to load. Please use Upload.');},30000);
    try { worker=new Worker('/assets/camera-worker.js'); } catch(e){clearTimeout(initTimeout);failure('Camera checks could not start. Please use Upload.');return;}
    worker.onerror=()=>{clearTimeout(initTimeout);failure('Camera checks could not start. Please use Upload.');};
    worker.onmessage=({data})=>{
      if(stopped)return;
      busy=false;
      if(data.type==='ready'){initialized=true;clearTimeout(initTimeout);status('waiting','Bring your face into the outline');return;}
      if(data.type==='error'){clearTimeout(initTimeout);failure(data.message);return;}
      if(data.type!=='result')return;
      const r=data.result,w=data.width,h=data.height;
      lastResult=performance.now();
      stable=r.ready?stable+1:0;
      const ready=stable>=4;
      shutter.disabled=!ready;
      progress.value=Math.min(stable,4);
      status(ready?'good':r.ready?'waiting':'bad',ready?'Ready. Take your photo when you are comfortable.':r.message);
      svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
      oval.setAttribute('cx',w*.5);oval.setAttribute('cy',h*.48);oval.setAttribute('rx',w*.26);oval.setAttribute('ry',h*.34);
      eyes.setAttribute('x1',w*.28);eyes.setAttribute('x2',w*.72);eyes.setAttribute('y1',h*.39);eyes.setAttribute('y2',h*.39);
      const pose=r.checks.find(c=>c.id==='pose');eyes.dataset.ok=pose?.ok==null?'waiting':String(pose.ok);
      box.style.display=r.box?'block':'none';
      if(r.box){box.setAttribute('x',r.box.originX);box.setAttribute('y',r.box.originY);box.setAttribute('width',r.box.width);box.setAttribute('height',r.box.height);}
      checks.replaceChildren(...r.checks.map(c=>{
        const el=document.createElement('span');el.className='capture-check';el.dataset.ok=String(c.ok);
        el.textContent=(c.ok?'✓ ':'○ ')+names[c.id];el.title=c.ok?'Looks good':c.message;return el;
      }));
    };
    worker.postMessage({type:'init'});
    timer=setInterval(async()=>{
      if(stopped || !worker)return;
      if(busy && performance.now()-frameSentAt>8000){failure('Camera checks paused. Switch to Upload or restart the camera.');return;}
      if(lastResult && performance.now()-lastResult>1500){shutter.disabled=true;stable=0;progress.value=0;status('waiting','Hold still while the camera checks update');}
      if(!initialized || busy || video.readyState<2 || document.hidden)return;
      const activeWorker=worker;
      busy=true;
      try {
        stage.style.aspectRatio=`${video.videoWidth} / ${video.videoHeight}`;
        const image=await createImageBitmap(video);
        if(stopped || activeWorker!==worker){image.close();return;}
        frameSentAt=performance.now();
        worker.postMessage({type:'frame',image,timestamp:frameSentAt},[image]);
      } catch(e){busy=false;failure('Could not read the camera. Please use Upload.');}
    },300);
  }
  function canCapture(){return !stopped && initialized && stable>=4 && performance.now()-lastResult<1500 && !document.hidden;}
  document.addEventListener('visibilitychange',()=>{stable=0;shutter.disabled=true;progress.value=0;});
  return {start,stop,canCapture};
}
