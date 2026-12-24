import test from 'node:test';
import assert from 'node:assert/strict';
import {attachGuide} from '../serve/assets/camera-guide.js';

test('shutter waits for stable passing checks and fails closed on stale data or errors',()=>{
  const previous={window:globalThis.window,document:globalThis.document,Worker:globalThis.Worker,performance:globalThis.performance,setInterval:globalThis.setInterval,clearInterval:globalThis.clearInterval};
  const element=()=>({dataset:{},style:{},setAttribute(){},textContent:''});
  const parts={'[data-oval]':element(),'[data-eyes]':element(),'[data-box]':element()};
  let worker,clock=1000;
  class FakeWorker {constructor(){worker=this;}postMessage(){}terminate(){this.terminated=true;}}
  const visibility=[];
  globalThis.window={Worker:FakeWorker,createImageBitmap(){},OffscreenCanvas(){}};
  globalThis.Worker=FakeWorker;
  globalThis.document={hidden:false,createElement:element,addEventListener(name,fn){visibility.push(fn);}};
  globalThis.performance={now:()=>clock};
  globalThis.setInterval=()=>1;globalThis.clearInterval=()=>{};
  const stage=element(),shutter=element(),svg={style:{},querySelector:s=>parts[s],setAttribute(){}},message=element(),checks={replaceChildren(){}},progress={value:0};
  let guide;
  try {
    guide=attachGuide({video:{},stage,shutter,svg,message,checks,progress});
    guide.start(true);
    assert.equal(shutter.disabled,true);
    worker.onmessage({data:{type:'ready'}});
    const result={ready:true,message:'Hold steady',checks:[{id:'pose',ok:true}],box:null};
    const emit=()=>worker.onmessage({data:{type:'result',result,width:640,height:480}});
    for(let n=0;n<3;n++){emit();assert.equal(shutter.disabled,true);}
    emit();assert.equal(shutter.disabled,false);assert.equal(guide.canCapture(),true);
    clock+=1600;assert.equal(guide.canCapture(),false);
    emit();assert.equal(guide.canCapture(),true);
    document.hidden=true;visibility.forEach(fn=>fn());assert.equal(shutter.disabled,true);assert.equal(guide.canCapture(),false);
    document.hidden=false;
    worker.onmessage({data:{type:'error',message:'Unavailable'}});
    assert.equal(shutter.disabled,true);assert.equal(guide.canCapture(),false);assert.equal(worker.terminated,true);
    guide.stop();assert.equal(guide.canCapture(),false);
  } finally {guide?.stop();for(const [key,value] of Object.entries(previous)){if(value===undefined)delete globalThis[key];else globalThis[key]=value;}}
});
