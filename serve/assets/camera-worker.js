let detector, quality;
const detectionCanvas = new OffscreenCanvas(640,480);
const cropCanvas = new OffscreenCanvas(512,512);
const cropContext = cropCanvas.getContext('2d',{willReadFrequently:true});
self.onmessage = async ({data}) => {
  if(data.type==='init') {
    try {
      const vision = await import('./vendor/vision_bundle.mjs');
      quality = await import('./capture-quality.mjs');
      const files = await vision.FilesetResolver.forVisionTasks('/assets/vendor/wasm');
      detector = await vision.FaceDetector.createFromOptions(files, {baseOptions:{modelAssetPath:'/assets/vendor/face-detector.tflite',delegate:'CPU'},runningMode:'VIDEO',minDetectionConfidence:.65});
      self.postMessage({type:'ready'});
    } catch(e) { self.postMessage({type:'error',message:'Live checks could not load. Use a clear photo in the Upload tab.'}); }
    return;
  }
  if(data.type!=='frame')return;
  const image=data.image;
  try {
    if(!detector)throw Error('Detector not ready');
    const scale=Math.min(1,640/image.width);
    const w=Math.round(image.width*scale),h=Math.round(image.height*scale);
    detectionCanvas.width=w;detectionCanvas.height=h;
    detectionCanvas.getContext('2d').drawImage(image,0,0,w,h);
    const faces=detector.detectForVideo(detectionCanvas,data.timestamp).detections;
    let metrics=null;
    if(faces.length===1 && faces[0].boundingBox) {
      const b=faces[0].boundingBox;
      const sx=Math.max(0,b.originX/scale),sy=Math.max(0,b.originY/scale);
      const sw=Math.min(image.width-sx,b.width/scale),sh=Math.min(image.height-sy,b.height/scale);
      cropCanvas.width=Math.max(8,Math.round(512*sw/Math.max(sw,sh)));
      cropCanvas.height=Math.max(8,Math.round(512*sh/Math.max(sw,sh)));
      cropContext.drawImage(image,sx,sy,sw,sh,0,0,cropCanvas.width,cropCanvas.height);
      metrics=quality.pixelMetrics(cropContext.getImageData(0,0,cropCanvas.width,cropCanvas.height));
    }
    self.postMessage({type:'result',result:quality.assessCapture(faces,w,h,image.width,image.height,metrics),width:w,height:h});
  } catch(e) { self.postMessage({type:'error',message:'Live checks are unavailable in this browser. Use the Upload tab.'}); }
  finally { image.close(); }
};
