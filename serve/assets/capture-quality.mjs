// Live capture heuristics, not clinical measurements or camera-distance estimation.
export function assessCapture(faces, width, height, originalWidth, originalHeight, pixels) {
  const check = (id, ok, message) => ({id, ok, message});
  const pending = id => check(id, null, 'Waiting for one clear face');
  if (faces.length !== 1) return {
    ready: false, tone: 'bad', message: faces.length ? 'Just one person in the frame, please' : 'Bring your face into the outline',
    checks: [check('face', false, faces.length ? 'Only one face' : 'Find your face'), ...['distance','position','pose','light','sharpness'].map(pending)], box: null
  };
  const face = faces[0], b = face.boundingBox;
  if (!b || b.width <= 0 || b.height <= 0) return assessCapture([], width, height, originalWidth, originalHeight, pixels);
  const area = b.width * b.height / (width * height);
  const facePixels = Math.min(b.width * originalWidth / width, b.height * originalHeight / height);
  const limited = Math.min(originalWidth, originalHeight) < 280;
  const close = area > .42 || b.originX < width * .025 || b.originY < height * .025 || b.originX + b.width > width * .975 || b.originY + b.height > height * .975;
  const far = facePixels < 280 || area < .15;
  const centered = Math.abs((b.originX + b.width / 2) / width - .5) < .11 && Math.abs((b.originY + b.height / 2) / height - .48) < .12;
  const k = face.keypoints || [];
  let pose = false;
  if (k.length >= 3) {
    const dx = Math.abs(k[0].x - k[1].x), eyeMid = (k[0].x + k[1].x) / 2;
    pose = dx > .02 && Math.abs(k[0].y - k[1].y) * height / (dx * width) < .14 && Math.abs(k[2].x - eyeMid) / dx < .22;
  }
  const light = pixels && pixels.mean >= 70 && pixels.mean <= 200 && pixels.clipped < .08 && pixels.imbalance < .3;
  const sharp = facePixels >= 280 && pixels && pixels.sharpness >= 100;
  const checks = [check('face',true,'One face found'), check('distance',!close && !far,limited ? 'Try a higher-resolution camera or upload a clearer photo' : close ? 'Move a little farther away' : far ? 'Move a little closer' : 'Distance looks good'),
    check('position',centered,'Center your face in the outline'), check('pose',pose,'Look straight ahead; keep your head level'),
    check('light',!!light,!pixels ? 'Checking light' : pixels.mean < 70 || pixels.clippedLow >= .08 ? 'Face a window or add soft front light' : pixels.mean > 200 || pixels.clippedHigh >= .08 ? 'Reduce harsh light; turn off flash' : 'Light both sides of your face evenly'),
    check('sharpness',!!sharp,facePixels < 280 ? 'Move closer for clearer detail' : 'Hold still and clean your camera lens')];
  const failed = checks.find(c => !c.ok);
  return {ready:!failed, tone:failed ? 'bad' : 'good', message:failed ? failed.message : 'Looking good. Hold still for a moment.', checks, box:{...b}, metrics:{facePixels,area}};
}

export function pixelMetrics(image) {
  const {data, width:w, height:h} = image;
  const gray = new Float32Array(w*h);
  let total=0, count=0, clipped=0, clippedLow=0, clippedHigh=0, left=0, right=0, nl=0, nr=0;
  for (let y=2;y<h-2;y++) for (let x=2;x<w-2;x++) {
    const nx=(x-w/2)/(w*.46), ny=(y-h/2)/(h*.46);
    if (nx*nx+ny*ny>1) continue;
    const i=y*w+x, j=i*4, value=.299*data[j]+.587*data[j+1]+.114*data[j+2];
    gray[i]=value; total+=value; count++; if(value<=2 || value>=253)clipped++;if(value<=2)clippedLow++;if(value>=253)clippedHigh++;
    if(x<w/2){left+=value;nl++;}else{right+=value;nr++;}
  }
  if(!count) return null;
  let sum=0, sum2=0, n=0;
  for(let y=3;y<h-3;y++) for(let x=3;x<w-3;x++) {
    const i=y*w+x;
    if(!gray[i] || !gray[i-1] || !gray[i+1] || !gray[i-w] || !gray[i+w])continue;
    const lap=gray[i-1]+gray[i+1]+gray[i-w]+gray[i+w]-4*gray[i];
    sum+=lap;sum2+=lap*lap;n++;
  }
  const mean=total/count;
  return {mean,clipped:clipped/count,clippedLow:clippedLow/count,clippedHigh:clippedHigh/count,imbalance:Math.abs(left/Math.max(1,nl)-right/Math.max(1,nr))/Math.max(40,mean),sharpness:n ? sum2/n-(sum/n)**2 : 0};
}
