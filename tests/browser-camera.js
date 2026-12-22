// Run under the production CSP with the actual self-hosted WASM and detector.
(async () => {
  const status = document.getElementById('status');
  const worker = new Worker('/assets/camera-worker.js');
  let resolve, reject;
  worker.onmessage = ({data}) => {
    if(data.type === 'error') reject(Error(data.message));
    else resolve(data);
  };
  worker.onerror = () => reject(Error('Worker execution failed'));
  function send(message, transfers = []) {
    return new Promise((ok, fail) => {
      const timeout = setTimeout(() => fail(Error('Worker timeout')), 30000);
      resolve = value => {clearTimeout(timeout);ok(value)};
      reject = error => {clearTimeout(timeout);fail(error)};
      worker.postMessage(message, transfers);
    });
  }
  function require(value, message) {if(!value) throw Error(message)}
  try {
    require((await send({type:'init'})).type === 'ready', 'Detector initialization');
    const blank = new OffscreenCanvas(640,480);
    const blankContext = blank.getContext('2d');
    blankContext.fillStyle = '#808080';blankContext.fillRect(0,0,640,480);
    let image = await createImageBitmap(blank);
    let response = await send({type:'frame',image,timestamp:1},[image]);
    require(!response.result.ready, 'Empty frame must block shutter');
    const fixture = await fetch('/assets/images/hero-portrait-v2.webp').then(r=>r.blob());
    image = await createImageBitmap(fixture);
    response = await send({type:'frame',image,timestamp:1000},[image]);
    require(response.result.box && response.result.metrics.facePixels > 0, 'Fixture face detection');
    const canvas = new OffscreenCanvas(1122,1402), context = canvas.getContext('2d');
    const portrait = await createImageBitmap(fixture);
    context.filter = 'brightness(25%)';context.drawImage(portrait,0,0);portrait.close();
    image = await createImageBitmap(canvas);
    response = await send({type:'frame',image,timestamp:2000},[image]);
    require(!response.result.ready, 'Dark fixture must block shutter');
    status.textContent = 'PASS: real WASM initialized under production CSP; empty frame blocked; generated face detected; dark frame blocked. Physical webcam calibration remains a manual check.';
  } catch(error) {status.textContent = 'FAIL: '+error.message}
  finally {worker.terminate()}
})();
