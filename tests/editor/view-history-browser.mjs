import fs from 'node:fs';
import assert from 'node:assert/strict';
import {loadChromium} from './browser/harness.mjs';
const chromium=await loadChromium();
const root=new URL('../../src/ars/front/editor/web/',import.meta.url).pathname.replace(/^\/([A-Za-z]:)/,'$1').replace(/\/$/,'');
const browser=await chromium.launch({channel:'msedge',headless:true});
try{
 const page=await browser.newPage({viewport:{width:1000,height:800}});const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.route('http://view.test/**',route=>{
  const path=new URL(route.request().url()).pathname;
  if(path==='/')return route.fulfill({contentType:'text/html',body:`<canvas id="canvas" tabindex="0" style="width:800px;height:600px"></canvas><button id="home">Home</button><div id="nav"></div><input id="text"><script type="importmap">{"imports":{"three":"/vendor/three.module.js","three/addons/controls/OrbitControls.js":"/vendor/OrbitControls.js","three/addons/controls/TransformControls.js":"/vendor/TransformControls.js"}}</script><script type="module">
  import {createViewport} from '/viewport/viewport.mjs';
  const c={current:null,unavailable:()=>true,abort(){},operation:null};
  window.v=createViewport(document.querySelector('canvas'),document.querySelector('#nav'),c,()=>{},()=>{});
  document.querySelector('#home').onclick=window.v.frame;
  </script>`});
  route.fulfill({contentType:'text/javascript',body:fs.readFileSync(root+path)});
 });
 await page.goto('http://view.test/');await page.waitForFunction(()=>window.v);
 const snap=()=>page.evaluate(()=>({p:v.camera.position.toArray(),t:v.orbit.target.toArray(),zoom:v.camera.zoom,kind:v.camera.type}));
 const near=(a,b)=>{assert.equal(a.kind,b.kind);for(const k of ['p','t'])a[k].forEach((n,i)=>assert(Math.abs(n-b[k][i])<1e-9));assert(Math.abs(a.zoom-b.zoom)<1e-9);};
 const start=await snap();await page.mouse.move(400,300);await page.mouse.down({button:'middle'});await page.mouse.move(500,340,{steps:30});await page.mouse.up({button:'middle'});
 const rotated=await snap();assert.notDeepEqual(start,rotated);assert.equal(await page.evaluate(()=>v.viewHistory.entries.length),1);
 await page.keyboard.press('[');near(await snap(),start);await page.keyboard.press(']');near(await snap(),rotated);
 for(let i=0;i<5;i++)await page.mouse.wheel(0,80);await page.waitForTimeout(300);
 assert.equal(await page.evaluate(()=>v.viewHistory.entries.length),2);await page.keyboard.press('[');near(await snap(),rotated);
 await page.evaluate(()=>v.projection());const ortho=await snap();assert.equal(ortho.kind,'OrthographicCamera');
 await page.keyboard.press('[');near(await snap(),rotated);await page.keyboard.press(']');near(await snap(),ortho);
 await page.locator('#text').focus();await page.keyboard.type('[]');assert.equal(await page.locator('#text').inputValue(),'[]');near(await snap(),ortho);
 await page.locator('canvas').focus();await page.mouse.wheel(0,100);await page.waitForTimeout(300);await page.keyboard.press('[');near(await snap(),ortho);
 await page.evaluate(async()=>{
  v.projection();
  const shape=(type,scale,entity_id,z,color)=>({type,scale,entity_id,shape_index:entity_id,body_index:-1,local_pose:[0,0,z,0,0,0,1],visual:true,color});
  await v.geometry.build({shapes:[shape('PLANE',[0,0,1],'ground',0,[.2,.2,.2]),shape('BOX',[.25,.25,.25],'box',.5,[1,0,0])]}, {check(){}},null,{body_q:[]});
 });
 await page.locator('#home').click();
 const home=await page.evaluate(async()=>{
  const THREE=await import('/vendor/three.module.js'),camera=v.camera;
  camera.updateMatrixWorld();
  const mesh=v.geometry.items.find(i=>i.entity==='box').mesh,bounds=new THREE.Box3().setFromObject(mesh),corners=[];
  for(const x of [bounds.min.x,bounds.max.x])for(const y of [bounds.min.y,bounds.max.y])for(const z of [bounds.min.z,bounds.max.z])corners.push(new THREE.Vector3(x,y,z).project(camera).toArray());
  const image=v.capture().canvas,pixels=image.getContext('2d').getImageData(0,0,image.width,image.height).data;
  let red=0;for(let i=0;i<pixels.length;i+=4)if(pixels[i]>100&&pixels[i]>2*pixels[i+1]&&pixels[i]>2*pixels[i+2])red++;
  return {position:camera.position.toArray(),target:v.orbit.target.toArray(),corners,red,distance:camera.position.distanceTo(v.orbit.target),far:camera.far};
 });
 console.log('home bounds:',JSON.stringify(home));
 assert.ok([...home.position,...home.target].every(Number.isFinite),'home camera must be finite');
 assert.ok(home.corners.every(p=>p.every(n=>Number.isFinite(n)&&Math.abs(n)<1)),'box must be inside the camera frustum');
 assert.ok(home.red>100,'box must render visible pixels after home');
 console.log('PASS: home ignores infinite ground and keeps the box visible');
 assert.deepEqual(errors,[]);console.log('PASS: real middle drag, wheel grouping, projection/zoom restoration, text exclusion, branching');
}finally{await browser.close();}
