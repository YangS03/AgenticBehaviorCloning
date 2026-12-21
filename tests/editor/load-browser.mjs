import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {loadChromium,readTarget} from './browser/harness.mjs';
const chromium=await loadChromium();
const ready=readTarget(process.argv[2]),out=process.argv[3];fs.mkdirSync(out,{recursive:true});
// Software WebGL fallback: hosts without a GPU-backed session (e.g. started over SSH) still render the page.
const browser=await chromium.launch({channel:'msedge',headless:true,args:['--enable-unsafe-swiftshader']});
const result={schema:'ars.load-browser-evidence.v1',started:new Date().toISOString(),checks:[],errors:[],responses:[],times:{}};
const began=performance.now();let session=null,last=null,manifest=null;const pages=[];
try{
 const context=await browser.newContext({viewport:{width:1500,height:1000}});
 await context.addInitScript(()=>{
  window.loadMetrics={longTasks:[],firstGeometry:null};
  new PerformanceObserver(list=>{for(const entry of list.getEntries())if(window.loadMetrics.longTasks.length<1000)window.loadMetrics.longTasks.push({start:entry.startTime,duration:entry.duration});}).observe({type:'longtask',buffered:true});
  const observer=new MutationObserver(()=>{const text=document.getElementById('loadingText')?.textContent||'';if(window.loadMetrics.firstGeometry===null&&/Current view mode · [1-9][0-9]* \/ /.test(text))window.loadMetrics.firstGeometry=performance.now();});
  observer.observe(document,{subtree:true,childList:true,characterData:true});
 });
 const page=await context.newPage();pages.push(page);
 page.on('pageerror',e=>result.errors.push(e.message));
 page.on('response',async response=>{if(response.url().includes('/manifest/'))result.responses.push({path:new URL(response.url()).pathname,status:response.status(),bytes:Number(response.headers()['content-length']||0)});});
 page.on('websocket',ws=>ws.on('framereceived',e=>{const m=JSON.parse(e.payload);if(m.type==='hello'){session=m.session_id;manifest=m.manifest;if(!result.times.hello)result.times.hello=performance.now()-began;}if(m.type==='state'){last=m.state;if(!result.times.firstState)result.times.firstState=performance.now()-began;}}));
 await page.goto(ready.url);result.times.http=performance.now()-began;
 if(process.argv.includes('--failed')){
  await page.locator('#loading[data-status="FAILED"]').waitFor({timeout:15000});
  assert((await page.locator('#loadingText').textContent()).includes('failed'));
  assert(await page.locator('#retryStartup').isVisible());assert(await page.locator('#one').isDisabled());
  await page.screenshot({path:path.join(out,'startup-failure.png'),fullPage:true});
  const observer=await context.newPage();await observer.goto(ready.url.split('&startup=')[0]);await observer.locator('#loading[data-status="FAILED"]').waitFor({timeout:15000});assert(await observer.locator('#retryStartup').isVisible());await observer.close();
  result.checks.push('actual startup failure remains visible; writes disabled; every local page may restart (no startup owner token)');result.status='PASS';
 }else{
 await page.waitForTimeout(2000);console.log(JSON.stringify({phase:'initial',loading:await page.locator('#loading').textContent(),status:await page.locator('#loading').getAttribute('data-status'),connection:await page.locator('#connection').textContent(),errors:result.errors}));
 await page.locator('#loading[data-status="COMPLETE"]').waitFor({timeout:120000});
 await page.getByText('Connected · actual state',{exact:true}).waitFor({timeout:15000});result.times.complete=performance.now()-began;
 result.checks.push('manifest and required geometry complete');
 result.manifest={id:manifest.manifest_id,session_id:session,resources:manifest.resource_count,bytes:manifest.resource_bytes,pages:manifest.pages.length};
 result.targets=await page.locator('.tree-target').count();result.tcpTargets=await page.locator('.tree-target').filter({hasText:' / TCP'}).count();
 const before={step:last.step,generation:last.generation,history:last.history_version};
 const observer=await context.newPage();pages.push(observer);
 let secondSession=null;observer.on('websocket',ws=>ws.on('framereceived',e=>{const m=JSON.parse(e.payload);if(m.type==='hello')secondSession=m.session_id;}));
 await observer.goto(ready.url.split('&startup=')[0]);await observer.locator('#loading[data-status="COMPLETE"]').waitFor({timeout:120000});
 assert.equal(secondSession,session);await observer.close();
 await page.locator('#reconnect').click();await page.locator('#loading[data-status="COMPLETE"]').waitFor({timeout:120000});await page.waitForTimeout(400);
 assert.equal(last.step,before.step);assert.equal(last.generation,before.generation);assert.equal(last.history_version,before.history);result.checks.push('observer close and reconnect preserve session, generation and step');
 await page.locator('#collisions').check();await page.locator('#loading[data-status="COMPLETE"]').waitFor({timeout:120000});await page.locator('#collisions').uncheck();await page.locator('#loading[data-status="COMPLETE"]').waitFor({timeout:120000});
 assert.equal(last.step,before.step);result.checks.push('collision display does not step');
 await page.locator('#home').click();await page.screenshot({path:path.join(out,'scene.png'),fullPage:true});
 if(manifest.resource_count>0){
  const fault=await context.newPage();pages.push(fault);let injected=false,firstStateAt=null,firstResourceAt=null;
  fault.on('websocket',ws=>ws.on('framereceived',e=>{if(JSON.parse(e.payload).type==='state'&&firstStateAt===null)firstStateAt=performance.now();}));
  await fault.route('**/resources/**',async route=>{if(!injected&&(await fault.locator('#tree').textContent()).trim()){injected=true;await new Promise(resolve=>setTimeout(resolve,750));firstResourceAt=performance.now();await route.fulfill({status:503,body:'controlled resource failure'});}else await route.continue();});
  await fault.goto(ready.url.split('&startup=')[0]);await fault.locator('#loading[data-status="PARTIAL"]').waitFor({timeout:120000});
  assert((await fault.locator('#tree').textContent()).trim().length>0);assert(firstStateAt!==null&&firstStateAt<firstResourceAt);
  assert(await fault.locator('#one').isDisabled());
  await fault.locator('#retryResources').click();await fault.locator('#loading[data-status="COMPLETE"]').waitFor({timeout:120000});
  assert.equal(last.step,before.step);assert.equal(last.generation,before.generation);assert.equal(last.history_version,before.history);
  result.checks.push('state precedes delayed resource; partial failure gates writes; resource-only retry preserves physics identity');
  await fault.close();
 }
 const cdp=await context.newCDPSession(page);await cdp.send('Performance.enable');result.browserMetrics=(await cdp.send('Performance.getMetrics')).metrics.filter(m=>['JSHeapUsedSize','JSHeapTotalSize','Nodes','Documents'].includes(m.name));
 const geometrySource=fs.readFileSync(new URL('../../src/ars/front/editor/web/viewport/geometry.mjs',import.meta.url),'utf8'),shellSource=fs.readFileSync(new URL('../../src/ars/front/editor/web/viewport/cloth-shell.mjs',import.meta.url),'utf8');
 const geometryCheck=await page.evaluate(async ([source,shell])=>{
  const THREE=await import(location.origin+'/vendor/three.module.js');
  // geometry.mjs imports ./cloth-shell.mjs; a blob module cannot resolve relative specifiers, so inline both.
  const three="from '"+location.origin+"/vendor/three.module.js'",shellUrl=URL.createObjectURL(new Blob([shell.replaceAll("from 'three'",three)],{type:'text/javascript'}));
  const url=URL.createObjectURL(new Blob([source.replaceAll("from 'three'",three).replace("from './cloth-shell.mjs'","from '"+shellUrl+"'")],{type:'text/javascript'}));
  try{
   const {GeometryView}=await import(url),g=new GeometryView(new THREE.Scene()),vertices=new Float32Array([0,0,0,1,0,0,0,1,0]),indices=new Uint32Array([0,1,2]);
   const desc={assets:{one:{vertices:{id:'v',dtype:'<f4'},indices:{id:'i',dtype:'<u4'}}},deformables:[],shapes:[1,3].map((scale,i)=>({shape_index:i,entity_id:'item'+i,type:'MESH',body_index:-1,local_pose:[i,0,0,0,0,0,1],scale:[scale,2,1],visual:true,collision:false,color:[1,1,1],asset_id:'one'}))};
   const pending=[];const building=g.build(desc,{get:key=>new Promise(resolve=>pending.push(()=>resolve((key.id==='v'?vertices:indices).buffer))),check(){}},()=>{},{body_q:[]});
   await new Promise(resolve=>setTimeout(resolve,0));const stateBeforeGeometry=g.items[1].placeholder&&g.items[1].mesh.matrix.elements[12]===1;
   for(const release of pending)release();await building;
   const reference=new THREE.BufferGeometry();reference.setAttribute('position',new THREE.BufferAttribute(vertices,3));reference.setIndex(new THREE.BufferAttribute(indices,1));reference.computeVertexNormals();const normalMatch=Array.from(reference.attributes.normal.array).every((n,i)=>n===g.items[0].mesh.geometry.attributes.normal.array[i]);reference.dispose();
   const shared=g.items[0].mesh.geometry===g.items[1].mesh.geometry,unmodified=vertices[3]===1,scales=g.items.map(i=>i.mesh.matrix.elements[0]);let disposed=0;g.items[0].mesh.geometry.addEventListener('dispose',()=>disposed++);g.clear();
   return {shared,unmodified,scales,disposed,normalMatch,stateBeforeGeometry};
  }finally{URL.revokeObjectURL(url);}
 },[geometrySource,shellSource]);
 assert.deepEqual(geometryCheck,{shared:true,unmodified:true,scales:[1,3],disposed:1,normalMatch:true,stateBeforeGeometry:true});result.geometrySharing=geometryCheck;
 result.checks.push('actual GeometryView shares geometry, isolates scale and disposes once');
 result.loadMetrics=await page.evaluate(()=>window.loadMetrics);
 result.render_status='PASS';
 if(!process.argv.includes('--render-only')){
 await page.locator('#acquire').click();await page.getByText('You have control',{exact:true}).waitFor();
 await page.locator('#one').click();await page.waitForFunction(step=>document.getElementById('step').textContent.startsWith(String(step+1)+' steps'),before.step);
 result.checks.push('real leased one-step command advances exactly one step');
 await page.getByText('Run & session',{exact:true}).click();await page.locator('#reset').click();await page.locator('#confirmYes').click();await page.waitForFunction(g=>document.getElementById('identity').textContent.includes('generation '+String(g+1)),before.generation);
 result.checks.push('reset changes generation');
 }
 assert.deepEqual(result.errors,[]);assert(result.responses.every(r=>r.bytes<=1048576));result.status='PASS';
 }
}catch(error){result.status='FAIL';result.error=error.stack;for(const page of pages)if(!page.isClosed())await page.screenshot({path:path.join(out,'failure.png'),fullPage:true}).catch(()=>{});process.exitCode=1;}
finally{result.duration_s=(performance.now()-began)/1000;fs.writeFileSync(path.join(out,'browser.json'),JSON.stringify(result,null,2));await browser.close();console.log(JSON.stringify({status:result.status,checks:result.checks,errors:result.errors,error:result.error,targets:result.targets,tcpTargets:result.tcpTargets,times:result.times}));}


