import fs from 'node:fs';
import assert from 'node:assert/strict';
import {loadChromium,readTarget} from './browser/harness.mjs';
const chromium=await loadChromium();
const act=r=>r.command?.name==='interaction_update'?r.command.payload.action:r.command;
const url=readTarget(process.argv[2]).url,out=process.argv[3];fs.mkdirSync(out,{recursive:true});
const browser=await chromium.launch({channel:'msedge',headless:true});
const page=await browser.newPage({viewport:{width:1366,height:768}}),errors=[],messages=[],requests=[];
page.setDefaultTimeout(60000);page.on('pageerror',e=>errors.push(e.message));
page.on('websocket',ws=>{ws.on('framesent',e=>requests.push(JSON.parse(e.payload)));ws.on('framereceived',e=>messages.push(JSON.parse(e.payload)));});
const result={checks:[],errors};
try {
 await page.goto(url);await page.getByText('Connected · actual state',{exact:true}).waitFor();
 const original=messages.find(m=>m.type==='hello'),bench=original.scene.editable_statics.find(s=>s.name==='bench');
 await page.locator('#acquire').click();await page.getByText('You have control',{exact:true}).waitFor();
 await page.locator('.tree-target').filter({hasText:'bench / scene position'}).click();await page.locator('#targetX:enabled').waitFor();
 assert(await page.locator('[data-tool=rotate]').isDisabled());
 const point=await page.evaluate(async position=>{
  const THREE=await import('/vendor/three.module.js');const rect=document.getElementById('viewport').getBoundingClientRect();const camera=new THREE.PerspectiveCamera(45,rect.width/rect.height,.01,1000);camera.up.set(0,0,1);camera.position.set(1.6,-2,1.4);camera.lookAt(.25,0,.4);camera.updateMatrixWorld();
  const p=new THREE.Vector3(...position),factor=p.distanceTo(camera.position)*1.9*Math.tan(Math.PI*45/360)*(120/rect.height*3.5)/4;p.z+=.45*factor;p.project(camera);return{x:rect.x+(p.x+1)*rect.width/2,y:rect.y+(1-p.y)*rect.height/2};
 },bench.position);
 await page.mouse.move(point.x,point.y);await page.mouse.down();await page.mouse.move(point.x,point.y-12,{steps:20});await page.mouse.up();
 const nextZ=Number(await page.locator('#targetZ').inputValue());assert(Math.abs(nextZ-bench.position[2])>.001);
 assert.equal(requests.filter(r=>r.kind==='project_edit').length,0);
 assert.equal((await page.locator('#operationHistory').textContent()).split('bench / scene position').length-1,1);
 result.checks.push('static pointer drag only changes preview; one source operation record; rotation unavailable');
 await page.locator('#applyTarget').click();
 await page.waitForFunction(()=>document.getElementById('notice').textContent.includes('Connecting to the start state of the new scene'),{},{timeout:120000});
 await page.getByText('Connected · actual state',{exact:true}).waitFor();
 await page.waitForFunction(()=>document.querySelectorAll('.tree-target').length>0);
 const updated=messages.filter(m=>m.type==='hello').at(-1);assert.notEqual(updated.session_id,original.session_id);
 assert.equal(requests.filter(r=>r.kind==='project_edit').length,1);
 const sent=requests.find(r=>r.kind==='project_edit').edit.position;
 assert.deepEqual(updated.scene.editable_statics.find(s=>s.name==='bench').position,sent);
 const shapes=updated.scene.shapes.filter(s=>s.entity_id==='bench');assert(shapes.length>0);for(const s of shapes)assert(Math.abs(s.local_pose[2]-sent[2])<1e-6);
 assert.equal((await page.locator('#operationHistory').textContent()).split('bench / scene position').length-1,1);
 assert((await page.locator('#operationHistory').textContent()).includes('Accepted'));
 assert(await page.locator('#play').isDisabled());result.checks.push('one apply builds a new real CUDA worker; displayed collision pose matches position; lease is not transferred');
 await page.locator('#acquire').click();await page.getByText('You have control',{exact:true}).waitFor();
 await page.locator('.tree-target').filter({hasText:'/ TCP'}).first().click();await page.locator('#targetZ:enabled').waitFor();
 await page.locator('#play').click();await page.waitForTimeout(300);
 const canvas=await page.locator('#viewport').boundingBox();await page.mouse.move(canvas.x+canvas.width/2,canvas.y+canvas.height/2);await page.locator('#viewport').focus();await page.keyboard.press('g');
 for(let i=1;i<=12;i++){await page.mouse.move(canvas.x+canvas.width/2+i,canvas.y+canvas.height/2);await page.waitForTimeout(90);}
 await page.keyboard.press('Enter');await page.waitForTimeout(300);
 assert(requests.filter(r=>act(r)?.name==='tcp_target').length>2);
 assert.equal((await page.locator('#operationHistory').textContent()).split('/ TCP').length-1,1);
 result.checks.push('one running modal movement records one operation while multiple physical inputs continue');
 await page.locator('#play.running:not(.pending)').click();await page.waitForTimeout(300);
 await page.screenshot({path:out+'/static-position.png'});result.status=errors.length?'FAIL':'PASS';
}catch(e){result.status='FAIL';result.failure=e.stack;await page.screenshot({path:out+'/failure.png'});}
finally{fs.writeFileSync(out+'/browser.json',JSON.stringify({...result,requests,messages},null,2));console.log(JSON.stringify(result));await browser.close();}
