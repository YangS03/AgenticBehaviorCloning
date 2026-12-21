import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {loadChromium,readTarget} from './browser/harness.mjs';
const chromium=await loadChromium();
const act=r=>r.command?.name==='interaction_update'?r.command.payload.action:r.command;
const ready=readTarget(process.argv[2]),out=path.resolve(process.argv[3]);fs.mkdirSync(out,{recursive:true});
const browser=await chromium.launch({channel:'msedge',headless:true});const page=await browser.newPage({viewport:{width:1366,height:768}}),requests=[],states=[],errors=[];
page.on('pageerror',e=>errors.push(e.message));page.on('websocket',ws=>{ws.on('framesent',e=>{const m=JSON.parse(e.payload);if(m.command)requests.push(m);});ws.on('framereceived',e=>{const m=JSON.parse(e.payload);if(m.type==='state')states.push(m.state);});});
const result={checks:[],errors};
try{
 await page.goto(ready.url);await page.getByText('Connected · actual state',{exact:true}).waitFor();await page.locator('#acquire').click();await page.getByText('You have control',{exact:true}).waitFor();await page.locator('.tree-target').filter({hasText:'/ TCP'}).first().click();await page.locator('#targetZ:enabled').waitFor();
 const position=JSON.parse(await page.locator('#draft').getAttribute('data-pose')).slice(0,3);
 const point=await page.evaluate(async position=>{
   const THREE=await import('/vendor/three.module.js');const rect=document.getElementById('viewport').getBoundingClientRect();const camera=new THREE.PerspectiveCamera(45,rect.width/rect.height,.01,1000);camera.up.set(0,0,1);camera.position.set(1.6,-2,1.4);camera.lookAt(.25,0,.4);camera.updateMatrixWorld();
   const p=new THREE.Vector3(...position),factor=p.distanceTo(camera.position)*1.9*Math.tan(Math.PI*45/360)*(120/rect.height*3.5)/4;
   p.z+=.45*factor;p.project(camera);return {x:rect.x+(p.x+1)*rect.width/2,y:rect.y+(1-p.y)*rect.height/2};
 },position);
 await page.mouse.move(point.x,point.y);await page.mouse.down();await page.mouse.move(point.x,point.y-10,{steps:10});await page.mouse.up();await page.waitForTimeout(200);
 const after=Number(await page.locator('#targetZ').inputValue());assert(Math.abs(after-position[2])>.001,'gizmo must change draft');assert.equal(requests.filter(r=>act(r)?.name==='tcp_target').length,0);result.checks.push('real mouse gizmo drag edits paused preview, normal pointerup ends');
 await page.locator('#applyTarget').click();await page.waitForFunction(()=>document.querySelector('#accepted').dataset.pose!=='');result.checks.push('mouse draft explicitly accepted through same tcp_target');
 await page.locator('#play').click();await page.waitForTimeout(500);
 const beforeContinuous=requests.filter(r=>act(r)?.name==='tcp_target').length;
 await page.mouse.move(point.x,point.y-10);await page.mouse.down();
 for(let i=1;i<=20;i++){await page.mouse.move(point.x,point.y-10-i*.4);await page.waitForTimeout(50);}
 await page.mouse.up();await page.waitForTimeout(350);
 assert(requests.filter(r=>act(r)?.name==='tcp_target').length>beforeContinuous+1,'running drag must emit intermediate and final goals');
 result.checks.push('running mouse drag emits multiple coalesced goals and final target');
 await page.locator('#play.running:not(.pending)').click();await page.waitForTimeout(400);assert(states.some(s=>s.step>0));result.checks.push('accepted mouse target followed by actual worker steps');
 await page.locator('.tree-target').filter({hasText:'/ TCP'}).first().click();await page.locator('#viewport').focus();await page.keyboard.press('g');
 await page.locator('[data-tool=select]').click();await page.waitForTimeout(150);
 const beforeOrbit=await page.locator('#viewport').screenshot();
 await page.mouse.move(400,400);await page.mouse.down({button:'middle'});await page.mouse.move(460,420,{steps:8});await page.mouse.up({button:'middle'});await page.waitForTimeout(150);
 assert(!beforeOrbit.equals(await page.locator('#viewport').screenshot()),'tool switch must restore camera input');result.checks.push('keyboard modal tool switch restores mouse navigation');
 await page.screenshot({path:path.join(out,'pointer.png')});result.status=errors.length?'FAIL':'PASS';
}catch(e){result.status='FAIL';result.failure=e.stack;await page.screenshot({path:path.join(out,'failure.png')});}
finally{result.requests=requests;result.states=states;fs.writeFileSync(path.join(out,'browser.json'),JSON.stringify(result,null,2));console.log(JSON.stringify({status:result.status,checks:result.checks,failure:result.failure,errors}));await browser.close();}
