import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {loadChromium,readTarget} from './browser/harness.mjs';
const chromium=await loadChromium();
const act=r=>r.command?.name==='interaction_update'?r.command.payload.action:r.command;
const ready=readTarget(process.argv[2]),out=path.resolve(process.argv[3]);fs.mkdirSync(out,{recursive:true});
const browser=await chromium.launch({channel:'msedge',headless:true});const page=await browser.newPage({viewport:{width:1366,height:768}}),errors=[],requests=[],messages=[];
page.setDefaultTimeout(60000);page.on('pageerror',e=>errors.push(e.message));page.on('websocket',ws=>{ws.on('framesent',e=>{const r=JSON.parse(e.payload);if(r.command)requests.push(r);});ws.on('framereceived',e=>{const r=JSON.parse(e.payload);if(['state','result'].includes(r.type))messages.push(r);});});
const result={checks:[],errors};
try{
 await page.goto(ready.url);await page.getByText('Connected · actual state',{exact:true}).waitFor();await page.locator('#acquire').click();await page.getByText('You have control',{exact:true}).waitFor();
 const target=page.locator('.tree-target').filter({hasText:'body spring'}).first();await target.click();await page.locator('#attach').click();await page.locator('#targetX:enabled').waitFor();
 const x=Number(await page.locator('#targetX').inputValue());await page.locator('#targetX').fill(String(x+.05));await page.locator('#applyTarget').click();await page.waitForTimeout(300);
 await page.locator('#play').click();await page.waitForTimeout(1500);await page.locator('#play.running:not(.pending)').click();await page.waitForFunction(()=>document.querySelector('#playback').textContent==='Paused');
 assert(requests.some(r=>act(r)?.name==='rigid_drag'&&act(r).payload.position[0]>x+.04));
 const states=messages.filter(r=>r.type==='state').map(r=>r.state);assert(states.some(s=>s.step>0));result.checks.push('rigid target accepted and worker advanced');
 await target.click();await page.locator('#detach').click();await page.locator('#attach:enabled').waitFor();result.checks.push('rigid release observed');
 const n=requests.length;await page.locator('#viewport').focus();await page.keyboard.press('g');assert.match(await page.locator('#notice').innerText(),/first/);assert.equal(requests.length,n);result.checks.push('unbound keyboard input rejected');
 await page.locator('#attach').click();await page.locator('#targetX:enabled').waitFor();await page.locator('#viewport').focus();await page.keyboard.press('g');await page.mouse.move(500,350);await page.mouse.move(530,350,{steps:4});await page.keyboard.press('x');await page.mouse.move(550,350);await page.keyboard.press('Escape');assert.equal(requests.filter(r=>act(r)?.name==='rigid_drag').length,3);result.checks.push('paused keyboard modal cancel emits no target');
 await page.screenshot({path:path.join(out,'rigid.png')});result.status=errors.length?'FAIL':'PASS';
}catch(e){result.status='FAIL';result.failure=e.stack;await page.screenshot({path:path.join(out,'failure.png')});}
finally{result.requests=requests;result.messages=messages;fs.writeFileSync(path.join(out,'browser.json'),JSON.stringify(result,null,2));console.log(JSON.stringify({status:result.status,checks:result.checks,errors,failure:result.failure}));await browser.close();}
