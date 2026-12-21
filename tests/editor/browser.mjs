// Real browser acceptance; caller supplies a ready-file path and an external evidence directory.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {loadChromium,readTarget} from './browser/harness.mjs';
const chromium=await loadChromium();
const act=r=>r.command?.name==='interaction_update'?r.command.payload.action:r.command;
const until=async(test,ms=20000)=>{const start=Date.now();while(!test()){if(Date.now()-start>ms)throw Error('timed out waiting for '+test);await new Promise(r=>setTimeout(r,50));}};
const ready=readTarget(process.argv[2]),out=path.resolve(process.argv[3]);fs.mkdirSync(out,{recursive:true});
const browser=await chromium.launch({channel:'msedge',headless:true});
const page=await browser.newPage({viewport:{width:1366,height:768}}),errors=[],messages=[],requests=[];
page.setDefaultTimeout(60000);
page.on('pageerror',e=>errors.push(e.message));
page.on('websocket',ws=>{ws.on('framereceived',e=>{try{const m=JSON.parse(e.payload);if(m.type!=='hello')messages.push(m);}catch{}});ws.on('framesent',e=>{try{const m=JSON.parse(e.payload);if(!String(m.schema).startsWith('ars.editor-hello.'))requests.push(m);}catch{}});});
const result={errors,checks:[],requests,receipts:[]};
try{
  await page.goto(ready.url);await page.getByText('Connected · actual state',{exact:true}).waitFor({timeout:60000});
  await page.waitForFunction(()=>document.querySelectorAll('.tree-target').length>0);
  await page.locator('#acquire').click();await page.getByText('You have control',{exact:true}).waitFor();
  const tcp=page.locator('.tree-target').filter({hasText:'/ TCP'}).first();await tcp.click();await page.locator('#targetX:enabled').waitFor();
  const initial=Number(await page.locator('#targetZ').inputValue());
  await page.locator('#targetZ').fill(String(initial+.01));await page.waitForTimeout(500);
  assert.equal(requests.filter(r=>act(r)?.name==='tcp_target').length,0);result.checks.push('paused numeric preview emits no target');
  await page.locator('#applyTarget').click();await until(()=>requests.filter(r=>act(r)?.name==='tcp_target').length>0);await page.waitForFunction(()=>document.querySelector('#accepted').dataset.pose!=='');
  assert.equal(requests.filter(r=>act(r)?.name==='tcp_target').length,1);result.checks.push('explicit numeric application uses existing tcp_target');
  await page.locator('[data-tool=rotate]').click();await page.waitForTimeout(500);assert.equal(await page.locator('[data-tool=rotate]').getAttribute('aria-pressed'),'true');
  const count=requests.length;await page.locator('#projection').click();await page.locator('#navigation button').first().click();await page.locator('#focus').click();await page.waitForTimeout(200);assert.equal(requests.length,count);result.checks.push('navigation/focus/projection do not write physics');
  await page.locator('[data-tool=translate]').click();
  const region=page.locator('.tree-target').filter({hasText:'/ left'}).first();
  if(await region.count()){
    await region.click();await page.locator('#attach:enabled').waitFor();await page.locator('#attach').click();await page.locator('#targetZ:enabled').waitFor({timeout:30000});
    const z=Number(await page.locator('#targetZ').inputValue());await page.locator('#targetZ').fill(String(z+.015));await page.locator('#applyTarget').click();
    await page.waitForTimeout(600);await tcp.click();await region.click();assert.match(await page.locator('#constraintStatus').innerText(),/ on/);result.checks.push('region selection leaves constraint active');
    await page.locator('#one').click();await page.waitForTimeout(1000);await page.locator('#detach').click();await page.locator('#attach:enabled').waitFor();result.checks.push('real region move/step/release');
  }
  await tcp.click();
  const before=requests.length;await page.keyboard.press('Control+K');await page.locator('#commandInput').fill('eval alert(1)');await page.locator('#commandInput').press('Enter');await page.waitForTimeout(100);assert.equal(requests.length,before);result.checks.push('unregistered command rejected');
  await page.screenshot({path:path.join(out,'workspace.png')});
  for(const [w,h] of [[1366,768],[1920,1080]])for(const zoom of [1,1.25,1.5]){
    await page.setViewportSize({width:Math.round(w/zoom),height:Math.round(h/zoom)});await page.waitForTimeout(100);
    const layout=await page.evaluate(()=>{const box=id=>{const r=document.getElementById(id).getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height};};return {viewport:box('viewport'),pause:box('play'),target:box('targetZ'),width:innerWidth,height:innerHeight,scroll:document.documentElement.scrollWidth};});
    assert(layout.viewport.h>100);assert(layout.pause.y+layout.pause.h<=layout.height);assert(layout.target.y+layout.target.h<=layout.height);assert(layout.scroll<=layout.width);result.checks.push({layout:[w,h,zoom],actual:layout});
    await page.screenshot({path:path.join(out,`layout-${w}-${zoom}.png`)});
  }
  await page.locator('#reset').evaluate(b=>b.click());await page.locator('#confirmYes').click();await page.waitForFunction(()=>document.querySelector('#targetName').textContent==='No selection');result.checks.push('reset invalidates selection');
  result.status=errors.length?'FAIL':'PASS';
}catch(error){result.status='FAIL';result.failure=error.stack;await page.screenshot({path:path.join(out,'failure.png')});}
finally{result.receipts=messages.filter(m=>m.type==='result');result.lastState=messages.filter(m=>m.type==='state').at(-1)?.state;fs.writeFileSync(path.join(out,'browser.json'),JSON.stringify(result,null,2));console.log(JSON.stringify({status:result.status,checks:result.checks,errors,failure:result.failure}));await browser.close();}
