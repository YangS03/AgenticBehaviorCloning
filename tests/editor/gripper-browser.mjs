// Real-page gripper handle: handles exist only for robots whose description publishes gripper finger facts,
// a drag previews a new channel value, release writes one actuators command for the whole channel and the
// worker inputs follow; Esc cancels without a command. Args: editor-ready.json, output dir, optional TCP name filter; ARS_PLAYWRIGHT_MODULE.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {loadChromium,readTarget} from './browser/harness.mjs';
const chromium=await loadChromium();
const act=r=>r.command?.name==='interaction_update'?r.command.payload.action:r.command;
const ready=readTarget(process.argv[2]),out=path.resolve(process.argv[3]);fs.mkdirSync(out,{recursive:true});
const browser=await chromium.launch({channel:'msedge',headless:true});
const page=await browser.newPage({viewport:{width:1600,height:1000}}),errors=[],requests=[],states=[];
page.setDefaultTimeout(60000);page.on('pageerror',e=>errors.push(e.message));
page.on('websocket',ws=>{ws.on('framesent',e=>{try{const m=JSON.parse(e.payload);if(m.command)requests.push(m);}catch{}});ws.on('framereceived',e=>{try{const m=JSON.parse(e.payload);if(m.type==='state')states.push(m.state);if(states.length>50)states.shift();}catch{}});});
const result={checks:[],errors};
const value=async()=>Number(await page.locator('#gripperValue').inputValue());
try{
  await page.goto(ready.url);await page.getByText('Connected · actual state',{exact:true}).waitFor({timeout:120000});
  await page.locator('#acquire').click();await page.getByText('You have control',{exact:true}).waitFor();
  await page.locator('.tree-target').filter({hasText:process.argv[4]||'/ TCP'}).first().click();await page.locator('#gripperValue').waitFor();
  assert(await page.locator('#gripperHandleNote').isHidden(),'robot description must publish gripper finger facts');
  await page.locator('#focus').click();
  const box=await page.locator('#viewport').boundingBox(),cx=box.x+box.width/2,cy=box.y+box.height/2;
  await page.mouse.move(cx,cy);for(let i=0;i<12;i++){await page.mouse.wheel(0,-120);await page.waitForTimeout(50);}
  await page.waitForTimeout(400);
  const sample=async step=>{const found=[];for(let y=cy-220;y<=cy+220;y+=step)for(let x=cx-300;x<=cx+300;x+=step){await page.mouse.move(x,y);if(await page.evaluate(()=>document.getElementById('viewport').style.cursor==='move'))found.push([x,y]);}return found;};
  // Exclusive tools: with translate (the default) the scale handle is hidden; S switches to the gripper tool.
  assert.equal(await page.locator('[data-tool="translate"]').getAttribute('aria-pressed'),'true');
  assert.equal((await sample(16)).length,0,'gripper handle must be hidden while translating');
  await page.keyboard.press('s');
  assert.equal(await page.locator('[data-tool="gripper"]').getAttribute('aria-pressed'),'true','S selects the gripper tool');
  result.checks.push('translate shows no gripper handle; S selects the gripper tool');
  const hits=await sample(8);
  assert(hits.length>0,'no gripper handle under the pointer');result.checks.push(`handles found at ${hits.length} sampled points`);
  await page.screenshot({path:path.join(out,'gripper-handles.png'),clip:{x:cx-300,y:cy-220,width:600,height:440}});
  // Drag the middle of the first hit cluster in the screen direction that changes the previewed value.
  const [hx,hy]=hits[Math.floor(hits.length/4)],start=await value(),before=requests.length;
  let moved=null;
  for(const [dx,dy] of [[40,0],[-40,0],[0,40],[0,-40]]){
    await page.mouse.move(hx,hy);await page.mouse.down();await page.mouse.move(hx+dx,hy+dy,{steps:8});await page.waitForTimeout(100);
    const preview=await value();
    if(Math.abs(preview-start)>1e-6){moved={dx,dy,preview};break;}
    await page.keyboard.press('Escape');await page.mouse.up();
  }
  assert(moved,'dragging the handle must change the previewed gripper value');
  await page.keyboard.press('Escape');await page.mouse.up();await page.waitForTimeout(400);
  assert.equal(await value(),start);assert.equal(requests.filter(r=>act(r)?.name==='actuators').length,requests.slice(0,before).filter(r=>act(r)?.name==='actuators').length);
  result.checks.push('Esc during a drag restores the value and sends no actuators command');
  await page.mouse.move(hx,hy);await page.mouse.down();await page.mouse.move(hx+moved.dx,hy+moved.dy,{steps:8});const preview=await value();await page.mouse.up();
  const until=async(test,ms=20000)=>{const t=Date.now();while(!test()){if(Date.now()-t>ms)throw Error('timed out');await new Promise(r=>setTimeout(r,50));}};
  await until(()=>requests.some(r=>act(r)?.name==='actuators'));
  const writes=requests.filter(r=>act(r)?.name==='actuators').map(act);assert.equal(writes.length,1);
  const values=Object.values(writes[0].payload.values);assert(values.length>0&&values.every(v=>Math.abs(v-preview)<1e-3),'all channel actuators get the previewed value');
  result.checks.push(`release sends one actuators write ${JSON.stringify(writes[0].payload.values)} (start ${start})`);
  await until(()=>{const s=states.at(-1),inputs=s?.model_robots?.find(r=>r.instance===writes[0].payload.instance)?.inputs;return inputs&&Object.entries(writes[0].payload.values).every(([k,v])=>Math.abs(inputs[k]-v)<1e-3);});
  result.checks.push('worker inputs follow the released value');
  // Forced reset: back out along the gripper approach (tcp_target), then write the finger joints (joint_positions).
  const resetFrom=requests.length;
  await page.locator('#gripperReset').click();
  await until(()=>requests.slice(resetFrom).some(r=>act(r)?.name==='joint_positions'),30000);
  const sentReset=requests.slice(resetFrom).map(act).filter(Boolean),retreat=sentReset.find(c=>c.name==='tcp_target'),joints=sentReset.find(c=>c.name==='joint_positions');
  assert(retreat&&sentReset.indexOf(retreat)<sentReset.indexOf(joints),'retreat before the joint write');
  assert(Object.keys(joints.payload.values).length>0);
  await page.getByText('Gripper reset').first().waitFor({timeout:30000});
  result.checks.push(`forced reset: tcp_target retreat then joint_positions ${JSON.stringify(joints.payload.values)}`);
  assert.deepEqual(errors,[]);result.status='PASS';
}catch(error){result.status='FAIL';result.failure=error.stack;await page.screenshot({path:path.join(out,'failure.png')}).catch(()=>{});}
console.log(JSON.stringify(result));await browser.close();
