// Real-page render stream in the redesigned workspace: switch the viewport to a server renderer, frames are
// painted under the overlay, the status cell reports them, and switching back restores raster.
// Args: editor-ready.json, output dir, optional renderer id (default newton_warp); ARS_PLAYWRIGHT_MODULE.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {loadChromium,readTarget} from './browser/harness.mjs';
const chromium=await loadChromium();
const ready=readTarget(process.argv[2]),out=path.resolve(process.argv[3]),renderer=process.argv[4]||'newton_warp';fs.mkdirSync(out,{recursive:true});
const browser=await chromium.launch({channel:'msedge',headless:true});
const page=await browser.newPage({viewport:{width:1366,height:768}}),errors=[];let frames=0;
page.setDefaultTimeout(60000);page.on('pageerror',e=>errors.push(e.message));
page.on('websocket',ws=>ws.on('framereceived',e=>{if(typeof e.payload!=='string')frames++;}));
const result={checks:[],errors};
try{
  await page.goto(ready.url);await page.getByText('Connected · actual state',{exact:true}).waitFor({timeout:120000});
  const option=page.locator(`#renderMode option[value="${renderer}"]`);
  assert.equal(await option.count(),1,'renderer not offered');assert(!await option.isDisabled(),'renderer declared unsupported: '+await option.getAttribute('title'));
  await page.locator('#renderMode').selectOption(renderer);
  // The preparation card (same as scene start-up) shows at once and while the worker builds the renderer.
  await page.locator('#streamLoading').waitFor({state:'visible',timeout:5000});
  const stages=new Set();
  const poll=setInterval(()=>page.locator('#streamLoadingText').textContent().then(t=>t&&stages.add(t.split(' · ')[0])).catch(()=>{}),100);
  await page.waitForFunction(()=>!document.getElementById('streamLayer').hidden,null,{timeout:180000});
  clearInterval(poll);
  await page.locator('#streamLoading').waitFor({state:'hidden',timeout:10000});
  result.checks.push('preparation card shown, then hidden at the first frame; stages seen: '+[...stages].join(' → '));
  // Frames follow view requests (identical views are deduplicated), so orbit the camera to request new ones.
  const box=await page.locator('#viewport').boundingBox(),cx=box.x+box.width/2,cy=box.y+box.height/2,first=frames;
  await page.mouse.move(cx,cy);await page.mouse.down({button:'middle'});
  for(let i=0;i<40;i++){await page.mouse.move(cx+i*6,cy+Math.sin(i/4)*30);await page.waitForTimeout(50);}
  await page.mouse.up({button:'middle'});await page.waitForTimeout(1000);
  assert(frames-first>5,'frames while orbiting: '+(frames-first));
  const status=await page.locator('#streamStatus').textContent();assert(status.trim().length>0,'stream status cell empty');
  result.checks.push(`server frames painted under the overlay (${frames} frames, status "${status.trim()}")`);
  await page.screenshot({path:path.join(out,'stream.png')});
  await page.locator('#renderMode').selectOption('raster');await page.waitForFunction(()=>document.getElementById('streamLayer').hidden);
  const before=frames;await page.waitForTimeout(1500);assert(frames-before<=2,'frames keep arriving after raster');
  result.checks.push('switching back to raster stops the stream');
  assert.deepEqual(errors,[]);result.status='PASS';
}catch(error){result.status='FAIL';result.failure=error.stack;await page.screenshot({path:path.join(out,'failure.png')}).catch(()=>{});}
console.log(JSON.stringify(result));await browser.close();
