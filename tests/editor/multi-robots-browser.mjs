import assert from 'node:assert/strict';
import {loadChromium,readTarget} from './browser/harness.mjs';
const chromium=await loadChromium();
const pageUrl=readTarget(process.argv[2]).url;
const browser=await chromium.launch({channel:'msedge',headless:true});
try{
 const page=await browser.newPage({viewport:{width:1440,height:1000}}),errors=[],messages=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('websocket',ws=>ws.on('framereceived',e=>messages.push(JSON.parse(e.payload))));
 await page.goto(pageUrl);await page.getByText('Connected · actual state',{exact:true}).waitFor();
 assert.equal(await page.locator('.tree-target').filter({hasText:' / TCP'}).count(),4);
 await page.locator('#acquire').click();await page.getByText('You have control',{exact:true}).waitFor();
 for(const instance of ['franka-panda','yam-linear-4310','ur5e','kuka-iiwa-14']){
  await page.locator('.tree-target').filter({hasText:instance+' / TCP'}).click();await page.locator('#targetX:enabled').waitFor();
  const x=Number(await page.locator('#targetX').inputValue());await page.locator('#targetX').fill(String(x+.005));await page.locator('#applyTarget').click();await page.locator('#undo:enabled').waitFor();
 }
 for(let i=0;i<4;i++){await page.locator('#undo:enabled').click();await page.waitForTimeout(600);}
 for(let i=0;i<4;i++){await page.locator('#redo:enabled').click();await page.waitForTimeout(600);}
 assert.equal(messages.filter(m=>m.result?.command?.name==='undo'&&m.result.status==='APPLIED').length,4);
 assert.equal(messages.filter(m=>m.result?.command?.name==='redo'&&m.result.status==='APPLIED').length,4);
 assert.deepEqual(errors,[]);
 await page.screenshot({path:process.argv[3],fullPage:true});
 console.log('PASS: four visible TCP targets, each numeric apply, four undo and redo receipts, no JS errors');
 await page.getByText('Run & session',{exact:true}).click();await page.locator('#reset').click();await page.locator('#confirmYes').click();await page.waitForTimeout(500);
}finally{await browser.close();}
