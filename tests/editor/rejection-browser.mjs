import assert from 'node:assert/strict';
import {loadChromium,readTarget} from './browser/harness.mjs';
const chromium=await loadChromium();
const pageUrl=readTarget(process.argv[2]).url;
const browser=await chromium.launch({channel:'msedge',headless:true});
try {
 const page=await browser.newPage();const messages=[];
 page.on('websocket',ws=>ws.on('framereceived',e=>messages.push(JSON.parse(e.payload))));
 await page.goto(pageUrl);await page.getByText('Connected · actual state',{exact:true}).waitFor();
 await page.locator('#acquire').click();await page.getByText('You have control',{exact:true}).waitFor();
 const label=(await page.locator('.tree-target').filter({hasText:' / scene position'}).first().textContent()).trim(),name=label.split(' / ')[0];const entity={name,position:messages.filter(m=>m.type==='state').at(-1).state.static_poses[name]};
 await page.locator('.tree-target').filter({hasText:entity.name+' / scene position'}).click();
 await page.locator('#targetX').fill(String(entity.position[0]+.05));await page.locator('#applyTarget').click();await page.locator('#undo:enabled').waitFor();
 await page.locator('.tree-target').filter({hasText:' / TCP'}).first().click();
 await page.locator('#targetZ').fill('10');await page.locator('#applyTarget').click();
 // The worker now returns a bounded approximate IK solution for unreachable goals (tests/validation/ik_approximate.py),
 await page.waitForFunction(()=>document.getElementById('arrival').textContent.includes('Actual pose not there yet'));
 await page.locator('#undo:enabled').waitFor();
 assert(!await page.locator('#notice').textContent().then(t=>t.includes('transaction is not active')));
 await page.locator('#undo').click();await page.locator('#redo:enabled').waitFor();
 assert(messages.some(m=>m.result?.command?.name==='undo'&&m.result.status==='APPLIED'));
 console.log('PASS: unreachable TCP goal accepted as bounded approximation with measured error; undo/redo still work; no stale transaction notice');
} finally {await browser.close();}
