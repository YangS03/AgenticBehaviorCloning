// Real-page TCP blockage diagnosis: a TCP goal below the ground is accepted (IK solves it exactly) but the TCP stops
// at the contact; the inspector says it is blocked and "Set target to current position" stops the arm pushing.
// Args: editor-ready.json, output dir, goal z below a support surface (default -0.05), optional TCP filter; ARS_PLAYWRIGHT_MODULE.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {loadChromium,readTarget} from './browser/harness.mjs';
const chromium=await loadChromium();
const ready=readTarget(process.argv[2]),out=path.resolve(process.argv[3]);fs.mkdirSync(out,{recursive:true});
const browser=await chromium.launch({channel:'msedge',headless:true,args:['--enable-unsafe-swiftshader']});
const page=await browser.newPage({viewport:{width:1366,height:768}}),errors=[];
page.setDefaultTimeout(60000);page.on('pageerror',e=>errors.push(e.message));
const result={checks:[],errors};
try{
  await page.goto(ready.url);await page.getByText('Connected · actual state',{exact:true}).waitFor({timeout:120000});
  await page.locator('#acquire').click();await page.getByText('You have control',{exact:true}).waitFor();
  await page.locator('.tree-target').filter({hasText:process.argv[5]||'/ TCP'}).first().click();
  await page.locator('[data-tool="translate"]').click();
  await page.locator('#targetZ').fill(process.argv[4]||'-0.05');await page.locator('#applyTarget').click();
  await page.locator('#play').click();
  await page.locator('#targetStatus').filter({hasText:'TCP blocked'}).waitFor({timeout:30000});
  const text=(await page.locator('#targetStatus').innerText()).replace(/\s+/g,' ');
  assert.match(await page.locator('#arrival').innerText(),/blocked/);
  result.checks.push('goal under the ground reported: '+text.slice(0,80));
  await page.getByRole('button',{name:'Set target to current position'}).click();
  await page.waitForFunction(()=>!document.getElementById('targetStatus').textContent.includes('blocked'),null,{timeout:30000});
  await page.waitForTimeout(1500);
  assert(!(await page.locator('#targetStatus').innerText()).includes('blocked'),'still blocked after holding at the actual pose');
  result.checks.push('Set target to current position clears the blockage');
  await page.screenshot({path:path.join(out,'blocked.png')});
  assert.deepEqual(errors,[]);result.status='PASS';
}catch(error){result.status='FAIL';result.failure=error.stack;await page.screenshot({path:path.join(out,'failure.png')}).catch(()=>{});}
console.log(JSON.stringify(result));await browser.close();
