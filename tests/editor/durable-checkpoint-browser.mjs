import fs from 'node:fs';
import {execSync} from 'node:child_process';
// When the browser runs on another host than the worker, ARS_REMOTE_READ (e.g. ssh host "type {path}") reads its artifacts.
const readText=file=>fs.existsSync(file)||!process.env.ARS_REMOTE_READ?fs.readFileSync(file,'utf8'):execSync(process.env.ARS_REMOTE_READ.replace('{path}',file)).toString();
import assert from 'node:assert/strict';
import {loadChromium,readTarget} from './browser/harness.mjs';
const chromium=await loadChromium();
const ready=readTarget(process.argv[2]),out=process.argv[3];fs.mkdirSync(out,{recursive:true});
const browser=await chromium.launch({channel:'msedge',headless:true});
const page=await browser.newPage({viewport:{width:1440,height:960}}),requests=[],messages=[],errors=[],checks=[];
page.setDefaultTimeout(45000);page.on('pageerror',e=>errors.push(e.message));
page.on('websocket',ws=>{ws.on('framesent',e=>{const m=JSON.parse(e.payload);if(m.command)requests.push(m.command);});ws.on('framereceived',e=>{const m=JSON.parse(e.payload);if(m.type==='state'||m.type==='result')messages.push(m);});});
const state=()=>messages.filter(m=>m.type==='state').at(-1)?.state;
const physical=()=>{const s=state();return JSON.stringify({generation:s.generation,step:s.step,time:s.time,body_q:s.body_q,body_qd:s.body_qd,rigid_drags:s.rigid_drags});};
const waitQuery=()=>page.waitForFunction(()=>!document.querySelector('#checkpointQueryStatus').textContent.includes('Reading')&&document.querySelector('#checkpointQueryStatus').textContent.includes('this page'));
const report={checks,errors};
try{
 await page.goto(ready.url);await page.getByText('Connected · actual state',{exact:true}).waitFor();await waitQuery();
 await page.locator('#acquire').click();await page.getByText('You have control',{exact:true}).waitFor();
 const choose=async()=>{await page.locator('.tree-target').filter({hasText:'/ body spring'}).first().click();await page.locator('#targetX:enabled').waitFor();};
 const apply=async(x)=>{await page.getByRole('tab',{name:'Properties'}).click();await choose();await page.locator('#targetX').fill(String(x));await page.locator('#applyTarget').click();await page.waitForFunction(()=>document.querySelector('#accepted').dataset.pose!=='');await page.waitForTimeout(500);};
 await apply(.15);await page.getByText('Run & session',{exact:true}).click();await page.locator('#count').fill('10');await page.locator('#advance').click();await page.waitForTimeout(600);
 await apply(-.15);await page.locator('#advance').click();await page.waitForTimeout(600);
 await page.getByRole('tab',{name:'Run & session'}).click();const before=physical(),n=requests.length;await page.locator('#checkpointRefresh').click();await waitQuery();
 assert.equal(await page.locator('#checkpointList option').count(),2);assert.equal(physical(),before);
 assert(requests.slice(n).every(r=>['checkpoint_query','history'].includes(r.name)));
 const query=messages.filter(m=>m.result?.data?.schema==='ars.checkpoint-page.v2').at(-1).result.data,branch=query.branch;
 checks.push('real UI operations create two durable points; query leaves current physical state byte-identical');
 await page.locator('#checkpointList').selectOption({index:1});assert.equal(physical(),before);
 assert((await page.locator('#checkpointDetails').textContent()).includes('State completeness'));
 await page.locator('#restoreCheckpoint:enabled').click();await page.getByText('Observer',{exact:true}).waitFor();await waitQuery();
 assert.equal(state().step,0);assert.equal(state().playback.running,false);assert(await page.locator('#restoreCheckpoint').isDisabled());
 const newBranch=messages.filter(m=>m.result?.data?.schema==='ars.checkpoint-page.v2').at(-1).result.data.branch;assert.notEqual(newBranch,branch);
 const atRestored=physical();await page.locator('#checkpointBranch').fill(branch);await page.locator('#checkpointRefresh').click();await waitQuery();
 assert.equal(await page.locator('#checkpointList option').count(),2);assert.equal(physical(),atRestored);checks.push('restore creates new branch and drops lease; observer browses retained old future without restoring');
 assert(await page.locator('#checkpointExport').isDisabled());await page.locator('#acquire').click();await page.getByText('You have control',{exact:true}).waitFor();
 await page.locator('#checkpointStart').fill('0');await page.locator('#checkpointEnd').fill('10');await page.locator('#checkpointRefresh').click();await waitQuery();
 await page.locator('#checkpointExport:enabled').click();await page.waitForFunction(()=>document.querySelector('#checkpointExportResult').textContent.includes('PARTIAL_CHECKPOINTS_ONLY'));
 const exported=messages.filter(m=>m.result?.command?.name==='checkpoint_export').at(-1).result.data;
 const manifest=JSON.parse(readText(exported.path+(exported.path.includes(String.fromCharCode(92))?String.fromCharCode(92):'/')+'manifest.json'));assert.equal(manifest.branch,branch);assert.equal(manifest.start_step,0);assert.equal(manifest.end_step,10);assert.equal(manifest.coverage,'PARTIAL_CHECKPOINTS_ONLY');assert.equal(manifest.selected.length,2);checks.push('UI exports exact selected branch interval through existing SQLite archive with partial coverage visible');
 await page.reload();await page.getByText('Connected · actual state',{exact:true}).waitFor();await waitQuery();await page.getByRole('tab',{name:'Run & session'}).click();assert(await page.locator('#restoreCheckpoint').isDisabled());
 assert.equal(await page.locator('#checkpointList option').count(),1);await page.locator('#checkpointBranch').fill(branch);await page.locator('#checkpointRefresh').click();await waitQuery();
 assert.equal(await page.locator('#checkpointList option').count(),2);checks.push('refresh reloads durable fork boundary and accepts prior branch identity; browsing needs no control lease');
 await page.locator('#checkpointDetails').scrollIntoViewIfNeeded();await page.screenshot({path:out+'/history-details.png'});
 await page.locator('#checkpointBranch').fill('unknown-branch');await page.locator('#checkpointRefresh').click();await page.waitForFunction(()=>document.querySelector('#checkpointQueryStatus').textContent.includes('unknown durable'));
 assert.equal(await page.locator('#checkpointList option').count(),0);assert(await page.locator('#restoreCheckpoint').isDisabled());checks.push('invalid branch clears stale restore selection and displays rejection');
 assert.deepEqual(errors,[]);report.status='PASS';report.export=exported;
}catch(error){report.status='FAIL';report.failure=error.stack;}
finally{report.requests=requests;report.receipts=messages.filter(m=>m.type==='result');report.lastState=state();await page.screenshot({path:out+'/history.png'});fs.writeFileSync(out+'/browser.json',JSON.stringify(report,null,2));console.log(JSON.stringify({status:report.status,checks,errors,failure:report.failure}));await browser.close();}
