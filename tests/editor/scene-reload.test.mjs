import test from 'node:test';
import assert from 'node:assert/strict';
import { SceneReloadStatus, LeaseRegrant, reloadRequest, isReloadId } from '../../src/ars/front/editor/web/ui/scene-reload.mjs';
const recorder=()=>{const toasts=[],logs=[],chips=[];return {toasts,logs,chips,status:new SceneReloadStatus({toast:(...a)=>toasts.push(a),log:(...a)=>logs.push(a),chip:t=>chips.push(t)})};};
test('reload request matches ars.editor-request.v1 scene_reload',()=>{
  assert.deepEqual(reloadRequest('s1','reload-1','a'.repeat(64)),{schema:'ars.editor-request.v1',id:'reload-1',session_id:'s1',kind:'scene_reload',reload:{carry:'unchanged',expected_config_sha256:'a'.repeat(64)}});
  assert.equal(reloadRequest('s1','reload-2').reload.expected_config_sha256,null);
  assert.ok(isReloadId('reload-x'));assert.ok(!isReloadId('cmd-1'));assert.ok(!isReloadId(null));
});
test('progress: one start toast, a chip per event, one log line per stage; RELOADED clears the chip',()=>{
  const {toasts,logs,chips,status}=recorder();
  for(const stage of ['config_loading','worker_starting','worker_starting','publication_validation'])status.progress({request_id:'r1',status:'PREPARING',stage,elapsed_s:1});
  status.progress({request_id:'r1',status:'PREPARING',stage:'model_assembly',completed:2,total:5,elapsed_s:1.5});
  status.progress({request_id:'r1',status:'SWITCHING',stage:'carry_export',elapsed_s:2});
  assert.equal(toasts.length,1);assert.equal(toasts[0][0],'info');
  assert.deepEqual(logs.map(l=>l[1].split(' (')[0]),['Scene reload: Read scene','Scene reload: Start the new scene','Scene reload: Check the published scene','Scene reload: model_assembly','Scene reload: Hand over the run state']);
  assert.equal(chips[4],'Rebuilding physics · model_assembly 2/5');assert.ok(chips.slice(0,6).every(c=>c.startsWith('Rebuilding physics')));
  status.progress({request_id:'r1',status:'RELOADED',stage:'switch',elapsed_s:3});
  assert.equal(chips.at(-1),null);assert.equal(toasts.length,1);assert.match(logs.at(-1)[1],/done/);
});
test('failure: a persistent error toast with code and diagnostic, chip hidden',()=>{
  const {toasts,chips,status}=recorder();
  status.progress({request_id:'r2',status:'PREPARING',stage:'config_loading',elapsed_s:0});
  status.progress({request_id:'r2',status:'FAILED',code:'WORKER_FAILED',message:'no module',diagnostic:'worker-0003-stderr.log',elapsed_s:.1});
  assert.equal(toasts.length,2);assert.deepEqual([toasts[1][0],toasts[1][3]],['error',0]);
  assert.match(toasts[1][2],/WORKER_FAILED: no module \(log worker-0003-stderr.log\)/);assert.equal(chips.at(-1),null);
});
test('receipts: only rejections that had no progress raise a toast',()=>{
  const {toasts,status}=recorder();
  status.receipt({status:'RELOADED'});status.receipt({status:'FAILED',error:{code:'WORKER_FAILED'}});assert.equal(toasts.length,0);
  status.receipt({status:'BUSY',error:{code:'BUSY',message:'a scene reload is already running'}});
  status.receipt({status:'REJECTED',error:'control lease required'});
  assert.deepEqual(toasts.map(t=>t[2]),['BUSY: a scene reload is already running','control lease required']);
});
test('lease regrant: only the page whose previous client held the lease acquires, once, after its reconnect',()=>{
  const lease=new LeaseRegrant();
  assert.equal(lease.hello({client_id:'c1'}),false);
  assert.equal(lease.changed({type:'scene_changed',lease:{policy:'regrant',client_id:'c1'}}),true);
  assert.equal(lease.hello({client_id:'c2'}),true);assert.equal(lease.hello({client_id:'c3'}),false);  // once
  assert.equal(lease.changed({lease:{policy:'regrant',client_id:'c1'}}),false);  // another page's client
  assert.equal(lease.hello({client_id:'c4'}),false);
  assert.equal(lease.changed({lease:{policy:'drop'}}),false);assert.equal(lease.hello({client_id:'c5'}),false);
  assert.equal(lease.changed({}),false);  // an older editor without the field
  assert.equal(new LeaseRegrant().changed({lease:{policy:'regrant',client_id:null}}),false);  // never matched before a hello
});
