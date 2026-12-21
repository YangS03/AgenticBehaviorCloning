import test from 'node:test';
import assert from 'node:assert/strict';
import { CheckpointHistory } from '../../src/ars/front/editor/web/interaction/checkpoints.mjs';
import { checkpointDetails } from '../../src/ars/front/editor/web/ui/checkpoints.mjs';
function fixture(){const calls=[];return {calls,model:new CheckpointHistory((payload,done)=>calls.push({payload,done}))};}
const row=(id,branch='b')=>({checkpoint_id:id,path:id+'.npz',branch,step:12,transaction_id:'op',fields:1,identity:{config:'sha',device:'cpu',graph:false}});
const page=(items,branch='b',next=null)=>({status:'APPLIED',data:{schema:'ars.checkpoint-page.v2',branch,items,next_cursor:next}});
test('query selection is read-only and export binds loaded interval, not an edited form',()=>{
 const {model,calls}=fixture();model.load({start:10,end:20});calls[0].done(page([row('a'),row('c')]));model.select('c.npz');
 assert.equal(calls.length,1);assert.equal(model.selected.checkpoint_id,'c');assert.deepEqual(model.exportPayload(),{branch:'b',start_step:10,end_step:20});
});
test('late reply cannot replace a different branch or new session',()=>{
 const {model,calls}=fixture();model.load();model.load({branch:'new'});calls[0].done(page([row('old')]));assert.equal(model.selected,null);
 calls[1].done(page([row('new','new')],'new'));assert.equal(model.selected.checkpoint_id,'new');model.reset();calls[1].done(page([row('late')]));assert.equal(model.selected,null);
});
test('previous and next use the same branch and interval with opaque cursor',()=>{
 const {model,calls}=fixture();model.load({branch:'b',start:5,end:20});calls[0].done(page([row('a')],'b','cursor1'));model.page(1);
 assert.deepEqual(calls[1].payload,{branch:'b',limit:50,cursor:'cursor1',start_step:5,end_step:20});calls[1].done(page([row('c')]));model.page(-1);
 assert.equal(calls[2].payload.cursor,null);assert.equal(model.selected,null);
});
test('failed or mismatched branch clears old selection and prevents export',()=>{
 for(const reply of [{status:'REJECTED',error:'disk unreadable'},page([row('x')],'other')]){
  const {model,calls}=fixture();model.load({branch:'b'});calls[0].done(page([row('a')]));model.load({branch:'b'});calls[1].done(reply);
  assert.equal(model.selected,null);assert.equal(model.items.length,0);assert.throws(()=>model.exportPayload());
 }
});
test('invalid intervals do not send queries; stale known IDs do not fabricate a page',()=>{
 const {model,calls}=fixture();assert.throws(()=>model.load({start:4,end:3}));assert.throws(()=>model.load({start:.5}));assert.equal(calls.length,0);
 model.load();calls[0].done(page([row('a')]));assert.throws(()=>model.load({start:4,end:3}));assert.equal(model.selected,null);assert.throws(()=>model.exportPayload());
 model.remember({records:[{checkpoint:{branch:'old'}}]});assert(model.known.has('old'));assert.equal(model.items.length,0);
});
test('metadata is not advertised as functional, integrity, performance or deployment qualification',()=>{
 const text=checkpointDetails(row('a'));for(const name of ['State completeness','Resume level','Restore scope','Performance','Deployment','Blocked by'])assert(text.includes(name));
 assert(text.includes('not published through the API'));assert(text.includes('has not checked the checkpoint data'));assert(text.includes('the 3D viewport still shows the current run'));
});

 test('run capability keeps unqualified and blocked asset export explicit',()=>{
 const text=checkpointDetails(row('a'),{complete:true,continuation:'UNQUALIFIED',scopes:{same_instance:true,new_process:false},
   performance:{status:'NOT_QUALIFIED'},deployment:{default_installation:'NOT_VERIFIED'},export:{coverage:'BLOCKED_ASSET_CLOSURE'},
   issues:[],run:{run_id:'current'},generation:4});
 for(const value of ['UNQUALIFIED','NOT_QUALIFIED','NOT_VERIFIED','BLOCKED_ASSET_CLOSURE','current','generation=4'])assert(text.includes(value));
 });
