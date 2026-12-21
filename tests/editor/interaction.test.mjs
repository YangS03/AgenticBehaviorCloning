import test from 'node:test';
import assert from 'node:assert/strict';
import { InteractionController, validPose } from '../../src/ars/front/editor/web/interaction/controller.mjs';
import { RequestQueue } from '../../src/ars/front/editor/web/transport/requests.mjs';
import { tcpAdapter, rigidAdapter, regionAdapter } from '../../src/ars/front/editor/web/interaction/targets/adapters.mjs';
const pose=x=>[x,0,0,0,0,0,1];
function fixture(){
  let clock=0,n=0;const sent=[];
  const q=new RequestQueue({write:r=>sent.push(r),identity:()=>({session:'s',generation:1,epoch:1}),now:()=>clock,uuid:()=>`r${++n}`});
  const c=new InteractionController({submit:(cmd,meta,done)=>q.enqueue('command',cmd,meta,done),cancel:p=>q.cancel(p),uuid:()=>`op${++n}`});c.controlled=true;
  const keys=[tcpAdapter({instance:'arm'}),rigidAdapter({name:'box'}),regionAdapter({entity:'ring',name:'left'},()=>20)].map((adapter,i)=>{
    const key=c.register({session:'s',generation:1,config:'c',world:0,kind:['tcp','rigid','region'][i],entity:String(i),sub:'target'},adapter,String(i));c.publish(key,{actual:pose(i),binding:'0'});return key;
  });
  const tick=()=>{clock+=100;q.tick();};
  const ack=(index=sent.length-1)=>q.receive({id:sent[index].id,session_id:'s',result:{status:'APPLIED',request_id:sent[index].command.request_id}});
  return {c,q,keys,sent,tick,ack,advance:t=>clock+=t};
}
test('TC-INT-09/10: 20 cross-target rounds preserve distinct drafts while actual advances',()=>{
  const {c,keys,sent}=fixture();for(let round=0;round<20;round++)for(let i=0;i<3;i++){
    c.select(keys[i]);c.begin('numeric');c.update(pose(i+10));c.end();
    for(let j=0;j<3;j++)c.publish(keys[j],{actual:pose(j+round),binding:'0'});
    assert.equal(c.current.draft[0],i+10);
  }
  for(let i=0;i<3;i++)assert.equal(c.targets.get(keys[i]).draft[0],i+10);assert.equal(sent.length,0);
});
test('TC-INT-11: A receipt cannot modify B draft; duplicate and obsolete receipts are ignored',()=>{
  const {c,keys,tick,ack,q,sent}=fixture();c.select(keys[0]);c.begin();c.update(pose(10));c.end({explicit:true});tick();
  c.select(keys[1]);c.begin('numeric');c.update(pose(20));const op=c.operation.id;ack();assert.equal(c.current.draft[0],20);assert.equal(c.operation.id,op);assert.equal(c.targets.get(keys[0]).accepted[0],10);assert.equal(q.receive({id:sent[0].id,session_id:'s',result:{status:'APPLIED'}}),false);
});
test('TC-INT-12: final target survives backlog and immediate selection change exactly once',()=>{
  const {c,keys,tick,ack,sent,q}=fixture();c.running=true;c.select(keys[0]);c.begin();c.update(pose(1));tick();
  for(let i=2;i<=100;i++)c.update(pose(i));c.end();c.end();c.select(keys[1]);assert.equal(q.queue.length,1);assert.equal(q.queue[0].meta.final,true);
  ack();tick();assert.equal(sent.length,2);assert.equal(sent[1].command.payload.position[0],100);ack();tick();assert.equal(sent.length,2);
});
test('TC-INT-12: unknown outcome retries exact envelope and business request ID',()=>{
  const {c,keys,tick,sent,q,advance}=fixture();c.select(keys[0]);c.begin();c.update(pose(1));c.end({explicit:true});tick();advance(5001);q.retryUnknown();assert.deepEqual(sent[1],sent[0]);
});
test('TC-INT-13: operation freezes frame, tool, orientation independently of actual',()=>{
  const {c,keys}=fixture();c.select(keys[0]);c.setOrientation('local');c.setTool('rotate');c.begin();const frame=structuredClone(c.operation.frame);c.publish(keys[0],{actual:[99,0,0,0,0,.70710678,.70710678],binding:'0'});assert.deepEqual(c.operation.frame,frame);assert.equal(c.tool,'rotate');
});
test('TC-INT-14/20: unsupported region rotation and observer input reject without writes',()=>{
  const {c,keys,sent}=fixture();c.select(keys[2]);c.setTool('rotate');assert.throws(()=>c.begin(),/rotation/);c.setTool('translate');c.controlled=false;assert.throws(()=>c.begin(),/take control/);assert.equal(sent.length,0);assert.throws(()=>validPose([0,0,0,0,0,0,0]));
});
test('TC-INT-15/16: selection does not release constraints; paused edit stays local',()=>{
  const {c,keys,q}=fixture();c.select(keys[2]);c.begin();c.update(pose(7));c.end();c.select(keys[0]);assert.equal(q.queue.length,0);assert.equal(c.targets.get(keys[2]).draft[0],7);
});
test('TC-INT-17: abort discards queued updates, keeps actual and in-flight receipt ownership',()=>{
  const {c,keys,tick,ack,q}=fixture();c.running=true;c.select(keys[0]);c.begin();c.update(pose(1));tick();c.update(pose(2));c.abort('Esc');assert.equal(q.queue.length,0);ack();assert.equal(c.current.actual[0],0);assert.equal(c.current.accepted[0],1);assert.match(c.current.status,/Esc/);
});
test('TC-INT-18: generation invalidation prevents old receipts and queued finals reviving',()=>{
  const {c,keys,tick,ack,q}=fixture();c.select(keys[0]);c.begin();c.update(pose(5));c.end({explicit:true});tick();c.invalidate('reset');ack();assert.equal(c.targets.get(keys[0]).accepted,null);assert.equal(q.queue.length,0);assert.equal(c.selected,null);
});
test('constraint release/rebind invalidates drafts and pending operations',()=>{
  const {c,keys,q}=fixture();c.select(keys[2]);c.begin();c.update(pose(7));c.publish(keys[2],{actual:pose(1),binding:'1'});assert.equal(c.operation,null);assert.equal(c.current.draft[0],1);assert.equal(q.queue.length,0);
});
test('TC-INT-19: exact existing command schemas, no operation metadata in payload',()=>{
  const p=[1,2,3,0,0,0,1];assert.deepEqual(tcpAdapter({instance:'arm'}).command(p),{name:'tcp_target',payload:{instance:'arm',position:[1,2,3],quaternion:[0,0,0,1]}});
  assert.equal(rigidAdapter({name:'box'}).command(p).name,'rigid_drag');assert.equal(regionAdapter({entity:'ring',name:'left'},()=>20).command(p).payload.steps,20);
});

test('100 streaming inputs preserve one operation identity and final sequence increases',()=>{
 const {c,keys,tick,ack,sent}=fixture();c.running=true;c.select(keys[0]);c.begin();const id=c.operation.id;
 for(let i=1;i<=100;i++){c.update(pose(i));tick();ack();}
 const seq=c.operation.seq;c.end();tick();ack();assert.equal(sent.length,101);
 c.begin();assert.notEqual(c.operation.id,id);assert.equal(seq,100);
});
test('paused preview and explicit apply retain operation identity',()=>{
 const {c,keys,q}=fixture();c.select(keys[0]);c.begin();const id=c.operation.id;c.update(pose(3));c.end();
 c.apply();assert.equal(q.queue[0].meta.operation_id,id);assert.equal(q.queue[0].meta.final,true);
});
test('static positions use the same live control command path',async()=>{
 const {staticAdapter}=await import('../../src/ars/front/editor/web/interaction/targets/adapters.mjs');
 const {c,q}=fixture();const key=c.register({session:'s',kind:'static',entity:'second-platform'},staticAdapter({name:'second-platform'}),'platform');
 c.publish(key,{actual:pose(0)});c.select(key);c.running=true;c.begin();for(let i=0;i<50;i++)c.update(pose(i));c.end();
 assert.equal(q.queue.length,1);assert.deepEqual(q.queue[0].command,{name:'static_position',payload:{entity:'second-platform',position:[49,0,0]}});
});
test('worker history cache rejects stale versions and does not invent nodes',async()=>{
 const {OperationHistory}=await import('../../src/ars/front/editor/web/interaction/history.mjs');const h=new OperationHistory();
 h.accept({status:'APPLIED',data:{schema:'ars.control-history.v1',session:'a',version:2,records:[{id:'backend-id'}]}});
 h.accept({status:'APPLIED',data:{schema:'ars.control-history.v1',session:'a',version:1,records:[]}});
 assert.equal(h.state.records.length,1);h.clear();assert.equal(h.state,null);
});

for (const final of [false,true]) test(`rejected ${final?'final':'intermediate'} input releases draft and cancels lifecycle backlog`,()=>{
 const {c,q,keys,tick,ack,sent}=fixture();c.running=true;c.select(keys[0]);c.begin();c.update(pose(1));tick();ack();
 c.update(pose(2));tick();const id=c.operation.id;c.update(pose(3));if(final)c.end();
 q.enqueue('command',{name:'interaction_end',payload:{transaction_id:id}});
 const interrupted=[];c.interrupt=id=>interrupted.push(id);
 q.receive({id:sent.at(-1).id,session_id:'s',result:{status:'REJECTED',error:'unreachable'}});
 assert.equal(c.operation,null);assert.equal(c.current.dirty,false);assert.equal(c.current.previewOperation,null);
 assert.deepEqual(c.current.draft,pose(1));assert.equal(q.queue.length,0);assert.deepEqual(interrupted,[id]);
 assert.match(c.current.status,/unreachable/);
});
test('late rejection preserves a newer draft on the same target',()=>{
 const {c,q,keys,tick,sent}=fixture();c.running=true;c.select(keys[0]);c.begin();c.update(pose(1));c.end();tick();
 c.begin();c.update(pose(2));const id=c.operation.id;
 q.receive({id:sent.at(-1).id,session_id:'s',result:{status:'REJECTED',error:'old failure'}});
 assert.equal(c.operation.id,id);assert.equal(c.current.dirty,true);assert.deepEqual(c.current.draft,pose(2));
 // The receipt frees the wire, so the newer input is sent at once rather than waiting for a timer.
 assert.equal(q.queue.length,0);assert.equal(q.pending.size,1);assert.equal(sent.at(-1).command.payload.position[0],2);
});
