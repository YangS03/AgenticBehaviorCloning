import test from 'node:test';
import assert from 'node:assert/strict';
import {InteractionController} from '../../src/ars/front/editor/web/interaction/controller.mjs';
import {RequestQueue} from '../../src/ars/front/editor/web/transport/requests.mjs';
const pose=x=>[x,0,1,0,0,0,1];
function fixture(){
  const begins=[],writes=[],interrupts=[],finished=[];let n=0;
  const c=new InteractionController({prepare:(command,op,done)=>begins.push({command,op,done}),
    submit:(command,meta,done)=>writes.push({command,meta,done}),finish:id=>finished.push(id),
    cancel:()=>{},interrupt:id=>interrupts.push(id),uuid:()=>`operation-${++n}`});
  c.checkpointsEnabled=true;c.controlled=true;
  const keys=['a','b'].map(entity=>{const key=c.register({session:'s',generation:1,config:'c',kind:'rigid',entity},
    {tools:['translate','rotate'],command:p=>({name:'rigid_drag',payload:{body:entity,position:p.slice(0,3),quaternion:p.slice(3)}})},entity);
    c.publish(key,{actual:pose(0),binding:'fixed'});return key;});
  c.select(keys[0]);
  const ready=(index=0)=>begins[index].done({status:'APPLIED',data:{ready:true,durable:true,step:12,checkpoint_id:'cp',path:'cp.npz'}});
  return {c,keys,begins,writes,interrupts,finished,ready};
}
test('TC-CHK-04: selection and published state create no begin; edit begins before update while paused',()=>{
  const {c,keys,begins,writes,ready}=fixture();c.select(keys[1]);assert.equal(begins.length,0);
  c.begin('numeric');assert.equal(begins.length,1);assert.equal(writes.length,0);
  c.update(pose(2));c.end();ready();assert.equal(writes.length,0);
  c.apply();assert.equal(begins.length,1);assert.equal(writes.length,1);assert.equal(writes[0].meta.final,true);
});
test('TC-CHK-05: delayed ready retains exactly the latest final input',()=>{
  const {c,begins,writes,ready}=fixture();c.running=true;c.begin();
  for(let i=1;i<=100;i++)c.update(pose(i));c.end();
  assert.equal(begins.length,1);assert.equal(writes.length,0);ready();
  assert.equal(writes.length,1);assert.equal(writes[0].command.payload.position[0],100);assert.equal(writes[0].meta.final,true);
});
for(const cancel of ['escape','switch','invalidate'])test(`TC-CHK-06: ${cancel} while waiting prevents late ready and queued final`,()=>{
  const {c,keys,writes,ready,interrupts}=fixture();c.running=true;c.begin();c.update(pose(9));c.end();
  if(cancel==='escape')c.abort('Esc');else if(cancel==='switch')c.select(keys[1]);else c.invalidate('new generation');
  ready();assert.equal(writes.length,0);assert.equal(interrupts.length,1);assert.equal(c.operation,null);
});
test('TC-CHK-07: failed preparation clears final and allows a new transaction',()=>{
  const {c,begins,writes}=fixture();c.begin();c.update(pose(9));c.end({explicit:true});
  begins[0].done({status:'FAILED_UNKNOWN',error:'disk full'});assert.equal(writes.length,0);assert.equal(c.current.dirty,false);
  c.begin();assert.equal(begins.length,2);
});
test('TC-CHK-11: empty operation completes without inventing an action',()=>{
  const {c,writes,finished,ready}=fixture();c.running=true;c.begin();c.end();ready();assert.equal(writes.length,0);assert.equal(finished.length,1);
});
test('TC-CHK-01/06: negotiated v2 and exact envelope retry',()=>{
  let now=0,n=0;const sent=[];
  const q=new RequestQueue({write:r=>sent.push(structuredClone(r)),identity:()=>({session:'s',generation:2,epoch:1,protocol:'ars.command.v2'}),uuid:()=>String(++n),now:()=>now});
  q.enqueue('command',{name:'interaction_begin',payload:{transaction_id:'op',action:{name:'rigid_drag',payload:{}}}});q.tick();
  assert.equal(sent[0].command.schema,'ars.command.v2');now=5001;q.retryUnknown();assert.deepEqual(sent[1],sent[0]);
});
