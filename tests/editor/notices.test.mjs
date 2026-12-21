import test from 'node:test';
import assert from 'node:assert/strict';
import { NoticeState } from '../../src/ars/front/editor/web/ui/notices.mjs';
const meta=(key,order)=>({key,order,ref:{entity:key}});
test('resolved IK warning clears only on a newer success for that target',()=>{
 let text='';const n=new NoticeState(v=>text=v);
 n.receipt(meta('arm',2),{status:'REJECTED',error:'IK solution outside native actuator limits'});
 n.receipt(meta('other',3),{status:'APPLIED'});assert.match(text,/IK solution/);
 n.receipt(meta('arm',1),{status:'APPLIED'});assert.match(text,/IK solution/);
 n.receipt(meta('arm',4),{status:'APPLIED'});assert.equal(text,'');
 n.receipt(meta('arm',2),{status:'REJECTED',error:'old failure'});assert.equal(text,'');
});
test('unrelated notices survive target success and scoped clearing',()=>{
 let text='';const n=new NoticeState(v=>text=v);n.receipt(meta('arm',1),{status:'REJECTED',error:'IK limit'});
 n.set('Connection failed');n.receipt(meta('arm',2),{status:'APPLIED'});n.clearTarget();assert.equal(text,'Connection failed');
 n.receipt(meta('arm',3),{status:'REJECTED',error:'IK limit'});n.clearTarget('other');assert.equal(text,'IK limit');n.clearTarget('arm');assert.equal(text,'');
});
