import test from 'node:test';
import assert from 'node:assert/strict';
import { ViewHistory } from '../../src/ars/front/editor/web/viewport/history.mjs';
test('view gestures coalesce and branch independently',()=>{
 let state={x:0};const h=new ViewHistory(()=>state,v=>state=v);
 h.begin();for(let i=1;i<=100;i++)state.x=i;h.commit();assert.equal(h.entries.length,1);
 h.travel('undo');assert.equal(state.x,0);h.travel('redo');assert.equal(state.x,100);
 h.travel('undo');h.change(()=>state.x=2);assert.equal(h.travel('redo'),false);assert.equal(state.x,2);
 h.change(()=>{});assert.equal(h.entries.length,1);
});
test('view snapshots retain projection and zoom and bound capacity',()=>{
 let state={projection:'perspective',zoom:1};const h=new ViewHistory(()=>state,v=>state=v,2);
 h.change(()=>state={projection:'ortho',zoom:2});h.change(()=>state.zoom=3);h.change(()=>state.zoom=4);
 assert.equal(h.entries.length,2);h.travel('undo');h.travel('undo');assert.deepEqual(state,{projection:'ortho',zoom:2});
 assert.equal(h.travel('undo'),false);
});
