import test from 'node:test';
import assert from 'node:assert/strict';
import { RequestQueue } from '../../src/ars/front/editor/web/transport/requests.mjs';
import { historyFetchDelay, HISTORY_MIN_INTERVAL_MS, HISTORY_FALLBACK_INTERVAL_MS } from '../../src/ars/front/editor/web/interaction/history.mjs';

function fixture(identity=()=>({session:'s',generation:1,epoch:1})){
  let n=0;const sent=[],frames=[];
  const q=new RequestQueue({write:r=>sent.push(r),identity,now:()=>0,uuid:()=>`r${++n}`,schedule:fn=>frames.push(fn)});
  const frame=()=>{for(const fn of frames.splice(0))fn();};
  const ack=(status='APPLIED')=>q.receive({id:sent.at(-1).id,session_id:'s',result:{status}});
  return {q,sent,frame,ack,frames};
}
const update=(op,seq,final=false)=>[{name:'interaction_update',payload:{sequence:seq}},{operation_id:op,input_seq:seq,final}];

test('enqueue sends on the next animation frame and coalesces the inputs of one frame',()=>{
  const {q,sent,frame,frames}=fixture();
  for(let i=1;i<=5;i++)q.enqueue('command',...update('op',i));
  assert.equal(sent.length,0);assert.equal(frames.length,1,'one flush per frame, however many inputs');
  frame();assert.equal(sent.length,1);assert.equal(sent[0].command.payload.sequence,5);
});

test('a receipt sends the next job at once: no fixed send floor, still one request in flight',()=>{
  const {q,sent,frame,ack}=fixture();
  q.enqueue('command',...update('op',1));frame();
  q.enqueue('command',...update('op',2));q.enqueue('command',...update('op',3));frame();
  assert.equal(sent.length,1,'the wire is busy until the receipt');
  ack();assert.equal(sent.length,2);assert.equal(sent[1].command.payload.sequence,3);
  ack();assert.equal(sent.length,2);assert.equal(q.pending.size,0);
});

test('An interim reply keeps the request pending and does not release the next job',()=>{
  const {q,sent,frame,ack}=fixture();
  q.enqueue('command',...update('op',1));q.enqueue('command',{name:'interaction_end',payload:{}});frame();
  ack('RUNNING');ack('not_executed');assert.equal(sent.length,1);assert.equal(q.pending.size,1);
  ack();assert.equal(sent.length,2);assert.equal(sent[1].command.name,'interaction_end');
});

test('jobs queued before the session is known wait for tick; a closed queue schedules nothing',()=>{
  let session=null;const {q,sent,frame,frames}=fixture(()=>({session,generation:1,epoch:1}));
  q.enqueue('command',{name:'play',payload:{}});frame();assert.equal(sent.length,0);
  session='s';q.tick();assert.equal(sent.length,1);
  q.close();q.enqueue('command',{name:'pause',payload:{}});assert.equal(frames.length,0);
});

test('history is fetched only when the published version differs, never during an interaction',()=>{
  const base={cached:3,published:3,pending:false,busy:false,last:0,now:10000};
  assert.equal(historyFetchDelay(base),null,'unchanged version: no request');
  assert.equal(historyFetchDelay({...base,published:4}),0);
  assert.equal(historyFetchDelay({...base,published:4,pending:true}),null,'one history request at a time');
  assert.equal(historyFetchDelay({...base,published:4,busy:true}),HISTORY_MIN_INTERVAL_MS,'deferred while dragging');
  assert.equal(historyFetchDelay({...base,published:4,last:9800}),HISTORY_MIN_INTERVAL_MS-200,'rate bounded');
  assert.equal(historyFetchDelay({...base,cached:undefined,published:0}),0,'first fetch');
});

test('without a published history version the client falls back to a slow poll',()=>{
  const base={cached:3,published:undefined,pending:false,busy:false,last:0,now:10000};
  assert.equal(historyFetchDelay(base),0);
  assert.equal(historyFetchDelay({...base,last:9500}),HISTORY_FALLBACK_INTERVAL_MS-500);
});
