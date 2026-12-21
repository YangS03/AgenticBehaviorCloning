import test from 'node:test';
import assert from 'node:assert/strict';
import {checkpointAction} from '../../src/ars/front/editor/web/interaction/checkpoint-action.mjs';
test('actuator action waits for durable ready and then ends in order',()=>{
  const calls=[];let done;
  checkpointAction((name,payload,reply)=>calls.push({name,payload,reply}),{name:'actuators',payload:{instance:'r',values:{finger:0}}},'tx',r=>done=r);
  assert.equal(calls.length,1);assert.equal(calls[0].name,'interaction_begin');
  calls[0].reply({status:'APPLIED',data:{ready:true}});
  assert.equal(calls[1].name,'interaction_update');assert.equal(done,undefined);
  calls[1].reply({status:'APPLIED'});assert.equal(calls[2].name,'interaction_end');
  calls[2].reply({status:'APPLIED'});assert.equal(done.status,'APPLIED');
});
test('failed begin cannot send a physical action',()=>{
  const calls=[];
  checkpointAction((name,payload,reply)=>{calls.push(name);reply({status:'REJECTED'});},{name:'actuators'},'tx',()=>{});
  assert.deepEqual(calls,['interaction_begin']);
});

for(const name of ['pin_particles','release_particles']){
  test(`${name} waits for ready and aborts a rejected update`,()=>{
    const calls=[];let result;
    const action={name,payload:{entity:'sponge',set:'top'}};
    checkpointAction((kind,payload,reply)=>calls.push({kind,payload,reply}),action,'region',r=>result=r);
    assert.equal(calls.length,1);
    assert.deepEqual(calls[0].payload.action,action);
    calls[0].reply({status:'APPLIED',data:{ready:true}});
    assert.equal(calls[1].kind,'interaction_update');
    assert.equal(calls[1].payload.sequence,0);
    calls[1].reply({status:'REJECTED',error:'inactive boundary'});
    assert.equal(calls[2].kind,'interaction_abort');
    calls[2].reply({status:'APPLIED'});
    assert.equal(result.status,'REJECTED');
  });
}
