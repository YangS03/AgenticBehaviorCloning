import { checkpointAction } from './interaction/checkpoint-action.mjs';
import * as THREE from 'three';
import { InteractionController } from './interaction/controller.mjs';
import { OperationHistory, historyFetchDelay } from './interaction/history.mjs';
import { CheckpointHistory } from './interaction/checkpoints.mjs';
import { renderCheckpointHistory, capabilityDetails } from './ui/checkpoints.mjs';
import { tcpAdapter, rigidAdapter, regionAdapter, staticAdapter, inspectAdapter } from './interaction/targets/adapters.mjs';
import { gripperChannel, gripperFingers, rotate } from './interaction/targets/gripper.mjs';
import { TcpBlockage } from './interaction/targets/blockage.mjs';
import { IkNotices } from './ui/ik-notices.mjs';
import { NoticeState, Toasts, EventLog } from './ui/notices.mjs';
import { SceneLoader } from './transport/loading.mjs';
import { LoadingPanel } from './ui/loading.mjs';
import { RequestQueue } from './transport/requests.mjs';
import { createViewport } from './viewport/viewport.mjs';
import { StreamView, RENDERER_LABELS, RENDERER_DETAILS, OPTION_LABELS, antiAliasingText } from './viewport/stream.mjs';
import { rendererChoice } from './viewport/render-reasons.mjs';
import { poseMatrix } from './viewport/geometry.mjs';
import { $, setupWorkspace, setupTabs, hydrateIcons, renderTree, runAction } from './ui/workspace.mjs';
import { renderPoses, renderArrival, renderStatus, renderCameraDetails, KIND_TEXT } from './ui/inspector.mjs';
import { PlaybackControl, pauseThenStep, advanceControl, setPlayIcon } from './ui/playback.mjs';
import { CheckpointTimeline } from './ui/timeline.mjs';
import { CommandPalette } from './ui/palette.mjs';
import { icon } from './assets/icons/icons.mjs';
import { actionColors } from './theme/tokens.mjs';
import { ArticulationTool } from './ui/articulation.mjs';
import { setupAgentPanel } from './ui/agent.mjs';
import { SceneReloadStatus, LeaseRegrant, reloadRequest, isReloadId } from './ui/scene-reload.mjs';
import { watchContextCreation, watchContextLoss, startFailed, startSucceeded } from './ui/start-guard.mjs';

const workspace=setupWorkspace();
// The agent panel may attach the user's current view; `view` exists by the time anyone presses send.
// With ARS tools the agent may also look itself (ars_view_capture / ars_view_render, see ui/agent.mjs answerCapture).
const rendererLabel=()=>$('renderMode').selectedOptions[0]?.textContent||$('renderMode').value;
setupAgentPanel({captureView:()=>({...view.capture(streamLayer.hidden?null:streamLayer),renderer:rendererLabel()}),
  vision:{camera:()=>view.cameraInfo(),state:()=>state&&{step:state.step,time_s:state.time_s},streaming:()=>!streamLayer.hidden,
    frameStep:()=>stream.stats?.header?.step,capture:side=>view.capture(streamLayer.hidden?null:streamLayer,side),
    render:camera=>view.renderFrom(camera),renderer:mode=>mode==='render'?'Browser raster (agent camera)':rendererLabel()}});
let socket=null,queue=null,epoch=0,session=null,pageClient=null,generation=null,desc=null,state=null,controlled=false,building=false,barrier=false;
let checkpointCapability=null,checkpointCapabilityGeneration=null;
let selectedRobot=null,gate='',entityTargets=new Map(),constraintVersions=new Map();
let remoteHistory=null,historyPending=false,historyRequestedAt=0,historyTimer=null;
let sceneLoader=null,geometryReady=false,loadSerial=0,startupState=null;
let treeFilter='all',gripperEdit=null,lastTreeSignature='';const collapsed=new Set();
const transactions=new Set(),historyCache=new OperationHistory();
const checkpointHistory=new CheckpointHistory((payload,done)=>queue.enqueue('command',{name:'checkpoint_query',payload},null,done),()=>render());
const events=new EventLog($('eventLog'));
const toasts=new Toasts($('toasts'),(severity,text)=>events.add(severity,text));
const sceneReload=new SceneReloadStatus({toast:(severity,title,text,ttl)=>toasts.show(severity,title,text,ttl),log:(severity,text)=>events.add(severity,text),
  chip:text=>{$('reloadPill').hidden=!text;if(text)$('reloadText').textContent=text;}});
const leaseRegrant=new LeaseRegrant();
const blockage=new TcpBlockage();
const ikNotices=new IkNotices((severity,text)=>severity==='warn'?toasts.show('warn','IK note',text):events.add(severity,text));
let resetting=false;const simWaiters=[];
const notices=new NoticeState(message=>{$('notice').textContent=message;$('notice').title=message;if(message)toasts.show('warn',message);});
const notice=message=>notices.set(message);
const showTab=setupTabs(name=>{if(name==='history')events.render();});
const controller=new InteractionController({
  prepare:(command,op,done)=>{
    transactions.add(op.id);
    queue.enqueue('command',{name:'interaction_begin',payload:{transaction_id:op.id,action:command}},null,r=>{done(r);refreshHistory();render();});
  },
  finish:id=>queue.enqueue('command',{name:'interaction_end',payload:{transaction_id:id}},null,r=>{transactions.delete(id);acceptHistory(r);render();}),
  submit:(command,meta,done)=>{
    if(!transactions.has(meta.operation_id)){
      transactions.add(meta.operation_id);
      queue.enqueue('command',{name:'interaction_begin',payload:{transaction_id:meta.operation_id,action:command}},null,r=>{if(r.status!=='APPLIED'){done(r);notices.receipt(meta,r);}render();});
    }
    queue.enqueue('command',{name:'interaction_update',payload:{transaction_id:meta.operation_id,sequence:meta.input_seq,action:command}},meta,r=>{
      done(r);if(meta.revision===controller.revision)notices.receipt(meta,r);render();view.sync(true);
    });
    if(meta.final)queue.enqueue('command',{name:'interaction_end',payload:{transaction_id:meta.operation_id}},null,r=>{
      transactions.delete(meta.operation_id);acceptHistory(r);render();
    });
  },
  interrupt:id=>{if(transactions.has(id)){queue?.enqueue('command',{name:'interaction_abort',payload:{transaction_id:id}},null,r=>{transactions.delete(id);acceptHistory(r);refreshHistory();render();});}},
  cancel:predicate=>queue?.cancel(predicate),
  changed:kind=>{if(kind==='tool'&&!jointTool())return;if(kind==='invalidate')notices.clearTarget();if(['abort','end','invalidate'].includes(kind))view?.finishInput();if(['selection','tool','orientation','invalidate','abort'].includes(kind))view?.sync(true);render(kind);}
});
// A refused WebGL context must not leave the page on the static startup text: see ui/start-guard.mjs.
const contextReason=watchContextCreation($('viewport'));
const view=(()=>{
  try{
    return createViewport($('viewport'),$('navigation'),controller,selectEntity,notice,label=>$('projection').textContent=label,{
      onPreview:()=>render(),onCommit:value=>applyGripper(value),onBlocked:reason=>notice(reason||'Gripper unavailable'),
    });
  }catch(error){startFailed(document,{error,reason:contextReason(),location});throw error;}
})();
watchContextLoss(document,$('viewport'),location);
// Articulation handles (debug tool, default off): link targets with one joint handle each (viewport) and the joint list
// and diagnosis (inspector card); robots are TCP-driven and excluded. See ui/articulation.mjs.
const articulation=new ArticulationTool({notice,shapes:()=>desc?.shapes,robots:()=>desc?.robots,
  request:(name,payload,done)=>queue.enqueue('command',{name,payload},null,done),
  release:safely(()=>{if(controller.current?.ref.kind==='link')controller.abort('Release the link drag');sendCommand('release_body_drag',{});}),
  changed:()=>{if(desc)installLinkTargets();if(state)refreshState(state);render();}});
function setArticulation(on){articulation.setEnabled(on,{state,controlled,config:desc?.config_sha256});render();}
// The joint tool J is the articulation handles: choosing it turns them on, leaving it turns them off (releasing a held
// link drag). It needs an articulated scene object that is not a robot.
function jointTool(){
  const on=controller.tool==='joint';
  if(on&&!articulation.available()){notice('No articulated object in the scene has a joint handle (robot arms are controlled at the TCP)');controller.setTool('select');return false;}
  if(on!==articulation.enabled)setArticulation(on);return true;
}
const streamLayer=$('streamLayer');let drawnFrame=0;
const STREAM_STAGES={renderer:'Create the renderer',scene:'Prepare the picture',import:'Import torch and Nyx (slow the first time; the worker imports them in the background after it starts)',shapes:'Build the scene shapes',startup:'Start the renderer (slow the first time)',load:'Load the scene',first_frame:'Render the first frame (compiles shaders the first time)'};
// Same card as scene start-up while the worker builds the server renderer; the raster view stays until the first frame.
function showStreamPreparing(message){
  const box=$('streamLoading');if(!message){box.hidden=true;return;}
  const label=RENDERER_LABELS[message.renderer]||message.renderer,total=message.total,done=message.completed;
  box.hidden=false;$('streamLoadingTitle').textContent='Preparing '+label;
  const bar=$('streamLoadingBar');bar.classList.toggle('busy',!(total>0));bar.firstElementChild.style.width=total>0?Math.round(100*done/total)+'%':'';
  $('streamLoadingText').textContent=(STREAM_STAGES[message.stage]||message.stage)+(total>0?` · ${done}/${total}`:'')+` · ${Number(message.elapsed_s||0).toFixed(1)} s so far · the simulation does not advance while this runs`;
}
// Label and numbers are separate spans: a short cell ellipsizes the renderer label, never size/fps/ms.
function showStreamStatus(text,parts){
  const el=$('streamStatus');el.title=parts?.title||text;
  if(!parts){el.textContent=text;return;}
  const label=document.createElement('span'),numbers=document.createElement('span');
  label.className='stream-label';label.textContent=parts.label;numbers.className='stream-numbers';numbers.textContent=' · '+parts.numbers;
  el.replaceChildren(label,numbers);
}
const stream=new StreamView({
  send:value=>{if(socket?.readyState===WebSocket.OPEN)socket.send(JSON.stringify(value));},
  draw:async(jpeg,header)=>{
    const bitmap=await createImageBitmap(new Blob([jpeg],{type:'image/jpeg'}));
    // Decodes may finish out of order; never paint an older frame over a newer one.
    const paint=stream.active&&header.frame_seq>drawnFrame;
    if(paint){if(!drawnFrame)view.setStreamMode(true);drawnFrame=header.frame_seq;streamLayer.width=header.width;streamLayer.height=header.height;streamLayer.getContext('2d').drawImage(bitmap,0,0);streamLayer.hidden=false;}
    bitmap.close();return paint;
  },
  report:message=>notice(message),status:showStreamStatus,
  stopped:()=>{view.setStreamMode(false);streamLayer.hidden=true;$('renderMode').value='raster';$('renderOptions').replaceChildren();},
  preparing:message=>showStreamPreparing(message),
});
view.onFrame=()=>{stream.update(session,view.streamCamera());};
let rendererRows=new Map();
// One control per option the selected renderer declares; values go out with the next view.
function installRendererOptions(id){
  const box=$('renderOptions');box.replaceChildren();
  const read=()=>Object.fromEntries([...box.querySelectorAll('input')].map(input=>[input.name,input.type==='checkbox'?input.checked:Number(input.value)]));
  for(const option of rendererRows.get(id)?.options||[]){
    const label=document.createElement('label'),input=document.createElement('input');input.name=option.name;
    if(option.kind==='bool'){input.type='checkbox';input.checked=Boolean(option.default);label.append(input,OPTION_LABELS[option.name]||option.name);}
    else{input.type='number';input.step='1';input.min=option.minimum;input.max=option.maximum;input.value=option.default;label.append(OPTION_LABELS[option.name]||option.name,input);}
    input.onchange=safely(()=>{if(input.type==='number')input.value=String(Math.min(option.maximum,Math.max(option.minimum,Math.round(Number(input.value)||option.default))));stream.setOptions(read());});
    box.append(label);
  }
  return read();
}
function installRenderers(capability){
  const select=$('renderMode');select.replaceChildren(new Option('Browser raster','raster'));select.options[0].title=antiAliasingText(view.anti_aliasing);rendererRows=new Map((capability?.renderers||[]).map(row=>[row.id,row]));$('renderOptions').replaceChildren();
  const details=[];
  for(const row of capability?.renderers||[]){const choice=rendererChoice(row,RENDERER_LABELS[row.id]||row.id),option=new Option(choice.text,row.id);option.disabled=choice.disabled;option.title=choice.detail||RENDERER_DETAILS[row.id]||'';option.title+=' · '+antiAliasingText(row.anti_aliasing);select.append(option);if(choice.detail)details.push(choice.detail);}
  // The closed selector carries why options are disabled and how to get them back (no silent dead entry).
  select.title=details.join('\n');select.setAttribute('aria-description',details.join('; '));
  select.value='raster';
}
$('renderMode').onchange=safely(event=>{
  const id=event.target.value;
  if(id==='raster'){stream.stop(null,session);$('renderOptions').replaceChildren();return;}
  drawnFrame=0;stream.start(id,{options:installRendererOptions(id)});
  showStreamPreparing({renderer:id,stage:'renderer',elapsed_s:0});
});
$('streamLoadingCancel').onclick=()=>{stream.stop(null,session);$('renderOptions').replaceChildren();};
function safely(action){return (...args)=>{try{return action(...args);}catch(error){notice(error.message);}};}
function showResult(result){if(result.status==='APPLIED'){if(result.command?.name==='reset')notices.clearTarget();if(result.command?.name==='actuators')notices.clearTarget(result.command.payload.instance);}$('result').textContent=JSON.stringify(result,null,2);if(result.error==='control lease required')setControl(false);if(!['APPLIED','ACQUIRED','RELEASED','READY'].includes(result.status))notice(result.error||result.status);}
// Why writing is impossible right now ('' = allowed); shown before the user tries.
function writeGate(){if(!geometryReady||!state||building)return 'Geometry and state of this page are not fully loaded';if(!controlled)return 'Observer mode: take control first';if(barrier)return 'Waiting for a global control command';return '';}
function canWrite(){const reason=writeGate();if(reason)throw Error(reason==='Observer mode: take control first'?'Take control first':reason);}
function sendCommand(name,payload={},done=()=>{}) {
  canWrite();queue.enqueue('command',{name,payload},null,r=>{showResult(r);done(r);});
}
function globalCommand(name,payload={},done=()=>{}) {
  canWrite();
  if(name==='reset'){
    controller.invalidate('Reset');view.abort('Global command barrier');
    queue.cancel(job=>job.kind==='command'&&job.command.name!=='result');
  }
  barrier=true;render();
  queue.enqueue('command',{name,payload},null,r=>{barrier=false;showResult(r);if(r.status!=='APPLIED')notice('Control command not finished: '+(r.error||r.status));done(r);render();});
}
function confirmDialog(title,body,yes='OK'){
  return new Promise(resolve=>{
    $('confirmTitle').textContent=title;$('confirmBody').textContent=body;$('confirmYes').textContent=yes;$('confirmWrap').hidden=false;$('confirmYes').focus();
    const done=value=>{$('confirmWrap').hidden=true;resolve(value);};
    $('confirmYes').onclick=()=>done(true);$('confirmNo').onclick=()=>done(false);
    $('confirmWrap').onpointerdown=e=>{if(e.target===$('confirmWrap'))done(false);};
  });
}
function selectEntity(entity,shape=null,kind='entity'){
  if(kind==='camera'){controller.select((entityTargets.get(entity)||[]).find(k=>controller.targets.get(k).ref.kind==='camera')||null);return;}
  const keys=entityTargets.get(entity)||[],link=articulation.pick(entity,shape);
  const linkKey=link&&keys.find(k=>controller.targets.get(k).ref.kind==='link'&&controller.targets.get(k).data.body.index===link.index);
  if(linkKey){controller.select(linkKey);return;}
  const tcp=keys.filter(k=>controller.targets.get(k).ref.kind==='tcp');
  const rigid=keys.find(k=>['rigid','static'].includes(controller.targets.get(k).ref.kind));
  const item=tcp.length===1?tcp[0]:rigid||keys.find(k=>controller.targets.get(k).ref.kind==='entity')||null;
  controller.select(item);
}
function installTargets(){
  controller.targets.clear();entityTargets=new Map();constraintVersions.clear();
  const add=addTarget;
  const entities=new Set([...(desc.shapes||[]).map(s=>s.entity_id),...(desc.deformables||[]).map(d=>d.entity_id)]);
  for(const entity of entities)add('entity',entity,'entity',inspectAdapter,entity,null);
  for(const camera of desc.cameras||[])add('camera',camera.id,'camera',{...inspectAdapter,centre:'Optical origin of the camera'},camera.id+' / camera',camera);
  for(const entity of desc.editable_statics||[])add('static',entity.name,'position',staticAdapter(entity),entity.name+' / scene position',entity);
  for(const robot of desc.robots||[])add('tcp',robot.instance,String(robot.body_index)+':'+JSON.stringify(robot.local_pose),tcpAdapter(robot),robot.instance+' / TCP'+(robot.tcp&&robot.tcp!=='default'?' / '+robot.tcp:''),robot);
  for(const body of desc.draggable_bodies||[])add('rigid',body.name,String(body.body_index),rigidAdapter(body),body.name+' / body spring',body);
  for(const d of desc.deformables||[])for(const s of d.sets){const region={...s,entity:d.entity_id};add('region',d.entity_id,s.name,regionAdapter(region,()=>Number($('particleSteps').value)),d.entity_id+' / '+s.name+(s.fixed?' · permanently fixed':' · region'),region,d.world_id);}
  for(const t of articulation.targets(desc.config_sha256))add('link',t.entity,t.body.label,t.adapter,t.label,t);
  renderTreeView();
}
function addTarget(kind,entity,sub,adapter,label,data,world=0){
  const key=controller.register({session,generation,config:desc.config_sha256,world,kind,entity,sub},adapter,label);
  controller.targets.get(key).data=data;
  if(!entityTargets.has(entity))entityTargets.set(entity,[]);entityTargets.get(entity).push(key);
}
// Toggling the articulation handles adds or drops only the link targets; every other target keeps its state.
function installLinkTargets(){
  for(const [key,item] of [...controller.targets])if(item.ref.kind==='link'){if(controller.selected===key)controller.select(null);controller.targets.delete(key);}
  for(const [entity,keys] of entityTargets)entityTargets.set(entity,keys.filter(k=>controller.targets.has(k)));
  for(const t of articulation.targets(desc.config_sha256))addTarget('link',t.entity,t.body.label,t.adapter,t.label,t);
  renderTreeView();
}
function treeStatus(item){
  if(item.status?.startsWith('Target rejected'))return ['error',item.status];
  if(item.dirty)return ['draft','Unapplied draft'];
  if(item.data?.fixed)return ['fixed','Permanently fixed'];
  if(item.constraint?.active)return ['active','Constraint / drive on'];
  return null;
}
function renderTreeView(){renderTree([...controller.targets.values()],controller.selected,view.geometry.hidden,key=>controller.select(key),(entity,kind)=>{const layer=kind==='camera'?view.cameras:view.geometry;layer.hidden.has(entity)?layer.hidden.delete(entity):layer.hidden.add(entity);layer.layers();renderTreeView();},
  {filter:treeFilter,status:treeStatus,collapsed,cameraHidden:view.cameras.hidden,collapse:name=>{collapsed.has(name)?collapsed.delete(name):collapsed.add(name);renderTreeView();}});}
function entityPose(entity) {
  const shape=desc.shapes.find(s=>s.entity_id===entity);
  if(shape)return shape.body_index>=0?state.body_q[shape.body_index]:(state.static_poses?.[shape.entity_id]||shape.local_pose);
  const d=desc.deformables?.find(d=>d.entity_id===entity);
  if(d&&state.particle_q){const p=[0,0,0];for(let i=d.start;i<d.end;i++)for(let j=0;j<3;j++)p[j]+=state.particle_q[i][j]/(d.end-d.start);return [...p,0,0,0,1];}
  return null;
}
function queryCheckpointCapability(){
  if(!controller.checkpointsEnabled||!session||generation===null)return;
  const version=epoch,requestedGeneration=generation,requestedSession=session;
  checkpointCapabilityGeneration=generation;checkpointCapability=null;
  queue.enqueue('command',{name:'checkpoint_capabilities',payload:{}},null,receipt=>{
    if(version!==epoch||requestedSession!==session||requestedGeneration!==generation)return;
    if(receipt.status==='APPLIED'&&receipt.data?.schema==='ars.checkpoint-capabilities.v1'&&receipt.data.generation===generation&&receipt.data.session===session)checkpointCapability=receipt.data;
    else checkpointCapability={complete:false,issues:[{owner:'capability',field:'query',reason:receipt.error||'The run identity does not match'}]};
    render();
  });
}
function refreshState(next){
  if(state&&next.generation<state.generation)return;
  if(!desc){state=next;return;}
  if(next.config_sha256!==desc.config_sha256 || next.generation<generation)return;
  view.cameras.update(next);
  if(building){state=next;view.geometry.update(next);return;}
  if(next.generation!==generation){controller.invalidate('The run generation has changed');generation=next.generation;installTargets();$('diagnosticResult').textContent='Read again after the reset';}
  for(const w of simWaiters.splice(0))if((next.time_s??0)>=w.until)w.resolve();else simWaiters.push(w);
  const wasRunning=Boolean(state?.playback?.running);
  state=next;controller.checkpointsEnabled=Boolean(state.checkpoints?.enabled);if(controller.checkpointsEnabled&&!checkpointHistory.loaded)checkpointHistory.load();if(controller.checkpointsEnabled&&checkpointCapabilityGeneration!==generation)queryCheckpointCapability();refreshHistory();controller.running=Boolean(state.playback?.running);view.geometry.update(state);
  if(wasRunning!==controller.running)events.add('info',controller.running?'Worker started running':'Worker paused (at '+state.step+' steps)');
  for(const item of controller.targets.values()){
    let actual=null,accepted=null,binding=null,reason='';const d=item.data;
    if(item.ref.kind==='camera'){actual=view.cameras.pose(d.id);reason=actual?'Read-only camera: can be hidden or focused':state.camera_poses?.[d.id]?.unavailable==='UNSUPPORTED_SCENE'?'No camera frame for this scene':'Waiting for the camera pose of the current run';}
    if(item.ref.kind==='entity'){actual=entityPose(item.ref.entity);reason=desc.static_entities?.includes(item.ref.entity)&&!desc.capabilities.static_position?.supported?'Static position edits are not validated for this backend combination':'Read-only: select a TCP, rigid body or region';}
    if(item.ref.kind==='static')actual=state.static_poses?.[d.name]||[...d.position,...d.quaternion];
    if(item.ref.kind==='tcp'){
      if(state.body_q[d.body_index]){const m=poseMatrix(state.body_q[d.body_index]).multiply(poseMatrix(d.local_pose)),p=new THREE.Vector3(),q=new THREE.Quaternion();m.decompose(p,q,new THREE.Vector3());actual=[...p.toArray(),...q.toArray()];}
      const goal=d.tcp&&d.tcp!=='default'?state.tcp_goals?.[d.instance]?.frames?.[d.tcp]:state.tcp_goals?.[d.instance];
      accepted=goal?.pose||null;
      const was=item.blockage?.state;item.blockage=blockage.observe(item.key,{goal:accepted,ikError:goal?.position_error_m||0,actual,time:state.time_s??0});
      item.ik=ikNotices.observe(item.key,item.label,goal);
      if(item.blockage.state==='blocked'&&was!=='blocked')toasts.show('warn','TCP blocked',`${item.label} stopped ${(item.blockage.distance*1000).toFixed(0)} mm from the target; the target may be inside an object, and the arm keeps pushing`);
    }
    if(item.ref.kind==='rigid'){
      actual=state.body_q[d.body_index];const b=state.rigid_drags?.find(v=>v.body===d.name);item.constraint=b;accepted=b?.active?b.target:null;reason=b?.active||controller.checkpointsEnabled?'':'Turn on the body spring drive first';
    }
    if(item.ref.kind==='region'){
      const b=state.particle_boundaries?.find(v=>v.entity===d.entity&&v.set===d.name);item.constraint=b;
      if(state.particle_q&&d.indices.length){const p=[0,0,0];for(const i of d.indices)for(let j=0;j<3;j++)p[j]+=state.particle_q[i][j]/d.indices.length;actual=[...p,...(b?.target?.slice(3)||[0,0,0,1])];}
      accepted=b?.active?b.target:null;reason=d.fixed?'A permanent boundary cannot be edited / released':b?.active?'':'Create the region constraint first';
    }
    if(['rigid','region'].includes(item.ref.kind)){
      const active=Boolean(item.constraint?.active),previous=constraintVersions.get(item.key);
      const version=previous?previous.version+(previous.active!==active?1:0):0;
      constraintVersions.set(item.key,{active,version});binding=controller.checkpointsEnabled&&item.ref.kind==='rigid'?'fixed-dragger:'+d.body_index:String(version)+':'+active+':'+JSON.stringify(item.constraint?.handle??item.constraint?.revision??null);
    }
    if(item.ref.kind==='link')({actual,accepted,binding,reason}=articulation.publish(d,state));
    controller.publish(item.key,{actual,accepted,binding,reason});
  }
  const nextGate=controller.current?.key+'|'+controller.unavailable();if(nextGate!==gate){gate=nextGate;view.sync(true);}
  render('state');
}

// ---------- rendering ----------
const playback=new PlaybackControl({
  running:()=>Boolean(state?.playback?.running),
  send:want=>new Promise(resolve=>{
    try{canWrite();}catch(error){notice(error.message);resolve({status:'REJECTED',error:error.message});return;}
    // Pausing only stops an in-progress drag; drafts that were not applied stay for later.
    if(!want&&controller.operation)view.abort('Pause ends the drag');
    queue.enqueue('command',{name:want?'play':'pause',payload:want?{speed:speed()}:{}},null,r=>{showResult(r);if(r.status!=='APPLIED')notice('Control command not finished: '+(r.error||r.status));resolve(r);});
  }),
  changed:()=>render(),
});
const speed=()=>Number(document.querySelector('#speed .on')?.dataset.speed||1);
function render(kind){
  if(!view)return;
  const item=controller.current,reason=item?.ref.kind==='camera'?item.reason:controller.unavailable(),busy=barrier||building||!geometryReady||!state,gateText=writeGate();
  controller.controlled=controlled&&!busy;
  renderLease(busy);renderTransport(gateText);renderInspector(item,reason,busy);renderGripper(item,gateText);
  articulation.render({item,state,controlled,busy,config:desc?.config_sha256});
  $('activeSummary').textContent=(item?.label||'No target selected')+' · '+({select:'Select',translate:'Move',rotate:'Rotate',gripper:'Gripper',joint:'Joint handle'}[controller.tool])+' · '+(controller.orientation==='world'?'World':'Local')+' · '+(reason||item?.status||'');
  for(const d of desc?.deformables||[])if(d.surface_thickness>0)$('activeSummary').textContent+=` · ${d.entity_id} ${(d.surface_thickness*1000).toFixed(1)} mm${d.coupling==='two_way'?' · two-way feedback':''}`;
  $('identity').textContent=`Session ${session||'—'} / generation ${generation??'—'} / ${state?.playback?.pause_reason||'run'}. Input wait ${queue?.pending.size||0}, queue ${queue?.queue.length||0}.`+
    (state?.playback?.recording_policy==='operations'?` Edit record mode · automatic steps are not saved per frame · receipt ${state.playback.receipt_count}, memory cache ${state.playback.receipt_cached}/${state.playback.receipt_capacity}.`:'');
  $('checkpointCapability').textContent=controller.checkpointsEnabled?capabilityDetails(checkpointCapability):'Whole-scene checkpoints: off (choose at restart)';
  $('centre').textContent='Center: '+(item?.adapter.centre||'—');
  for(const button of document.querySelectorAll('[data-tool]')){const tool=button.dataset.tool;button.setAttribute('aria-pressed',String(tool===controller.tool));
    if(tool==='joint'){button.disabled=!articulation.available();button.title=button.disabled?'No articulated object in the scene has a joint handle (robot arms are controlled at the TCP)':'Joint handle J (debug): click a link, drag the ring or slide arrow; a physical spring pulls it, joint positions are not written; not for robot arms';continue;}
    button.disabled=tool!=='select'&&(!item?.adapter.tools.includes(tool)||!controlled);button.title=(button.disabled?(item?.reason||(controlled?'This target does not support this tool':'Observer mode: take control first')):tool==='translate'?'Move G':tool==='rotate'?'Rotate R':tool==='gripper'?'Open / close gripper S':'Select');}
  $('orientation').value=controller.orientation;
  $('focus').disabled=!item?.actual;
  renderHistoryList();
  const historyBusy=historyBlocked(busy);
  $('undo').disabled=Boolean(historyBusy)||!remoteHistory?.can_undo;$('undo').title=historyBusy||(!remoteHistory?.can_undo?'No finished edit to undo':'Ctrl+Z');
  $('undoLabel').textContent=controller.checkpointsEnabled?'Undo whole scene Ctrl+Z':'Undo Ctrl+Z';
  $('redo').disabled=controller.checkpointsEnabled||Boolean(historyBusy)||!remoteHistory?.can_redo;$('redo').title=controller.checkpointsEnabled?'Checkpoint mode has no physics redo':historyBusy||'Ctrl+Shift+Z';
  renderCheckpoints(busy,historyBusy);
  $('releaseAllRigids').disabled=controller.checkpointsEnabled||!controlled||busy||!state?.rigid_drags?.some(d=>d.active);
  $('releaseAllRigids').title=controller.checkpointsEnabled?'Not available in checkpoint mode':gateText||(!state?.rigid_drags?.some(d=>d.active)?'No body drive is on':'');
  $('diagnostics').hidden=!desc?.deformables?.some(d=>d.backend==='superdex');
  if(kind==='state')timeline.setLive(`Current · step ${(state?.step??0).toLocaleString()} `,state?.playback?.running);
  // The tree only rebuilds when what it shows changes (selection, filter, per-target state dots).
  const treeSignature=[controller.selected,treeFilter,$('search').value,controller.targets.size,...[...controller.targets.values()].map(i=>treeStatus(i)?.[0]||'')].join('|');
  if(treeSignature!==lastTreeSignature){lastTreeSignature=treeSignature;renderTreeView();}
}
function renderLease(busy){
  $('leaseBox').dataset.state=controlled?'owner':'observer';$('lease').textContent=controlled?'You have control':'Observer';
  $('acquire').hidden=controlled;$('release').hidden=!controlled;
  $('acquire').disabled=!session||controlled||busy;$('release').disabled=!controlled||busy;
  $('acquire').title=!session?'Not connected yet':busy?'Waiting for geometry and state':'';
  $('observerBanner').hidden=!geometryReady||!state||controlled;
  const ck=controller.checkpointsEnabled;$('checkpointPill').dataset.tone=state?(ck?'info':'neutral'):'neutral';
  $('checkpointMode').textContent=!state?'Waiting for the run mode':ck?'Start points: on (fixed for this run)':'Start points: off (choose at restart)';
}
function renderTransport(gateText){
  const stepping=controlled&&Boolean(state?.paced_step),running=Boolean(state?.playback?.running)||stepping,pending=playback.pending;
  // While the wish is in flight the button keeps showing the actual worker state, greyed.
  const play=$('play');setPlayIcon(play,running,icon);play.classList.toggle('running',running);play.classList.toggle('pending',pending);
  play.disabled=(!stepping&&Boolean(gateText))||generation===null;
  play.title=stepping?'Pause the multi-step advance (Space)':gateText||(pending?(playback.wanted?'Starting, waiting for the worker…':'Pausing, waiting for the worker…'):running?'Pause (Space)':'Start (Space)');
  play.setAttribute('aria-label',running?'Pause':'Start');play.setAttribute('aria-busy',String(pending));
  $('one').disabled=Boolean(gateText)||generation===null;$('one').title=gateText||(running?'Pause and step (→)':'Single step (→, hold to repeat)');
  const advance=advanceControl({gate:gateText,running});$('advance').disabled=advance.disabled;$('advance').title=advance.title;
  $('reset').disabled=Boolean(gateText)||generation===null;$('reset').title=gateText||'Reset';
  for(const b of $('speed').children)b.disabled=Boolean(gateText);
  $('playback').textContent=running?'Running':'Paused';
  $('step').textContent=(state?.step??0)+' steps · '+(state?.time_s??0).toFixed(3)+' s'+(pending?(playback.wanted?' · starting…':' · pausing…'):'');
}
const KIND_ICON={entity:'box',tcp:'tcp',rigid:'spring',region:'region',static:'move',camera:'camera'};
// Stop pushing: the accepted TCP goal becomes the pose the TCP actually holds (existing tcp_target path).
function holdAtActual(){
  canWrite();const item=controller.current;if(item?.ref.kind!=='tcp'||!item.actual)throw Error('No actual TCP pose available');
  if(!item.adapter.tools.includes(controller.tool))controller.setTool('translate');
  controller.begin('numeric');controller.update(item.actual.slice());controller.end({explicit:true});
}
function renderInspector(item,reason,busy){
  $('targetIcon').innerHTML=icon(item?(item.data?.fixed?'anchor':KIND_ICON[item.ref.kind]):'select');
  $('targetName').textContent=item?.label||'No selection';
  $('targetKind').textContent=item?KIND_TEXT[item.ref.kind]+' · center: '+item.adapter.centre:'Select a target in the viewport or the scene browser';
  const status=$('targetStatus');
  if(!item)renderStatus(status,'info','Select an entity or an editable part');
  else if(item.ref.kind==='camera')renderStatus(status,'info',item.reason||'Read-only camera');
  else if(item.status?.startsWith('Target rejected'))renderStatus(status,'error',item.status);
  else if(reason==='Observer mode: take control first')renderStatus(status,'lock',reason,session&&!busy?['Take control',acquire]:null);
  else if(item.blockage?.state==='blocked')renderStatus(status,'warn',`TCP blocked: stopped ${(item.blockage.distance*1000).toFixed(0)} mm from the target. The target may be inside an object; the arm is pushing with full servo force`,controller.controlled&&!busy&&!controller.operation?['Set target to current position',safely(holdAtActual)]:null);
  else if(item.blockage?.state==='unreachable')renderStatus(status,'warn',`The target is out of reach: IK gets as close as ${(item.blockage.ikError*1000).toFixed(0)} mm`+(item.ik?.text?'.'+item.ik.text:''));
  else if(item.ik?.text)renderStatus(status,'warn',item.ik.text);
  else if(reason)renderStatus(status,item.ref.kind==='entity'||['select','gripper','joint'].includes(controller.tool)?'info':'warn',reason);
  else renderStatus(status,item.dirty?'info':'ok',item.dirty?(item.status+' · press Enter or Apply target'):(!item.status||item.status==='Read-only actual state'?'Editable · actual physics state is read-only':item.status));
  const editable=Boolean(item?.adapter.tools.length);$('poseCard').hidden=!editable;
  const rotation=poseTool(item)==='rotate';
  $('inputMode').textContent=rotation?'Target rotation ° (XYZ)':'Target position m';$('poseUnit').textContent=rotation?'Rotation ° (XYZ Euler)':'Position m';
  for(const b of document.querySelectorAll('[data-input]')){b.classList.toggle('on',(b.dataset.input==='rotate')===rotation);b.disabled=controller.tool==='joint'||!item?.adapter.tools.includes(b.dataset.input);}
  let values=item?.draft?.slice(0,3);
  if(item?.draft&&rotation){const e=new THREE.Euler().setFromQuaternion(new THREE.Quaternion(...item.draft.slice(3)),'XYZ');values=[e.x,e.y,e.z].map(THREE.MathUtils.radToDeg);}
  for(const [i,id] of ['targetX','targetY','targetZ'].entries()){const input=$(id);input.disabled=Boolean(reason)||busy;input.parentElement.classList.toggle('dirty',Boolean(item?.dirty));if(!controller.operation&&document.activeElement!==input)input.value=values?.[i]?.toFixed(5)??'';}
  $('applyTarget').disabled=Boolean(reason)||busy;$('applyTarget').title=reason||'';
  $('discardTarget').disabled=!item?.dirty&&!controller.operation;
  $('draftHint').textContent=item?.dirty?'● draft not applied':'';
  $('regionDuration').hidden=item?.ref.kind!=='region';$('staticEditNote').hidden=item?.ref.kind!=='static';
  renderPoses({actual:$('actual'),accepted:$('accepted'),draft:$('draft')},$('poseDelta'),item,rotation);
  renderCameraDetails(status,item);
  renderArrival($('arrival'),item,item?.blockage);$('regionNote').hidden=item?.ref.kind!=='region';
  $('constraintPanel').hidden=!['rigid','region'].includes(item?.ref.kind);
  $('constraintTitle').textContent=item?.ref.kind==='rigid'?'Spring drive':'Region constraint';
  $('constraintStatus').textContent=item?.constraint?.active?'Constraint / drive on · stays on when you select another target':'No constraint';
  $('attach').disabled=!controlled||busy||!item||item.data?.fixed||Boolean(item.constraint?.active);
  $('detach').disabled=(controller.checkpointsEnabled&&item?.ref.kind!=='region')||!controlled||busy||!item?.constraint?.active||item.data?.fixed;
  $('detach').title=controller.checkpointsEnabled&&item?.ref.kind==='rigid'?'In checkpoint mode a body drive cannot be released on its own':'';
  const robot=item?.ref.kind==='tcp'?item.data:null;$('robotPanel').hidden=!robot;
  if(selectedRobot!==robot){selectedRobot=robot;gripperEdit=null;buildActuators(robot);}
  const inputs=robotInputs(robot);
  for(const input of document.querySelectorAll('[data-actuator]')){if(document.activeElement!==input&&!input.dataset.edited)input.value=inputs?.[input.dataset.actuator]??'';input.disabled=!controlled||busy;}
  $('applyActuators').disabled=!controlled||busy||!robot;
}
const robotInputs=robot=>robot?state?.model_robots?.find(r=>r.instance===robot.instance)?.inputs:null;
// Gripper channel declared by the robot description; its actuators move together.
const robotGripper=robot=>gripperChannel(robot,robotInputs(robot));
// Body-frame points of a body's shapes (their mean is the finger point the handle sits on).
const shapePoints=index=>(desc?.shapes||[]).filter(s=>s.body_index===index&&s.local_pose).map(s=>s.local_pose.slice(0,3));
function renderGripper(item,gateText){
  const robot=item?.ref.kind==='tcp'?item.data:null,channel=robotGripper(robot);
  const fingers=channel&&state?gripperFingers(robot,state.body_q,shapePoints,item.actual):[];
  $('gripperBox').hidden=!channel;$('gripperNone').hidden=Boolean(channel)||!robot;
  $('gripperHandleNote').hidden=!channel||fingers.length>0;
  // Exclusive tools: the scale handle shows only with the gripper tool, the transform gizmo only with translate/rotate.
  view.gripper.set({visible:controller.tool==='gripper'&&fingers.length>0&&!view.geometry.hidden.has(item?.ref.entity),fingers,centre:item?.actual?.slice(0,3),value:channel?.value,range:channel?.range,enabled:!gateText,reason:gateText});
  if(!channel)return;
  const [lo,hi]=channel.range,shown=gripperEdit??view.gripper.preview??channel.value,step=(hi-lo)/1000||.001;
  $('gripperLabel').textContent=`Opening (${lo}–${hi})`;
  for(const id of ['gripperRange','gripperValue']){const el=$(id);el.min=lo;el.max=hi;el.step=step;el.disabled=Boolean(gateText);if(document.activeElement!==el&&Number.isFinite(shown))el.value=shown;}
  for(const id of ['gripperClose','gripperOpen']){$(id).disabled=Boolean(gateText);$(id).title=gateText;}
  const resettable=robot?.gripper?.fingers?.some(f=>f.joint);
  $('gripperReset').disabled=Boolean(gateText)||!resettable||resetting;$('gripperReset').title=gateText||(resettable?'':'The gripper description has no finger joints');
}
function historyBlocked(busy){
  if(!controlled)return 'Take control first';if(busy)return 'Waiting for a global control command or loading';
  if(controller.operation)return 'End the current edit first';
  const dirty=[...controller.targets.values()].filter(i=>i.previewOperation||i.dirty);if(dirty.length)return 'Apply or discard the draft first: '+dirty.map(i=>i.label).join(', ');
  if(document.querySelector('[data-actuator][data-edited]'))return 'Edited actuator inputs are not applied';
  if(queue?.pending.size||queue?.queue.length)return 'Waiting for the request';
  return '';
}
const ACTIONS={tcp_target:'Arm target',actuators:'Actuator target',targets:'Joint target',rigid_drag:'Rigid-body spring target',body_drag:'Link spring target',release_body_drag:'Release link spring',move_particles:'Region target',pin_particles:'Create region constraint',release_particles:'Release region constraint',static_position:'Static position'};
const actionName=action=>typeof action==='string'?action:action?.name||'';
function recordState(history,record){
  const path=history.mode==='checkpoint'?history.checkpoint_path:history.path,index=path.indexOf(record.id);
  return !record.changed?'No change':index<0?'Inactive branch':index>=(history.mode==='checkpoint'?path.length:history.cursor)?'Undone':'Applied';
}
function renderHistoryList(){
  const list=$('operationHistory'),history=remoteHistory,records=history?.records||[];
  $('historyBadge').textContent=records.length||'';
  $('historyMode').textContent=controller.checkpointsEnabled?'Checkpoint mode: Ctrl+Z restores the previous whole-scene start point (play state and control stay); there is no physics redo.':'Control mode: undo / redo change control targets only; physics continues from the current state.';
  const signature=history?history.version+':'+records.length:'';if(list.dataset.signature===signature)return;list.dataset.signature=signature;
  if(!records.length){const li=document.createElement('li');li.className='faint';li.textContent='None';list.replaceChildren(li);return;}
  list.replaceChildren(...[...records].reverse().map(record=>{
    const name=actionName(record.action),status=recordState(history,record),li=document.createElement('li');
    if(status==='Undone'||status==='Inactive branch')li.className='undone';
    const mark=document.createElement('i');mark.style.background=actionColors[name]||actionColors.default;
    const body=document.createElement('div'),title=document.createElement('b'),meta=document.createElement('small');
    title.textContent=`${record.target.entity} · ${ACTIONS[name]||name}`;meta.textContent=`Step ${record.step??'—'} ${record.status==='INTERRUPTED'?' · kept after the interruption':''}`;body.append(title,meta);
    const chip=document.createElement('span');chip.className='chip';chip.textContent=status;li.append(mark,body,chip);return li;
  }));
}
function renderCheckpoints(busy,historyBusy){
  const enabled=controller.checkpointsEnabled;
  checkpointHistory.remember(remoteHistory);
  renderCheckpointHistory(checkpointHistory,$,{enabled,canRestore:enabled&&checkpointCapability?.complete&&controlled&&!busy&&!historyBusy,
    canExport:enabled&&checkpointCapability?.export?.coverage==='PARTIAL_CHECKPOINTS_ONLY'&&controlled&&!busy&&!historyBusy,liveStep:state?.step,capability:checkpointCapability});
}

// ---------- checkpoint timeline ----------
let timelineSerial=0,timelineVersion=null;
const timeline=new CheckpointTimeline({view:$('tlView'),lane:$('tlLane'),nav:$('tlNav'),mini:$('tlMini'),thumb:$('tlThumb'),zoom:$('tlZoom'),
  zoomIn:$('tlZoomIn'),zoomOut:$('tlZoomOut'),fit:$('tlFit'),latest:$('tlLatest'),latestText:$('tlLatestText')},
  {open:item=>openTimelineItem(item),restore:item=>restoreFromTimeline(item),closed:()=>closePopover()});
function timelineItemFromCheckpoint(row,branch){
  const record=remoteHistory?.records?.find(r=>r.id===row.transaction_id),name=actionName(record?.action);
  const label=record?`${record.target.entity} · ${ACTIONS[name]||name}`:'Edit '+String(row.transaction_id).slice(0,8);
  return {id:row.checkpoint_id||row.path,step:row.step,color:actionColors[name]||actionColors.default,inherited:row.branch!==branch,restorable:true,row,label,
    title:`Step ${row.step} · before ${label}${row.branch!==branch?' · from branch '+row.branch.slice(0,8):''}`};
}
// Checkpoint mode: the current branch lineage from the durable index (newest-first pages, at most 1000 rows).
// Otherwise: control-history records, which cannot be restored.
function loadTimeline(){
  if(!session||!state)return;
  if(!controller.checkpointsEnabled){
    const records=remoteHistory?.records||[];
    timeline.setItems(records.map(record=>{const name=actionName(record.action),status=recordState(remoteHistory,record),label=`${record.target.entity} · ${ACTIONS[name]||name}`;
      return {id:record.id,step:record.step,color:actionColors[name]||actionColors.default,faded:status!=='Applied',restorable:false,record,label,title:`Step ${record.step??'—'} · ${label} · ${status}`};}),'None');
    $('tlTitle').textContent='Edits';$('tlBranch').textContent='Checkpoints off';$('tlCount').textContent=records.length?records.length+' items':'';return;
  }
  const serial=++timelineSerial,rows=[],version=epoch;
  const page=cursor=>queue.enqueue('command',{name:'checkpoint_query',payload:{branch:null,limit:200,cursor,start_step:0,end_step:null}},null,r=>{
    if(serial!==timelineSerial||version!==epoch)return;
    if(r.status!=='APPLIED'||r.data?.schema!=='ars.checkpoint-page.v2'){timeline.setItems([],'Could not read the checkpoint index: '+(r.error||r.status));return;}
    rows.push(...r.data.items);
    if(r.data.next_cursor&&rows.length<1000){page(r.data.next_cursor);return;}
    const branch=r.data.branch;timeline.setItems(rows.reverse().map(row=>timelineItemFromCheckpoint(row,branch)),'No checkpoints yet · saved at the start of every edit');
    $('tlTitle').textContent='Checkpoints';$('tlBranch').textContent='Branch '+branch.slice(0,8);$('tlBranch').title=branch;$('tlCount').textContent=rows.length?rows.length+' checkpoints'+(r.data.next_cursor?'(latest 1000 shown)':''):'';
  });
  page(null);
}
// Reload only when the set of operations changed, and never while input is in flight: timeline queries share the
// single ordered request queue with interaction updates.
let timelineTimer=null;
function maybeLoadTimeline(){
  const h=remoteHistory,v=[h?.records?.length,h?.cursor,h?.checkpoint_path?.length,h?.segment,generation,controller.checkpointsEnabled].join(':');
  if(v===timelineVersion||timelineTimer)return;
  timelineTimer=setTimeout(function attempt(){
    if(controller.operation||queue?.pending.size||queue?.queue.length){timelineTimer=setTimeout(attempt,300);return;}
    timelineTimer=null;timelineVersion=[remoteHistory?.records?.length,remoteHistory?.cursor,remoteHistory?.checkpoint_path?.length,remoteHistory?.segment,generation,controller.checkpointsEnabled].join(':');loadTimeline();
  },250);
}
function restoreBlocked(){
  const reason=writeGate();if(reason)return {text:reason,fix:!controlled&&session&&geometryReady?['Take control',acquire]:null};
  const busy=historyBlocked(false);if(busy)return {text:busy,fix:busy.startsWith('Apply or discard the draft first')?['Discard all drafts',()=>{controller.abort('Discard draft');for(const item of controller.targets.values())if(item.dirty){item.dirty=false;item.draft=item.accepted||item.actual;}render();}]:null};
  if(!checkpointCapability?.complete)return {text:'The capability record of this run is incomplete or not loaded; cannot restore',fix:null};
  return null;
}
function openTimelineItem(item){
  const anchor=timeline.select(item.id);if(!anchor)return;
  const i=timeline.items.indexOf(item),n=timeline.items.length,pop=$('checkpointPopover');
  let body=CheckpointTimeline.header((item.restorable?'Checkpoint #':'Edit #')+(i+1),item.step);
  if(item.restorable){
    const identity=item.row.identity||{};
    const blocked=restoreBlocked();
    body+=`<p class="small">Saved before <b></b></p><dl class="kv"><dt>Branch</dt><dd class="mono"></dd><dt>Device / mode</dt><dd></dd><dt>Edit ID</dt><dd class="mono small"></dd></dl>`+
      (blocked?`<div class="warn"><span></span>${blocked.fix?'<button class="btn sm" data-action="fix"></button>':''}</div>`:'')+
      `<div class="row between"><span class="row"><button class="btn sm" data-action="prev" ${i?'':'disabled'} title="Previous (←)">‹</button><button class="btn sm" data-action="next" ${i<n-1?'':'disabled'} title="Next (→)">›</button></span>
      <span class="row"><button class="btn sm" data-action="close">Close</button><button class="btn sm primary" data-action="restore" ${blocked?'disabled':''}>Restore here</button></span></div>
      <p class="faint small">Restore = pause → return to this state → new branch → release control. Double-click a checkpoint to restore it directly; until then the 3D viewport shows the current run.</p>`;
    timeline.showPopover(pop,anchor,body);
    pop.querySelector('p b').textContent=item.label;const dd=pop.querySelectorAll('dd');
    dd[0].textContent=item.row.branch.slice(0,12)+(item.inherited?'(inherited)':'');dd[1].textContent=(identity.device||'unknown')+' / '+(identity.graph?'actual graph':'eager');dd[2].textContent=item.row.transaction_id;
    if(blocked){pop.querySelector('.warn span').textContent=blocked.text;if(blocked.fix){const fix=pop.querySelector('[data-action=fix]');fix.textContent=blocked.fix[0];fix.onclick=async()=>{await blocked.fix[1]();setTimeout(()=>openTimelineItem(item),300);};}}
  }else{
    body+=`<p class="small"><b></b></p><div class="warn"><span>Checkpoints are off in this run: no restore to this point; Ctrl+Z undoes control targets only.</span></div>
      <div class="row between"><span class="row"><button class="btn sm" data-action="prev" ${i?'':'disabled'}>‹</button><button class="btn sm" data-action="next" ${i<n-1?'':'disabled'}>›</button></span><button class="btn sm" data-action="close">Close</button></div>`;
    timeline.showPopover(pop,anchor,body);pop.querySelector('p b').textContent=item.title;
  }
  pop.querySelector('[data-action=close]').onclick=()=>closePopover();
  pop.querySelector('[data-action=prev]').onclick=()=>timeline.step(-1);pop.querySelector('[data-action=next]').onclick=()=>timeline.step(1);
  const restore=pop.querySelector('[data-action=restore]');if(restore)restore.onclick=()=>restoreFromTimeline(item);
}
function closePopover(){if($('checkpointPopover').hidden&&timeline.selected===null)return;$('checkpointPopover').hidden=true;timeline.selected=null;timeline.render();}
async function restoreFromTimeline(item){
  const blocked=restoreBlocked();if(blocked){openTimelineItem(item);notice('Cannot restore now: '+blocked.text);return;}
  closePopover();
  const i=timeline.items.indexOf(item);
  if(!await confirmDialog(`Restore checkpoint #${i+1} (step ${item.step})?`,`Return to the state before “${item.label}”. The simulation pauses, a new branch starts and control is released (take it again). Later progress stays on the old branch.`,'Restore'))return;
  restorePath(item.row.path);
}
function restorePath(path){
  canWrite();if(!path)throw Error('Select a saved start point');
  controller.invalidate('Restore the whole-scene start point');queue.cancel(job=>job.kind==='command');barrier=true;render();
  queue.enqueue('command',{name:'checkpoint_restore',payload:{path}},null,r=>{
    barrier=false;setControl(false);showResult(r);refreshHistory();render();
    if(r.status==='APPLIED'){toasts.show('ok','Whole scene restored and paused','Take control again');$('checkpointBranch').value='';checkpointHistory.load();timeline.follow=true;timelineVersion=null;}
  });
}

// ---------- checkpoint panel (Run tab) ----------
$('checkpointRefresh').onclick=safely(()=>checkpointHistory.load({branch:$('checkpointBranch').value.trim()||null,
  start:Number($('checkpointStart').value),end:$('checkpointEnd').value.trim()===''?null:Number($('checkpointEnd').value)}));
$('checkpointPrevious').onclick=safely(()=>checkpointHistory.page(-1));
$('checkpointNext').onclick=safely(()=>checkpointHistory.page(1));
$('checkpointList').onchange=()=>checkpointHistory.select($('checkpointList').value);
$('checkpointExport').onclick=safely(()=>{
  canWrite();const payload=checkpointHistory.exportPayload();barrier=true;render();
  queue.enqueue('command',{name:'checkpoint_export',payload},null,r=>{barrier=false;showResult(r);
    $('checkpointExportResult').textContent=r.status==='APPLIED'?`Checkpoint range exported: ${r.data.path}\n${r.data.coverage} · selected ${r.data.selected} items; no continuous frames or full event links.`:'Export failed: '+(r.error||r.status);render();});
});
$('restoreCheckpoint').onclick=safely(()=>restorePath(checkpointHistory.selected?.path));

// ---------- robot inputs ----------
function buildActuators(robot){
  $('actuators').replaceChildren();if(!robot)return;
  for(const [name,range] of Object.entries(robot.ranges)){
    const label=document.createElement('label');label.textContent=name+(range?` (${range[0]}–${range[1]})`:'');const input=document.createElement('input');input.type='number';input.step='.001';input.dataset.actuator=name;input.setAttribute('aria-label',name);if(range){input.min=range[0];input.max=range[1];}input.oninput=()=>{input.dataset.edited='true';render();};input.onkeydown=event=>{if(event.key==='Escape'){delete input.dataset.edited;input.blur();render();}};label.append(input);$('actuators').append(label);
  }
}
function applyActuatorValues(values,label){
  canWrite();if(!selectedRobot)throw Error('No active arm');
  for(const v of Object.values(values))if(!Number.isFinite(v))throw Error('Actuator inputs must be finite numbers');
  const target=controller.current;controller.abort('Native actuator input');queue.cancel(job=>job.meta?.key===target?.key);
  const action={name:'actuators',payload:{instance:selectedRobot.instance,values}};
  return new Promise(resolve=>submitOneShot(action,r=>{
    barrier=false;showResult(r);refreshHistory();if(controller.checkpointsEnabled)checkpointHistory.load();
    if(r.status==='APPLIED'){
      events.add('ok',label+' · TCP target cleared');
      if(target&&controller.targets.get(target.key)===target){target.accepted=null;target.acceptedOrder=-1;target.dirty=false;target.draft=target.actual?[...target.actual]:null;target.status='Native input accepted · TCP target cleared';}
    }
    render();resolve(r);
  }));
}
$('applyActuators').onclick=safely(()=>{
  const values={};for(const input of $('actuators').querySelectorAll('input')){const v=Number(input.value);if(input.value===''||!Number.isFinite(v))throw Error('Actuator inputs must be finite numbers');values[input.dataset.actuator]=v;delete input.dataset.edited;}
  return applyActuatorValues(values,'Native actuator input accepted');
});
async function applyGripper(value){
  const channel=robotGripper(selectedRobot);
  try{
    if(!channel)throw Error('This arm declares no gripper channel');
    const v=Math.max(channel.range[0],Math.min(channel.range[1],Number(value)));
    const r=await applyActuatorValues(Object.fromEntries(channel.names.map(name=>[name,v])),`Gripper input ${v.toFixed(4)}`);
    if(r?.status!=='APPLIED')view.gripper.clearPreview();
  }catch(error){view.gripper.clearPreview();notice(error.message);}
  gripperEdit=null;render();
}
$('gripperRange').oninput=e=>{gripperEdit=Number(e.target.value);render();};
$('gripperRange').onchange=e=>applyGripper(Number(e.target.value));
$('gripperValue').onchange=e=>applyGripper(Number(e.target.value));
$('gripperClose').onclick=()=>{const c=robotGripper(selectedRobot);if(c)applyGripper(c.range[0]);};
$('gripperOpen').onclick=()=>{const c=robotGripper(selectedRobot);if(c)applyGripper(c.range[1]);};
$('gripperReset').onclick=()=>forceResetGripper().catch(error=>{resetting=false;notice(error.message);render();});
// Forced gripper reset. Fingers jammed by contact (pressed into or embedded in an object) are freed in two steps
// built only from generic commands: back the TCP out along the gripper's own approach direction (from the TCP towards
// the finger joint anchors, so no robot-specific axis), let it settle while running, then write the finger joints to the
// position the current gripper input commands (`joint_positions`, a physical state write recorded like reset).
function waitSim(seconds,timeoutMs=4000){
  if(!state?.playback?.running)return Promise.resolve();
  return new Promise(resolve=>{const w={until:(state.time_s??0)+seconds,resolve};simWaiters.push(w);setTimeout(()=>{const i=simWaiters.indexOf(w);if(i>=0){simWaiters.splice(i,1);resolve();}},timeoutMs);});
}
function oneShot(action){return new Promise(resolve=>submitOneShot(action,r=>{barrier=false;showResult(r);refreshHistory();if(controller.checkpointsEnabled)checkpointHistory.load();resolve(r);}));}
async function forceResetGripper(){
  canWrite();const item=controller.current,robot=item?.ref.kind==='tcp'?item.data:null,channel=robotGripper(robot);
  const fingers=(robot?.gripper?.fingers||[]).filter(f=>f.joint);
  if(!channel||!fingers.length||!item.actual)throw Error('Select a TCP with a gripper finger description');
  resetting=true;controller.abort('Force reset gripper');render();
  const anchors=fingers.map(f=>{const q=state.body_q[f.body_index],r=rotate(q.slice(3),f.anchor);return [0,1,2].map(i=>q[i]+r[i]);});
  const base=[0,1,2].map(i=>anchors.reduce((s,a)=>s+a[i],0)/anchors.length),away=base.map((v,i)=>v-item.actual[i]),n=Math.hypot(...away);
  const dir=n>1e-3?away.map(v=>v/n):[0,0,1],pose=[...item.actual.slice(0,3).map((v,i)=>v+.03*dir[i]),...item.actual.slice(3)];
  const back=await oneShot(item.adapter.command(pose));
  if(back.status!=='APPLIED'){resetting=false;render();throw Error('Retreat failed: '+(back.error||back.status));}
  item.draft=[...pose];item.dirty=false;
  await waitSim(1);
  const values=Object.fromEntries(fingers.map(f=>[f.joint,Math.min(Math.max(f.q_at_zero+f.dq_dctrl*channel.value,f.limit[0]),f.limit[1])]));
  const r=await oneShot({name:'joint_positions',payload:{instance:robot.instance,values}});
  resetting=false;
  if(r.status==='APPLIED')toasts.show('ok','Gripper reset',`${item.label} Retreated 3 cm; fingers are at the current opening input`);else notice('Force reset failed: '+(r.error||r.status));
  render();
}
function submitOneShot(action,completed){
  if(controller.checkpointsEnabled){
    barrier=true;render();
    const version=epoch,owner=session,revision=generation;
    const request=(name,payload,done)=>queue.enqueue('command',{name,payload},null,r=>{
      if(version!==epoch||owner!==session||revision!==generation)return;
      done(r);
    });
    checkpointAction(request,action,crypto.randomUUID(),completed);
  }else sendCommand(action.name,action.payload,completed);
}
function changeRegionConstraint(name,item){
  controller.abort('Change region constraint');queue.cancel(job=>job.meta?.key===item.key);
  submitOneShot({name,payload:{entity:item.ref.entity,set:item.ref.sub}},r=>{
    barrier=false;showResult(r);refreshHistory();
    if(controller.checkpointsEnabled)checkpointHistory.load();
    render();
  });
}

// ---------- target input ----------
// Numeric input edits position or rotation; under the joint tool it follows the selected link's own handle.
function poseTool(item){return controller.tool==='joint'?item?.adapter.tools[0]:controller.tool;}
function numericUpdate(){
  canWrite();const values=['targetX','targetY','targetZ'].map(id=>$(id).value.trim()===''?NaN:Number($(id).value));
  if(!values.every(Number.isFinite))throw Error('Enter three finite numbers');
  if(!controller.operation)controller.begin('numeric');
  const pose=[...controller.current.draft];
  if(poseTool(controller.current)==='rotate'){const q=new THREE.Quaternion().setFromEuler(new THREE.Euler(...values.map(THREE.MathUtils.degToRad),'XYZ'));pose.splice(3,4,...q.toArray());}else pose.splice(0,3,...values);
  controller.update(pose);
}
function applyTarget(){numericUpdate();controller.end({explicit:true});}
for(const id of ['targetX','targetY','targetZ']){
  $(id).oninput=safely(numericUpdate);$(id).onkeydown=safely(e=>{if(e.key==='Enter'){e.preventDefault();applyTarget();}if(e.key==='Escape'){e.preventDefault();controller.abort('Number input canceled');$(id).blur();render();}});
}
$('applyTarget').onclick=safely(applyTarget);
$('discardTarget').onclick=()=>{controller.abort('Discard draft');render();};
for(const b of document.querySelectorAll('[data-tool]'))b.onclick=safely(()=>controller.setTool(b.dataset.tool));
for(const b of document.querySelectorAll('[data-input]'))b.onclick=safely(()=>controller.setTool(b.dataset.input));
$('orientation').onchange=safely(()=>controller.setOrientation($('orientation').value));
$('focus').onclick=view.focus;$('clearSelection').onclick=()=>controller.select(null);$('search').oninput=renderTreeView;
for(const b of document.querySelectorAll('[data-filter]'))b.onclick=()=>{treeFilter=b.dataset.filter;for(const x of document.querySelectorAll('[data-filter]'))x.classList.toggle('on',x===b);renderTreeView();};
$('projection').onclick=()=>view.projection();
$('home').onclick=view.frame;$('grid').onchange=()=>view.grid.visible=$('grid').checked;
$('display').onchange=()=>view.geometry.root.visible=$('display').checked;
$('collisions').onchange=()=>{view.geometry.collision=$('collisions').checked;view.geometry.layers();loadGeometryMode();};
$('meshWire').onchange=()=>{for(const i of view.geometry.items)if(i.d)i.mesh.material.wireframe=$('meshWire').checked;};
$('touchpad').onclick=()=>{const enabled=view.orbit.mouseButtons.RIGHT===null;view.orbit.mouseButtons.RIGHT=enabled?THREE.MOUSE.ROTATE:null;$('touchpad').textContent='Touchpad navigation: '+(enabled?'right button rotates / Shift+right pans':'off');};
$('attach').onclick=safely(()=>{const item=controller.current;canWrite();if(!item||item.data.fixed)throw Error('No temporary constraint is possible on this target');if(item.ref.kind==='rigid'){if(controller.checkpointsEnabled){controller.begin('attach');controller.update(item.actual);controller.end({explicit:true});}else sendCommand('rigid_drag',{body:item.data.name,position:item.actual.slice(0,3),quaternion:item.actual.slice(3)});}else if(item.ref.kind==='region')changeRegionConstraint('pin_particles',item);});
$('detach').onclick=safely(()=>{const item=controller.current;canWrite();controller.abort('Release this constraint');queue.cancel(job=>job.meta?.key===item.key);if(item.ref.kind==='rigid')sendCommand('release_rigid',{body:item.data.name});else if(item.ref.kind==='region'&&!item.data.fixed)changeRegionConstraint('release_particles',item);});
$('releaseAllRigids').onclick=safely(()=>{controller.abort('Release all body drives');queue.cancel(job=>job.meta?.ref.kind==='rigid');sendCommand('release_all_rigids');});
function readDiagnostic(name){
  if(!session)throw Error('Not connected yet');const entity=desc.deformables.find(d=>d.backend==='superdex').entity_id;
  $('diagnosticResult').textContent='Reading…';queue.enqueue('command',{name,payload:name==='host_contacts'?{entity}:{}},null,r=>{
    showResult(r);if(r.status!=='APPLIED'){$('diagnosticResult').textContent='Read failed: '+(r.error||r.status);return;}
    const lines=[`Step ${r.after?.step??'?'} snapshot`];
    if(name==='host_contacts'){const counts=new Map();for(const b of r.data.body)counts.set(b,(counts.get(b)||0)+1);lines.push(`${r.data.body.length} contact samples (not a sign of a successful grasp)`);for(const [b,n] of counts){const s=desc.shapes.find(s=>s.body_index===b);lines.push(`${b===-1?'static environment':s?.link_id||s?.entity_id||b}: ${n}`);}}
    else {if(r.data.actor.diverged){$('diagnosticResult').textContent='The soft-body solve has failed';return;}const rows=r.data.actor.feedback.map((w,i)=>({i,f:Math.hypot(...w.slice(0,3)),t:Math.hypot(...w.slice(3,6))})).filter(v=>v.f>1e-6||v.t>1e-6);for(const v of rows.slice(0,12))lines.push(`body ${v.i}: ${v.f.toPrecision(3)} N / ${v.t.toPrecision(3)} N·m`);lines.push(rows.length?'Shows the filtered / limited reaction; the torque is approximate':'Feedback is zero or below the display threshold; this does not mean no contact');}
    $('diagnosticResult').textContent=lines.join('\n');
  });
}
$('readContacts').onclick=safely(()=>readDiagnostic('host_contacts'));$('readFeedback').onclick=safely(()=>readDiagnostic('host_state'));

// ---------- run control ----------
async function pauseBatch(){
  if(!controlled||!state?.paced_step)return;
  const response=await fetch('/step/interrupt',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({session_id:session,client_id:pageClient,request_id:state.paced_step})});
  if(!response.ok)throw Error(await response.text());
  const result=await response.json();if(result.status!=='ACCEPTED')notice(result.error||result.status);
}
function togglePlayback(){
  if(state?.paced_step){pauseBatch().catch(e=>notice(e.message));return;}
  canWrite();playback.toggle();
}
let stepBusy=false;
async function stepOnce(count=1){
  if(stepBusy)return;canWrite();stepBusy=true;
  try{await pauseThenStep(playback,n=>new Promise(resolve=>globalCommand('step',{count:n},resolve)),count);}   // stepping while running pauses first
  finally{stepBusy=false;render();}
}
async function advanceSteps(){
  const count=Number($('count').value);if(!Number.isInteger(count)||count<1||count>10000)throw Error('Steps must be 1–10000');
  await stepOnce(count);
}
async function resetScene(){
  canWrite();
  if(!await confirmDialog('Reset to the start state?','The simulation returns to its start state, clears all control targets, drafts and constraints, and starts a new history segment.','Reset'))return;
  playback.reset();globalCommand('reset');
}
$('play').onclick=safely(togglePlayback);
$('one').onclick=()=>stepOnce().catch(e=>notice(e.message));
$('reset').onclick=()=>resetScene().catch(e=>notice(e.message));
$('advance').onclick=()=>advanceSteps().catch(e=>notice(e.message));
for(const b of $('speed').children)b.onclick=safely(()=>{
  for(const x of $('speed').children)x.classList.toggle('on',x===b);
  if(state?.playback?.running){canWrite();queue.enqueue('command',{name:'play',payload:{speed:speed()}},null,showResult);}
});

// ---------- command palette ----------
const commandActions={
  select:args=>{const value=args.join(' '),items=[...controller.targets.values()].filter(t=>t.label===value);if(items.length!==1)throw Error('Use the full name of one target');controller.select(items[0].key);},
  tool:args=>{if(args.length!==1)throw Error('tool select / translate / rotate / gripper / joint');controller.setTool(args[0]);},
  reload:()=>{if(!session||!socket||socket.readyState!==WebSocket.OPEN)throw Error('Not connected yet');socket.send(JSON.stringify(reloadRequest(session,'reload-'+Date.now().toString(36)+Math.random().toString(36).slice(2,8),state?.config_sha256)));},
  focus:()=>view.focus(),play:()=>{canWrite();playback.set(true);},pause:()=>{if(state?.paced_step)return pauseBatch().catch(e=>notice(e.message));canWrite();playback.set(false);},step:()=>stepOnce().catch(e=>notice(e.message)),apply:()=>applyTarget(),
  // Alias of the joint tool: on = tool joint; off leaves it for the select tool.
  articulation:args=>{if(args.length!==1||!['on','off'].includes(args[0]))throw Error('articulation on / off');if(args[0]==='on')controller.setTool('joint');else if(controller.tool==='joint')controller.setTool('select');}
};
const palette=new CommandPalette({wrap:$('paletteWrap'),form:$('commandForm'),input:$('commandInput'),list:$('paletteList')},{
  items:()=>{const gateText=writeGate();return [
    {name:'Start running',command:'play',hint:'Space',disabled:gateText},{name:'Pause',command:'pause',hint:'Space',disabled:controlled&&state?.paced_step?'':gateText},{name:'Single step',command:'step',hint:'→',disabled:gateText},
    {name:'Reload scene',command:'reload',hint:'Read the scene file',disabled:session?'':'Not connected yet'},
    {name:'Apply target',command:'apply',hint:'Enter',disabled:controller.unavailable()},{name:'Focus selection',command:'focus',hint:'Numpad .'},
    {name:'Tool: select',command:'tool select'},{name:'Tool: move',command:'tool translate',hint:'G'},{name:'Tool: rotate',command:'tool rotate',hint:'R'},{name:'Tool: gripper',command:'tool gripper',hint:'S'},{name:'Tool: joint handle (debug)',command:'tool joint',hint:'J',disabled:articulation.available()?'':'No articulated object in the scene has a joint handle (robot arms are controlled at the TCP)'},
    ...[...controller.targets.values()].map(t=>({name:'Select '+t.label,command:'select '+t.label,hint:KIND_TEXT[t.ref.kind]})),
  ];},
  run:text=>runAction(text,commandActions),error:message=>notice(message),
});
$('openPalette').onclick=()=>palette.open();
$('openHelp').onclick=()=>{$('helpWrap').hidden=false;};$('helpWrap').onpointerdown=()=>{$('helpWrap').hidden=true;};
$('helpGrid').innerHTML=[['Space','Start / pause'],['→','Single step (pauses first)'],['Shift+→','Advance N steps (pauses first)'],['G / R / S / J','Move / rotate / gripper / joint handle (debug)'],['X / Y / Z','Lock an axis while dragging (Shift locks a plane)'],['Enter / Esc','Apply / cancel'],['Ctrl+Z','Undo / undo whole scene'],['Ctrl+Shift+Z','Redo (not in checkpoint mode)'],['[ / ]','View history back / forward'],['Numpad .','Focus selection'],['End','Timeline to latest'],['\\','Timeline: fit all'],['- / =','Timeline zoom'],['Ctrl+K','Command palette'],['T / N','Collapse / open scene browser / properties'],['Ctrl+`','Collapse / open the agent terminal']]
  .map(([k,v])=>`<kbd>${k}</kbd><span>${v}</span>`).join('');

// ---------- lease ----------
function setControl(value){if(controlled&&!value)controller.invalidate('Control lost');controlled=value;controller.controlled=value;view.sync(true);render();}
function acquire(){return new Promise(resolve=>{if(!session){resolve();return;}queue.enqueue('acquire',null,null,r=>{showResult(r);if(r.status==='ACQUIRED'){setControl(true);events.add('ok','You have control');}resolve(r);});});}
$('acquire').onclick=acquire;$('bannerAcquire').onclick=acquire;
$('release').onclick=()=>{controller.invalidate('Release control');queue.cancel(job=>Boolean(job.command));barrier=true;queue.enqueue('release',null,null,r=>{barrier=false;showResult(r);if(r.status==='RELEASED'){setControl(false);events.add('info','Control released');}render();});};

// ---------- control history ----------
function acceptHistory(receipt){
  if(historyCache.accept(receipt)){remoteHistory=historyCache.state;maybeLoadTimeline();}
}
// History follows the version published in the state; see historyFetchDelay. A deferred check covers a paused
// worker that publishes no further state.
function refreshHistory(){
  if(!session)return;
  const delay=historyFetchDelay({cached:remoteHistory?.version,published:state?.history_version,pending:historyPending,
    busy:Boolean(transactions.size||controller.operation),last:historyRequestedAt,now:Date.now()});
  if(delay===null)return;
  if(delay>0){if(!historyTimer)historyTimer=setTimeout(()=>{historyTimer=null;refreshHistory();},delay);return;}
  historyPending=true;historyRequestedAt=Date.now();
  queue.enqueue('command',{name:'history',payload:{}},null,r=>{historyPending=false;acceptHistory(r);render();});
}
function traverseHistory(direction){
  if($(direction).disabled){
    notice(controller.checkpointsEnabled&&direction==='redo'?'Checkpoint mode has no physics redo':$(direction).title||'No finished edit to undo, or inputs are waiting to be sent');
    return;
  }
  canWrite();
  const physical=controller.checkpointsEnabled;
  if(physical){controller.invalidate('Undo whole scene');queue.cancel(job=>job.kind==='command');}
  barrier=true;render();
  queue.enqueue('command',{name:direction,payload:{expected_version:remoteHistory.version}},null,r=>{
    barrier=false;showResult(r);acceptHistory(r);
    if(r.status==='APPLIED'){
      if(physical&&r.data?.physical_restore){
        const restored=r.data.physical_restore;
        if(restored.generation>generation){generation=restored.generation;installTargets();}
        checkpointHistory.load();timelineVersion=null;
        toasts.show('ok',restored.running?'Whole scene undone, still playing':'Whole scene undone, still paused','Control kept');
      }else events.add('ok',direction==='undo'?'Control target undone':'Control target redone');
      for(const item of controller.targets.values()){item.dirty=false;item.acceptedOrder=-1;item.accepted=null;}
      if(state)refreshState(state);
    }
    render();view.sync(true);
  });
}
$('undo').onclick=safely(()=>traverseHistory('undo'));
$('redo').onclick=safely(()=>traverseHistory('redo'));

// ---------- keyboard ----------
window.addEventListener('keydown',safely(event=>{
  const key=event.key.toLowerCase();
  if((event.ctrlKey||event.metaKey)&&key==='k'){event.preventDefault();palette.open();return;}
  if((event.ctrlKey||event.metaKey)&&event.code==='Backquote'){event.preventDefault();workspace.fold('agent');return;}
  if(!$('confirmWrap').hidden){if(key==='escape')$('confirmNo').click();return;}
  if(!$('agentApprovalWrap').hidden){if(key==='escape')$('agentApprovalWrap').hidden=true;return;}
  if(!$('helpWrap').hidden){$('helpWrap').hidden=true;return;}
  if(palette.isOpen)return;
  if(event.target.closest?.('input,textarea,select,[contenteditable="true"]'))return;
  if((event.ctrlKey||event.metaKey)&&key==='z'){event.preventDefault();if(event.repeat)return;traverseHistory(event.shiftKey?'redo':'undo');return;}
  if(event.ctrlKey||event.metaKey||event.altKey)return;
  if(!$('checkpointPopover').hidden&&['arrowleft','arrowright','escape','enter'].includes(key)){
    event.preventDefault();const item=timeline.items.find(it=>it.id===timeline.selected);
    if(key==='arrowleft')timeline.step(-1);else if(key==='arrowright')timeline.step(1);else if(key==='enter'&&item?.restorable)restoreFromTimeline(item);else closePopover();return;
  }
  if(key===' '&&!event.target.closest?.('button')){event.preventDefault();if(!event.repeat)togglePlayback();}
  else if(key==='arrowright'){event.preventDefault();if(event.shiftKey)advanceSteps().catch(e=>notice(e.message));else stepOnce().catch(e=>notice(e.message));}
  else if(key==='end')timeline.latest();else if(key==='\\')timeline.fit();else if(key==='='||key==='+')timeline.zoomBy(1.4);else if(key==='-')timeline.zoomBy(1/1.4);
  else if(key==='?'){$('helpWrap').hidden=false;}
  else if(key==='t')workspace.fold('left');else if(key==='n')workspace.fold('right');
}));
document.addEventListener('pointerdown',e=>{if(!$('checkpointPopover').hidden&&!e.target.closest('#checkpointPopover,.tl-item,#confirmWrap'))closePopover();});

// ---------- connection ----------
// No page token: the server only listens on 127.0.0.1 and its local_only middleware rejects foreign Host/Origin.
// Every local page may cancel/retry startup (there is no separate startup owner any more).
const loading=new LoadingPanel(async(action,current)=>{
  try{
    if(action==='resources'){if(desc)await loadGeometryMode();else connect();return;}
    const response=await fetch('/startup/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({attempt_id:current.attempt_id})});
    if(!response.ok)throw Error('Start refused: '+response.status);
    startupState=await response.json();loading.startup(startupState,true);if(action==='retry')connect();
  }catch(error){loading.error(error);}
});
async function loadGeometryMode(initial=false){
  if(!desc||!sceneLoader)return;
  const version=epoch,serial=++loadSerial;building=true;geometryReady=false;controller.controlled=false;render();
  try{
    if(initial)view.grid.material.visible=desc.shapes.some(s=>s.entity_id==='ground'&&s.type==='PLANE');
    const result=initial?await view.geometry.build(desc,sceneLoader,value=>{if(version===epoch)loading.geometry(value);},state):await view.geometry.loadMode();
    if(version!==epoch||serial!==loadSerial)return;
    building=false;geometryReady=result.complete;installTargets();if(state)refreshState(state);render();
    $('connection').textContent=geometryReady&&state?'Connected · actual state':'Connected · picture incomplete';$('connectionPill').dataset.tone=geometryReady&&state?'ok':'pending';
    $('empty').hidden=view.geometry.items.some(i=>!i.placeholder);
    if(geometryReady&&initial)toasts.show('info','Scene ready',controlled?'':'Observer mode; take control to edit');
  }catch(error){if(version===epoch&&serial===loadSerial){building=false;geometryReady=false;loading.error(error);render();}}
}
function connect(){
  checkpointCapability=null;checkpointCapabilityGeneration=null;timelineVersion=null;timelineSerial++;clearTimeout(timelineTimer);timelineTimer=null;
  remoteHistory=null;historyCache.clear();historyPending=false;clearTimeout(historyTimer);historyTimer=null;transactions.clear();checkpointHistory.reset();$('checkpointExportResult').textContent='';playback.reset();
  const version=++epoch;loadSerial++;sceneLoader?.close();queue?.close();if(socket)socket.close();controller.invalidate('Connection changed');controller.targets.clear();session=null;generation=null;desc=null;state=null;barrier=false;building=false;geometryReady=false;setControl(false);view.geometry.clear();view.cameras.clear();$('empty').hidden=false;$('connection').textContent='Connecting…';$('connectionPill').dataset.tone='pending';
  stream.reset();view.setStreamMode(false);streamLayer.hidden=true;installRenderers(null);timeline.setItems([],'Waiting for the run');
  const connection=new WebSocket(`ws://${location.host}/ws`);socket=connection;connection.binaryType='arraybuffer';
  queue=new RequestQueue({identity:()=>({session,generation,epoch,protocol:state?.checkpoints?.protocol||desc?.capabilities?.checkpoints?.protocol||'ars.command.v1'}),write:value=>{if(connection.readyState===WebSocket.OPEN)connection.send(JSON.stringify(value));},changed:()=>render()});
  connection.onopen=()=>{if(version===epoch)connection.send(JSON.stringify({schema:'ars.editor-hello.v2'}));};
  connection.onmessage=async event=>{
    if(version!==epoch)return;
    try{
      if(event.data instanceof ArrayBuffer){await stream.receiveFrame(event.data,session);return;}
      const msg=JSON.parse(event.data);
      if(msg.type==='startup'){startupState=msg;loading.startup(msg,true);}
      else if(msg.type==='hello'||(msg.type==='topology'&&msg.session_id===session)){
        if(msg.type==='hello'){session=msg.session_id;pageClient=msg.client_id;queue.kick();}
        else{loadSerial++;sceneLoader?.close();view.geometry.clear();view.cameras.clear();desc=null;state=null;}
        building=true;geometryReady=false;
        if(msg.type==='hello'&&leaseRegrant.hello(msg))acquire().then(r=>{if(version!==epoch)return;if(r?.status==='ACQUIRED')notice('Control restored');else notice('Control was not restored; take control again');});
        const loader=new SceneLoader({current:()=>version===epoch&&session===msg.session_id&&sceneLoader===loader,changed:value=>{if(version===epoch)loading.progress(value);}});sceneLoader=loader;
        let next;try{next=await loader.manifest(msg.manifest,session);}catch(error){if(sceneLoader!==loader)return;throw error;}
        if(sceneLoader!==loader||version!==epoch)return;loader.check();
        desc=next;generation=desc.generation;view.cameras.build(desc);installTargets();installRenderers(desc.capabilities?.render_stream);$('unsupported').textContent=JSON.stringify(desc.unsupported,null,2);
        await loadGeometryMode(true);
      }else if(msg.type==='state'&&msg.session_id===session){refreshState(msg.state);maybeLoadTimeline();if(geometryReady){$('connection').textContent='Connected · actual state';$('connectionPill').dataset.tone='ok';}}
      else if(msg.type==='result'&&msg.session_id===session&&isReloadId(msg.id))sceneReload.receipt(msg.result);
      else if(msg.type==='result'&&msg.session_id===session){if(!stream.receiveResult(msg,session))queue.receive(msg);}
      else if(msg.type==='scene_reload')sceneReload.progress(msg);
      else if(msg.type==='render_stream'&&msg.session_id===session)stream.receiveStatus(msg,session);
      else if(msg.type==='scene_changed'){sceneReload.chip(null);const regrant=leaseRegrant.changed(msg);notice(`Scene switched to ${String(msg.to?.config_sha256||'').slice(0,8)}${msg.to?.commit?` · ${msg.to.commit.slice(0,8)}`:''}, reconnecting; ${regrant?'control will be restored':'Take control again'}`);connect();}
      else if(msg.type==='error'&&msg.status==='WORKER_SILENT'){
        const doing=msg.stage?`, stopped at “${RENDERER_LABELS[msg.renderer]||msg.renderer} · ${STREAM_STAGES[msg.stage]||msg.stage}”`:'';
        const text=`The simulation process has not answered for ${Math.round(msg.silent_s)} s${doing}. Restart the editor.`;
        loading.error(Error(text),'The simulation process does not answer');notice(text);
      }
      else if(msg.type==='error')throw Error(msg.error||'Connection refused');
    }catch(error){if(version===epoch){loading.error(error);notice(error.message);}}
  };
  connection.onclose=()=>{if(version!==epoch)return;stream.reset();view.setStreamMode(false);streamLayer.hidden=true;installRenderers(null);epoch++;loadSerial++;sceneLoader?.close();queue.close();setControl(false);session=null;geometryReady=false;controller.invalidate('Connection lost');view.cameras.invalidate();$('connection').textContent='Connection lost';$('connectionPill').dataset.tone='error';$('diagnosticResult').textContent='Connection lost; reconnect, then read again';render();};
  connection.onerror=()=>{if(version===epoch){$('connection').textContent='Connection failed';$('connectionPill').dataset.tone='error';}};
}
$('reconnect').onclick=connect;
let startupPoll=false;
setInterval(async()=>{
  if(startupPoll||startupState?.status==='READY')return;startupPoll=true;const version=epoch;
  try{const response=await fetch('/startup');if(response.ok&&version===epoch){startupState=await response.json();loading.startup(startupState,true);}}catch{}finally{startupPoll=false;}
},1000);
// Sends are event driven (RequestQueue.kick / receipts); this slow timer only retries unknown outcomes and
// flushes jobs queued before the session was known or while animation frames are paused (hidden tab).
setInterval(()=>{queue?.tick();queue?.retryUnknown();},250);
// Passive: re-derives the displayed fps from frame arrival times, so a stalled stream does not keep a stale rate.
setInterval(()=>stream.refresh(),500);
hydrateIcons();
connect();
startSucceeded(document);
