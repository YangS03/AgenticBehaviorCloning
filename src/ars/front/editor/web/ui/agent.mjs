// Agent CLI panel. It exists only when the server enables ARS_AGENT_TERMINAL (GET /agent/status answers 200);
// otherwise nothing is shown or connected. It reads ars.agent-event.v1 only, so a new CLI backend needs no change here.
// Up to status.policy.max_sessions sessions run at once: one transcript and one tab per session, and every request
// names the session it is for.
import { $, hydrateIcons } from './workspace.mjs';

export const AGENT_SCHEMA='ars.agent-event.v1';
export const DECISION_TEXT={accept:'Allow',accept_session:'Allow for this session',accept_tool_session:'Always allow this tool in this session',decline:'Decline',cancel:'Decline and stop the turn'};
const DECISION_TITLE={accept_tool_session:'Later calls of this tool in this session run without asking, with any arguments. Revoke it under Allowed in the panel title bar; it ends with the session'};
const STATE_TEXT={starting:'starting',idle:'ready',busy:'Running',closed:'ended',failed:'failed'};
const SESSION_ROW_TEXT={starting:'Session started',closed:'Session ended',failed:'Session failed'};
const STATUS_TEXT={running:'Running',completed:'done',failed:'failed',declined:'declined',interrupted:'interrupted',inProgress:'Running'};
const ERROR_TEXT={START_FAILED:'Start failed',BACKEND_ERROR:'agent error',BACKEND_EXITED:'the agent process exited unexpectedly',UNSUPPORTED_REQUEST:'the agent asked for an interaction the editor does not support; declined automatically',
  CONFIG_READ_FAILED:'could not read the Codex configuration',ARS_TOOLS_UNAVAILABLE:'ARS tools unavailable'};
export const composerState=(connected,t)=>({disabled:!connected||!t.active,label:t.busy?'interjection':'Send'});
export function inputStateText(r){
  if(r.inputState==='unknown')return 'not known whether it arrived; check the history, then resend by hand';
  if(r.inputState==='rejected')return `failed (${r.reason||'request refused'})`;
  if(r.inputState==='queued')return 'queued for the next turn';
  if(['accepted','committed'].includes(r.inputState)&&r.queued)return 'sent to the next turn';
  if(['accepted','committed'].includes(r.inputState))return r.mode==='steer'?'added to this turn':'sent';
  return r.inputState==='requested'?'sending':'';
}
const ACTION_TEXT={command:'Run command',file_change:'Change files',ars_tool:'ARS action'};
export const TIER_NAME={1:'build',2:'privileged',3:'policy'};
// The server decides whether a policy session can wait for a running privileged session.
export function startFields({backend,tier,policy,model}){
  const level=Number(tier),file=(policy||'').trim();
  return {backend,tier:level,...(level===3&&file?{policy:file}:{}),...(model?{model}:{})};
}
const CHANGE_TEXT={add:'added',delete:'deleted',update:'change'};
const OPEN_KEY='ars.agent.open',VIEW_KEY='ars.agent.view',DEBUG_KEY='ars.agent.debug';
// The view goes as one JPEG; the server refuses data URLs over 4 MiB characters, so quality steps down if needed.
const VIEW_LIMIT=4*1024*1024,VIEW_QUALITY=[.85,.7,.5];
// Agent vision (agent_terminal/vision.py): the page reports its camera when it changes (checked every VISION_REPORT_MS)
// and answers the server's `capture` requests with one JPEG of its own view or of an agent camera.
export const VISION_REPORT_MS=250;
export const VISION_WAIT_MS=1500;
const round4=v=>Math.round(v*1e4)/1e4;
// Rounded so float noise from the orbit controls does not count as a change.
export function cameraReport(c){
  return {perspective:Boolean(c.perspective),position:c.position.map(round4),target:c.target.map(round4),up:(c.up||[0,0,1]).map(round4),
    fov:Number.isFinite(c.fov)?round4(c.fov):null,width:Math.round(c.width||0),height:Math.round(c.height||0)};
}
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
// One `capture` request -> its `capture_result`. Waits (up to VISION_WAIT_MS) until the shown state, and in stream
// mode the shown server frame, reach the step the tool read when it was called; then renders and encodes.
export const answerCapture=async(vision,m,{wait=VISION_WAIT_MS,poll=25,now=()=>performance.now()}={})=>{
  const base={type:'capture_result',capture:m.capture};
  try{
    const render=m.mode==='render',deadline=now()+wait,want=Number.isInteger(m.min_step)?m.min_step:null;
    const fresh=()=>{
      if(want===null)return true;const s=vision.state();if(!s||!(s.step>=want))return false;
      return render||!vision.streaming()||vision.frameStep()>=want;
    };
    while(!fresh()&&now()<deadline)await sleep(poll);
    const shot=render?vision.render(m.camera):vision.capture(m.max_side),canvas=shot.canvas;
    let image=null;
    for(const quality of [m.quality/100,.5,.35])if(quality>0){image=canvas.toDataURL('image/jpeg',quality);if(image.length<=VIEW_LIMIT)break;image=null;}
    if(!image)throw Error('image too large');
    const s=vision.state(),stream=!render&&vision.streaming();
    return {...base,image,camera:shot.camera,width:canvas.width,height:canvas.height,step:s?.step??null,time_s:s?.time_s??null,
      renderer:vision.renderer(m.mode),...(stream?{frame_step:vision.frameStep()??null}:{})};
  }catch(error){return {...base,error:String(error?.message||error)};}
};
const fmt=values=>'('+values.map(v=>v.toFixed(3)).join(', ')+')';
export function viewNote(view,width,height){
  const c=view.camera;
  return `[Attached: screenshot of the current editor view ${width}×${height} (render:${view.renderer}). Camera position ${fmt(c.position)} m, looking at ${fmt(c.target)} m, `+
    `${c.perspective?`perspective fov ${Math.round(c.fov)}°`:'orthographic'}, world coordinates, Z up.]`;
}

// Pure fold of unified events into display rows: deltas append, final events replace, repeated or older seq numbers
// are ignored (snapshot + live stream overlap), and unknown kinds are skipped so a newer server never breaks this page.
export class AgentTranscript {
  constructor(){this.reset();}
  reset(){this.rows=[];this.byKey=new Map();this.last=0;this.state=null;this.info=null;this.backend=null;this.tier=null;this.role=null;this.policy=null;this.session=0;this.pending=new Map();this.dirty=new Set();this.allowances=new Map();}
  row(key,init){let r=this.byKey.get(key);if(!r){r={key,...init};this.byKey.set(key,r);this.rows.push(r);}this.dirty.add(r);return r;}
  input(e){
    const r=this.row(`i:${e.session??this.session}:${e.client_id}`,{type:'message',role:'user',text:e.text??''});
    if(e.text!==undefined)r.text=e.text;
    for(const key of ['mode','origin','origin_session','images','reason'])if(e[key]!==undefined)r[key]=e[key];
    if(e.state==='queued')r.queued=true;
    if(r.inputState!=='committed'&&!(r.inputState==='accepted'&&e.state==='unknown'))r.inputState=e.state;
    return r;
  }
  add(e){
    if(!e||e.schema!==AGENT_SCHEMA||!(e.seq>this.last))return false;
    this.last=e.seq;const s=e.session??0;
    switch(e.kind){
      case 'session':
        this.session=s;this.state=e.state;this.backend=e.backend??this.backend;this.tier=e.tier??this.tier;this.role=e.role??this.role;this.policy=e.policy??this.policy;if(e.info&&e.state!=='closed')this.info=e.info;
        if(['starting','closed','failed'].includes(e.state))this.row(`s:${s}:${e.state}`,{type:'session',state:e.state,backend:e.backend});
        if(e.state==='closed'||e.state==='failed'){for(const r of this.pending.values()){r.open=false;this.dirty.add(r);}this.pending.clear();}
        // A per-tool session allowance never outlives its session.
        if(e.state!=='idle'&&e.state!=='busy')this.allowances.clear();
        break;
      case 'input':this.input(e);break;
      case 'message':{
        if(e.role==='user'&&e.client_ids?.length){
          for(const id of e.client_ids){const r=this.input({session:s,client_id:id,state:'committed'});r.final=true;}
          break;
        }
        const r=this.row(`m:${s}:${e.id}`,{type:'message',role:e.role||'assistant',text:''});if(e.role)r.role=e.role;if(e.origin)r.origin=e.origin;
        if(e.final){r.text=e.text??'';r.final=true;if(e.images)r.images=e.images;}else if(typeof e.delta==='string')r.text+=e.delta;break;}
      case 'tool_call':{
        const r=this.row(`t:${s}:${e.id}`,{type:'tool',tool:'',title:'',status:'running',output:''});
        for(const k of ['tool','title','status','exit_code','hint'])if(e[k]!==undefined&&e[k]!==null)r[k]=e[k];
        if(e.final)r.output=e.output??'';else if(typeof e.delta==='string')r.output+=e.delta;break;}
      case 'file_change':{const r=this.row(`f:${s}:${e.id}`,{type:'file',changes:[]});if(Array.isArray(e.changes))r.changes=e.changes;r.status=e.status;break;}
      case 'approval_request':{
        const r=this.row(`a:${s}:${e.id}`,{type:'approval',id:e.id,session:s,origin:e.origin||'user',action:e.action,tool:e.tool||'',title:e.title||'',detail:e.detail||'',changes:e.changes||[],options:e.options||[],open:true});
        this.pending.set(r.key,r);break;}
      case 'approval_resolved':{
        const r=this.byKey.get(`a:${s}:${e.id}`);if(r){r.open=false;r.decision=e.decision;r.by=e.by;this.dirty.add(r);this.pending.delete(r.key);}break;}
      case 'allowance':
        if(e.state==='granted')this.allowances.set(e.tool,{tool:e.tool,since:e.t});else this.allowances.delete(e.tool);
        if(e.by==='user')this.row(`l:${e.seq}`,{type:'allowance',tool:e.tool,state:e.state});break;
      case 'done':this.row(`d:${e.seq}`,{type:'done',status:e.status,error:e.error,usage:e.usage});break;
      case 'policy':
        // Each control-spec version, as written (pending) and as it took effect (applied): the session's policy history.
        this.row(`p:${e.seq}`,{type:'policy',version:e.version,state:e.state,source:e.source,policy:e.policy,record:e.record,thread:e.thread,carried:e.carried});
        if(e.state==='applied')this.policy={...(this.policy||{}),state:'applied',source:e.source,version:e.version,effective:e.policy,robot:e.policy?.robot};
        break;
      case 'error':{
        // Consecutive retry notices (e.g. "Reconnecting... 2/5") update one row instead of stacking.
        const last=this.rows[this.rows.length-1];
        if(e.retrying&&last?.type==='error'&&last.retrying&&last.code===e.code){last.message=e.message;this.dirty.add(last);}
        else this.row(`e:${e.seq}`,{type:'error',code:e.code,message:e.message,detail:e.detail,hint:e.hint,retrying:!!e.retrying});break;}
      default:return false;
    }
    return true;
  }
  get busy(){return this.state==='busy';}
  get active(){return ['starting','idle','busy'].includes(this.state);}
  firstPending(){return this.pending.values().next().value||null;}
  take(){const rows=[...this.dirty];this.dirty.clear();return rows;}
}

// The session's events go to its own transcript; events without a session number belong to session 0.
export class AgentSessions {
  constructor(){this.byNumber=new Map();}
  get(number){let t=this.byNumber.get(number);if(!t){t=new AgentTranscript();t.session=number;this.byNumber.set(number,t);}return t;}
  add(e){return e?.schema===AGENT_SCHEMA?this.get(e.session??0).add(e):false;}
  clear(){this.byNumber.clear();}
  get list(){return [...this.byNumber.entries()].sort((a,b)=>a[0]-b[0]).map(([,t])=>t);}
  get running(){return this.list.filter(t=>t.active).length;}
  firstPending(){for(const t of this.list){const p=t.firstPending();if(p)return p;}return null;}
  get pendingCount(){return this.list.reduce((n,t)=>n+t.pending.size,0);}
}
// Model choice (interactive choice; the agent has no tool for it). The list is the installed CLI's own (`models` request:
// Codex `model/list`), never a list in this page; a model it does not list can still be typed (Other model id…).
export const CUSTOM_MODEL='__custom__';
// The model a session started without one uses: ARS_AGENT_TERMINAL_MODEL, else the CLI config's, else the CLI's default.
export const defaultModel=(listing,envModel)=>envModel||listing?.config_model||(listing?.models||[]).find(m=>m.default)?.id||null;
// <option> rows: for a new session (`start`) the default first and Other model id… last; for a running session only model
// ids (its current one added when the list lacks it).
export function modelOptions(listing,{start=true,envModel=null,current=null}={}){
  const models=Array.isArray(listing?.models)?listing.models:[],out=[];
  if(start){const d=defaultModel(listing,envModel);out.push({value:'',text:d?`Default model (${d})`:'Default model',title:envModel?'ARS_AGENT_TERMINAL_MODEL set for the editor':'the model in the Codex configuration'});}
  for(const m of models)out.push({value:m.id,text:m.label||m.id,title:[m.id,m.description,m.efforts?.length?'reasoning effort '+m.efforts.join(' / '):''].filter(Boolean).join(' · ')});
  if(current&&!models.some(m=>m.id===current))out.push({value:current,text:current,title:'not in the model list of the installed Codex'});
  if(start)out.push({value:CUSTOM_MODEL,text:'Other model id…',title:'type a Codex model id'});
  return out;
}
export const modelListNote=listing=>!listing?'Reading the model list of the installed Codex…':listing.error?`Could not read the model list of the installed Codex (${listing.error}); choose Other model id… to type one`:
  `Model of the new session (model/list of the installed Codex,${(listing.models||[]).length} models); after the start you can switch it under the session tab, from the next turn`;
const POLICY_SOURCE_TEXT={start:'given at launch',env:'ARS_AGENT_TERMINAL_POLICY',teacher:'written by a privileged session'};
// One control-spec version in the transcript: version, state, who wrote it and its main limits.
export function policyText(r){
  const p=r.policy||{},limits=p.action_space==='joint'?`joint ${p.joint?.mode} · each step ≤ ${p.joint?.max_delta_rad} rad`:
    `eef ${p.eef?.mode} · each step ≤ ${p.eef?.max_translation_m} m / ${p.eef?.max_rotation_rad} rad`;
  // A version that changed the tool list took effect on a fresh Codex thread (with the last messages carried over).
  const thread=r.thread==='new'?` · new Codex thread (with the last ${r.carried||0} messages)`:r.thread==='same'?' · same thread':'';
  return `Control policy v${r.version} · ${r.state==='pending'?'written; the policy session uses it from its next turn':'in effect'} · ${POLICY_SOURCE_TEXT[r.source]||r.source||''} · ${p.robot||''} · ${limits}${thread}`;
}
export const tabText=t=>`Session ${t.session} · ${TIER_NAME[t.tier??1]}`+(t.policy?.state==='waiting'?' · waiting for a control policy':'');

export function usageText(usage){
  if(!usage)return '';
  const n=v=>Number.isFinite(v)?v.toLocaleString('en-US'):'—';
  return `Total tokens: input ${n(usage.input)} (cached ${n(usage.cached_input)}) · output ${n(usage.output)}`;
}

// Debug info (off by default, per viewer). With it off every display row is classified here and nowhere else:
// shown = drawn as in the debug view (minus the parts noted in agent_terminal/INTERFACES.md), summarised = one compact
// line, hidden = kept in memory but not drawn. Turning debug on redraws the same rows in full, so nothing is lost.
export function classify(r){
  switch(r?.type){
    case 'tool':return 'summarised';
    case 'approval':return r.open?'shown':'summarised';
    case 'error':return r.retrying?'summarised':'shown';
    case 'message':case 'file':case 'done':case 'session':case 'allowance':case 'policy':return 'shown';
    default:return 'hidden';
  }
}
const VIEW_NOTE=/\n*\[Attached: screenshot of the current editor view[^\]]*\]\s*$/;
export const stripViewNote=text=>String(text??'').replace(VIEW_NOTE,'');
const parse=text=>{try{return JSON.parse(text);}catch{return undefined;}};
const isObject=v=>Boolean(v)&&typeof v==='object'&&!Array.isArray(v);
const count=v=>Array.isArray(v)?v.length:0;
const num=v=>Number.isFinite(v)?String(Math.round(v*1000)/1000):'?';
const vec=v=>Array.isArray(v)?'('+v.map(num).join(', ')+')':'';
const oneLine=(text,max=160)=>{const s=String(text??'').trim().split('\n')[0];return s.length>max?s.slice(0,max-1)+'…':s;};
// "cabinet/cabinet/worldbody/left_door" → "cabinet/left_door": the entity and the last path part.
export function shortName(label){const p=String(label??'').split('/').filter(Boolean);return p.length>1&&p[0]!==p.at(-1)?p[0]+'/'+p.at(-1):p.at(-1)||'';}
export const toolName=tool=>String(tool||'tool').replace(/^ars\//,'');
// The command as typed: Codex wraps it in `powershell.exe -Command '…'` on Windows.
export function shellCommand(command){
  let c=String(command??'').trim();
  const m=c.match(/^(?:"[^"]*(?:powershell|pwsh)(?:\.exe)?"|\S*(?:powershell|pwsh)(?:\.exe)?)\s+(?:-NoProfile\s+)?-Command\s+([\s\S]+)$/i);
  if(m){c=m[1].trim();if(/^'[\s\S]*'$/.test(c))c=c.slice(1,-1).replace(/''/g,"'");else if(/^"[\s\S]*"$/.test(c))c=c.slice(1,-1);}
  return oneLine(c,300);
}
// An MCP tool result as the backend forwards it ({content, structuredContent, _meta} or an error {message}) →
// {data, text}: data is the JSON payload, text a plain-text answer (e.g. a rejection reason). Clipped output is {}.
export function mcpResult(output){
  const raw=parse(output);
  if(!isObject(raw))return {data:null,text:''};
  if(!Array.isArray(raw.content))return {data:null,text:typeof raw.message==='string'?raw.message:''};
  if(isObject(raw.structuredContent))return {data:raw.structuredContent,text:''};
  const text=raw.content.filter(c=>c?.type==='text').map(c=>c.text).join('\n'),data=parse(text);
  return isObject(data)?{data,text:''}:{data:null,text};
}
const ARS_ACTION={
  ars_scene:()=>'Read scene',ars_state:a=>'Read state'+(a.entity?' · '+a.entity:''),ars_articulations:a=>'Read articulations'+(a.entity?' · '+a.entity:''),
  ars_joint_pose:a=>`Joint pose ${shortName(a.joint)} q=${num(a.q)}`,ars_history:()=>'Read history',
  ars_tcp_target:a=>`TCP target ${a.instance??''} `+(a.position?'→ '+vec(a.position):'Δ'+(a.delta_position?vec(a.delta_position):'')+(a.delta_rotation?' rotate '+vec(a.delta_rotation):''))+
    (a.steps!==undefined?` + ${a.steps} steps`:''),
  ars_actuators:a=>{const v=Object.entries(isObject(a.values)?a.values:{});return `Actuators ${a.instance??''}: `+v.slice(0,3).map(([k,x])=>`${k}=${num(x)}`).join(', ')+(v.length>3?' …':'');},
  ars_play:a=>'Play'+(a.speed!==undefined?' ×'+num(a.speed):''),ars_pause:()=>'Pause',ars_step:a=>`Advance ${a.count??'?'} steps`,ars_undo:()=>'Undo',ars_redo:()=>'Redo',
  ars_view_capture:()=>'Look at the current view',ars_view_render:a=>`From ${vec(a.position)} look at ${vec(a.target)}`};
const ARS_READ={
  ars_scene:d=>`Scene read: ${count(d.articulated_entities)} articulated, ${count(d.robots)} robots`+
    (count(d.static_entities)?`, ${count(d.static_entities)} static entities`:'')+(count(d.draggable_free_bodies)?`, ${count(d.draggable_free_bodies)} draggable bodies`:''),
  ars_state:(d,a)=>`State read: step ${d.step??'?'} · ${num(d.time_s)} s`+(d.playback?.running?' · running':'')+(a.entity?' · '+a.entity:'')+(isObject(d.body_drag)?' · dragging '+shortName(d.body_drag.body):''),
  ars_articulations:d=>`Articulations read: ${count(d.entities)} entities, ${(d.entities||[]).reduce((n,e)=>n+(e.joints||[]).filter(j=>j.q_count>0).length,0)} movable joints`,
  ars_joint_pose:d=>`Joint pose ${shortName(d.joint)} q=${num(d.q_target)}`+(d.clamped?'(clamped to the limit)':''),
  ars_history:d=>`History read: ${count(d.records)} records · ${d.can_undo?'undo possible':'no undo'}`,
  ars_view_capture:d=>`View captured: ${d.width??'?'}×${d.height??'?'} · step ${d.step??'?'}`,
  ars_view_render:(d,a)=>`From ${vec(a.position)} view: ${d.width??'?'}×${d.height??'?'} · step ${d.step??'?'}`};
// An agent-issued TCP target that was applied outside the IK tolerance (or with an IK warning): one warning line, else ''.
export function toolWarning(r){
  if(toolName(r.tool)!=='ars_tcp_target'||!String(r.tool).startsWith('ars/')||!r.output)return '';
  const ik=mcpResult(r.output).data?.ik;
  if(!isObject(ik)||(ik.status!=='warning'&&ik.within_tolerance!==false))return '';
  const mm=Number.isFinite(ik.position_error_m)?`residual ${num(ik.position_error_m*1000)} mm`:'';
  return (ik.within_tolerance===false?'IK outside tolerance':'IK warning')+(mm?': '+mm:'')+(ik.budget_exhausted?' (budget used up)':'');
}
// One human line per tool call, from its arguments (title) and structured result; '' leaves only name and status.
export function toolSummary(r){
  if(r.tool==='shell')return shellCommand(r.title);
  if(r.tool==='web_search')return r.title?'Search: '+oneLine(r.title):'';
  const name=toolName(r.tool),act=ARS_ACTION[name];
  if(!String(r.tool).startsWith('ars/')||!act)return '';
  try{
    const a=parse(r.title),args=isObject(a)?a:{},base=act(args);
    if(!r.output)return base;
    const {data,text}=mcpResult(r.output);
    if(!data)return text?base+': '+oneLine(text):base;
    if(data.error||data.status==='REJECTED')return `${base}: refused (${oneLine(data.error||data.status)})`;
    if(ARS_READ[name]&&!('status' in data))return ARS_READ[name](data,args);
    const step=data.steps?.after?.step??data.after?.step,warning=toolWarning(r);
    return base+(Number.isInteger(step)?` → step ${step}`:'')+(warning?' · '+warning:'');
  }catch{return '';}
}
export function retryText(message){const m=String(message??'').match(/(\d+)\s*\/\s*(\d+)/);return 'agent is retrying'+(m?` (${m[1]}/${m[2]})`:'');}

function el(tag,className,text){const node=document.createElement(tag);if(className)node.className=className;if(text!==undefined&&text!==null)node.textContent=String(text);return node;}
function chip(text,tone){const c=el('span','chip',text);if(tone)c.dataset.tone=tone;return c;}
function fold(summary,body,open){const d=el('details','agent-fold');d.open=open;d.append(el('summary','',summary),el('pre','',body));return d;}
const lines=text=>text?String(text).split('\n').length:0;
// Debug view only: the images a tool returned. Their data stays out of the event log; each image block of the output
// keeps a digest, and the server serves the session's kept image by it (GET /agent/image/<session>/<digest>).
export const toolImages=output=>{const raw=parse(output);return Array.isArray(raw?.content)?raw.content.filter(c=>c?.type==='image'&&typeof c.digest==='string').map(c=>c.digest):[];};
// Thumbnails five per row, left aligned; a click enlarges one to the panel width, another click (or Esc) shrinks it.
export function thumbGrid(session,digests){
  const grid=el('div','agent-thumbs');
  for(const digest of digests){
    const img=el('img');img.src=`/agent/image/${session}/${encodeURIComponent(digest)}`;img.alt='image returned by the tool';img.loading='lazy';img.title='click to enlarge; click again or Esc to go back';
    img.onclick=()=>{const open=!img.classList.contains('open');for(const o of grid.children)o.classList.remove('open');img.classList.toggle('open',open);};
    grid.append(img);
  }
  return grid;
}
const resolution=r=>r.by==='backend'?'withdrawn by the agent or ended with the turn':r.by==='timeout'?'no answer in time, declined':r.by==='allowance'?'allowed by the session permission':
  r.decision?'chosen: '+(DECISION_TEXT[r.decision]||r.decision):'session ended without an answer';
const clock=t=>Number.isFinite(t)?new Date(t*1000).toLocaleTimeString('en-GB',{hour12:false}):'';
export const allowanceText=row=>row.state==='granted'?`— always allowed in this session ${row.tool} (revoke it under Allowed in the title bar)`:`— revoked ${row.tool} : permission for this session; every later call asks again`;

export class AgentPanel {
  constructor(status,captureView=null,vision=null){
    this.status=status;this.captureView=captureView;this.vision=vision;this.lastView=null;
    if(vision)setInterval(()=>this.reportView(),VISION_REPORT_MS);this.sessions=new AgentSessions();this.current=0;this.blank=new AgentTranscript();
    this.ws=null;this.waiters=new Map();this.nextId=0;this.frame=0;this.prompted=null;
    const select=$('agentBackend');select.replaceChildren();
    for(const b of status.backends){const o=el('option','',b.label+(b.available?'':'(unavailable)'));o.value=b.name;o.disabled=!b.available;o.title=b.reason||'';select.append(o);}
    const firstAvailable=status.backends.find(b=>b.available);if(firstAvailable)select.value=firstAvailable.name;
    const tier=$('agentTier');tier.value=String(status.policy?.tier||1);
    const policy=$('agentPolicy'),showPolicy=()=>{policy.hidden=Number(tier.value)!==3;};
    tier.onchange=showPolicy;showPolicy();
    // Each session has its own model: picked here before Start, or changed for the shown session (next turn on).
    this.models=null;const model=$('agentModel'),modelId=$('agentModelId');this.drawModels();
    model.onchange=()=>{modelId.hidden=model.value!==CUSTOM_MODEL;if(!modelId.hidden)modelId.focus();};
    $('agentSessionModel').onchange=()=>{const value=$('agentSessionModel').value;if(value&&this.current)this.act('model',{model:value,session:this.current}).then(reply=>{if(!reply){this.modelKey=null;this.render();}});};
    $('agentStart').onclick=async()=>{
      const picked=model.value===CUSTOM_MODEL?modelId.value.trim():model.value;
      const fields=startFields({backend:select.value,tier:tier.value,policy:policy.value,model:picked});
      const reply=await this.act('start',fields);if(reply?.session)this.select(reply.session);};
    $('agentInterrupt').onclick=()=>this.act('interrupt',this.target());
    $('agentStop').onclick=()=>this.act('stop',this.target());
    $('agentCompose').onsubmit=event=>{event.preventDefault();this.submit();};
    $('agentInput').onkeydown=event=>{if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();this.submit();}};
    $('agentApprovalLater').onclick=()=>{$('agentApprovalWrap').hidden=true;};
    let view=false;try{view=localStorage.getItem(VIEW_KEY)==='1';}catch{}
    $('agentView').setAttribute('aria-pressed',String(view));
    $('agentView').onclick=()=>{const on=$('agentView').getAttribute('aria-pressed')!=='true';$('agentView').setAttribute('aria-pressed',String(on));try{localStorage.setItem(VIEW_KEY,on?'1':'0');}catch{}};
    let debug=false;try{debug=localStorage.getItem(DEBUG_KEY)==='1';}catch{}
    this.debug=debug;$('agentDebug').setAttribute('aria-pressed',String(debug));$('agentDebug').onclick=()=>this.setDebug(!this.debug);
    $('agentAllow').onclick=()=>this.showAllowances($('agentAllowMenu').hidden);
    $('agentAllowMenu').onkeydown=event=>{if(event.key==='Escape'){this.showAllowances(false);$('agentAllow').focus();}};
  }
  // The transcript of the shown tab (an empty one before any session).
  get transcript(){return this.sessions.byNumber.get(this.current)||this.blank;}
  target(){return this.current?{session:this.current}:{};}
  select(number){
    if(number===this.current)return;this.current=number;$('agentLog').replaceChildren();
    for(const row of this.transcript.rows)this.transcript.dirty.add(row);this.allowKey=null;this.render();
  }
  drawTabs(){
    const list=this.sessions.list.filter(t=>t.session>0),tabs=$('agentTabs');tabs.hidden=!list.length;
    const key=list.map(t=>[t.session,t.tier,t.state,t.policy?.state,t.pending.size,t.session===this.current].join(':')).join('|');if(key===this.tabKey)return;this.tabKey=key;
    tabs.replaceChildren(...list.map(t=>{
      const b=el('button','seg-sm agent-tab mono',tabText(t)+(t.pending.size?` · approval waiting ${t.pending.size}`:''));b.type='button';b.setAttribute('role','tab');
      b.setAttribute('aria-selected',String(t.session===this.current));b.setAttribute('aria-pressed',String(t.session===this.current));b.dataset.state=t.state||'';b.title=STATE_TEXT[t.state]||'';b.onclick=()=>this.select(t.session);return b;}));
  }
  // The installed CLI's model list, read once per page (a failed read is retried on the next connection).
  async loadModels(){
    if(this.models&&!this.models.error)return;
    try{this.models=await this.request('models',{backend:$('agentBackend').value||'codex'});}catch(error){this.models={models:[],error:error.message};}
    this.drawModels();this.modelKey=null;this.render();
  }
  drawModels(){
    const select=$('agentModel'),keep=select.value;
    select.replaceChildren(...modelOptions(this.models,{envModel:this.status.policy?.model}).map(o=>{const n=el('option','',o.text);n.value=o.value;n.title=o.title;return n;}));
    select.value=[...select.options].some(o=>o.value===keep)?keep:'';select.title=modelListNote(this.models);
    $('agentModelId').hidden=select.value!==CUSTOM_MODEL;
  }
  // The shown running session's model: its own select under the tabs, changed from the next turn on.
  drawSessionModel(){
    const t=this.transcript,row=$('agentSessionModelRow'),current=t.info?.model||null,show=t.active&&t.session>0&&Boolean(current);row.hidden=!show;
    const key=show?[t.session,current,this.models?.t??'',(this.models?.models||[]).length].join('|'):'';if(!show||key===this.modelKey)return;this.modelKey=key;
    const select=$('agentSessionModel');
    select.replaceChildren(...modelOptions(this.models,{start:false,current}).map(o=>{const n=el('option','',o.text);n.value=o.value;n.title=o.title;return n;}));
    select.value=current;select.title=`Session ${t.session} : its model; a switch takes effect from the next turn (the running turn keeps its model)`;
  }
  showAllowances(open){$('agentAllowMenu').hidden=!open;$('agentAllow').setAttribute('aria-expanded',String(open));this.allowKey=null;if(open)this.drawAllowances();}
  // The header list of per-tool session allowances; each can be revoked, and all end with the session.
  drawAllowances(){
    const list=[...this.transcript.allowances.values()],menu=$('agentAllowMenu');
    $('agentAllow').hidden=!list.length;$('agentAllow').textContent=`Allowed ${list.length}`;
    $('agentAllow').title=list.length?'ARS tools always allowed in this session: '+list.map(a=>a.tool).join(', '):'';
    if(!list.length){menu.hidden=true;$('agentAllow').setAttribute('aria-expanded','false');}
    const key=menu.hidden?'':list.map(a=>a.tool+'@'+a.since).join('|');if(menu.hidden||key===this.allowKey)return;this.allowKey=key;
    const rows=list.map(a=>{const row=el('div','agent-allow-row');const b=el('button','btn sm','Undo');b.type='button';b.onclick=()=>this.act('revoke',{tool:a.tool,...this.target()});
      row.append(el('span','mono agent-title',a.tool),el('span','faint small',clock(a.since)),b);return row;});
    const all=el('button','btn sm','Revoke all');all.type='button';all.onclick=()=>this.act('revoke',this.target());
    const foot=el('div','row between');foot.append(el('span','faint small','ends with the session'),all);
    menu.replaceChildren(el('div','faint small','always allowed in this session (no more questions)'),...rows,foot);
  }
  // Redraws every row from memory in the other view.
  setDebug(on){
    this.debug=on;$('agentDebug').setAttribute('aria-pressed',String(on));try{localStorage.setItem(DEBUG_KEY,on?'1':'0');}catch{}
    for(const row of this.transcript.rows)this.transcript.dirty.add(row);this.render();
  }
  // A running tool call whose approval is still open (an ARS write, or the command a shell approval names).
  awaiting(r){
    if(r.status!=='running')return false;
    for(const p of this.transcript.pending.values())if(p.action==='ars_tool'?'ars/'+p.tool===r.tool:p.action==='command'&&r.tool==='shell'&&p.title===r.title)return true;
    return false;
  }
  connect(){
    const ws=new WebSocket(`ws://${location.host}/agent/ws`);this.ws=ws;this.lastView=null;
    ws.onopen=()=>{if(this.ws===ws){this.reportView();this.loadModels();}};
    ws.onmessage=event=>{if(this.ws===ws)this.receive(JSON.parse(event.data));};
    ws.onclose=()=>{
      if(this.ws!==ws)return;this.ws=null;
      for(const w of this.waiters.values())w.reject(Object.assign(Error('agent connection lost'),{unknown:true}));this.waiters.clear();
      this.notice('agent connection lost, reconnecting…');this.render();setTimeout(()=>this.connect(),2000);
    };
  }
  // Sends the camera only when it (or the tab's visibility) changed since the last report on this connection.
  reportView(){
    if(!this.vision||this.ws?.readyState!==WebSocket.OPEN)return;
    let camera;try{camera=cameraReport(this.vision.camera());}catch{return;}
    const visible=document.visibilityState!=='hidden',key=JSON.stringify([camera,visible]);
    if(key===this.lastView)return;this.lastView=key;this.ws.send(JSON.stringify({type:'view',camera,visible}));
  }
  receive(message){
    if(message.type==='capture'){
      const ws=this.ws;if(!this.vision)return;
      answerCapture(this.vision,message).then(reply=>{if(ws.readyState===WebSocket.OPEN)ws.send(JSON.stringify(reply));});return;
    }
    if(message.type==='snapshot'){
      this.status=message.status;this.sessions.clear();$('agentLog').replaceChildren();for(const e of message.events)this.sessions.add(e);this.notice('');
      // The bounded event history may have lost a grant: the server's lists are authoritative.
      for(const s of message.status?.sessions||[])if(Array.isArray(s.allowances))this.sessions.get(s.number).allowances=new Map(s.allowances.map(a=>[a.tool,a]));
      const numbers=this.sessions.list.map(t=>t.session).filter(n=>n>0);
      this.current=numbers.includes(this.current)?this.current:(numbers.at(-1)||0);this.tabKey=null;
      for(const e of this.localInputs?.values()||[]){const t=this.sessions.get(e.session),r=t.byKey.get(`i:${e.session}:${e.client_id}`);if(!r||r.inputState==='requested')t.input(e);}
    }
    else if(message.type==='event'){
      const e=message.event;this.sessions.add(e);
      if(e?.kind==='input')this.localInputs?.delete(e.client_id);
      // A session that starts while the shown one is not running is shown.
      if(e?.kind==='session'&&e.state==='starting'&&!this.transcript.active)this.select(e.session??0);
    }
    else if(message.type==='reply'){const w=this.waiters.get(message.id);if(w){this.waiters.delete(message.id);if(message.ok)w.resolve(message);else w.reject(Error(message.error||'request refused'));}}
    this.schedule();
  }
  request(type,fields={}){
    if(!this.ws||this.ws.readyState!==WebSocket.OPEN)return Promise.reject(Error('agent connection not ready'));
    const id='r'+(++this.nextId);this.ws.send(JSON.stringify({type,id,...fields}));
    return new Promise((resolve,reject)=>{
      const timer=type==='send'?setTimeout(()=>{this.waiters.delete(id);reject(Object.assign(Error('no receipt in time'),{unknown:true}));},65000):null;
      this.waiters.set(id,{resolve:value=>{clearTimeout(timer);resolve(value);},reject:error=>{clearTimeout(timer);reject(error);}});
    });
  }
  async act(type,fields){this.notice('');try{return await this.request(type,fields);}catch(error){this.notice(error.message);return null;}}
  get imagesAllowed(){return Boolean(this.captureView&&this.status.backends.find(b=>b.name===this.transcript.backend)?.images);}
  // The view is captured at send time, so it is exactly what the user sees when pressing Enter.
  attachView(text){
    const view=this.captureView(),canvas=view.canvas;
    for(const quality of VIEW_QUALITY){
      const image=canvas.toDataURL('image/jpeg',quality);
      if(image.length<=VIEW_LIMIT)return {text:text+'\n\n'+viewNote(view,canvas.width,canvas.height),image};
    }
    throw Error('the view screenshot is too large; not sent');
  }
  async submit(){
    const input=$('agentInput'),text=input.value.trim();if(!text||!this.transcript.active)return;
    const target=this.target(),client_id=crypto.randomUUID(),entry={...target,client_id,text,state:'requested'};
    try{
      const withView=this.imagesAllowed&&$('agentView').getAttribute('aria-pressed')==='true';
      const fields={...(withView?this.attachView(text):{text}),...target,client_id};
      this.localInputs??=new Map();this.localInputs.set(client_id,entry);this.transcript.input(entry);
      input.value='';this.render();
      await this.request('send',fields);this.notice('');
    }catch(error){
      Object.assign(entry,{state:error.unknown?'unknown':'rejected',reason:error.message});this.localInputs?.set(client_id,entry);
      this.sessions.get(target.session).input(entry);this.notice(inputStateText({inputState:entry.state,reason:entry.reason}));
    }
    finally{this.render();input.focus();}
  }
  decide(row,decision){$('agentApprovalWrap').hidden=true;this.prompted=null;this.act('approval',{approval:row.id,decision,...(row.session?{session:row.session}:{})});}
  notice(text){$('agentNotice').textContent=text;$('agentNotice').hidden=!text;}
  schedule(){if(!this.frame)this.frame=requestAnimationFrame(()=>{this.frame=0;this.render();});}
  render(){
    const t=this.transcript,log=$('agentLog'),stick=log.scrollHeight-log.scrollTop-log.clientHeight<40;
    // The compact view marks running calls that wait for approval, which changes without a tool event.
    if(!this.debug)for(const row of t.rows)if(row.type==='tool'&&row.status==='running')t.dirty.add(row);
    for(const row of t.take()){const node=this.draw(row);if(!node.isConnected)log.append(node);}
    if(stick)log.scrollTop=log.scrollHeight;
    const connected=this.ws?.readyState===WebSocket.OPEN,state=t.state;
    $('agentState').textContent=connected?(STATE_TEXT[state]||'not started'):'Not connected';$('agentState').dataset.tone=state==='busy'?'info':state==='failed'?'error':state==='idle'?'ok':'';
    const available=this.status.backends.some(b=>b.available),full=this.sessions.running>=(this.status.policy?.max_sessions||1);
    $('agentStart').disabled=!connected||full||!available;
    $('agentInterrupt').disabled=!connected||!t.busy;$('agentStop').disabled=!connected||!t.active;
    const composer=composerState(connected,t);
    $('agentInput').disabled=composer.disabled;$('agentSend').disabled=composer.disabled;$('agentSend').textContent=composer.label;
    $('agentView').disabled=!this.imagesAllowed;
    $('agentView').title=this.imagesAllowed?'Attach a screenshot of the current view (exactly what you see)':'the current agent backend takes no images, or no session is running';
    $('agentStart').title=available?'':'No agent CLI available: '+this.status.backends.map(b=>b.reason).filter(Boolean).join('; ');
    const policy=this.status.policy||{},info=t.info||{};
    $('agentInfo').textContent=[info.version&&`${t.backend||''} ${info.version}`,info.model,TIER_NAME[t.tier??policy.tier??1],`sandbox ${policy.sandbox}`,`approval ${policy.approval}`,policy.cwd].filter(Boolean).join(' · ');
    $('agentInfo').title=$('agentInfo').textContent;
    $('toggleAgent').dataset.pending=this.sessions.pendingCount?'true':'false';this.drawAllowances();this.drawTabs();this.drawSessionModel();
    $('agentSessionModel').disabled=!connected;
    const pending=this.sessions.firstPending();
    if(pending&&pending!==this.prompted&&$('agentApprovalWrap').hidden)this.prompt(pending);
    if(!pending&&!$('agentApprovalWrap').hidden){$('agentApprovalWrap').hidden=true;this.prompted=null;}
  }
  prompt(row){
    this.prompted=row;
    const who=this.sessions.byNumber.get(row.session),label=who?tabText(who)+' · ':'';
    $('agentApprovalTitle').textContent=label+'The agent asks for approval: '+(ACTION_TEXT[row.action]||row.action)+(row.tool?' · '+row.tool:'')+(row.origin==='teacher'?'(turn started by the privileged session)':'');
    // A file change lists its paths with their kind, so its title (the same paths) is not repeated.
    const changes=row.changes.map(c=>`${CHANGE_TEXT[c.kind]||c.kind} ${c.path}${c.move_path?' → '+c.move_path:''}`);
    $('agentApprovalDetail').textContent=[changes.length?'':row.title,row.detail,changes.join('\n')].filter(Boolean).join('\n\n');
    const actions=$('agentApprovalActions');actions.replaceChildren();
    for(const option of row.options){const b=el('button','btn'+(option==='accept'?' primary':option==='cancel'?' danger':''),DECISION_TEXT[option]||option);b.type='button';if(DECISION_TITLE[option])b.title=DECISION_TITLE[option];b.onclick=()=>this.decide(row,option);actions.append(b);}
    $('agentApprovalWrap').hidden=false;actions.querySelector('.primary')?.focus();
  }
  draw(r){
    const n=r.node||(r.node=el('div'));n.className='agent-row '+r.type;n.replaceChildren();
    const view=this.debug?'shown':classify(r);n.hidden=view==='hidden';
    if(view==='summarised'){n.classList.add('compact');this.drawCompact(r,n);}
    else if(r.type==='message'){
      n.dataset.role=r.role;const text=r.role==='user'&&!this.debug?stripViewNote(r.text):r.text;
      if(r.origin==='teacher')n.append(chip('from the privileged session','info'));
      if(r.inputState)n.append(chip(inputStateText(r),r.inputState==='rejected'?'failed':'info'));
      n.append(el('div','agent-text',(r.role==='user'?'› ':'')+text));if(r.images)n.append(chip('view screenshot attached','info'));
    }
    else if(r.type==='tool'){
      const head=el('div','agent-head');head.append(chip(r.tool||'tool'),el('span','agent-title',r.tool==='shell'?'$ '+r.title:r.title),chip(STATUS_TEXT[r.status]||r.status,r.status));
      if(Number.isInteger(r.exit_code)&&r.exit_code!==0)head.append(chip('exit code '+r.exit_code,'failed'));
      const warning=toolWarning(r);if(warning)head.append(chip(warning,'pending'));n.append(head);
      const images=toolImages(r.output);if(images.length&&this.current)n.append(thumbGrid(this.current,images));
      if(r.output)n.append(fold(`output · ${lines(r.output)} lines`,r.output,r.status==='running'||lines(r.output)<=8));
      if(r.hint)n.append(el('div','agent-hint',r.hint));
    }else if(r.type==='file'){
      const head=el('div','agent-head');head.append(chip('File'),el('span','agent-title',`${r.changes.length} changes`),chip(STATUS_TEXT[r.status]||r.status,r.status));n.append(head);
      for(const c of r.changes)n.append(fold(`${CHANGE_TEXT[c.kind]||c.kind||''} ${c.path}${c.move_path?' → '+c.move_path:''}`,c.diff||'',false));
    }else if(r.type==='approval'){
      const head=el('div','agent-head');head.append(chip('approval',r.open?'pending':''),el('span','agent-title',(ACTION_TEXT[r.action]||r.action)+(r.tool?' · '+r.tool:'')));n.append(head);
      n.append(el('pre','',[r.title,r.detail].filter(Boolean).join('\n')));
      if(r.open){const row=el('div','row');for(const option of r.options){const b=el('button','btn sm'+(option==='accept'?' primary':''),DECISION_TEXT[option]||option);b.type='button';if(DECISION_TITLE[option])b.title=DECISION_TITLE[option];b.onclick=()=>this.decide(r,option);row.append(b);}n.append(row);}
      else n.append(el('div','faint small',resolution(r)));
    }else if(r.type==='done'){n.append(el('div','faint small',['— end of turn · '+(STATUS_TEXT[r.status]||r.status),r.error,usageText(r.usage)].filter(Boolean).join(' · ')));}
    else if(r.type==='error'&&r.retrying)n.append(el('div','faint small','agent is retrying'+(r.message?': '+r.message:'')));
    else if(r.type==='error'){
      n.append(el('div','agent-error',(ERROR_TEXT[r.code]||r.code||'Error')+(r.message?': '+r.message:'')));
      if(r.detail&&this.debug)n.append(el('pre','',r.detail));if(r.hint)n.append(el('div','agent-hint',r.hint));
    }
    else if(r.type==='allowance')n.append(el('div','faint small',allowanceText(r)));
    else if(r.type==='policy'){n.append(el('div','faint small',policyText(r)));n.append(fold('Policy JSON',JSON.stringify(r.policy,null,2),false));}
    else if(r.type==='session'){const label=this.status.backends.find(b=>b.name===r.backend)?.label||r.backend||'';n.append(el('div','faint small',`— ${label} ${SESSION_ROW_TEXT[r.state]||r.state}`));}
    return n;
  }
  // The compact (debug off) line: no raw arguments, output or MCP envelope; sandbox hints stay.
  drawCompact(r,n){
    if(r.type==='tool'){
      const summary=toolSummary(r),wait=this.awaiting(r),head=el('div','agent-head');
      head.append(chip(toolName(r.tool)),el('span','agent-title',summary&&(r.tool==='shell'?'$ '+summary:summary)),
        wait?chip('Waiting for approval','pending'):chip(STATUS_TEXT[r.status]||r.status,r.status));
      if(Number.isInteger(r.exit_code)&&r.exit_code!==0)head.append(chip('exit code '+r.exit_code,'failed'));
      const warning=toolWarning(r);if(warning)head.append(chip(warning,'pending'));
      head.title=summary;n.append(head);if(r.hint)n.append(el('div','agent-hint',r.hint));
    }else if(r.type==='approval'){
      const head=el('div','agent-head'),title=r.changes.length?r.changes.map(c=>c.path).join(', '):r.title;
      head.append(chip('approval'),el('span','agent-title',(ACTION_TEXT[r.action]||r.action)+(r.tool?' · '+r.tool:'')+(title?': '+oneLine(title):'')),el('span','faint small',resolution(r)));
      head.title=title||'';n.append(head);
    }else if(r.type==='error')n.append(el('div','faint small',retryText(r.message)));
  }
}

// Shows the toggle and panel only when the server answers a valid status; a 404 (switch off) leaves the page unchanged.
export function setupAgentPanel({captureView=null,vision=null}={}){
  return fetch('/agent/status').then(response=>response.ok?response.json():null).then(status=>{
    if(status?.schema!=='ars.agent-terminal-status.v1'||!status.enabled)return null;
    const panel=new AgentPanel(status,captureView,status.policy?.ars_tools?vision:null),toggle=$('toggleAgent');

    const show=open=>{document.body.classList.toggle('agent-open',open);$('agentPanel').hidden=!open;toggle.setAttribute('aria-pressed',String(open));try{localStorage.setItem(OPEN_KEY,open?'1':'0');}catch{}};
    toggle.hidden=false;hydrateIcons(toggle.parentElement);toggle.onclick=()=>show($('agentPanel').hidden);$('agentClose').onclick=()=>show(false);
    document.addEventListener('keydown',event=>{if(event.key==='Escape')for(const img of $('agentLog').querySelectorAll('.agent-thumbs img.open'))img.classList.remove('open');});
    let open=false;try{open=localStorage.getItem(OPEN_KEY)==='1';}catch{}
    show(open);panel.connect();panel.render();return panel;
  }).catch(()=>null);
}
