// Scene reload (ars.scene-reload.v1): the request a page sends, and what the page shows for progress and receipts.
// While a reload prepares, the old scene stays live and interactive: a non-blocking chip says so. A failure stays as a
// toast until closed. The switch itself arrives as `scene_changed`, after which the page reconnects and must acquire
// control again (no hand-over), except after an agent-started reload: `scene_changed.lease` is then
// {policy:'regrant', client_id} and the page whose previous client_id matches acquires once after its reconnect.

export const RELOAD_STAGE_TEXT={config_loading:'Read scene',worker_starting:'Start the new scene',publication_validation:'Check the published scene',carry_export:'Hand over the run state',switch:'Switch'};
export function reloadRequest(session,id,config){
  return {schema:'ars.editor-request.v1',id,session_id:session,kind:'scene_reload',reload:{carry:'unchanged',expected_config_sha256:config??null}};
}
export const isReloadId=id=>typeof id==='string'&&id.startsWith('reload-');
export class LeaseRegrant {
  constructor(){this.client=null;this.pending=false;}
  // scene_changed: true when this page held the lease and gets it back (acquire once after the next hello).
  changed(msg){this.pending=msg?.lease?.policy==='regrant'&&this.client!=null&&msg.lease.client_id===this.client;return this.pending;}
  // hello: remembers this connection's client id; true once when a regrant is pending.
  hello(msg){const due=this.pending;this.pending=false;this.client=msg?.client_id??null;return due;}
}
export class SceneReloadStatus {
  // toast(severity,title,text,ttl): ttl 0 keeps the toast; chip(text|null) shows or hides the progress chip.
  constructor({toast,log,chip=()=>{}}){this.toast=toast;this.log=log;this.chip=chip;this.request=null;this.stage=null;}
  progress(msg){
    if(msg.status==='FAILED'||msg.status==='RELOADED'){
      const done=msg.status==='RELOADED';this.request=null;this.stage=null;this.chip(null);
      if(done)this.log('info',`Scene reload done (${Number(msg.elapsed_s||0).toFixed(1)} s), switching`);
      else this.toast('error','Scene reload failed',`${msg.code||'FAILED'}: ${msg.message||''}${msg.diagnostic?` (log ${msg.diagnostic})`:''}; the old scene stays`,0);
      return;
    }
    if(this.request!==msg.request_id){this.request=msg.request_id;this.stage=null;this.toast('info','Reloading the scene','the old scene keeps running until the new one is ready');}
    const stage=RELOAD_STAGE_TEXT[msg.stage]||msg.stage||'';
    const count=msg.total?` ${msg.completed??0}/${msg.total}`:'';
    this.chip(`Rebuilding physics · ${stage}${count}`);
    if(msg.stage&&msg.stage!==this.stage){this.stage=msg.stage;this.log('info',`Scene reload: ${stage} (${Number(msg.elapsed_s||0).toFixed(1)} s)`);}
  }
  receipt(result){
    // FAILED already raised its toast from the progress event; RELOADED is followed by scene_changed.
    if(result?.status==='RELOADED'||result?.status==='FAILED')return;
    const error=result?.error;this.toast('error','Scene reload refused',typeof error==='string'?error:`${error?.code||result?.status}: ${error?.message||''}`);
  }
}
