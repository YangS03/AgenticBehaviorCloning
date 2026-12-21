// Startup text belongs to the browser; the server publishes only phase data.
const NAMES={config_loading:'Read the configuration',worker_starting:'Start the simulation process',engine_initialization:'Initialize the engine',asset_preparation:'Prepare the assets',model_assembly:'Assemble the model',model_finalization:'Finalize the model',model_physics_initialization:'Initialize model and physics',physics_initialization:'Initialize the physics backend',execution_initialization:'Initialize the run state',interaction_preparation:'Prepare the controls',state_publication:'Publish the actual state',physics_ready:'Physics ready',resource_publication:'Publish the scene assets',publication_validation:'Check the asset list',scene_published:'Scene published',cancelled:'Canceled'};
export class LoadingPanel {
  constructor(action) {
    const $=id=>document.getElementById(id);
    this.root=$('loading');this.text=$('loadingText');this.title=$('loadingTitle');this.bar=$('loadingBar');this.stages=$('loadingStages');
    this.cancel=$('cancelStartup');this.retry=$('retryStartup');this.resources=$('retryResources');this.current=null;this.owner=false;this.seen=[];
    this.cancel.onclick=()=>action('cancel',this.current);this.retry.onclick=()=>action('retry',this.current);this.resources.onclick=()=>action('resources');
  }
  // Stages are listed in the order the server actually reported them; nothing is invented ahead of time.
  stage(stage,done) {
    if(stage&&!this.seen.includes(stage))this.seen.push(stage);
    const index=this.seen.indexOf(stage);
    this.stages.replaceChildren(...this.seen.map((name,i)=>{const li=document.createElement('li');li.textContent=NAMES[name]||name;li.className=done||i<index?'done':i===index?'current':'';return li;}));
  }
  show(status) {this.root.hidden=false;this.root.dataset.status=status;this.root.classList.toggle('done',status==='COMPLETE');}
  startup(value,owner) {
    if(this.current?.attempt_id===value.attempt_id&&this.current.sequence>value.sequence)return;
    if(this.current?.attempt_id!==value.attempt_id)this.seen=[];
    this.current=value;this.owner=owner;this.stage(value.stage,value.status==='READY');
    this.title.textContent=value.status==='FAILED'?'Start failed':value.status==='CANCELLED'?'Start canceled':value.status==='READY'?'Simulation ready, loading the scene':'Starting the simulation';
    this.text.textContent=(NAMES[value.stage]||value.stage)+' · '+value.elapsed_s.toFixed(1)+' s'+(value.total!=null?' · '+value.completed+' / '+value.total:'')+(value.no_progress_s>=60?' · no progress in this phase yet, still waiting':'')+(value.error?' · failed: '+value.error.code+' · '+value.error.message+' · log '+value.error.diagnostic:'');
    if(value.total)this.bar.style.width=Math.min(70,70*value.completed/value.total)+'%';
    this.cancel.hidden=!owner||!['LOADING','CANCELLING'].includes(value.status);this.cancel.disabled=value.status==='CANCELLING';
    this.retry.hidden=!owner||!['FAILED','CANCELLED'].includes(value.status);this.show(value.status);
  }
  progress(value) {this.text.textContent=value.phase==='manifest'?'Reading the scene list · '+value.completed+' / '+value.total:'Downloading assets · '+(value.bytes/1048576).toFixed(1)+' MiB';if(value.phase==='manifest'&&value.total)this.bar.style.width=(70+10*value.completed/value.total)+'%';}
  geometry(value) {
    this.title.textContent=value.failed?'Some geometry failed to load':'Loading the scene geometry';
    this.text.textContent='Current view mode · '+value.completed+' / '+value.total+' geometries ready'+(value.failed?' · '+value.failed+' failed, can be retried · '+(value.failures||[]).map(([key,reason])=>key+': '+reason).join('; '):'');
    if(value.total)this.bar.style.width=(80+20*value.completed/value.total)+'%';
    this.resources.hidden=!value.failed;this.show(value.failed?'PARTIAL':value.completed===value.total?'COMPLETE':'LOADING');
  }
  error(error,title='Loading failed') {this.title.textContent=title;this.text.textContent=title+': '+error.message;this.resources.hidden=false;this.show('FAILED');}
}
