// Start guard for the 3D view. createViewport needs a WebGL context. When the browser refuses one (its GPU process
// has just reset and Chromium blocks 3D APIs for this site: "Web page caused context loss and was blocked") main would
// abort before connect() and the page would sit on the static Connecting / Waiting for the startup report without a reason. The guard puts
// the reason and the action that recovers into the startup card. Measured on Edge (restart trials): a reload started
// by the page itself stays blocked (0/12 within 4 s), a browser reload (F5) recovers (5/5, from 7.5 s), and
// the other loopback host name recovers at once (9/9), so the guard does not reload by itself.
// index.html's inline safety net reports any other start failure and stays quiet once <html data-start> is set: by
// this guard for a WebGL failure, or by main after the viewport and connect() succeeded.

// Returns a reader of the browser's reason for the last failed context creation on this canvas.
export function watchContextCreation(canvas){let reason='';canvas.addEventListener('webglcontextcreationerror',e=>{reason=e.statusMessage||reason;});return ()=>reason;}
// The same editor under the other loopback name (the block is per site), or '' when the page is not on loopback.
export function otherLoopbackUrl(location){
  const other={'127.0.0.1':'localhost',localhost:'127.0.0.1'}[location.hostname];
  return other?`${location.protocol}//${other}${location.port?':'+location.port:''}${location.pathname}${location.search}`:'';
}
// What to do when the browser blocks 3D for this site; shared by the start failure and a context lost at runtime.
export function recoveryAdvice(location){
  const other=otherLoopbackUrl(location);
  return 'Press F5 (the reload button of the browser) to load the page again'+(other?`, or use ${other} open`:'')+'; if it still fails, restart the browser or check its hardware acceleration setting';
}
export function startFailed(doc,{error,reason,location}){
  const $=id=>doc.getElementById(id);
  doc.documentElement.dataset.start='webgl-failed';
  $('loadingTitle').textContent='Cannot create the 3D view';
  $('loadingText').textContent='The browser refused a WebGL context: '+(reason||error?.message||String(error))
    +' · right after its GPU process was reset, the browser blocks 3D on this site for a while: '+recoveryAdvice(location);
  const loading=$('loading');loading.hidden=false;loading.dataset.status='FAILED';
}
export function startSucceeded(doc){doc.documentElement.dataset.start='ok';}

export const CONTEXT_LOST_TITLE='3D view lost';
// A context lost while the editor runs (GPU process reset) left a dark, frozen canvas. three.js keeps the context
// restorable (its own listener calls preventDefault) and its animation loop skips frames until the context is back,
// so the guard only explains it: the same card with the same advice while lost, and the card as it was once the
// browser restores the context. Anything the loading panel wrote meanwhile is newer and is left alone.
export function watchContextLoss(doc,canvas,location){
  const $=id=>doc.getElementById(id);let saved=null;
  canvas.addEventListener('webglcontextlost',()=>{
    const loading=$('loading');
    saved??={title:$('loadingTitle').textContent,text:$('loadingText').textContent,hidden:loading.hidden,status:loading.dataset.status,done:loading.classList.contains('done')};
    $('loadingTitle').textContent=CONTEXT_LOST_TITLE;
    $('loadingText').textContent='The browser lost the WebGL context of the 3D view (usually after a reset of its GPU process); waiting for it to recover · if it does not: '+recoveryAdvice(location);
    loading.hidden=false;loading.dataset.status='FAILED';loading.classList.remove('done');
  });
  canvas.addEventListener('webglcontextrestored',()=>{
    const loading=$('loading');
    if(saved&&$('loadingTitle').textContent===CONTEXT_LOST_TITLE){
      $('loadingTitle').textContent=saved.title;$('loadingText').textContent=saved.text;loading.hidden=saved.hidden;
      if(saved.status===undefined)delete loading.dataset.status;else loading.dataset.status=saved.status;
      loading.classList.toggle('done',saved.done);
    }
    saved=null;
  });
}
