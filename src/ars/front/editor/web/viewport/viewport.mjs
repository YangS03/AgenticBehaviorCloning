import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { GeometryView, readPose, writePose } from './geometry.mjs';
import { CameraView } from './cameras.mjs';
import { ViewHistory } from './history.mjs';
import { createWorldGrid } from './grid.mjs';
import { createGripperHandle } from './gripper.mjs';
import { createJointHandle } from './articulation.mjs';
import { handlePose } from '../interaction/targets/articulation.mjs';
import { theme } from '../theme/tokens.mjs';
export function createViewport(canvas, nav, controller, selectEntity, report, projectionChanged = () => {}, gripperEvents = {}) {
  const scene=new THREE.Scene(); scene.background=new THREE.Color(theme.background);
  let camera=new THREE.PerspectiveCamera(45,1,.01,1000); camera.up.set(0,0,1); camera.position.set(1.6,-2,1.4);
  const renderer=new THREE.WebGLRenderer({canvas,antialias:true,alpha:true}); renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  let orbit=new OrbitControls(camera,canvas); orbit.target.set(.25,0,.4);
  function configureOrbit() {orbit.enableDamping=false; orbit.mouseButtons={LEFT:null,MIDDLE:THREE.MOUSE.ROTATE,RIGHT:null};}
  configureOrbit(); orbit.update();
  scene.add(new THREE.HemisphereLight(0xb9dbff,0x293546,2.8));
  const light=new THREE.DirectionalLight(0xffffff,3); light.position.set(3,-3,5); scene.add(light);
  const grid=createWorldGrid(); scene.add(grid);
  const geometry=new GeometryView(scene), cameras=new CameraView(scene), draft=new THREE.Object3D(), accepted=new THREE.Object3D(), actual=new THREE.Object3D();
  draft.add(new THREE.AxesHelper(.1)); actual.add(new THREE.AxesHelper(.065));
  const acceptedRing=new THREE.Mesh(new THREE.SphereGeometry(.013,12,8),new THREE.MeshBasicMaterial({color:0xf5f14d,wireframe:true,transparent:true,opacity:.7})); accepted.add(acceptedRing);
  scene.add(draft,accepted,actual); draft.visible=accepted.visible=actual.visible=false;
  const gizmo=new TransformControls(camera,canvas); gizmo.setColors(theme.x,theme.y,theme.z,'#ffffff'); scene.add(gizmo.getHelper());
  // The pinned library provides broad picker meshes. Remove unsupported free/view rings from both maps.
  for(const group of [gizmo._gizmo.gizmo.rotate,gizmo._gizmo.picker.rotate]) {
    for(const child of [...group.children]) if(['E','XYZE'].includes(child.name)) group.remove(child);
  }
  for(const group of [gizmo._gizmo.gizmo.translate,gizmo._gizmo.picker.translate]) {
    for(const child of [...group.children]) if(['X','Y','Z'].includes(child.name)) {
      child.geometry.computeBoundingBox();
      const centre=child.geometry.boundingBox.getCenter(new THREE.Vector3());
      if(centre.getComponent({X:0,Y:1,Z:2}[child.name]) < -.01)group.remove(child);
    }
  }
  const box=new THREE.Box3(),highlight=new THREE.Box3Helper(box,0xffba62); scene.add(highlight); highlight.visible=false;
  const staticPreview=new THREE.Box3Helper(new THREE.Box3(),0xffdd44);scene.add(staticPreview);staticPreview.visible=false;
  let dragging=false, modal=false, pointer=null, startPointer=null, fineStart=null, normalUp=false, shiftFine=false;
  // Articulation handles: a link target is edited only through the one handle of its joint (ring or arrow, see
  // viewport/articulation.mjs); the free G/R gizmo, pose axes, accepted marker and selection box stay off for it.
  let joint=null, jointDrag=null, modalJoint=null;
  const linkHandle=item=>item?.ref.kind==='link'&&!geometry.hidden.has(item.ref.entity)?item.adapter.handle?.(item.draft)||null:null;
  function sync(rebind=false) {
    const item=controller.current, link=item?.ref.kind==='link';
    cameras.select(item?.ref.kind==='camera'?item.ref.entity:null);
    if(item?.draft && !dragging) writePose(draft,item.draft);
    draft.visible=Boolean(!link && item?.draft && item.adapter.tools.length);
    accepted.visible=Boolean(!link && item?.accepted); if(item?.accepted) writePose(accepted,item.accepted);
    actual.visible=Boolean(!link && item?.actual && item.adapter.tools.length); if(item?.actual) writePose(actual,item.actual);
    if(rebind) {
      const reason=controller.unavailable();
      if(reason||link) gizmo.detach();
      else {if(gizmo.object!==draft)gizmo.attach(draft); gizmo.setMode(controller.tool); gizmo.setSpace(controller.orientation);}
      gizmo.enabled=!reason&&!link;
    }
    const handle=linkHandle(item);
    if(handle&&!joint){joint=createJointHandle({scene,canvas,camera:()=>camera});jointEvents();}
    joint?.show(handle,{active:Boolean(handle)&&!controller.unavailable()&&controller.tool==='joint'&&!modal,dragging:Boolean(jointDrag),size:gizmo.size,cam:camera});
    box.makeEmpty();
    if(item&&!link&&item.ref.kind!=='camera') for(const entry of geometry.items) if(entry.entity===item.ref.entity && entry.mesh.visible) box.expandByObject(entry.mesh);
    highlight.visible=!box.isEmpty();
    staticPreview.visible=Boolean(item?.ref.kind==='static'&&item.dirty&&!box.isEmpty());
    if(staticPreview.visible){staticPreview.box.copy(box).translate(new THREE.Vector3(...item.draft).sub(new THREE.Vector3(...item.actual)));}
  }
  function finishInput() {
    modal=false; dragging=false; gizmo.dragging=false; gizmo.axis=null; fineStart=null; orbit.enabled=true; jointDrag=null; modalJoint=null; joint?.cancel();
    gizmo.showX=gizmo.showY=gizmo.showZ=true; sync(true);
  }
  function abort(reason) {controller.abort(reason);finishInput();}
  gizmo.addEventListener('mouseDown',()=>{
    try {controller.begin('pointer'); dragging=true; orbit.enabled=false;} catch(e) {report(e.message); abort('not available');}
  });
  gizmo.addEventListener('objectChange',()=>{
    if(!dragging || !controller.operation)return;
    try {
      const raw=readPose(draft);
      if(shiftFine){
        if(!fineStart)fineStart={raw,pose:[...controller.current.draft]};
        const position=new THREE.Vector3(...fineStart.pose).add(new THREE.Vector3(...raw).sub(new THREE.Vector3(...fineStart.raw)).multiplyScalar(.1));
        const rotation=new THREE.Quaternion(...fineStart.pose.slice(3));
        const delta=new THREE.Quaternion(...raw.slice(3)).multiply(new THREE.Quaternion(...fineStart.raw.slice(3)).invert());
        rotation.premultiply(new THREE.Quaternion().slerp(delta,.1));
        writePose(draft,[...position.toArray(),...rotation.toArray()]);
      }else fineStart=null;
      controller.update(readPose(draft));
    } catch(e) {report(e.message);}
  });
  gizmo.addEventListener('mouseUp',()=>{
    if(!dragging)return; controller.end(); dragging=false; orbit.enabled=true;fineStart=null;gizmo.showX=gizmo.showY=gizmo.showZ=true; sync(true);
  });
  // Joint handle drags: the amount along / about the joint axis becomes the link target through handlePose.
  function jointEvents(){
    joint.gizmo.addEventListener('mouseDown',()=>{
      try {const handle=linkHandle(controller.current);if(!handle)throw Error('Joint handle unavailable');controller.begin('pointer');joint.grab();jointDrag={spec:handle.spec,start:[...controller.current.draft],fine:null,last:0};dragging=true;orbit.enabled=false;}
      catch(e) {report(e.message); abort('not available');}
    });
    joint.gizmo.addEventListener('objectChange',()=>{
      if(!jointDrag||!controller.operation)return;
      try {
        let amount=joint.amount();
        if(shiftFine){if(!jointDrag.fine)jointDrag.fine={raw:amount,amount:jointDrag.last};amount=jointDrag.fine.amount+(amount-jointDrag.fine.raw)*.1;}else jointDrag.fine=null;
        jointDrag.last=amount;controller.update(handlePose(jointDrag.spec,jointDrag.start,amount));
      } catch(e) {report(e.message);}
    });
    joint.gizmo.addEventListener('mouseUp',()=>{
      if(!jointDrag)return; controller.end(); jointDrag=null; dragging=false; orbit.enabled=true; sync(true);
    });
  }
  canvas.addEventListener('pointerdown',e=>{startPointer=[e.clientX,e.clientY];pointer=[e.clientX,e.clientY];});
  canvas.addEventListener('pointerup',e=>{
    if(e.button!==0||gizmo.axis||joint?.axis||jointDrag||modal||!startPointer||Math.hypot(e.clientX-startPointer[0],e.clientY-startPointer[1])>4)return;
    const r=canvas.getBoundingClientRect(),ray=new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2((e.clientX-r.left)/r.width*2-1,1-(e.clientY-r.top)/r.height*2),camera);
    const hit=ray.intersectObjects(geometry.items.filter(i=>i.mesh.visible&&geometry.root.visible).map(i=>i.mesh),false)[0];
    const span=camera.isPerspectiveCamera?2*camera.position.distanceTo(orbit.target)*Math.tan(camera.fov*Math.PI/360):(camera.top-camera.bottom)/camera.zoom;
    const cameraHit=cameras.pick(ray,span/r.height*5);
    if(cameraHit&&(!hit||cameraHit.distance<hit.distance)){selectEntity(cameraHit.object.userData.cameraId,null,'camera');return;}
    selectEntity(hit?.object.userData.entity ?? null, hit?.object.userData.shape ?? null);
  });
  canvas.addEventListener('pointerup',()=>{normalUp=true;queueMicrotask(()=>normalUp=false);},true);
  canvas.addEventListener('lostpointercapture',()=>{if(dragging&&!normalUp)abort('pointer capture lost');});
  canvas.addEventListener('pointercancel',()=>abort('pointer canceled'));
  canvas.addEventListener('contextmenu',e=>{e.preventDefault(); if(controller.operation)abort('canceled by right click');});
  window.addEventListener('blur',()=>abort('window lost focus'));
  document.addEventListener('focusin',e=>{
    if(e.target.closest('input,textarea,select,[contenteditable=true]')&&controller.operation?.source!=='numeric'&&controller.operation)abort('input focus moved');
  });
  const focusRaw=()=>{const p=controller.current?.actual;if(!p)return;const offset=camera.position.clone().sub(orbit.target);orbit.target.fromArray(p);camera.position.copy(orbit.target).add(offset);orbit.update();};
  let axisLock=null;
  function keyboard(e) {
    if(e.target.closest('input,textarea,select,[contenteditable=true]'))return;
    const key=e.key.toLowerCase();
    if(['[',']'].includes(key)&&!e.ctrlKey&&!e.altKey&&!e.metaKey){
      e.preventDefault();if(!e.repeat&&!dragging&&!modal&&!navigating&&!navStart){commitView();viewHistory.travel(key==='['?'undo':'redo');}return;
    }
    if(key==='z'&&(e.ctrlKey||e.metaKey))return;
    if(key==='escape'){e.preventDefault();abort('canceled by Esc');return;}
    if(key==='enter'&&modal){e.preventDefault();controller.end({explicit:true});modal=false;orbit.enabled=true;sync(true);return;}
    if(['g','r'].includes(key)&&!e.ctrlKey&&!e.altKey&&!e.metaKey){
      e.preventDefault();try{
        // Under the joint tool G / R grab the selected link along / about its own joint (the key must match it); otherwise they choose the tool.
        const tool=key==='g'?'translate':'rotate',link=controller.tool==='joint'&&controller.current?.ref.kind==='link'?controller.current:null,handle=link&&linkHandle(link);
        if(link&&!handle)throw Error('Joint handle unavailable');if(handle&&handle.spec.tool!==tool)throw Error(handle.spec.tool==='rotate'?'Hinge link: press R to rotate about the joint axis':'Slide link: press G to move along the joint axis');
        if(!link)controller.setTool(tool);controller.begin('keyboard');modalJoint=handle&&{spec:handle.spec};modal=true;axisLock=null;startPointer=pointer;orbit.enabled=false;sync(true);}catch(error){report(error.message);}return;
    }
    if(key==='s'&&!e.ctrlKey&&!e.altKey&&!e.metaKey&&!controller.operation&&!modal){e.preventDefault();try{controller.setTool('gripper');sync(true);}catch(error){report(error.message);}return;}
    if(key==='j'&&!e.ctrlKey&&!e.altKey&&!e.metaKey&&!controller.operation&&!modal){e.preventDefault();try{controller.setTool('joint');sync(true);}catch(error){report(error.message);}return;}
    if(controller.operation&&!modalJoint&&['x','y','z'].includes(key)){e.preventDefault();axisLock={axis:key,plane:e.shiftKey};gizmo.showX=!axisLock.plane?key==='x':key!=='x';gizmo.showY=!axisLock.plane?key==='y':key!=='y';gizmo.showZ=!axisLock.plane?key==='z':key!=='z';}
    if(e.code==='NumpadDecimal')focus();
  }
  window.addEventListener('keydown',keyboard);
  canvas.addEventListener('pointermove',e=>{
    pointer=[e.clientX,e.clientY];
    gizmo.setTranslationSnap(e.ctrlKey?.01:null); gizmo.setRotationSnap(e.ctrlKey?THREE.MathUtils.degToRad(5):null);
    joint?.gizmo.setTranslationSnap(e.ctrlKey?.01:null); joint?.gizmo.setRotationSnap(e.ctrlKey?THREE.MathUtils.degToRad(5):null);
    if(!modal)return;
    if(!startPointer){startPointer=pointer;return;}
    const op=controller.operation;if(!op)return;
    const factor=e.shiftKey?.1:1, dx=(e.clientX-startPointer[0])*factor,dy=(e.clientY-startPointer[1])*factor;
    const p=new THREE.Vector3(...op.start.slice(0,3)),q=new THREE.Quaternion(...op.start.slice(3));
    const basis=op.orientation==='local'?new THREE.Quaternion(...op.frame.slice(3)):new THREE.Quaternion();
    if(modalJoint){
      // Link: the pointer moves the target only along the slide axis, or about the hinge axis through its anchor.
      const spec=modalJoint.spec;let amount;
      if(spec.tool==='translate'){amount=new THREE.Vector3(dx,-dy,0).applyQuaternion(camera.quaternion).multiplyScalar(camera.position.distanceTo(orbit.target)/canvas.clientHeight).dot(new THREE.Vector3(...spec.axis));if(e.ctrlKey)amount=Math.round(amount/.01)*.01;}
      else{amount=dx*.01;if(e.ctrlKey)amount=Math.round(amount/THREE.MathUtils.degToRad(5))*THREE.MathUtils.degToRad(5);}
      controller.update(handlePose(spec,op.start,amount));sync();return;
    }
    if(op.tool==='translate') {
      let delta=new THREE.Vector3(dx,-dy,0).applyQuaternion(camera.quaternion).multiplyScalar(camera.position.distanceTo(orbit.target)/canvas.clientHeight);
      delta.applyQuaternion(basis.clone().invert());
      if(axisLock){const index={x:0,y:1,z:2}[axisLock.axis];for(let i=0;i<3;i++)if(axisLock.plane?i===index:i!==index)delta.setComponent(i,0);}
      if(e.ctrlKey)for(let i=0;i<3;i++)delta.setComponent(i,Math.round(delta.getComponent(i)/.01)*.01);
      p.add(delta.applyQuaternion(basis));
    } else {
      if(axisLock?.plane){report('Rotation can lock one axis only');return;}
      const axis=new THREE.Vector3(...(axisLock?{x:[1,0,0],y:[0,1,0],z:[0,0,1]}[axisLock.axis]:[0,0,1])).applyQuaternion(basis);
      let angle=dx*.01;if(e.ctrlKey)angle=Math.round(angle/THREE.MathUtils.degToRad(5))*THREE.MathUtils.degToRad(5);
      q.premultiply(new THREE.Quaternion().setFromAxisAngle(axis,angle));
    }
    controller.update([...p.toArray(),...q.toArray()]);sync();
  });
  canvas.addEventListener('pointermove',e=>{shiftFine=e.shiftKey;},true);
  function resize(){const w=canvas.clientWidth,h=canvas.clientHeight;renderer.setSize(w,h,false);if(camera.isPerspectiveCamera)camera.aspect=w/h;else{const half=camera.userData.half;camera.left=-half*w/h;camera.right=half*w/h;}camera.updateProjectionMatrix();gizmo.setSize(120/Math.max(1,h)*3.5);}
  new ResizeObserver(resize).observe(canvas);
  function replaceProjection(){
    const position=camera.position.clone(),target=orbit.target.clone(),distance=position.distanceTo(target),isPerspective=camera.isPerspectiveCamera;
    const next=isPerspective?new THREE.OrthographicCamera(-1,1,1,-1,.01,1000):new THREE.PerspectiveCamera(45,1,.01,1000);
    next.userData.half=distance*Math.tan(THREE.MathUtils.degToRad(22.5));next.up.set(0,0,1);next.position.copy(position);next.lookAt(target);
    const rightButton=orbit.mouseButtons.RIGHT;orbit.dispose();camera=next;orbit=new OrbitControls(camera,canvas);orbit.target.copy(target);configureOrbit();orbit.mouseButtons.RIGHT=rightButton;bindOrbitHistory();gizmo.camera=camera;resize();orbit.update();return isPerspective?'orthographic':'Perspective';
  }
  const captureView=()=>({perspective:Boolean(camera.isPerspectiveCamera),position:camera.position.toArray(),
    target:orbit.target.toArray(),up:camera.up.toArray(),zoom:camera.zoom,half:camera.userData.half??null});
  function restoreView(value) {
    if(Boolean(camera.isPerspectiveCamera)!==value.perspective)replaceProjection();
    camera.position.fromArray(value.position);camera.up.fromArray(value.up);camera.zoom=value.zoom;
    camera.userData.half=value.half;orbit.target.fromArray(value.target);resize();orbit.update();
    projectionChanged(camera.isPerspectiveCamera?'Perspective':'orthographic');
  }
  const defaultView=captureView();
  const viewHistory=new ViewHistory(captureView,restoreView);
  let wheelEvent=false,wheelTimer=null,navigating=false;
  const commitView=()=>{clearTimeout(wheelTimer);wheelTimer=null;viewHistory.commit();};
  canvas.addEventListener('wheel',()=>{wheelEvent=true;setTimeout(()=>wheelEvent=false,0);},{capture:true,passive:true});
  canvas.addEventListener('pointerdown',commitView,true);
  function bindOrbitHistory(){
    orbit.addEventListener('start',()=>{viewHistory.begin();if(!wheelEvent)navigating=true;});
    orbit.addEventListener('end',()=>{
      if(wheelEvent){clearTimeout(wheelTimer);wheelTimer=setTimeout(commitView,250);}
      else{navigating=false;commitView();}
    });
  }
  bindOrbitHistory();
  const changeView=action=>{if(dragging||modal||navigating||navStart)return;commitView();return viewHistory.change(action);};
  const projection=()=>changeView(()=>{const label=replaceProjection();projectionChanged(label);return label;});
  const focus=()=>changeView(focusRaw);
  window.addEventListener('blur',()=>{navigating=false;navStart=null;commitView();});
  canvas.addEventListener('pointercancel',()=>{navigating=false;commitView();});
  const endpoints=[];
  for(const [i,axis] of ['X','Y','Z'].entries())for(const sign of [-1,1]){
    const b=document.createElement('button');b.className='nav-axis';b.textContent=(sign>0?'':'−')+axis;b.title=({X:'right / left view',Y:'back / front view',Z:'top / bottom view'})[axis];b.setAttribute('aria-label',sign+axis+' direction view');
    b.style.background=theme[axis.toLowerCase()];nav.append(b);const direction=new THREE.Vector3();direction.setComponent(i,sign);endpoints.push({b,direction});
    b.onclick=()=>changeView(()=>{const d=camera.position.distanceTo(orbit.target);camera.position.copy(orbit.target).addScaledVector(direction,d);if(i===2)camera.position.y-=1e-6;camera.lookAt(orbit.target);orbit.update();});
  }
  let navStart=null;
  nav.addEventListener('pointerdown',e=>{if(e.target===nav&&!dragging&&!modal){commitView();viewHistory.begin();navStart=[e.clientX,e.clientY,camera.position.clone().sub(orbit.target)];nav.setPointerCapture(e.pointerId);}});
  nav.addEventListener('pointermove',e=>{if(!navStart)return;const v=navStart[2].clone().applyAxisAngle(new THREE.Vector3(0,0,1),-(e.clientX-navStart[0])*.01);const right=new THREE.Vector3(1,0,0).applyQuaternion(camera.quaternion);v.applyAxisAngle(right,-(e.clientY-navStart[1])*.01);camera.position.copy(orbit.target).add(v);camera.lookAt(orbit.target);orbit.update();});
  const endNav=()=>{navStart=null;commitView();};
  for(const type of ['pointerup','pointercancel','lostpointercapture'])nav.addEventListener(type,endNav);
  const gripper=createGripperHandle({scene,canvas,camera:()=>camera,orbit:()=>orbit,...gripperEvents});
  renderer.setAnimationLoop(()=>{
    orbit.update();sync();gripper.update();
    const inverse=camera.quaternion.clone().invert();
    for(const {b,direction} of endpoints){const p=direction.clone().applyQuaternion(inverse);b.style.left=(48+p.x*31)+'px';b.style.top=(48-p.y*31)+'px';b.style.opacity=String(p.z<0?.5:1);b.style.zIndex=String(Math.round(p.z*10+10));}
    renderer.render(scene,camera);
    api.onFrame?.();
  });
  // Server frames replace scene colour; meshes stay as depth for picking and overlay occlusion.
  function setStreamMode(on){
    scene.background=on?null:new THREE.Color(theme.background);geometry.depthOnly=on;geometry.layers();
  }
  const streamCamera=()=>({perspective:Boolean(camera.isPerspectiveCamera),fov:camera.fov,matrixWorld:camera.matrixWorld.elements,
    width:canvas.clientWidth,height:canvas.clientHeight});
  // One image of what the user sees (e.g. for the agent panel): `under` (the server frame in stream mode) stretched like
  // its CSS, then the WebGL overlay. The drawing buffer is only readable in the task that rendered it, so render here.
  function capture(under=null,maxSide=1280){
    renderer.render(scene,camera);
    const scale=Math.min(1,maxSide/Math.max(canvas.width,canvas.height,1)),out=document.createElement('canvas');
    out.width=Math.max(1,Math.round(canvas.width*scale));out.height=Math.max(1,Math.round(canvas.height*scale));
    const context=out.getContext('2d');
    if(under)context.drawImage(under,0,0,out.width,out.height);
    context.drawImage(canvas,0,0,out.width,out.height);
    const p=camera.position,t=orbit.target;
    return {canvas:out,camera:{perspective:Boolean(camera.isPerspectiveCamera),fov:camera.isPerspectiveCamera?camera.fov:null,
      position:[p.x,p.y,p.z],target:[t.x,t.y,t.z],up:camera.up.toArray()}};
  }
  // The live camera for the agent's vision tools (reported to the server only when it changes; see ui/agent.mjs).
  const cameraInfo=()=>({perspective:Boolean(camera.isPerspectiveCamera),position:camera.position.toArray(),target:orbit.target.toArray(),
    up:camera.up.toArray(),fov:camera.isPerspectiveCamera?camera.fov:null,width:canvas.clientWidth,height:canvas.clientHeight});
  // The scene from another camera (agent ars_view_render) into an off-screen target: the user's canvas and camera are
  // untouched. In stream mode the meshes are depth-only, so colour is switched on for this one render and restored.
  function renderFrom({position,target,up=[0,0,1],fov=45,width,height}){
    const view=new THREE.PerspectiveCamera(fov,width/height,.01,1000);view.up.fromArray(up);view.position.fromArray(position);
    view.lookAt(new THREE.Vector3().fromArray(target));view.updateMatrixWorld();
    const out=new THREE.WebGLRenderTarget(width,height,{samples:4});out.texture.colorSpace=THREE.SRGBColorSpace;
    const pixels=new Uint8Array(width*height*4),background=scene.background,depthOnly=geometry.depthOnly,previous=renderer.getRenderTarget(),cameraVisible=cameras.root.visible;
    try{
      cameras.root.visible=false;
      if(depthOnly){geometry.depthOnly=false;geometry.layers();}
      if(!background)scene.background=new THREE.Color(theme.background);
      renderer.setRenderTarget(out);renderer.clear();renderer.render(scene,view);
      renderer.readRenderTargetPixels(out,0,0,width,height,pixels);
    }finally{
      cameras.root.visible=cameraVisible;
      renderer.setRenderTarget(previous);scene.background=background;
      if(depthOnly){geometry.depthOnly=true;geometry.layers();}
      out.dispose();
    }
    const image=document.createElement('canvas');image.width=width;image.height=height;
    const context=image.getContext('2d'),data=context.createImageData(width,height),row=width*4;
    for(let y=0;y<height;y++)data.data.set(pixels.subarray((height-1-y)*row,(height-y)*row),y*row);
    for(let i=3;i<data.data.length;i+=4)data.data[i]=255;
    context.putImageData(data,0,0);
    return {canvas:image,camera:{perspective:true,fov,position,target,up}};
  }
  const gl=renderer.getContext(),samples=gl.getParameter(gl.SAMPLES);
  const anti_aliasing={method:samples>1?'msaa':'none',effective_samples:samples||1,default_on:samples>1};
  const api={anti_aliasing,get joint(){return joint;},geometry,cameras,scene,sync,abort,finishInput,focus,projection,grid,viewHistory,setStreamMode,streamCamera,capture,cameraInfo,renderFrom,gripper,onFrame:null, get camera(){return camera;},get orbit(){return orbit;},gizmo,
    frame(){return changeView(()=>{
      const bounds=new THREE.Box3();
      if(geometry.root.visible)for(const {mesh,shape,placeholder} of geometry.items){
        if(!mesh.visible||placeholder)continue;
        if(shape?.type==='PLANE'&&Math.min(...shape.scale.slice(0,2))<=0)continue;
        const box=new THREE.Box3().setFromObject(mesh);
        if(box.isEmpty()||![...box.min.toArray(),...box.max.toArray()].every(Number.isFinite))continue;
        bounds.union(box);
      }
      if(bounds.isEmpty()){restoreView(defaultView);return;}
      const centre=bounds.getCenter(new THREE.Vector3()),size=Math.max(.4,bounds.getSize(new THREE.Vector3()).length());
      orbit.target.copy(centre);camera.position.copy(centre).add(new THREE.Vector3(1,-1.5,.9).multiplyScalar(size));orbit.update();
    });}};
  return api;
}
