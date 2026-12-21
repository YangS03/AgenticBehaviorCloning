import * as THREE from 'three';
import { cameraColors } from '../theme/tokens.mjs';

// Optical coordinates are right/down/forward. Pixel edges, not pixel centres, bound the image.
// size is the larger image-plane dimension in metres, a personal display scale, never an optical parameter.
export function cameraFrame(camera,size=.2) {
  const {width:w,height:h,intrinsics:{fx,fy,cx,cy}}=camera,d=size/Math.max(w/fx,h/fy);
  return [[-.5,-.5],[w-.5,-.5],[w-.5,h-.5],[-.5,h-.5]].map(([u,v])=>[(u-cx)*d/fx,(v-cy)*d/fy,d]);
}

// Editor-only sibling of GeometryView.root. Geometry is allocated on descriptor changes, never on a frame.
export class CameraView {
  constructor(scene) {
    this.root=new THREE.Group();scene.add(this.root);this.items=new Map();this.hidden=new Set();
    this.config=null;this.generation=null;this.step=null;this.selected=null;
  }
  clear() {
    for(const item of this.items.values())item.group.traverse(o=>{o.geometry?.dispose();o.material?.dispose();});
    this.root.clear();this.items.clear();this.hidden.clear();this.generation=null;this.step=null;this.selected=null;
  }
  build(desc) {
    this.clear();this.config=desc.config_sha256;this.generation=desc.generation;
    for(const camera of desc.cameras||[]) {
      const frame=cameraFrame(camera),origin=[0,0,0],vertices=[];
      const edge=(a,b)=>vertices.push(...a,...b);
      for(let i=0;i<4;i++){edge(origin,frame[i]);edge(frame[i],frame[(i+1)%4]);}
      const [a,b]=frame,width=b[0]-a[0],height=frame[3][1]-a[1],mid=(a[0]+b[0])/2;
      const marker=[[mid-width*.18,a[1]-height*.06,a[2]],[mid+width*.18,a[1]-height*.06,a[2]],[mid,a[1]-height*.35,a[2]]];
      for(let i=0;i<3;i++)edge(marker[i],marker[(i+1)%3]);
      const material=new THREE.LineBasicMaterial({color:cameraColors.normal});
      const lines=new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position',new THREE.Float32BufferAttribute(vertices,3)),material);
      const point=new THREE.Points(new THREE.BufferGeometry().setAttribute('position',new THREE.Float32BufferAttribute(origin,3)),
        new THREE.PointsMaterial({color:cameraColors.normal,size:6,sizeAttenuation:false}));
      const group=new THREE.Group();group.matrixAutoUpdate=false;group.visible=false;group.add(lines,point);
      lines.userData.cameraId=point.userData.cameraId=camera.id;this.root.add(group);
      this.items.set(camera.id,{group,lines,point,valid:false});
    }
  }
  invalidate() {for(const item of this.items.values()){item.valid=false;item.group.visible=false;}}
  update(state) {
    if(state.config_sha256!==this.config||state.generation<this.generation||
      (state.generation===this.generation&&this.step!==null&&state.step<this.step))return;
    this.generation=state.generation;this.step=state.step;
    if(state.health?.valid===false||state.health?.stale){this.invalidate();return;}
    for(const [id,item] of this.items) {
      const matrix=state.camera_poses?.[id]?.world_from_optical;
      item.valid=Boolean(matrix);
      // Matrix4.set accepts row-major arguments; fromArray would silently transpose the wire matrix.
      if(matrix){item.group.matrix.set(...matrix.flat());item.group.matrixWorldNeedsUpdate=true;}
    }
    this.layers();
  }
  layers() {for(const [id,item] of this.items)item.group.visible=item.valid&&!this.hidden.has(id);}
  select(id) {
    if(id===this.selected)return;this.selected=id;
    for(const [key,item] of this.items)for(const object of [item.lines,item.point])object.material.color.set(key===id?cameraColors.selected:cameraColors.normal);
  }
  pose(id) {
    const item=this.items.get(id);if(!item?.valid)return null;
    const p=new THREE.Vector3(),q=new THREE.Quaternion();item.group.matrix.decompose(p,q,new THREE.Vector3());
    return [...p.toArray(),...q.toArray()];
  }
  pick(ray,threshold) {
    this.root.updateMatrixWorld(true);
    const oldLine=ray.params.Line.threshold,oldPoint=ray.params.Points.threshold;
    try {
      ray.params.Line.threshold=ray.params.Points.threshold=threshold;
      return ray.intersectObjects([...this.items.values()].filter(i=>i.group.visible&&this.root.visible).flatMap(i=>[i.lines,i.point]),false)[0];
    } finally {ray.params.Line.threshold=oldLine;ray.params.Points.threshold=oldPoint;}
  }
}
