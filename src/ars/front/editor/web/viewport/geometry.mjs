import * as THREE from 'three';
import {clothShell,updateClothShell} from './cloth-shell.mjs';
export const poseMatrix = pose => new THREE.Matrix4().compose(new THREE.Vector3(...pose.slice(0,3)),new THREE.Quaternion(...pose.slice(3)),new THREE.Vector3(1,1,1));
export function readPose(object) { return [...object.position.toArray(), ...object.quaternion.toArray()]; }
export function writePose(object, pose) {object.position.fromArray(pose); object.quaternion.fromArray(pose.slice(3));}

// Eight-millisecond cooperative slices; numerical mesh buffers are not simplified.
async function indexedGeometry(vertices,indices,current) {
  const normals=new Float32Array(vertices.length),min=new THREE.Vector3(Infinity,Infinity,Infinity),max=new THREE.Vector3(-Infinity,-Infinity,-Infinity);
  let started=performance.now();
  const checkpoint=async()=>{if(performance.now()-started>=8){await new Promise(resolve=>setTimeout(resolve,0));current();started=performance.now();}};
  if(vertices.length%3||indices.length%3)throw Error('INVALID_GEOMETRY');
  for(let j=0;j<vertices.length;j+=3){
    const x=vertices[j],y=vertices[j+1],z=vertices[j+2];if(!Number.isFinite(x)||!Number.isFinite(y)||!Number.isFinite(z))throw Error('INVALID_GEOMETRY');
    min.x=Math.min(min.x,x);min.y=Math.min(min.y,y);min.z=Math.min(min.z,z);max.x=Math.max(max.x,x);max.y=Math.max(max.y,y);max.z=Math.max(max.z,z);
    if(j%12288===0)await checkpoint();
  }
  for(let j=0;j<indices.length;j+=3){
    const a=indices[j]*3,b=indices[j+1]*3,c=indices[j+2]*3;if(a>=vertices.length||b>=vertices.length||c>=vertices.length)throw Error('INVALID_GEOMETRY');
    const cx=vertices[c]-vertices[b],cy=vertices[c+1]-vertices[b+1],cz=vertices[c+2]-vertices[b+2],ax=vertices[a]-vertices[b],ay=vertices[a+1]-vertices[b+1],az=vertices[a+2]-vertices[b+2];
    const nx=cy*az-cz*ay,ny=cz*ax-cx*az,nz=cx*ay-cy*ax;
    for(const offset of [a,b,c]){normals[offset]+=nx;normals[offset+1]+=ny;normals[offset+2]+=nz;}
    if(j%12288===0)await checkpoint();
  }
  const center=vertices.length?min.clone().add(max).multiplyScalar(.5):new THREE.Vector3();let radius2=0;
  for(let j=0;j<vertices.length;j+=3){
    const x=normals[j],y=normals[j+1],z=normals[j+2],inverse=1/(Math.sqrt(x*x+y*y+z*z)||1);normals[j]=x*inverse;normals[j+1]=y*inverse;normals[j+2]=z*inverse;
    const dx=vertices[j]-center.x,dy=vertices[j+1]-center.y,dz=vertices[j+2]-center.z;radius2=Math.max(radius2,dx*dx+dy*dy+dz*dz);
    if(j%12288===0)await checkpoint();
  }
  current();const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(vertices,3));geometry.setAttribute('normal',new THREE.BufferAttribute(normals,3));geometry.setIndex(new THREE.BufferAttribute(indices,1));
  geometry.boundingBox=new THREE.Box3(min,max);geometry.boundingSphere=new THREE.Sphere(center,Math.sqrt(radius2));return geometry;
}

export class GeometryView {
  constructor(scene) {this.root=new THREE.Group();scene.add(this.root);this.items=[];this.hidden=new Set();this.collision=false;this.version=0;this.modeVersion=0;this.shared=new Map();this.meshJobs=new Map();this.geometryBytes=0;this.pending=new Map();this.latest=null;this.depthOnly=false;}
  clear() {
    this.version++;const geometries=new Set();
    for(const {mesh} of this.items){geometries.add(mesh.geometry);mesh.material.map?.dispose();mesh.material.dispose();}
    for(const g of this.shared.values())geometries.add(g);
    for(const g of geometries)g.dispose();this.root.clear();this.items=[];this.hidden.clear();this.shared.clear();this.meshJobs=new Map();this.geometryBytes=0;this.pending.clear();this.latest=null;this.desc=null;
  }
  async build(desc,loader,progress,latestState=null) {
    this.clear();this.desc=desc;this.loader=loader;this.progress=progress;this.latest=latestState;
    const version=this.version;let slice=performance.now();
    for(const shape of desc.shapes){
      const mesh=new THREE.Mesh(new THREE.BoxGeometry(.04,.04,.04),new THREE.MeshBasicMaterial({color:0x808080,wireframe:true}));
      mesh.matrixAutoUpdate=false;mesh.userData={entity:shape.entity_id,shape,placeholder:true};this.root.add(mesh);const item={mesh,shape,entity:shape.entity_id,placeholder:true};this.items.push(item);if(this.latest)this.update(this.latest,[item]);
      if(performance.now()-slice>=8){await new Promise(resolve=>setTimeout(resolve,0));if(version!==this.version)return {complete:false};this.loader.check();slice=performance.now();}
    }
    return this.loadMode();
  }
  async loadMode() {
    const mode=++this.modeVersion,version=this.version,desc=this.desc;if(!desc)return {complete:false};
    const wanted=desc.shapes.filter(s=>this.collision?s.collision:s.visual);
    const jobs=[...wanted.map(shape=>({key:'s'+shape.shape_index,shape})),...(desc.deformables||[]).map(d=>({key:'d'+d.entity_id,d}))];
    const report=()=>{const completed=jobs.filter(j=>this.items.some(i=>!i.placeholder&&(j.shape?i.shape===j.shape:i.d===j.d))).length;const failed=jobs.filter(j=>this.errors?.has(j.key)).length;if(mode===this.modeVersion)this.progress?.({completed,total:jobs.length,failed,failures:[...this.errors.entries()].slice(0,5)});return {complete:completed===jobs.length,completed,total:jobs.length,failed};};
    this.errors=new Map();let cursor=0;
    const run=async()=>{while(cursor<jobs.length&&version===this.version){const job=jobs[cursor++];
      if(this.items.some(i=>!i.placeholder&&(job.shape?i.shape===job.shape:i.d===job.d)))continue;
      try{
        const pending=this.pending;
        if(!pending.has(job.key))pending.set(job.key,this.create(job,version).finally(()=>pending.delete(job.key)));
        await this.pending.get(job.key);
      }catch(error){if(version===this.version)this.errors.set(job.key,error.message);}
      if(version!==this.version)return;report();await new Promise(resolve=>setTimeout(resolve,0));
    }};
    this.layers();await Promise.all(Array.from({length:4},run));if(version!==this.version)return {complete:false};return report();
  }
  async create({shape,d},version) {
    const current=()=>{this.loader.check();if(version!==this.version)throw Error('STALE_GEOMETRY');};
    let geometry,meshes=[];
    if(shape){const s=shape.scale;
      switch(shape.texture?'MESH':shape.type){
        case 'ELLIPSOID': case 'CONE': case 'HFIELD': case 'CONVEX_MESH': case 'MESH': {
          const asset=this.desc.assets[shape.asset_id];
          if(!asset||asset.vertices.dtype!=='<f4'||asset.indices.dtype!=='<u4')throw Error('RESOURCE_GEOMETRY_DTYPE');
          const [v,i]=await Promise.all([this.loader.get(asset.vertices),this.loader.get(asset.indices)]);current();
          const jobs=this.meshJobs;
          if(!jobs.has(shape.asset_id))jobs.set(shape.asset_id,(async()=>{
            const estimate=v.byteLength*2+i.byteLength;if(this.geometryBytes+estimate>536870912)throw Error('BROWSER_GEOMETRY_BUDGET');
            this.geometryBytes+=estimate;let g;
            try{g=await indexedGeometry(new Float32Array(v),new Uint32Array(i),current);current();this.shared.set(shape.asset_id,g);return g;}
            catch(error){if(version===this.version)this.geometryBytes-=estimate;g?.dispose();jobs.delete(shape.asset_id);throw error;}
          })());
          geometry=await jobs.get(shape.asset_id);current();break;
        }
        case 'PLANE':geometry=new THREE.PlaneGeometry(...(Math.min(...s.slice(0,2))>0?[2*s[0],2*s[1]]:[1000,1000]));break;
        case 'BOX':geometry=new THREE.BoxGeometry(2*s[0],2*s[1],2*s[2]);break;
        case 'SPHERE':geometry=new THREE.SphereGeometry(s[0],24,16);break;
        case 'CAPSULE':geometry=new THREE.CapsuleGeometry(s[0],2*s[1],8,16);geometry.rotateX(Math.PI/2);break;
        case 'CYLINDER':geometry=new THREE.CylinderGeometry(s[0],s[0],2*s[1],24);geometry.rotateX(Math.PI/2);break;
        default:throw Error('UNSUPPORTED_GEOMETRY');
      }
      let map=null;
      if(shape.texture){
        const [uv,pixels]=await Promise.all([this.loader.get(shape.uvs),this.loader.get(shape.texture)]);current();
        geometry.setAttribute('uv',new THREE.BufferAttribute(new Float32Array(uv),2));
        map=new THREE.DataTexture(new Uint8Array(pixels),...shape.texture_size,THREE.RGBAFormat);
        map.flipY=true;map.wrapS=map.wrapT=THREE.RepeatWrapping;map.magFilter=map.minFilter=THREE.LinearFilter;map.colorSpace=THREE.SRGBColorSpace;map.needsUpdate=true;
      }
      current();const color=shape.visual?new THREE.Color(...(shape.rgba||shape.color)):new THREE.Color('#83b0bf');
      const mesh=new THREE.Mesh(geometry,new THREE.MeshStandardMaterial({color,map,flatShading:shape.type==='BOX',opacity:shape.rgba?.[3]??1,transparent:(shape.rgba?.[3]??1)<1,roughness:.68,metalness:.12,side:THREE.DoubleSide}));mesh.matrixAutoUpdate=false;mesh.userData={entity:shape.entity_id,shape};meshes.push({mesh,shape,entity:shape.entity_id});
      const placeholder=this.items.find(item=>item.shape===shape&&item.placeholder);
      if(placeholder){this.root.remove(placeholder.mesh);placeholder.mesh.geometry.dispose();placeholder.mesh.material.dispose();this.items.splice(this.items.indexOf(placeholder),1);}
    }else{
      await Promise.all((d.sets||[]).map(async selection=>{
        if(!selection.indices_resource)return;
        if(selection.indices_resource.dtype!=='<u4')throw Error('RESOURCE_SELECTION_DTYPE');
        const indices=new Uint32Array(await this.loader.get(selection.indices_resource));current();
        if(indices.some(n=>n<d.start||n>=d.end))throw Error('INVALID_SELECTION_TOPOLOGY');selection.indices=indices;
      }));
      if(d.triangles.dtype!=='<u4')throw Error('RESOURCE_TOPOLOGY_DTYPE');
      const triangles=new Uint32Array(await this.loader.get(d.triangles));current();
      if(triangles.length){
        if(triangles.length%3||triangles.some(n=>n>=d.end-d.start))throw Error('INVALID_TOPOLOGY');
        const shell=d.surface_thickness>0?clothShell(triangles,d.end-d.start,d.surface_thickness):null;
        const g=new THREE.BufferGeometry();g.userData.shell=shell;g.setAttribute('position',new THREE.BufferAttribute(shell?shell.positions:new Float32Array((d.end-d.start)*3),3).setUsage(THREE.DynamicDrawUsage));g.setIndex(new THREE.BufferAttribute(shell?shell.indices:triangles,1));
        const mesh=new THREE.Mesh(g,new THREE.MeshStandardMaterial({color:0x5ec8c1,side:THREE.DoubleSide,roughness:.7}));mesh.frustumCulled=false;mesh.userData={entity:d.entity_id};meshes.push({mesh,d,entity:d.entity_id});
      }else for(let i=d.start;i<d.end-1;i++){
        const mesh=new THREE.Mesh(new THREE.CylinderGeometry(d.radius,d.radius,1,8),new THREE.MeshStandardMaterial({color:0x70b8e7}));mesh.frustumCulled=false;mesh.userData={entity:d.entity_id};meshes.push({mesh,d,segment:i,entity:d.entity_id});
      }
    }
    current();for(const item of meshes){this.root.add(item.mesh);this.items.push(item);}this.layers();if(this.latest)this.update(this.latest,meshes);
  }
  layers(){for(const item of this.items){item.mesh.visible=!this.hidden.has(item.entity)&&(!item.shape||(this.collision?item.shape.collision:item.shape.visual));item.mesh.material.colorWrite=!this.depthOnly;item.mesh.material.transparent=!this.depthOnly&&item.mesh.material.opacity<1;item.mesh.renderOrder=this.depthOnly?-1:0;}}
  update(state,items=this.items){
    this.latest=state;
    for(const {mesh,shape,d,segment,placeholder} of items){
      if(shape){const local=poseMatrix(shape.body_index<0?(state.static_poses?.[shape.entity_id]||shape.local_pose):shape.local_pose);
        if(shape.body_index>=0&&state.body_q[shape.body_index])mesh.matrix.multiplyMatrices(poseMatrix(state.body_q[shape.body_index]),local);else mesh.matrix.copy(local);
        if((shape.type==='MESH'||shape.type==='CONVEX_MESH')&&!placeholder)mesh.matrix.scale(new THREE.Vector3(...shape.scale));mesh.matrixWorldNeedsUpdate=true;
      }else if(state.particle_q){
        if(segment!==undefined){const a=new THREE.Vector3(...state.particle_q[segment]),b=new THREE.Vector3(...state.particle_q[segment+1]),delta=b.clone().sub(a);mesh.position.copy(a).add(b).multiplyScalar(.5);mesh.scale.y=delta.length();mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),delta.normalize());}
        else {const attr=mesh.geometry.attributes.position,shell=mesh.geometry.userData.shell;if(shell)updateClothShell(shell,state.particle_q,d.start);else for(let i=d.start;i<d.end;i++)attr.setXYZ(i-d.start,...state.particle_q[i]);attr.needsUpdate=true;mesh.geometry.computeVertexNormals();mesh.geometry.computeBoundingSphere();}
      }
    }
  }
}
