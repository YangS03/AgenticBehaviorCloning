import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
const three=new URL('../../src/ars/front/editor/web/vendor/three.module.js',import.meta.url).href;
const source=(await fs.readFile(new URL('../../src/ars/front/editor/web/viewport/geometry.mjs',import.meta.url),'utf8'))
  .replace("from 'three'",`from '${three}'`)
  .replace("from './cloth-shell.mjs'",`from '${new URL('../../src/ars/front/editor/web/viewport/cloth-shell.mjs',import.meta.url).href}'`);
const {GeometryView}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
const THREE=await import(three);
const cameraSource=(await fs.readFile(new URL('../../src/ars/front/editor/web/viewport/cameras.mjs',import.meta.url),'utf8'))
  .replace("from 'three'",`from '${three}'`).replace("from '../theme/tokens.mjs'",`from '${new URL('../../src/ars/front/editor/web/theme/tokens.mjs',import.meta.url).href}'`);
const {CameraView,cameraFrame}=await import('data:text/javascript;base64,'+Buffer.from(cameraSource).toString('base64'));
const {pinholeView}=await import('../../src/ars/front/editor/web/viewport/stream.mjs');
const declaredCamera={id:'robot',width:640,height:480,intrinsics:{fx:800,fy:600,cx:201,cy:187}};
test('camera glyph preserves off-centre calibration and optical/Three matrix roundtrip',()=>{
  const corners=cameraFrame(declaredCamera),{fx,fy,cx,cy}=declaredCamera.intrinsics;
  const edges=[[-.5,-.5],[639.5,-.5],[639.5,479.5],[-.5,479.5]];
  corners.forEach(([x,y,z],i)=>{assert.ok(Math.abs(fx*x/z+cx-edges[i][0])<1e-10);assert.ok(Math.abs(fy*y/z+cy-edges[i][1])<1e-10);});
  const view=new CameraView(new THREE.Scene());view.build({config_sha256:'a',generation:0,cameras:[declaredCamera]});
  const matrix=[[0,-1,0,2],[1,0,0,3],[0,0,1,4],[0,0,0,1]];
  view.update({config_sha256:'a',generation:0,step:5,camera_poses:{robot:{world_from_optical:matrix}}});
  const pose=view.pose('robot');assert.deepEqual(pose.slice(0,3),[2,3,4]);
  assert.ok(Math.abs(pose[5]-Math.SQRT1_2)<1e-12);assert.ok(Math.abs(pose[6]-Math.SQRT1_2)<1e-12);
  const converted=view.items.get('robot').group.matrix.clone().multiply(new THREE.Matrix4().makeScale(1,-1,-1));
  pinholeView(converted.elements,45,4/3,640,480).world_from_optical.flat().forEach((v,i)=>assert.ok(Math.abs(v-matrix.flat()[i])<1e-12));
  const geometry=view.items.get('robot').lines.geometry;
  view.update({config_sha256:'a',generation:0,step:6,camera_poses:{robot:{world_from_optical:matrix}}});
  assert.equal(view.items.get('robot').lines.geometry,geometry,'frames reuse geometry');view.clear();
});
test('camera selection, hidden picking and reset/reload cannot retain old poses',()=>{
  const scene=new THREE.Scene(),physical=new THREE.Group();scene.add(physical);
  const view=new CameraView(scene);view.build({config_sha256:'a',generation:0,cameras:[declaredCamera]});
  const matrix=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
  const sample=(generation,step,camera_poses={robot:{world_from_optical:matrix}})=>({config_sha256:'a',generation,step,camera_poses});
  view.update(sample(0,5));view.select('robot');assert.equal(view.items.get('robot').lines.material.color.getHexString(),'ffa028');
  assert.equal(physical.children.length,0);
  const ray=new THREE.Raycaster(new THREE.Vector3(0,0,-1),new THREE.Vector3(0,0,1));
  assert.equal(view.pick(ray,.01).object.userData.cameraId,'robot');
  view.hidden.add('robot');view.layers();assert.equal(view.pick(ray,.01),undefined);assert.ok(view.pose('robot'),'hidden camera remains focusable');
  view.hidden.clear();view.layers();view.update({...sample(0,6),health:{valid:false,stale:true}});
  assert.equal(view.pose('robot'),null);assert.equal(view.pick(ray,.01),undefined);
  view.update(sample(0,7,{robot:{unavailable:'UNSUPPORTED_SCENE'}}));
  assert.equal(view.pose('robot'),null);assert.equal(view.pick(ray,.01),undefined);
  view.update(sample(1,0,{}));view.update(sample(0,7));assert.equal(view.pose('robot'),null);
  view.update(sample(1,1));assert.ok(view.pose('robot'));
  view.build({config_sha256:'b',generation:0,cameras:[declaredCamera]});view.update(sample(1,2));assert.equal(view.pose('robot'),null);
  view.clear();assert.equal(view.root.children.length,0);
});
test('supported geometry has Newton shape-frame extents',async()=>{
  const kinds=['PLANE','BOX','SPHERE','CAPSULE','CYLINDER','MESH','ELLIPSOID','CONE','HFIELD','CONVEX_MESH'];
  for(const type of kinds){
    const scale=[.3,.5,.2],meshType=['MESH','CONVEX_MESH'].includes(type);
    const half=type==='PLANE'?[.3,.5,0]:type==='SPHERE'?[.3,.3,.3]:type==='CAPSULE'?[.3,.3,.8]:['CYLINDER','CONE'].includes(type)?[.3,.3,.5]:[.3,.5,.2];
    const lo=half.map(v=>-v),hi=half;
    // Mesh assets are unscaled; centrally tessellated assets already carry shape scale.
    const vertices=new Float32Array([...lo,...hi,...[hi[0],lo[1],lo[2]]].map((v,i)=>meshType?v/scale[i%3]:v));
    const indices=new Uint32Array([0,1,2]);
    const shape={type,scale,asset_id:'mesh',entity_id:type,shape_index:0,body_index:-1,local_pose:[0,0,0,0,0,0,1],visual:true,color:[1,0,0]};
    const view=new GeometryView(new THREE.Scene());
    const result=await view.build({shapes:[shape],assets:{mesh:{vertices:{dtype:'<f4',data:vertices.buffer},indices:{dtype:'<u4',data:indices.buffer}}}},
      {check(){},async get(resource){return resource.data;}},null,{body_q:[]});
    assert.equal(result.complete,true,type);
    const mesh=view.items[0].mesh;mesh.geometry.computeBoundingBox();
    const bounds=mesh.geometry.boundingBox.clone().applyMatrix4(mesh.matrix);
    for(const [actual,expected] of [[bounds.min.toArray(),lo],[bounds.max.toArray(),hi]])
      actual.forEach((v,i)=>assert.ok(Math.abs(v-expected[i])<1e-3,`${type} axis ${i}: ${v} != ${expected[i]}`));
    view.clear();
  }
});

test('MJCF texture resources retain server UVs, repeat wrapping and rgba',async()=>{
  const vertices=new Float32Array([-2,-3,0,2,-3,0,2,3,0]),indices=new Uint32Array([0,1,2]);
  const uv=new Float32Array([-1.5,0,.5,0,.5,-1]),pixels=new Uint8Array([120,80,40,255,30,20,10,255]);
  const resource=(data,dtype)=>({data:data.buffer,dtype});
  const shape={type:'BOX',scale:[2,3,1],asset_id:'box',shape_index:0,entity_id:'cabinet',body_index:-1,
    local_pose:[0,0,0,0,0,0,1],visual:true,color:[1,1,1],rgba:[.62,.43,.25,1],
    uvs:resource(uv,'<f4'),texture:resource(pixels,'<u4'),texture_size:[2,1]};
  const view=new GeometryView(new THREE.Scene());
  const result=await view.build({shapes:[shape],assets:{box:{vertices:resource(vertices,'<f4'),indices:resource(indices,'<u4')}}},
    {check(){},async get(r){return r.data;}},null,{body_q:[]});
  assert.equal(result.complete,true);
  const {geometry,material}=view.items[0].mesh;
  assert.deepEqual(geometry.attributes.uv.array,uv);
  assert.deepEqual(material.map.image.data,pixels);
  assert.deepEqual(material.color.toArray(),shape.rgba.slice(0,3));
  assert.equal(material.map.wrapS,THREE.RepeatWrapping);assert.equal(material.map.wrapT,THREE.RepeatWrapping);
  assert.equal(material.map.flipY,true);assert.equal(material.map.colorSpace,THREE.SRGBColorSpace);
  view.clear();
});
