import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
const three=new URL('../vendor/three.module.js',import.meta.url).href;
const source=(await fs.readFile(new URL('./geometry.mjs',import.meta.url),'utf8'))
  .replace("from 'three'",`from '${three}'`)
  .replace("from './cloth-shell.mjs'",`from '${new URL('./cloth-shell.mjs',import.meta.url).href}'`);
const {GeometryView}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
const THREE=await import(three);
test('stream proxies precede the opaque grid and restore raster transparency',async()=>{
  const view=new GeometryView(new THREE.Scene()),grid=new THREE.GridHelper();
  const shapes=[1,.4].map((alpha,i)=>({type:'BOX',scale:[1,1,1],shape_index:i,entity_id:String(i),body_index:-1,
    local_pose:[0,0,0,0,0,0,1],visual:true,rgba:[1,1,1,alpha]}));
  view.depthOnly=true;
  await view.build({shapes,assets:{}},{check(){}},null,{body_q:[]});
  for(const {mesh} of view.items){
    assert.equal(mesh.material.transparent,false);
    assert.equal(mesh.material.depthWrite,true);
    assert.equal(mesh.material.colorWrite,false);
    assert.ok(mesh.renderOrder<grid.renderOrder);
  }
  view.depthOnly=false;view.layers();
  assert.deepEqual(view.items.map(i=>i.mesh.material.transparent),[false,true]);
  assert.deepEqual(view.items.map(i=>i.mesh.material.opacity),[1,.4]);
  assert.ok(view.items.every(i=>i.mesh.material.colorWrite&&i.mesh.renderOrder===0));
  view.clear();
});
