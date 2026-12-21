// Actual WebGL pixel regression for the world grid; no worker or physics fixture.
// Args: external evidence directory. ARS_PLAYWRIGHT_MODULE follows the shared harness.
import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
import {loadChromium} from './browser/harness.mjs';
const root=fileURLToPath(new URL('../../src/ars/front/editor/web/',import.meta.url)),out=path.resolve(process.argv[2]);
fs.mkdirSync(out,{recursive:true});
const html=`<!doctype html><body style="margin:0"><canvas></canvas><script type="importmap">{"imports":{"three":"/vendor/three.module.js"}}</script><script type="module">
import * as THREE from 'three';import {createWorldGrid} from '/viewport/grid.mjs';
const canvas=document.querySelector('canvas'),renderer=new THREE.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});renderer.setSize(932,852);
const scene=new THREE.Scene();scene.background=new THREE.Color(0x303030);const grid=createWorldGrid();scene.add(grid);
const camera=new THREE.PerspectiveCamera(45,932/852,.01,1000);camera.up.set(0,0,1);
window.checkGrid=(position,target,visible=true)=>{
  camera.position.fromArray(position);camera.lookAt(...target);camera.updateMatrixWorld();grid.visible=visible;renderer.render(scene,camera);
  const gl=renderer.getContext(),pixels=new Uint8Array(932*852*4);gl.readPixels(0,0,932,852,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
  const sample=(x,y)=>{let brightness=0;for(let dx=-2;dx<=2;dx++)for(let dy=-2;dy<=2;dy++)brightness=Math.max(brightness,pixels[((y+dy)*932+x+dx)*4]);return brightness;};
  const checks=[];
  for(let axis=0;axis<2;axis++)for(let i=-6;i<=6;i++)for(let j=-6;j<=6;j++){
    const point=axis?[j*.25+.125,i*.25,.001]:[i*.25,j*.25+.125,.001];
    const p=new THREE.Vector3(...point).project(camera);
    if(Math.abs(p.x)>.85||Math.abs(p.y)>.85||p.z<-1||p.z>1)continue;
    checks.push({axis,point,brightness:sample(Math.round((p.x+1)*932/2),Math.round((p.y+1)*852/2))});
  }
  const debug=gl.getExtension('WEBGL_debug_renderer_info');
  return {checks,renderer:debug?gl.getParameter(debug.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER)};
};window.gridReady=true;
</script>`;
const server=http.createServer((req,res)=>{
  if(req.url==='/'){res.setHeader('Content-Type','text/html');res.end(html);return;}
  const file=path.resolve(root,'.'+req.url.split('?')[0]);
  if(!file.startsWith(root)||!fs.existsSync(file)){res.writeHead(404).end();return;}
  res.setHeader('Content-Type','text/javascript');res.end(fs.readFileSync(file));
});
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
const chromium=await loadChromium(),results=[];
try{
  for(const mode of ['default','swiftshader']){
    const browser=await chromium.launch({channel:'msedge',headless:true,args:mode==='swiftshader'?['--use-angle=swiftshader','--enable-unsafe-swiftshader']:[]});
    try{
      const page=await browser.newPage({viewport:{width:932,height:852}}),errors=[];page.on('pageerror',e=>errors.push(e.message));
      await page.goto('http://127.0.0.1:'+server.address().port);await page.waitForFunction(()=>window.gridReady);
      const views=[{name:'initial',position:[1.6,-2,1.4],target:[.25,0,.4]},
        {name:'orbit',position:[-1.6,-2,1.4],target:[.25,0,.4]},
        {name:'zoom',position:[.925,-1,.9],target:[.25,0,.4]}];
      for(const view of views){
        const result=await page.evaluate(v=>window.checkGrid(v.position,v.target),view);
        assert.ok(result.checks.filter(c=>c.axis===0).length>10&&result.checks.filter(c=>c.axis===1).length>10);
        const missing=result.checks.filter(c=>c.brightness<=50);assert.deepEqual(missing,[],`${mode}/${view.name}: grid samples disappeared`);
        await page.screenshot({path:path.join(out,`${mode}-${view.name}.png`)});
        results.push({mode,view:view.name,renderer:result.renderer,samples:result.checks.length,missing:missing.length});
      }
      const hidden=await page.evaluate(v=>window.checkGrid(v.position,v.target,false),views[0]);
      assert.ok(hidden.checks.every(c=>c.brightness===48),'hidden grid must not leave lines');
      const restored=await page.evaluate(v=>window.checkGrid(v.position,v.target),views[0]);assert.ok(restored.checks.every(c=>c.brightness>50));
      assert.deepEqual(errors,[]);
    }finally{await browser.close();}
  }
}finally{await new Promise(resolve=>server.close(resolve));fs.writeFileSync(path.join(out,'grid-browser.json'),JSON.stringify(results,null,2));}
console.log(JSON.stringify({status:'PASS',results}));
