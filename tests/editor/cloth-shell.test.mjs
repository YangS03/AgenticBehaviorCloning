import test from 'node:test';
import assert from 'node:assert/strict';
import {clothShell,updateClothShell} from '../../src/ars/front/editor/web/viewport/cloth-shell.mjs';
test('8 mm closed shell follows rotated midsurface without changing state',()=>{
  const shell=clothShell(new Uint32Array([0,1,2,0,2,3]),4,.008);
  const points=[[0,0,0],[1,0,0],[1,1,0],[0,1,0]],original=structuredClone(points);
  const p=updateClothShell(shell,points);assert.equal(shell.indices.length,36);
  for(let i=0;i<4;i++){assert.ok(Math.abs(p[3*i+2]-.004)<1e-9);assert.ok(Math.abs(p[3*(i+4)+2]+.004)<1e-9);}
  assert.deepEqual(points,original);
  const edges=new Map();for(let i=0;i<shell.indices.length;i+=3){const [a,b,c]=shell.indices.slice(i,i+3);for(const [u,v] of [[a,b],[b,c],[c,a]]){const key=[u,v].sort((a,b)=>a-b).join(':');edges.set(key,(edges.get(key)||0)+1);}}
  assert.ok([...edges.values()].every(n=>n===2));
  updateClothShell(shell,points.map(([x,y,z])=>[z,y,-x]));
  for(let i=0;i<4;i++)assert.ok(Math.abs(p[3*i]-.004)<1e-9);
});
