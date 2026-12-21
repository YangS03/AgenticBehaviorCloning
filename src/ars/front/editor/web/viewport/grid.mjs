import * as THREE from 'three';

export function createWorldGrid() {
  const divisions=40, grid=new THREE.GridHelper(10,divisions,0x626262,0x454545);
  const source=grid.geometry, p=source.attributes.position, c=source.attributes.color, positions=[], colors=[];
  // Cell-sized segments prevent missing long lines in the tested software WebGL renderer.
  for(let i=0;i<p.count;i+=2) for(let j=0;j<divisions;j++) for(const t of [j/divisions,(j+1)/divisions]) {
    for(let k=0;k<3;k++) positions.push(p.array[i*3+k]*(1-t)+p.array[(i+1)*3+k]*t);
    colors.push(c.getX(i),c.getY(i),c.getZ(i));
  }
  grid.geometry=new THREE.BufferGeometry();
  grid.geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
  grid.geometry.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
  source.dispose();
  grid.rotation.x=Math.PI/2; grid.position.z=.001;
  return grid;
}
