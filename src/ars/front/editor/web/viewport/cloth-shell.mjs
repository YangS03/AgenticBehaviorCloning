// Render a closed shell around the simulated midsurface. No physics state lives here.
export function clothShell(triangles, count, thickness) {
  if(!Number.isFinite(thickness)||thickness<=0)throw Error('INVALID_CLOTH_THICKNESS');
  const edges=new Map(),index=[];
  for(let i=0;i<triangles.length;i+=3){
    const a=triangles[i],b=triangles[i+1],c=triangles[i+2];
    index.push(a,b,c,c+count,b+count,a+count);
    for(const [u,v] of [[a,b],[b,c],[c,a]]){
      const key=Math.min(u,v)+':'+Math.max(u,v),edge=edges.get(key);
      if(edge)edge.count++;else edges.set(key,{u,v,count:1});
    }
  }
  for(const {u,v,count:n} of edges.values()){
    if(n>2)throw Error('NONMANIFOLD_CLOTH');
    if(n===1)index.push(v,u,u+count,v,u+count,v+count);
  }
  return {triangles,count,thickness,indices:new Uint32Array(index),positions:new Float32Array(count*6),normals:new Float64Array(count*3)};
}
export function updateClothShell(shell, points, start=0) {
  const {count,triangles,normals,positions,thickness}=shell;normals.fill(0);
  for(let i=0;i<triangles.length;i+=3){
    const ids=[triangles[i],triangles[i+1],triangles[i+2]],a=points[start+ids[0]],b=points[start+ids[1]],c=points[start+ids[2]];
    const ux=b[0]-a[0],uy=b[1]-a[1],uz=b[2]-a[2],vx=c[0]-a[0],vy=c[1]-a[1],vz=c[2]-a[2];
    const n=[uy*vz-uz*vy,uz*vx-ux*vz,ux*vy-uy*vx];
    for(const j of ids)for(let k=0;k<3;k++)normals[3*j+k]+=n[k];
  }
  for(let j=0;j<count;j++){
    const length=Math.hypot(normals[3*j],normals[3*j+1],normals[3*j+2]);
    for(let k=0;k<3;k++){
      const offset=length?normals[3*j+k]*thickness/(2*length):0;
      positions[3*j+k]=points[start+j][k]+offset;
      positions[3*(j+count)+k]=points[start+j][k]-offset;
    }
  }
  return positions;
}
