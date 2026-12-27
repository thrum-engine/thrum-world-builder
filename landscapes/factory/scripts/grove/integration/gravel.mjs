// Inspect the exact template consumed by both Thrum backends. Check at
// both ends of the legal shape range, including the moment the fine
// indices retire. No graphics device or engine checkout is required.
import {Vector3} from 'three'
import {pebbleChart,pebble} from '../clast.mjs'
import assert from 'node:assert/strict'

const chart=pebbleChart()
const {vertices,coarse,fine:close}=chart,faces=coarse.length/3
assert.equal(close.length,4*coarse.length)
const unique=new Set(coarse)
// Envelope used by Thrum to retire entire groups. Compare it to actual
// generated vertices, with both signs of tilt and quantised orientations.
let across=0,rise=0,worst=0
for(const [x,y,z,nx,ny,nz,,,px,pz] of vertices){
  const turn=Math.max(0,Math.min(.54,.99998-(nx*nx+ny*ny+nz*nz)))*.425
  for(const k of [0,turn]){
    const X=Math.abs(x+k*nx),Z=Math.abs(z+k*nz)
    const h=Math.abs(y+k*ny)+.16*X+.265*Z
    across=Math.max(across,Math.hypot(X+.5*Math.abs(px)+.155*h,Z+.5*Math.abs(pz)+.115*h))
    rise=Math.max(rise,h)
  }
}
for(const angle of [0,1.14,2.38,4.59,6.11])for(const phase of [0,.38,.64,1]){
  const c=Math.round(Math.cos(angle)*32767)/32767,s=Math.round(Math.sin(angle)*32767)/32767
  for(const [gx,gz] of [[0,0],[1,-1],[-1,.35],[.9,.55]])for(const radius of [.013,.42]){
    const span=radius*across*Math.hypot(c,s),up=radius*rise+span*Math.hypot(gx,gz)
    for(const distance of [0,.71,2.88,3.39,7.63]){
      const {p}=pebble(chart,{root:[0,0,0],support:[c,s,gx,gz],height:1,width:1,radius,phase},distance)
      for(let j=0;j<p.length;j+=3)worst=Math.max(worst,Math.hypot(p[j],p[j+2])/span,Math.abs(p[j+1])/up)
    }
  }
}
assert(worst<=1.00001&&worst>.5)
let drift=0,limit=0
for(const [i,v] of vertices.entries()){
  limit=Math.max(limit,Math.hypot(v[6],v[7]))
  if(unique.has(i))assert(Math.abs(Math.hypot(...v.slice(3,6))-1)<1e-5)
}
assert(limit<.46)
const uv=p=>vertices[p].slice(6,8)
const aspects=[[],[]]
let minimum=Infinity,dot=1,flips=0,back=0
for(const skew of [-.5,-.35,-.2,0,.2,.35,.5])for(const w of [.45,.6,.81,1])for(const h of [.223,.34,.61,.85]){
  const mesh=t=>{
    const distance=[27,19.17,0][2*t]
    const {p}=pebble(chart,{root:[0,0,0],support:[1,0,0,0],radius:.1,
      height:h,width:w,phase:skew+.5},.1*distance)
    return vertices.map((_,i)=>new Vector3().fromArray(p,i*3).multiplyScalar(10))
  }
  const flat=mesh(0)
  for(let i=0;i<faces;i++){
    const [a,b,c]=coarse.slice(i*3,i*3+3)
    const [ab,bc,ca]=close.slice(i*12+9,i*12+12)
    for(const [x,y,z] of [[a,b,ab],[b,c,bc],[c,a,ca]]){
      const midpoint=flat[x].clone().lerp(flat[y],.5)
      drift=Math.max(drift,midpoint.distanceTo(flat[z]))
      for(let j=3;j<10;j++)assert(Math.abs(vertices[z][j]-.5*(vertices[x][j]+vertices[y][j]))<.000001)
    }
  }
  for(const [tier,t,set] of [[0,0,coarse],[1,.5,close],[1,1,close]]){
    const model=mesh(t)
    for(let i=0;i<set.length;i+=3){
      const [a,b,c]=set.slice(i,i+3)
      const p=model[a],x=model[b].clone().sub(p),y=model[c].clone().sub(p)
      const normal=new Vector3().crossVectors(x,y)
      minimum=Math.min(minimum,normal.length())
      if(normal.dot(p)<=0)flips++
      const n=new Vector3()
      for(const q of [a,b,c])n.add(new Vector3(...vertices[q].slice(3,6)))
      n.set(n.x-.32*skew*n.y,n.y/h,(n.z+.53*skew*n.y)/w).normalize()
      const alignment=normal.normalize().dot(n)
      dot=Math.min(dot,alignment)
      if(alignment<=0)back++
      const [u,v]=uv(a),du=uv(b)[0]-u,dv=uv(b)[1]-v,U=uv(c)[0]-u,V=uv(c)[1]-v
      assert(Math.abs(du*V-dv*U)>1e-6)
      const A=x.clone().multiplyScalar(V).addScaledVector(y,-dv)
      const B=x.clone().multiplyScalar(-U).addScaledVector(y,du)
      const s=A.lengthSq()+B.lengthSq()
      const k=Math.sqrt((A.lengthSq()-B.lengthSq())**2+4*A.dot(B)**2)
      aspects[tier].push(Math.sqrt((s+k)/(s-k)))
    }
  }
}
const ratios=aspects.map(a=>[.5,.95,.99,1].map(n=>a.sort((x,y)=>x-y)[Math.floor(n*(a.length-1))]))
console.log(JSON.stringify({across,rise,worst,coarse:faces,close:close.length/3,vertices:vertices.length,faces:aspects.flat().length,limit,drift,minimum,dot,flips,back,ratios}))
assert(drift<.000001&&minimum>1e-5&&!flips&&!back)
assert(ratios.every(([,p95,,worst])=>p95<2.8&&worst<6))
