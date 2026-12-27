// Streamed river gravel. The same small template feeds the game, portable
// reconstruction and review rays. A midpoint interpolates the *coefficients*
// of each placement's asymmetric wear, not just its unweathered position.
// At the transition every edge then agrees before and after the index swap.
import assert from 'node:assert/strict'
import {clamp,ramp} from './math.mjs'

export function pebbleChart(){
  const ring=7,vertices=[],coarse=[],fine=[]
  function add(x,y,z,nx,ny,nz,u,v){
    const len=Math.hypot(nx,ny,nz)
    const warp=.39*x+.271*z+.51*(x*z-.15)
    return vertices.push([x,y,z,nx/len,ny/len,nz/len,u,v,x*warp,z*warp].map(Math.fround))-1
  }
  add(.04,1,.12,.03,1,.07,.016,.043)
  // Unfold the rounded cap into concentric rings. A side projection
  // would squeeze the texture over the top of a flattened chip.
  for(const [row,scale,level,shift,ny,uv] of [[0,.706,.72,0,.786,.258],[1,1,-.11,.17,.012,.455]]){
    for(let i=0;i<ring;i++){
      const t=2*Math.PI*i/ring+shift,c=Math.cos(t),s=Math.sin(t)
      const x=c*scale*(1+.098*Math.cos(4*t))
      const y=level+.149*Math.sin(3*t+row)
      const z=-s*scale*(1+.1*Math.cos(3*t))
      add(x,y,z,.86*x,ny,.86*z,uv*c,-uv*s)
    }
  }
  const bottom=add(0,-.78,0,0,-1,0,0,0)
  const edges=new Map()
  function midpoint(a,b){
    const id=Math.min(a,b)*32+Math.max(a,b)
    if(!edges.has(id)){
      const v=vertices[a].map((x,i)=>Math.fround((x+vertices[b][i])*.5))
      edges.set(id,vertices.push(v)-1)
    }
    return edges.get(id)
  }
  function face(a,b,c){
    coarse.push(a,b,c)
    const x=midpoint(a,b),y=midpoint(b,c),z=midpoint(c,a)
    fine.push(a,x,z,x,b,y,z,y,c,x,y,z)
  }
  for(let i=0;i<ring;i++){
    const a=1+i,b=1+(i+1)%ring,c=a+ring,d=b+ring
    face(0,a,b);face(a,c,b);face(b,c,d);face(bottom,d,c)
  }
  return {version:1,vertices,coarse,fine}
}

export function grainSite(bytes,row){
  const k=row*28,f=i=>bytes.readFloatLE(k+4*i),sn=i=>bytes.readInt16LE(k+16+i*2)/32767
  assert(bytes[k+26]<12,'Expected a gravel record')
  return {root:[f(0),f(1),f(2)],radius:f(3),support:[sn(0),sn(1),sn(2),sn(3)],
    height:bytes[k+24]/255,width:bytes[k+25]/255,palette:bytes[k+26],phase:bytes[k+27]/255}
}

// Reconstruct the presented shape without a GPU. Radius and slope live in
// the page, so the survey and the artist's current scene are not consulted.
export function pebble(chart,site,distance=0){
  assert(chart.version===1&&Number.isFinite(distance)&&distance>=0)
  const {root:[x,y,z],radius:r,support:[c,s,gx,gz],height:h,width:w,phase}=site
  const turn=phase*72.113,A=Math.cos(turn),B=Math.sin(turn)
  const k=phase-.5,swatch=Math.floor(((phase*5.73+.28)%1)*4)
  const end=Math.min(11.45,3.8+r*86),limit=Math.min(3.2,r*27)
  const scale=r*(1-ramp(.64*end,end,distance)),blend=1-ramp(.42*limit,limit,distance)
  const p=[],t=[],n=[],faces=blend>0?chart.fine:chart.coarse
  if(scale>0)for(const [a,b,d,nx,ny,nz,u,v,cx,cz] of chart.vertices){
    const t0=clamp(.99998-(nx*nx+ny*ny+nz*nz),0,.54)*.425*blend
    const l=a+t0*nx,q=d+t0*nz
    const Y=h*(b+t0*ny+k*(.32*l-.53*q))
    const X=l+k*(cx+.31*Y),Z=w*(q+k*cz)-.23*Y*k
    const dx=scale*(c*X-s*Z),dz=scale*(s*X+c*Z)
    p.push(x+dx,y+scale*Y+gx*dx+gz*dz,z+dz)
    const i=nx-.32*k*ny,j=(nz+.53*k*ny)/w
    n.push(c*i-s*j-gx*ny/h,ny/h,s*i+c*j-gz*ny/h)
    t.push((u*A-v*B+.5+swatch%2)/2,(u*B+v*A+.5+(swatch>>1))/2)
  }
  return {p,t,n,faces:scale>0?faces:[],scale,blend,swatch}
}
