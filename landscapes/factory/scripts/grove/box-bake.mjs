// A sculpture can keep its shape but lose almost all its UV islands.
// Six small orthographic bakes give a closed, distant shell a continuous
// colour within each face, at most sqrt(3) geometric stretch, and no
// dependency on the sculptor's intermediate texture coordinates.
import assert from 'node:assert/strict'
import {point} from './math.mjs'
import {Surface} from './mesh.mjs'

const linear=Float64Array.from({length:256},(_,i)=>i<=10?i/3294.6:((i/255+.055)/1.055)**2.4)
const encode=x=>Math.round(255*(x<=.0031308?12.92*x:1.055*x**(1/2.4)-.055))

function raster(src,{data,width,height},coord,axis,sign,size){
  const n=size*size,depth=new Float32Array(n).fill(-Infinity),color=new Int32Array(n).fill(-1)
  const {p,uv,i:indices}=src
  const projected=new Float64Array(src.count*2)
  for(let i=0;i<src.count;i++){
    const [x,y]=coord(p,i,axis)
    projected[2*i]=size*x
    projected[2*i+1]=size*y
  }
  for(let i=0;i<indices.length;i+=3){
    const a=indices[i],b=indices[i+1],c=indices[i+2]
    const x=projected[2*a],y=projected[2*a+1]
    const bx=projected[2*b]-x,by=projected[2*b+1]-y
    const cx=projected[2*c]-x,cy=projected[2*c+1]-y
    const det=bx*cy-cx*by
    if(Math.abs(det)<1.e-10)continue
    for(let j=Math.floor(y+Math.min(0,by,cy));j<y+Math.max(0,by,cy);j++){
      for(let k=Math.floor(x+Math.min(0,bx,cx));k<x+Math.max(0,bx,cx);k++){
        const s=k+.5-x,t=j+.5-y
        const l=(s*cy-t*cx)/det,r=(t*bx-s*by)/det,u=1-l-r
        if(l<0||r<0||u<0)continue
        const z=sign*(u*p[3*a+axis]+l*p[3*b+axis]+r*p[3*c+axis]),q=j*size+k
        if(z<=depth[q])continue
        depth[q]=z
        const U=u*uv[2*a]+l*uv[2*b]+r*uv[2*c],V=u*uv[2*a+1]+l*uv[2*b+1]+r*uv[2*c+1]
        color[q]=3*(Math.floor((U-Math.floor(U))*width)+width*Math.floor((V-Math.floor(V))*height))
      }
    }
  }
  return color
}

// Dilation is local to one view. Give every unoccupied texel its
// neighbour's pigment before texture compression or mip filtering.
function filter(samples,data,side,aa){
  const n=side*side,seen=new Uint8Array(n),queue=new Int32Array(n)
  const rgb=Buffer.alloc(n*3)
  let length=0
  for(let j=0;j<side;j++)for(let i=0;i<side;i++){
    let count=0,x=0,y=0,z=0
    for(let v=j*aa;v<(j+1)*aa;v++)for(let u=i*aa;u<(i+1)*aa;u++){
      const s=samples[v*side*aa+u]
      if(s<0)continue
      x+=linear[data[s]];y+=linear[data[s+1]];z+=linear[data[s+2]];count++
    }
    if(!count)continue
    const q=j*side+i
    rgb[q*3]=encode(x/count)
    rgb[q*3+1]=encode(y/count)
    rgb[q*3+2]=encode(z/count)
    seen[q]=1;queue[length++]=q
  }
  assert(length,'Expected an opaque volume')
  function grow(a,b){
    if(seen[b])return
    seen[b]=1;queue[length++]=b
    for(let k=0;k<3;k++)rgb[3*b+k]=rgb[3*a+k]
  }
  for(let i=0;i<length;i++){
    const j=queue[i]
    if(j%side)grow(j,j-1)
    if((j+1)%side)grow(j,j+1)
    if(j>=side)grow(j,j-side)
    if(j<n-side)grow(j,j+side)
  }
  return rgb
}

export function boxBake(src,shell,texture,material,{side=96,aa=4}={}){
  assert(Number.isSafeInteger(side)&&side>=16&&side<=512)
  assert(Number.isSafeInteger(aa)&&aa>=1&&aa<=8)
  assert(texture.width*texture.height*3===texture.data.length,'Expected an RGB source')
  const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity]
  for(const s of [src,shell])for(const [i,x] of s.p.entries()){
    min[i%3]=Math.min(min[i%3],x);max[i%3]=Math.max(max[i%3],x)
  }
  const span=Math.max(...max.map((x,j)=>x-min[j]))*1.25
  const mid=max.map((x,j)=>(x+min[j])*.5)
  function coord(p,i,k){
    const a=(k+1)%3,b=(k+2)%3
    return [.5+(p[i*3+a]-mid[a])/span,.5-(p[i*3+b]-mid[b])/span]
  }
  const width=3*side,height=side*2,data=Buffer.alloc(width*height*3)
  for(let k=0;k<3;k++)for(let j=0;j<2;j++){
    const samples=raster(src,texture,coord,k,j?-1:1,side*aa)
    const rgb=filter(samples,texture.data,side,aa)
    for(let y=0;y<side;y++)rgb.copy(data,3*((j*side+y)*width+k*side),3*side*y,3*side*(y+1))
  }
  const out=new Surface(material),joined=new Map()
  const {p,n,c,i:indices}=shell
  const a=point(),b=point(),o=point()
  for(let f=0;f<indices.length;f+=3){
    o.fromArray(p,indices[f]*3)
    const axis=a.fromArray(p,indices[f+1]*3).sub(o).cross(b.fromArray(p,indices[f+2]*3).sub(o))
    const abs=axis.toArray().map(Math.abs),k=abs.indexOf(Math.max(...abs)),j=axis.getComponent(k)<0?1:0
    for(let l=f;l<f+3;l++){
      const i=indices[l],v=point().fromArray(p,i*3),normal=point().fromArray(n,i*3)
      const tint=c.slice(4*i,4*i+3)
      const key=[k,j,...v.toArray(),...normal.toArray(),...tint].join('/')
      if(!joined.has(key)){
        const [u,w]=coord(p,i,k)
        joined.set(key,out.vertex(v,normal,(k+u)/3,(j+w)/2,tint.map(x=>x/255)))
      }
      out.i.push(joined.get(key))
    }
  }
  return {surface:out,width,height,data}
}
