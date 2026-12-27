// Sky occlusion must follow the visible needles, including when a later
// mesh trims transparent borders or changes diagonal. Integrate the alpha
// test once per distinct UV triangle. All copies reuse the same moments.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {describe} from './gltf.mjs'

export function cutout(data,width,height,block=256){
  assert(Number.isInteger(width)&&width>0&&Number.isInteger(height)&&height>0&&data.length===width*height&&Number.isInteger(block)&&block>0)
  const nx=Math.ceil(width/block),ny=Math.ceil(height/block)
  const cache=new Map()
  function moments(x,y,u,v,s,t){
    const key=[x,y,u,v,s,t].join(',')
    if(cache.has(key))return cache.get(key)
    const points=[[x*width,y*height],[u*width,v*height],[s*width,t*height]].sort((a,b)=>a[1]-b[1])
    const [a,b,c]=points
    const cross=(u-x)*(t-y)-(s-x)*(v-y)
    const area=Math.abs(cross)*width*height*.5
    assert(area>1e-8,'Degenerate canopy UV triangle')
    const cells=new Map()
    const hit=(p,q,j)=>p[0]+(j-p[1])/(q[1]-p[1])*(q[0]-p[0])
    // Half-open spans assign a shared edge to exactly one triangle, even
    // when the centres of many texels land directly on the diagonal.
    for(let j=Math.max(0,Math.ceil(a[1]-.5));j<height&&j+.5<c[1];j++){
      const left=hit(a,c,j+.5),right=j+.5<b[1]?hit(a,b,j+.5):hit(b,c,j+.5)
      const end=Math.min(width,Math.ceil(Math.max(left,right)-.5))
      for(let i=Math.max(0,Math.ceil(Math.min(left,right)-.5));i<end;){
        const id=Math.floor(i/block)+nx*Math.floor(j/block)
        const limit=Math.min(end,(Math.floor(i/block)+1)*block)
        let n=0,sum=0
        for(;i<limit;i++)if(data[j*width+i]>=128){n++;sum+=i+.5}
        if(!n)continue
        const m=cells.get(id)??[0,0,0]
        m[0]+=n;m[1]+=sum;m[2]+=(j+.5)*n
        cells.set(id,m)
      }
    }
    const result=[]
    for(const [id,[n,xx,yy]] of cells){
      const dx=xx/(n*width)-x,dy=yy/(n*height)-y
      result.push([id,n/area,(dx*(t-y)-dy*(s-x))/cross,(dy*(u-x)-dx*(v-y))/cross])
    }
    cache.set(key,result)
    return result
  }
  return {moments,cells:nx*ny}
}

export const masked=new Set(['fir','maple','willow','salal'])
export async function crownMasks(kit,models){
  const masks={}
  const names=new Set(Object.values(models).flatMap(m=>m.parts.map(p=>p.material)))
  for(const name of masked){
    if(!names.has(name))continue
    const {data,info}=await sharp(join(kit,describe(name).base)).extractChannel(3).raw().toBuffer({resolveWithObject:true})
    masks[name]=cutout(data,info.width,info.height)
  }
  return masks
}

// Pool area and first moments across the triangles of one connected
// leaf/spray, never across separate leaves that share an atlas frame.
export function foliage({attributes:{POSITION:p,TEXCOORD_0:uv},indices},mask){
  assert(mask&&uv,'Canopy cutout needs UVs and a verified opacity mask')
  const ids=Int32Array.from({length:p.length/3},(_,i)=>i)
  const root=k=>{while(ids[k]!==k){ids[k]=ids[ids[k]];k=ids[k]}return k}
  for(let i=0;i<indices.length;i+=3){
    const a=root(indices[i]),b=root(indices[i+1]),c=root(indices[i+2])
    ids[a]=ids[b]=ids[c]=Math.min(a,b,c)
  }
  const groups=new Map()
  for(let i=0;i<indices.length;i+=3){
    const r=indices[i],s=indices[i+1],t=indices[i+2],key=root(r)*mask.cells
    const a=3*r,b=3*s,c=3*t
    const x=p[b]-p[a],y=p[b+1]-p[a+1],z=p[b+2]-p[a+2]
    const u=p[c]-p[a],v=p[c+1]-p[a+1],w=p[c+2]-p[a+2]
    const area=Math.hypot(y*w-z*v,z*u-x*w,x*v-y*u)*.5
    if(!area)continue
    for(const [cell,f,h,k] of mask.moments(uv[2*r],uv[2*r+1],uv[2*s],uv[2*s+1],uv[2*t],uv[2*t+1])){
      const m=groups.get(key+cell)??[0,0,0,0],weight=area*f
      m[0]+=weight*(p[a]+h*x+k*u);m[1]+=weight*(p[a+1]+h*y+k*v)
      m[2]+=weight*(p[a+2]+h*z+k*w);m[3]+=weight
      groups.set(key+cell,m)
    }
  }
  return Array.from(groups.values(),([x,y,z,m])=>[x/m,y/m,z/m,m])
}

