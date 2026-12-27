// Cheap offline reference for the contribution of the delivered meshes.
// Samples an ID and inverse depth at pixel centres in the recorded view.
// No engine, no lighting and no model inference. See workload.mjs for scope.
import assert from 'node:assert/strict'
import {nearPlane} from './solid-view.mjs'
import {dither} from './foliage-detail.mjs'

export function planes(s,w,h){
  const {fx:x,fy:y,fz:z,focal:f}=s
  const lines=[[x,y,z,-nearPlane]]
  for(const sign of [-1,1]){
    const a=sign*2*f/w,b=sign*2*f/h
    lines.push([x+a*s.rightX,y,z+a*s.rightZ,0],[x+b*s.upX,y+b*s.upY,z+b*s.upZ,0])
  }
  return lines
}
export function enters(lines,x,y,z,rx,ry,rz){
  for(const [a,b,c,k] of lines){
    if(x*a+y*b+z*c+k+Math.abs(a)*rx+Math.abs(b)*ry+Math.abs(c)*rz<0)return false
  }
  return true
}
function near(a,b){
  const f=(nearPlane-a[2])/(b[2]-a[2])
  return a.map((n,i)=>i===2?nearPlane:n+f*(b[i]-n))
}

export function footprint(s,w,h,reuse={}){
  assert(Number.isInteger(w)&&Number.isInteger(h)&&w>=1&&h>=1&&w*h<=16777216)
  if(reuse.owner?.length!==w*h){
    reuse.owner=new Uint32Array(w*h)
    reuse.depth=new Float64Array(w*h)
  }else{
    reuse.owner.fill(0);reuse.depth.fill(0)
  }
  const {owner,depth}=reuse
  const half=w*.5,mid=h*.5,focal=s.focal
  // Temporary buffers shared between repeated instances of a prototype.
  let clip=reuse.clip??new Float64Array(0)
  let gate
  function sample(q,a,b,c,id,mask,bill){
    const ia=1/q[a+2],ib=1/q[b+2],ic=1/q[c+2]
    const x=half+q[a]*ia,y=mid+q[a+1]*ia
    const u=half+q[b]*ib,v=mid+q[b+1]*ib
    const p=half+q[c]*ic,t=mid+q[c+1]*ic
    const l=Math.max(0,Math.ceil(Math.min(x,u,p)-.5)),r=Math.min(w-1,Math.floor(Math.max(x,u,p)-.5))
    const top=Math.max(0,Math.ceil(Math.min(y,v,t)-.5)),bottom=Math.min(h-1,Math.floor(Math.max(y,v,t)-.5))
    if(l>r||top>bottom)return
    const area=(u-x)*(t-y)-(p-x)*(v-y)
    if(Math.abs(area)<1e-10)return
    // Resolve shared edges with a half-open fill convention. Count submitted
    // fragments before testing the depth buffer to avoid order dependence.
    const bx=(t-y)/area,by=(x-p)/area,cx=(y-v)/area,cy=(u-x)/area
    const edge=(x,y)=>x>0||(!x&&y>0)?-1e-10:1e-10
    const aa=edge(-bx-cx,-by-cy),bb=edge(bx,by),cc=edge(cx,cy)
    const startX=l+.5-x
    let any=false
    for(let j=top;j<=bottom;j++){
      const oy=j+.5-y
      let g=startX*bx+oy*by,m=startX*cx+oy*cy
      for(let i=l;i<=r;i++,g+=bx,m+=cx){
        const f=1-g-m
        if(f<aa||g<bb||m<cc)continue
        any=true
        bill.fragments++
        if(gate){
          const value=dither(i,j)
          if(value<gate.lo||value>=gate.hi)continue
        }
        const fa=f*ia,fb=g*ib,fc=m*ic,den=fa+fb+fc
        if(mask){
          const u=(q[a+3]*fa+q[b+3]*fb+q[c+3]*fc)/den
          const v=(q[a+4]*fa+q[b+4]*fb+q[c+4]*fc)/den
          const col=Math.floor((u-Math.floor(u))*mask.width)
          const row=Math.floor((v-Math.floor(v))*mask.height)
          if(mask.data[col+row*mask.width]<128){bill.empty++;continue}
        }
        const offset=j*w+i
        if(den>depth[offset]){
          depth[offset]=den;owner[offset]=id
        }
      }
    }
    return any
  }
  function draw(model,matrix,id,bill,cover){
    gate=cover&&(cover.lo>0||cover.hi<1)?cover:null
    const {p,uv,indices,mask}=model
    const q=clip.length<p.length/3*5?(reuse.clip=clip=new Float64Array(p.length/3*5)):clip
    const dx=matrix[12]-s.x,dy=matrix[13]-s.y,dz=matrix[14]-s.z
    for(let i=0,k=0;i<p.length;i+=3,k+=5){
      const a=p[i],b=p[i+1],c=p[i+2]
      const x=matrix[0]*a+matrix[4]*b+matrix[8]*c+dx
      const y=matrix[1]*a+matrix[5]*b+matrix[9]*c+dy
      const z=matrix[2]*a+matrix[6]*b+matrix[10]*c+dz
      q[k]=focal*(s.rightX*x+s.rightZ*z)
      q[k+1]=-focal*(s.upX*x+s.upY*y+s.upZ*z)
      q[k+2]=s.fx*x+s.fy*y+s.fz*z
      if(mask){
        q[k+3]=uv[2*i/3]
        q[k+4]=uv[2*i/3+1]
      }
    }
    for(let i=0;i<indices.length;i+=3){
      const a=5*indices[i],b=5*indices[i+1],c=5*indices[i+2]
      if(q[a+2]>=nearPlane&&q[b+2]>=nearPlane&&q[c+2]>=nearPlane){
        if(sample(q,a,b,c,id,mask,bill))bill.sampled++
      }else if(q[a+2]>=nearPlane||q[b+2]>=nearPlane||q[c+2]>=nearPlane){
        const poly=[]
        let prev=q.slice(c,c+5)
        for(const k of [a,b,c]){
          const v=q.slice(k,k+5)
          if((v[2]>=nearPlane)!==(prev[2]>=nearPlane))poly.push(...near(prev,v))
          if(v[2]>=nearPlane)poly.push(...v)
          prev=v
        }
        let any=false
        for(let i=10;i<poly.length;i+=5)if(sample(poly,0,i-5,i,id,mask,bill))any=true
        if(any)bill.sampled++
      }
    }
  }
  return {owner,draw,depth}
}

