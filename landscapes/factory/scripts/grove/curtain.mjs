// The pivot and most of the wood are on the vertical axis of the source
// tree. Bend only the outside of its profile, between the layers of shoots.
import {mix} from './math.mjs'
import assert from 'node:assert/strict'
export function foldCrown(p,uv,{planes=3,segments=5,twist=.46,drop=.027,gain=1.03,phase=0}={}){
  const pos=[],norm=[],coords=[],idx=[],wind=[]
  assert(planes>=2&&segments>=1&&twist>=0)
  for(let plane=0;plane<planes;plane++){
    const axis=plane%2?2:0
    const stretch=Math.PI*plane/planes
    const origin=axis?4:0
    const min=p[3*origin+axis],max=p[3*(origin+1)+axis]
    const bottom=p[3*origin+1],top=p[3*(origin+2)+1]
    const u0=uv[2*origin],u1=uv[2*origin+2]
    const mid=mix(u0,u1,-min/(max-min))
    for(const direction of [-1,1]){
      const k=plane+(direction>0?planes:0)
      const reach=(direction<0?min:max)*gain
      for(let j=0;j<=segments;j++){
        const f=j/segments
        const base=j===0||j===segments?f:f+.031*Math.sin(j*13.47+phase)
        const height=mix(bottom,top,base)
        const fold=twist*(j%2?1:-1)*(.84+.16*Math.cos(k*11.41+phase+7.61*j))
        const angle=stretch+fold
        const a=Math.cos(angle),b=Math.sin(angle)
        const v=mix(uv[2*origin+1],uv[2*origin+5],base)
        const w=Math.min(1,Math.max(0,base))
        const first=pos.length/3
        pos.push(0,height,0)
        coords.push(mid,v)
        norm.push(-Math.sin(stretch),.03,Math.cos(stretch))
        wind.push(w)
        const offset=j===0||j===segments?0:drop*Math.abs(reach)*(1.2*Math.sin(j*26.44+k*2.7+phase)-.67)
        pos.push(reach*a,height+offset,reach*b)
        coords.push(direction>0?u1:u0,v)
        const nx=-b+.79*a*direction,nz=a+.79*b*direction,ny=.157
        const l=Math.hypot(nx,nz,ny)
        norm.push(nx/l,ny/l,nz/l)
        wind.push(w)
        if(j){
          if(direction>0)idx.push(first-2,first-1,first,first-1,first+1,first)
          else idx.push(first-1,first-2,first+1,first-2,first,first+1)
        }
      }
    }
  }
  return {p:pos,n:norm,uv:coords,i:idx,weight:wind}
}
