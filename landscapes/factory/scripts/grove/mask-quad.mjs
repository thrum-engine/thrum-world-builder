// Four supporting lines trimmed against a padded opacity mask. Each side
// rotates in turn. Its closest possible intercept is the most restrictive
// texel on that side. Keep all corners inside the original chart so filtered
// samples never reach its neighbours. UVs follow the same intersections.
import assert from 'node:assert/strict'
import {clamp,mix} from './math.mjs'

const corners=([x,z])=>[[x,z],[1-z,x],[1-x,1-z],[z,1-x]]
export function quadArea(poly){
  return Math.abs(poly.reduce((v,[x,z],i)=>{
    const [u,w]=poly[(i+1)%poly.length]
    return v+x*w-u*z
  },0)/2)
}

export function maskQuad(rows,initial){
  const clouds=[[],[],[],[]]
  for(const [z,l,r] of rows){
    assert(z>=0&&z<=1&&l>=0&&l<=r&&r<=1)
    for(const x of [l,r])corners([x,z]).forEach((p,i)=>clouds[i].push(p))
  }
  const lines=clouds.map(()=>[0,0])
  if(initial){
    const [[,a,b],[,c,d]]=initial
    assert(a>=0&&a<b&&b<=1&&c>=0&&c<d&&d<=1)
    lines[0]=[a,c-a]
    lines[2]=[1-d,d-b]
  }
  function corner(i){
    const [a,b]=lines[i],[e,f]=lines[(i+3)%4]
    const t=(e+f*(1-a))/(1+b*f),d=a+b*t
    return [[d,t],[t,1-d],[1-d,1-t],[1-t,d]][i]
  }
  const poly=()=>lines.map((_,i)=>corner(i))
  if(!rows.length)return poly()
  const choices=clouds.map(cloud=>{
    // Retain a small margin around the silhouette in addition to the
    // filter guard already supplied in the rows. Include chart borders.
    const options=[[0,0]]
    for(let i=-45;i<=45;i++){
      const b=i/48
      let a=1
      for(const [d,t] of cloud)a=Math.min(a,d-b*t)
      options.push([a-1e-7,b])
    }
    return options
  })
  let best=quadArea(poly())
  for(let turn=0;turn<3;turn++){
    const prev=best
    for(let k=0;k<4;k++){
      let chosen=lines[k]
      for(const edge of choices[k]){
        lines[k]=edge
        const shape=poly()
        if(shape.some(q=>q.some(x=>x<0||x>1)))continue
        const area=quadArea(shape)
        if(area<.003||area>=best-1e-8)continue
        if(shape.some((p,i)=>{
          const [u,v]=shape[(i+1)%4],[x,z]=shape[(i+2)%4]
          return (u-p[0])*(z-v)-(v-p[1])*(x-u)>=-1e-5
        }))continue
        best=area
        chosen=edge
      }
      lines[k]=chosen
    }
    if(prev-best<1e-7)break
  }
  const result=poly()
  for(let k=0;k<4;k++){
    const [a,b]=lines[k]
    for(const [d,t] of clouds[k])assert(d>=a+b*t-1e-8,'Fitted quad cuts the mask')
  }
  return result.map(p=>p.map(x=>clamp(x)))
}


// A two-triangle LOD still has four degrees of freedom along its edges.
// For a given slope the closest enclosing line touches one of the source
// rows. Its midpoint clearance is concave in slope. Fit both edges this way
// while keeping the parent joint fixed and leaving space for alpha mips.
export function taper(rows,pivot){
  const keep=[...rows,[0,pivot-.025,pivot+.025],[1,pivot-.025,pivot+.025]]
  function edge(k){
    const support=keep.map(q=>[q[0]-.5,k===1?q[1]:1-q[2]])
    function intercept(slope){
      let min=1-Math.abs(slope)*.5
      for(const [t,h] of support)min=Math.min(min,h-slope*t)
      return min
    }
    let lo=-1,hi=1
    // Do not clamp an unconstrained line at the atlas edge. It would
    // pivot about the other end and can then cross the silhouette.
    for(const [x,h] of support){
      if(x<.5)lo=Math.max(lo,-h/(.5-x))
      if(x>-.5)hi=Math.min(hi,h/(.5+x))
    }
    for(let i=0;i<36;i++){
      const left=mix(lo,hi,1/3),right=mix(lo,hi,2/3)
      if(intercept(left)<intercept(right))lo=left
      else hi=right
    }
    const slope=(lo+hi)*.5,mid=intercept(slope)
    return [0,1].map(t=>clamp(mid+(t-.5)*slope-1e-7))
  }
  const left=edge(1),right=edge(2)
  const stations=[0,1].map(t=>[t,left[t],1-right[t]])
  for(const [t,l,r] of rows){
    assert(mix(...left,t)<=l+1e-6&&1-mix(...right,t)>=r-1e-6,'Taper clips visible texels')
  }
  return stations
}
