import {sample} from './terrain.mjs'

// A cheap first-person silhouette test, independent of the proxy trees and sky.
// Measure the angle above horizontal in three sectors, at the same camera yaw.
export function measure(r,d,view,zone) {
  const {width,length,step,origin:[x0,z0]}=r.grid
  const eye=sample(d,r,view.x,view.z)+view.height
  const sectors=[0,0,0]
  for(let ray=0;ray<45;ray++){
    const theta=(view.yaw+2*(ray-22))*Math.PI/180
    let peak=0
    for(let dist=step;dist<Math.hypot(width,length);dist+=step){
      const x=view.x+Math.sin(theta)*dist,z=view.z-Math.cos(theta)*dist
      if(x<x0||x>x0+width||z<z0||z>z0+length)break
      peak=Math.max(peak,(sample(d,r,x,z)-eye)/dist)
    }
    sectors[Math.floor(ray/15)]+=Math.atan(peak)*180/Math.PI/15
  }
  let water=0,cover=0,local=0,localHeight=0,localPlanting=0
  // Rate all candidates on the same footprint, even if the radius varies.
  const radius=zone && (Array.isArray(zone.radius)?Math.max(...zone.radius):zone.radius)
  for(let k=0;k<d.h.length;k++){
    if(d.h[k]<d.rows[Math.floor(k/d.nx)].stage)water++
    const weight=(d.surface[k]>>>8)&255
    cover+=weight
    if(zone && Math.hypot(x0+k%d.nx*step-zone.x,z0+Math.floor(k/d.nx)*step-zone.z)<=radius){
      local++
      localHeight+=d.h[k]
      localPlanting+=weight
    }
  }
  const [left,centre,right]=sectors
  if(zone&&!local)throw Error('No grid points at edit site')
  return {left,centre,right,...(zone?{localHeight:localHeight/local,localPlanting:100*localPlanting/(255*local)}:{}),water:100*water/d.h.length,planting:100*cover/(255*d.h.length)}
}

export function loss(values,targets){
  // Absolute error in units of the requested tolerance. Lower is closer.
  let score=0
  for(const [key,pair] of Object.entries(targets)){
    if(!Array.isArray(pair)||pair.length!==2||!pair.every(Number.isFinite)||pair[1]<=0||
       !Number.isFinite(values[key]))throw Error('Invalid target '+key)
    score+=Math.abs(values[key]-pair[0])/pair[1]
  }
  return score
}

export function protectedChanges(r,base,d,areas){
  const {origin:[x0,z0],step}=r.grid
  for(const {x,z,radius} of areas){
    if(![x,z,radius].every(Number.isFinite)||radius<step||x<x0||z<z0||
       x>x0+r.grid.width||z>z0+r.grid.length)throw Error('Invalid protection area')
    for(let j=0;j<d.nz;j++){
      if(Math.abs(z0+j*step-z)>radius)continue
      for(let i=0;i<d.nx;i++){
        if(Math.hypot(x0+i*step-x,z0+j*step-z)>radius)continue
        const k=j*d.nx+i
        if(base.h[k]!==d.h[k]||base.surface[k]!==d.surface[k])return true
      }
    }
  }
  return false
}
