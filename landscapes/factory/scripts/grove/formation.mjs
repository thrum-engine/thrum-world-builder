// The durable mineral layer precedes any living stand. Its footprint and
// the soil it traps are available to growth and to the public site query.
// Fragments deposited by later events belong to those events instead.
import {clamp,ramp,rounded} from './math.mjs'
import {nearestEdge} from './neighbours.mjs'

export const mineral=p=>p.asset.startsWith('rock-')||p.asset.startsWith('column-')

export function formation(sites,registry){
  const footprints=[]
  for(const p of sites){
    if(!mineral(p))continue
    const {id,asset,x,z,scale:[sx,sy,sz]}=p
    const {hull}=registry[asset]
    let r
    if(hull){
      // A conservative support bound covers late tilt, full per-axis
      // scaling and the uniformly scaled version in a rigid game batch.
      if(Math.max(sx,sy,sz)<.145)continue
      const scale=Math.cbrt(sx*sy*sz)
      r=0
      for(const [a,b,c] of hull)r=Math.max(r,Math.hypot(sx*a,sy*b,sz*c),scale*Math.hypot(a,b,c))
      r+=.035
    }else if(asset.startsWith('column-'))r=sx*1.03
    else r=Math.max(sx,sz)
    footprints.push({id,x,z,radius:rounded(r,5)})
  }
  return footprints
}

// Stones interrupt runoff. Soil can collect on the uphill side and in
// the lee of stream deposits. Accumulate it independently of later trees.
export function trapping(footprints,{origin:[ax,az],step},{h,nx,nz}){
  const pockets=new Float32Array(nx*nz)
  for(const {x,z,radius:r} of footprints){
    if(r<.26)continue
    const reach=2.1*r+.75,u=(x-ax)/step,v=(z-az)/step,w=reach/step
    const i=clamp(Math.round(u),1,nx-2),j=clamp(Math.round(v),1,nz-2),k=i+j*nx
    const dx=h[k+1]-h[k-1],dz=h[k+nx]-h[k-nx]
    const slope=Math.hypot(dx,dz)
    for(let b=Math.max(0,Math.ceil(v-w));b<nz&&b<=v+w;b++)
      for(let a=Math.max(0,Math.ceil(u-w));a<nx&&a<=u+w;a++){
        const X=(a-u)*step,Z=(b-v)*step,d=Math.hypot(X,Z)
        if(d<=r||d>=reach)continue
        const lee=slope>.09?(X*dx+Z*dz)/(slope*d):Z/d
        const band=ramp(r,r+.22,d)*(1-ramp(r+.25,reach,d))
        const trapped=band*clamp(.24+.76*lee)*clamp(r)
        const p=b*nx+a
        pockets[p]=Math.max(pockets[p],trapped)
      }
  }
  return pockets
}

// A small rock may lie wholly between metre samples. Keep the actual
// horizontal exclusion in addition to the continuous soil channels.
export function onFormation(at,rocks){
  if(!rocks?.length)return at
  const closest=nearestEdge(rocks,3)
  function read(x,z){
    const value=at(x,z)
    if(!value)return
    const hit=closest(x,z)
    if(hit?.distance<=0)return {...value,bedrock:1,soilDepth:0,fertility:0}
    return value
  }
  read.nearest=closest
  return read
}
