// Optional landscape geology in metres, before roads, climate and growth.
// Inclined beds break at joints. Drainage exploits the weaker faces, and
// loose material can settle on the shelves below them. This is a relief
// model, not a reconstruction of a particular mountain or a fluid solver.
import assert from 'node:assert/strict'
import {noise,ramp,clamp} from './math.mjs'
import {drainage} from './ecology.mjs'
import {incise,incisionControls} from './incision.mjs'
import {settle} from './talus.mjs'

const degrees=Math.PI/180
const bytes=h=>Buffer.from(h.buffer,h.byteOffset,h.byteLength)
import {sha} from './files.mjs'
export function strata(world,base,profile){
  const {h:src,nx,nz,rows}=base
  const {seed,grid:{origin:[x0,z0],step},edits=[],trail}=world
  const {strength=.85,above=24,strike=18,dip=19,spacing=8.4,cycles=3}=profile
  const cutProfile=profile.incision===undefined?null:incisionControls(profile.incision)
  assert(step===1&&src.length===nx*nz&&rows.length===nz)
  assert([strength,above,strike,dip,spacing].every(Number.isFinite)&&strength>=0&&strength<=3&&above>=3&&Math.abs(dip)<=65&&spacing>=3&&spacing<=65)
  assert(Number.isInteger(cycles)&&cycles>=0&&cycles<=12)
  const s=Math.sin(strike*degrees),c=Math.cos(strike*degrees),d=Math.tan(dip*degrees)
  const h=new Float32Array(src),w=new Float32Array(h.length)
  const {flow}=drainage(src,nx,nz)
  let changed=0,peak=0,deepest=0,total2=0
  for(let j=1;j<nz-1;j++){
    const {stage,path}=rows[j],z=z0+j
    for(let i=1;i<nx-1;i++){
      const k=j*nx+i,x=x0+i,y=src[k],dy=y-stage
      if(dy<=above||!strength)continue
      const u=Math.min(i,nx-1-i,5),v=Math.min(j,nz-1-j,5)
      const dx=(src[k+u]-src[k-u])/(2*u),dz=(src[k+v*nx]-src[k-v*nx])/(2*v)
      const slope=Math.hypot(dx,dz)
      let weight=ramp(above,above+27,dy)*ramp(.18,.83,slope)*ramp(0,4,Math.min(u,v))
      if(trail?.enabled!==false&&trail)weight*=ramp(2,10,Math.abs(x-path)-trail.width/2)
      if(!weight)continue
      for(const e of edits)weight*=ramp(e.radius,e.radius+7,Math.hypot(x-e.x,z-e.z))
      if(!weight)continue
      w[k]=weight
      // Continuous in global coordinates. Two fracture families cut across
      // the same strata at different angles and at different spatial scales.
      const a=c*x+s*z,b=c*z-s*x
      const field=(i,j,p)=>2*noise(i,j,seed+p)-1
      const twist=field(a/58,b/78,271)*7.8+field(a/21,b/29,291)*1.9
      const plane=y+d*b+twist
      const seam=plane/spacing+.06*field(x/5,z/7,357)
      const phase=seam-Math.floor(seam)
      const face=(ramp(.29,.64,phase)-phase)*spacing
      const u1=a+.22*y+.35*twist,v1=b+.31*a+.12*y
      const large=field(u1/23,v1/40,764),small=field(u1/11,v1/26,488)
      const joint=1-Math.abs(large+.31*small)
      const corrugation=field((u1+.24*v1)/4.3,v1/12,690)
      const flutes=field(v1/6.2,(u1-1.6*v1)/9,375)
      const cap=clamp(1.41-.45*slope,.66,1.08)
      const buttress=8.3*(joint-.61)+2.75*small+1.24*corrugation+.66*flutes
      const cut=ramp(1.52,5.63,Math.log(flow[k]))*(1.6+1.8*ramp(.28,1.6,slope))
      const displacement=cap*(buttress+.67*face+.41*field(x/2.2,z/2.2,438)-cut)
      h[k]=y+weight*strength*clamp(displacement,-.56*dy,.56*dy)
      h[k]=Math.max(h[k],stage+above)
    }
  }
  const incision=cutProfile?.depth&&strength?incise(world,base,h,w,cutProfile,{above,c,s,dip}):null
  // Mobilise a small part of over-steep deposits. Double buffering keeps
  // redistribution independent of traversal direction. No sediment enters
  // an authored, dry guard cell or a protected lowland from a neighbour.
  const delta=new Float32Array(h.length)
  let transported=0
  for(let n=0;n<cycles;n++){
    delta.fill(0)
    for(let k=nx+1;k<h.length-nx-1;k++){
      if(!w[k])continue
      const stable=.76+.62*ramp(.18,.79,noise((x0+k%nx)/9,(z0+Math.floor(k/nx))/9,seed+941))
      for(const off of [1,-1,nx,-nx]){
        if(!w[k+off])continue
        const excess=h[k]-h[k+off]-stable
        if(excess<=0)continue
        const move=.061*excess*Math.min(w[k],w[k+off])
        delta[k]-=move;delta[k+off]+=move
        transported+=move
      }
    }
    for(let k=0;k<h.length;k++)if(delta[k])h[k]+=delta[k]
  }
  const talus=profile.talus===undefined?null:settle(world,base,h,profile)
  for(let k=0;k<h.length;k++){
    const m=h[k]-src[k]
    if(!m)continue
    assert(Number.isFinite(m)&&(w[k]||talus?.mask[k]))
    changed++;total2+=m*m
    peak=Math.max(peak,m);deepest=Math.min(deepest,m)
  }
  const report={parent:sha(bytes(src)),result:sha(bytes(h)),changed,peak,deepest,
    rms:Math.sqrt(total2/Math.max(1,changed)),transported}
  if(incision)report.incision=incision
  if(talus)report.talus=talus.report
  return {h,geology:report}
}
