import {layoutFor,hasLayout,treadWear} from './layout.mjs'
import assert from 'node:assert/strict'
import {forestFloor} from './forest-floor.mjs'
import {mineral} from './formation.mjs'
import {cleavage} from './fracture.mjs'
import {weatheredBed} from './jointing.mjs'
import {section} from './survey.mjs'
import {settle} from './windthrow.mjs'
import {restBranch} from './balance.mjs'
import {seatTrunk} from './grounding.mjs'
import {clusterGap} from './emergence.mjs'
import {seatFoot} from './foot.mjs'
import {refined} from '../../viewers/grove/relief.js'
import {SPECIES} from './species-registry.mjs'
import {clamp,ramp,noise,random,mix,rounded,TAU} from './math.mjs'

// Solve local relief *after* major landmarks compete for space. Keep the
// survey unchanged. A work rectangle includes enough extra samples for
// neighbour normals, footprint fitting and material masks on its perimeter.
export function embed(spec,world,kit,sites,coarse,core,context){
  const forest=spec.canopy==='fir'
  const mats=forestFloor(spec)
  const {resolution:k,relief}=spec.ground
  const {origin:[ax,az],step,width,length}=world.grid
  assert(step===1&&Number.isInteger(k)&&[2,4,8].includes(k),'Choose 2, 4 or 8 samples per metre')
  const [left,top,right,bottom]=core
  const pad=spec.understory.windthrow?4:3
  const x0=Math.max(ax,left-pad),z0=Math.max(az,top-pad),x1=Math.min(ax+width,right+pad),z1=Math.min(az+length,bottom+pad)
  const owns=(x,z)=>x>=left&&x<right&&z>=top&&z<bottom
  const nx=(x1-x0)*k+1,nz=(z1-z0)*k+1,n=nx*nz
  const h=new Float32Array(n),bank=new Float32Array(n),edge=new Float32Array(n),drift=new Float32Array(n)
  // A younger root mound can cover old stone. It must not lift or
  // reorient it. Keep the two elevations local to this work rectangle.
  const rockBed=new Float32Array(n),humus=new Float32Array(n),litter=new Float32Array(n)
  const cover=new Uint8Array(n*3)
  const meta={origin:[x0,z0],step:1/k,nx,nz,triangles:'00-11',
    channels:['litter and soil accumulation','worn ground','exposed material']}
  const ground=refined(coarse,meta,h),foundation=refined(coarse,meta,rockBed)
  const obs=sites.filter(p=>{
    const f=kit.registry[p.asset],t=p.asset.split('-')[0]
    return p.x>ax&&p.x<ax+width&&p.z>az&&p.z<az+length&&
      (f?.canopy||t==='maple'||SPECIES[t]?.layer==='tree'||t==='column'||t==='stump'||t==='rock'&&p.scale[0]>.19)
  })
  // Trapped humus and a mound at each foot. A mineral obstruction has a
  // downstream shelter, a shallower upstream wedge and a scoured outer ring.
  let roots=0,stones=0
  for(const p of obs){
    const type=p.asset.split('-')[0],alive=kit.registry[p.asset].canopy||type==='maple'||SPECIES[type]?.layer==='tree'||type==='stump'
    const r=p.scale[0]*(kit.registry[p.asset].radius||(alive?.44:.89))
    const range=r*(alive?4.7:2.8)
    if(owns(p.x,p.z)){if(alive)roots++;else stones++}
    const a=spec.seed+p.x*11-p.z*3
    for(let j=Math.max(0,Math.floor((p.z-range-z0)*k));j<nz&&j<=(p.z+range-z0)*k;j++){
      for(let i=Math.max(0,Math.floor((p.x-range-x0)*k));i<nx&&i<=(p.x+range-x0)*k;i++){
        const x=x0+i/k-p.x,z=z0+j/k-p.z
        const d=Math.hypot(x,z)/r
        if(d>range/r)continue
        const theta=Math.atan2(z,x),idx=j*nx+i
        const lobe=.73+.22*Math.cos(theta*5+a+.74*d)+.13*Math.sin(theta*8-a)
        const lee=Math.exp(-((x/r*.89)**2+(z/r-1)**2*.52))
        const base=alive?(1-ramp(.31,3.8,d))*lobe:(.52*lee+.52*(1-ramp(.52,1.56,d)))
        const scour=Math.exp(-((d-(alive?3.3:1.55))**2)*6)
        if(alive){
          humus[idx]+=r*(.48*base-.86*.093*scour*lobe)
          litter[idx]=Math.max(litter[idx],clamp(base*1.57+.4*lee))
        }else{
          bank[idx]+=r*.175*base
          edge[idx]+=r*.086*scour*(1-lee)
          drift[idx]=Math.max(drift[idx],clamp(base*1.47+.4*lee))
        }
      }
    }
  }
  let max=0,min=0,sum=0,center=0,samples=0
  const layout=hasLayout(world)?layoutFor(world):null
  const weathering=clamp(spec.ground.weathering??0)
  const joints=!spec.ground.locked&&cleavage(world,spec.strata)
  const fracture=spec.ground.jointing&&!spec.ground.locked?weatheredBed(spec.seed,spec.ground.jointing):null
  for(let j=0;j<nz;j++){
    const z=z0+j/k,row=section(world,z)
    const wander=.19*(noise(z*.39,1,spec.seed)-.5)+.48*(noise(z*.17,4,3)-.5)
    const half=(.68+.34*noise(z*.47,-15,38))*(1-weathering*(.11+.28*noise(z*.19,16,527)))
    const meander=weathering*.67*(noise(z*.21,36,791)-.5)
    const hollow=weathering*(noise(z*.29,8,207)-.56)
    for(let i=0;i<nx;i++){
      const x=x0+i/k,o=j*nx+i,original=coarse(x,z),y=original-row.stage
      const fade=ramp(1,3,Math.min(x-ax,z-az,ax+width-x,az+length-z))
      const macro=noise(x*.337,z*.299,spec.seed+137)-.5
      const crease=noise(x*.86+2.42*macro,z*1.14,792)-.5
      const fine=noise(x*2.7,z*2.61,spec.seed+14)-.5
      const grain=noise(x*4.38,z*4.47,1101)-.5
      const d=Math.abs(x-row.path-wander-meander+.15*fine)
      const ribs=weathering*(.23*crease+.086*grain-.15*fine)
      let print=1-ramp(half*.29,half*1.49,d+ribs)
      let verge=1-ramp(.42,1.64-weathering*.31,d+.64*ribs)
      const route=layout?.nearest(x,z,true)
      if(route){
        const tread=treadWear(route,macro,crease,fine,grain)
        print=Math.max(print,tread.wear)
        verge=Math.max(verge,tread.verge)
      }
      const water=ramp(-.19,.18,y)
      const shore=(1-ramp(.29,1.21,y))
      const waves=noise(x*1.72+.44*crease,z*.54+macro,811)-.5
      const terrain=(.56*macro+.241*crease+.086*fine+.027*grain)*relief
      const silt=waves*.122+.06*crease+.038*fine+.027*grain+.073*macro
      const bankShape=clamp(bank[o]-.86*edge[o],-.092,.36)
      const wash=weathering*verge>0?.019*Math.sin(z*6.28+.58*x+1.23*crease)*ramp(.42,-.33,macro):0
      const path=(.039*macro-.041*print+.033*crease+.025*fine+.01*grain)+
        .215*hollow+weathering*(.063*macro-.026*print+.045*crease+wash)
      let cut=0
      if((fracture||joints&&y>(spec.strata.above??24))&&y>.42&&verge<1){
        const grade=Math.hypot(coarse(x+.5,z)-coarse(x-.5,z),coarse(x,z+.5)-coarse(x,z-.5))
        if(fracture)cut=fracture(x,z,y,grade,macro,grain)*(1-verge)
        if(joints){
          const stone=joints(x,z,original,grade,row.stage)
          if(stone)cut+=stone.offset*(1-verge)*(1-.91*drift[o])
        }
      }
      const substrate=mix(mix(terrain,silt,shore),path,verge)+cut
      // Preserve every triangle under a graded street through the final
      // terrain pass. Wheel wear remains visible in the material channels.
      const deck=spec.settlementReport&&layout?.deckHit?.({x,z,radius:Math.SQRT2/k})
      const street=deck?0:route&&spec.settlementReport?ramp(Math.SQRT2/k,Math.max(1,route.path.shoulder),route.edge):1
      const weight=spec.ground.locked?0:street*fade*(1-(layout?.cover(x,z,1/k).level??0))*(.41+.59*water)*(.38+.62*ramp(-.015,.145,Math.abs(y)))
      rockBed[o]=original+(substrate+bankShape*(1-.89*print))*weight
      // Thin the younger mantle on the exposed core of an outcrop.
      const surface=clamp(bankShape+humus[o]*(1-.86*drift[o]),-.092,.36)
      const offset=(substrate+surface*(1-.89*print))*weight
      h[o]=original+offset
      drift[o]=Math.max(drift[o],litter[o])
      if(x>=left&&z>=top&&(x<right||x===ax+width)&&(z<bottom||z===az+length)){
        samples++
        max=Math.max(max,offset);min=Math.min(min,offset);sum+=Math.abs(offset)
        if(Math.abs(x-row.path)<.35||route&&route.edge+route.path.width/2<.35)center=Math.max(center,Math.abs(offset))
      }
      const decay=context?.at(x,z,3)??0,wet=context?.at(x,z,0)??.5
      // The material at distance inherits the same colonies as the live
      // cover. Ground colours still carry the mat when small leaves fade.
      const mat=mats&&y>.16?mats(x,z,wet,context?.at(x,z,2)??0,decay)*ramp(.16,.71,y):0
      cover[o*3]=255*clamp((drift[o]+.19*crease+.13*fine+.42*decay+.22*(wet-.44)+mat*.54)*(1-.9*print)*fade)
      const puddle=weathering*ramp(.13,.41,crease+.49*macro+.27*grain)
      cover[o*3+1]=255*clamp((1-.49*puddle)*print*fade)
      cover[o*3+2]=255*clamp((.36-.61*macro+.62*crease+.42*fine+ .22*waves-.42*drift[o]-.26*decay-.22*(wet-.49)-.33*mat*(1-print))*fade)
    }
  }
  meta.contact={roots,stones,samples,min,max,sum,centralPathMax:center,caught:0}
  // Creases collect needles. Finer debris breaks the contact edge of the
  // larger stones. Stable parent IDs mean a moved rock carries its own drift.
  const scatter=[]
  const gravel=spec.understory.rock?.filter(i=>i<6)
  const evergreen=spec.understory.litter?.filter(i=>i<9)
  for(const p of obs){
    const entry=kit.registry[p.asset],t=p.asset.split('-')[0],wood=entry.canopy||t==='maple'||SPECIES[t]?.layer==='tree'||t==='stump'
    const r=p.scale[0]*(entry.radius||(wood?.41:.87))
    if(r<.127)continue
    const total=Math.ceil((wood?32:17)*Math.min(1.46,r**.46))
    const bearing=random('stream',spec.seed,p.id)(0,TAU)
    // Debris from a cooling front fans downhill and collects under ledges.
    // Use the survey so neighbouring placement pages agree at their edge.
    const avalanche=spec.ground?.jointing&&p.asset.startsWith('column')
    const down=avalanche?Math.atan2(coarse(p.x,p.z-.5)-coarse(p.x,p.z+.5),
      coarse(p.x-.5,p.z)-coarse(p.x+.5,p.z)):Math.PI*.5
    for(let j=0;j<total;j++){
      const id='catch/'+p.id+'/'+j,f=random(spec.seed,id)
      const a=wood?bearing+TAU*(j%3)/3+f(-.73,.73):down+f(-1.34,1.34)
      const d=r*(wood?f(1,3.04):f(.78,1.82))
      const x=p.x+d*Math.cos(a),z=p.z+d*Math.sin(a)
      if(x<=ax||x>=ax+width||z<=az||z>=az+length||x<x0||x>x1||z<z0||z>z1)continue
      const row=section(world,z)
      if(Math.abs(x-row.path)<.66||layout&&(!layout.cover(x,z).floor||layout.nearest(x,z,true)?.edge<0)||ground(x,z)-row.stage<-.11)continue
      const kind=wood&&forest&&f()<.52?'litter':wood&&f()<.43?'tuft':'rock'
      const ids=kind==='rock'&&gravel?.length?gravel:
        kind==='litter'&&spec.understory.maple&&!p.asset.startsWith('maple-')?evergreen:spec.understory[kind]
      if(!ids?.length)continue
      const fractured=avalanche&&j%6===0&&r>.47
      const slab=fractured?spec.understory.rock?.filter(i=>i>=6):null
      const pool=slab?.length?slab:ids
      const asset=kind+'-'+pool[Math.floor(pool.length*f())]
      const s=fractured?f(.18,.37)*Math.min(r,1.2):
        kind==='litter'?f(.49,1.08):kind==='tuft'?f(.29,.83):f(.025,.121)*Math.min(r*3.1,1.5)
      if(owns(x,z))meta.contact.caught++
      scatter.push({id,x,z,y:coarse(x,z),asset,scale:[s,s*f(.76,1.12),s],tilt:[0,0],tone:f(.61,1.05),yaw:a+f(-.49,.62),range:kind==='rock'?clamp(.17+1.35*s):.8})
    }
  }
  function seat(p,established=false){
    const floor=established&&mineral(p)?foundation:ground
    if(kit.registry[p.asset].bole)return settle(p,kit.registry[p.asset].bole,ground)
    const {x,z,scale:[s]}=p
    const type=p.asset.split('-')[0],g=floor(x,z)
    // A trunk follows the final, fitted ground. A transient difference between
    // raw and rounded candidate coordinates must not move a retained tree.
    const sp=SPECIES[type]
    const offset=kit.registry[p.asset].canopy||type==='maple'||sp?.layer==='tree'?0:p.y-coarse(x,z)
    const at=(u,v)=>floor(x+u,z+v)
    const shed=type==='litter'&&Number(p.asset.slice(7))>=9
    const stride=shed?.072:clamp(s*.44,.0625,.78)
    const delta=at(stride,0)-at(-stride,0)
    const dx=Math.atan2(delta,2*stride)
    const dz=Math.atan2(at(0,stride)-at(0,-stride),Math.hypot(2*stride,delta))
    if(type==='rock'||type==='litter'){
      const w=type==='rock'?(p.id.startsWith('scree/')?.71:.82):.95
      p.tilt=[-dz*w+p.tilt[0]*(1-w),dx*w+p.tilt[1]*(1-w)]
    }else if(type==='sorrel'){
      // A low clonal mat leans with the bank while tall stems grow upward.
      p.tilt=[-dz*.88,dx*.88]
    }else if(type==='column'||type==='stump'){
      const a=type==='column'?.33:.79
      p.tilt=[-dz*a,dx*a]
    }else if(['tuft','glass','fern','salal','maple','willow'].includes(type)||(sp&&sp.layer!=='epiphyte')){
      const w=sp?.archetype==='bryophyte'?.85:.37
      p.tilt=[-dz*w,dx*w]
    }
    const entry=kit.registry[p.asset]
    if(entry.twig){
      // A locally planar floor usually needs only a vertical correction.
      // Reserve the two-axis search for flood debris and uneven landings.
      const pose=restBranch(p,entry.twig,ground)
      p.tilt=pose.tilt
      p.yaw=pose.yaw
      p.y=rounded(pose.y,5)
      return p
    }
    const root=entry.canopy
    const sink=type==='rock'?Math.min(s*.101,.029):type==='litter'?.002:
      root?.031:sp?(sp.layer==='tree'?.026:sp.layer==='shrub'?.018:sp.archetype==='fern'?.014:.008)*s:
      ({maple:.026,willow:.012,column:.095,stump:.062,glass:.019,fern:.017,salal:.023,tuft:.007,flower:.008,sorrel:.011}[type]||0)*s
    p.y=rounded(shed?g-.00131*p.scale[1]:g+offset-sink,5)
    if(entry.baseEdges)p.y=rounded(seatTrunk(p,entry.baseEdges,meta,ground),5)
    const foot=entry.foot
    if(foot&&(s>=.165||type!=='rock')){
      const extra=seatFoot(p,foot,floor)
      if(extra)p.y=rounded(p.y-extra,5)
    }
    if(entry.cluster){
      const extra=clusterGap(entry.cluster,p,meta,ground)+.002
      if(extra>0)p.y=rounded(p.y-extra,5)
    }
    return p
  }
  return {ground,foundation,meta,h,rockBed,cover,seat,scatter}
}
