// Reusable AAA procedural botanical archetypes for multi-biome worlds.
// One declarative species registry (species-registry.mjs) drives 10 universal
// morphological archetypes covering temperate, boreal, alpine, arid, tropical,
// wetland, savanna, chaparral, and volcanic/alien biomes:
//   conifer, broadleaf-tree, palm-rosette-tree, shrub, fern, forb,
//   graminoid, succulent, fungi, bryophyte.
//
// Structural craft contract (enforced by macro-inspect.mjs & tests):
//   - Wood-to-wood joins use shoot-junction.mjs socket() raycasts, swollen
//     compression-flanged collars, and comb() parent-normal blending.
//   - Bark UVs use circumference-matched taperUV scaling inside a 512px strip
//     so bark grain flows seamlessly from trunk into branch without scale jumps.
//   - Every leaf, blossom, berry, and flower connects via a real 3D petiole,
//     pedicel, or scape back to its stem/rhizome (zero floating organs).
//   - Every model records tags.inspect close-up cameras and tags.junctions.
import assert from 'node:assert/strict'
import {Model,spray} from './mesh.mjs'
import {socket,junctionStats} from './shoot-junction.mjs'
import {LeafSpace} from './leaf-space.mjs'
import {SPECIES} from './species-registry.mjs'
import {sculptFlower,sculptAggregateBerry,sculptTrifoliateLeaf} from './organ-mesh.mjs'
import {clamp,mix,ramp,point,plus,scale,polar,walkPath,UP,TAU,random,white,still} from './math.mjs'

// Atlas UV rect helpers for 4x2 packed sheets (pnw-leaves.cutout.png, pnw-forbs.cutout.png)
const PAD=.004
export function slotRect(slot,anchor=.5,end=1){
  const col=slot%4,row=Math.floor(slot/4)
  return [col*.25+PAD,row*.5+PAD,(col+1)*.25-PAD,(row+1)*.5-PAD,anchor,end]
}
export function halfSlotRect(slot,top=true,anchor=.5,end=1){
  const col=slot%4,row=Math.floor(slot/4)
  const vLo=row*.5+(top?PAD:.25+PAD)
  const vHi=row*.5+(top?.25-PAD:.5-PAD)
  return [col*.25+PAD,vLo,(col+1)*.25-PAD,vHi,anchor,end]
}
export function quarterSlotRect(slot,top=true,left=true,anchor=.5,end=1){
  const col=slot%4,row=Math.floor(slot/4)
  const uLo=col*.25+(left?PAD:.125+PAD)
  const uHi=col*.25+(left?.125-PAD:.25-PAD)
  const vLo=row*.5+(top?PAD:.25+PAD)
  const vHi=row*.5+(top?.25-PAD:.5-PAD)
  return [uLo,vLo,uHi,vHi,anchor,end]
}

// Blend vertex normals & collar lip gently out of parent wood (adapted from
// shoot-junction.mjs comb()) so trunk-to-branch shading transitions seamlessly.
function combCollar(part,start,first,parent,radius,extraRings){
  const adjustments=[]
  const q=point(),n=point()
  let row=0,prior=part.uv[2*start+1]
  for(let i=start;i<part.count;i++){
    const v=part.uv[2*i+1]
    if(v!==prior){prior=v;if(++row>extraRings)break}
    q.fromArray(part.p,3*i)
    const plane=parent.plane(q)
    if(plane.signed>radius*1.35)continue
    n.fromArray(part.n,3*i)
    const facing=n.dot(plane.normal)
    const influence=ramp(-.85,-.10,facing)*(1-ramp(-.15,1.35,plane.signed/radius))
    if(!influence)continue
    const weight=influence*(row?.76:.90)
    const pos=q.clone(),original=n.clone()
    n.lerp(plane.normal,weight).normalize()
    if(row>0){
      const offset=radius*.21*influence*(1-ramp(.52,1.3,plane.distance/radius))
      q.addScaledVector(n,offset)
    }
    adjustments.push({i,original,pos,shade:n.clone(),next:q.clone()})
  }
  if(!adjustments.length)return
  const stop=adjustments.at(-1).i
  const a=point(),b=point(),c=point(),d=point()
  function continuous(){
    for(let i=first;i<part.i.length;i+=3){
      const x=part.i[i],y=part.i[i+1],z=part.i[i+2]
      if(Math.min(x,y,z)>stop)continue
      a.fromArray(part.p,x*3)
      b.fromArray(part.p,y*3).sub(a)
      c.fromArray(part.p,z*3).sub(a)
      const face=b.cross(c).normalize()
      const light=d.fromArray(part.n,x*3).add(a.fromArray(part.n,y*3)).add(c.fromArray(part.n,z*3))
      if(face.dot(light)<.32)return false
    }
    return true
  }
  for(const f of [1,.82,.60,.38,0]){
    for(const {i,original,pos,shade,next} of adjustments){
      n.copy(original).lerp(shade,f).normalize().toArray(part.n,3*i)
      q.copy(pos).lerp(next,f).toArray(part.p,3*i)
    }
    if(continuous())break
  }
}

// Parallel-transported woody tube mapped strictly inside one 512x1024 bark strip
// with circumference-matched taperUV so bark grain flows continuously across forks.
function barkTube(m,path,radii,sides,strip,opt={}){
  const segs=path.length-1
  const uLo=strip*.25+.008,uSpan=.234
  const colorFn=typeof opt.color==='function'?opt.color:()=>opt.color??white
  const windFn=opt.wind??(()=>still)
  // Strip pixel aspect is 512w x 1024h -> 1 vertical tile equals ~2x circumference
  const aspect=opt.aspect??2.0
  // Fit after socket collars have inserted their extra rings. A straight
  // or well-spaced stem needs no per-vertex adjustment.
  const move=opt.fitRings?.(path,radii)??opt.move
  let axis,prevTangent,vRun=opt.vStart??0
  for(let i=0;i<=segs;i++){
    const p=path[i],t=i/segs
    if(i){
      const segLen=p.distanceTo(path[i-1])
      const rGeom=Math.sqrt(Math.max(1e-6,radii[i]*radii[i-1]))
      const circum=TAU*rGeom
      // Circumference-matched taperUV: keeps bark grain 1:1 from trunk into branch!
      const vTile=opt.tile??clamp(circum*aspect,.16,2.8)
      vRun+=segLen/vTile
    }
    const before=Math.max(0,i-1),after=Math.min(segs,i+1)
    const tangent=path[after].clone().sub(path[before])
    const len=Math.max(1e-5,tangent.length())
    const slope=(radii[before]-radii[after])/len
    tangent.normalize()
    if(!axis)axis=Math.abs(tangent.y)>.92?point(1,0,0):UP.clone()
    else{
      const cross=point().crossVectors(prevTangent,tangent)
      const sinA=cross.length()
      if(sinA>1e-6)axis.applyAxisAngle(cross.divideScalar(sinA),Math.atan2(sinA,clamp(prevTangent.dot(tangent),-1,1)))
    }
    axis.addScaledVector(tangent,-axis.dot(tangent)).normalize()
    prevTangent=tangent.clone()
    const other=point().crossVectors(tangent,axis)
    const col=colorFn(t,p,i),w=windFn(t,p,i)
    if(opt.pointed&&i===segs){
      const prev=m.count-sides-1
      const tip=m.vertex(p,tangent,uLo+uSpan*.5,-vRun,col,w)
      for(let k=0;k<sides;k++)m.i.push(prev+k,prev+k+1,tip)
      continue
    }
    for(let k=0;k<=sides;k++){
      const a=(k%sides)/sides*TAU
      const dir=axis.clone().multiplyScalar(Math.cos(a)).addScaledVector(other,Math.sin(a))
      const flute=opt.flute?opt.flute(t,dir,a,i):1
      const q=plus(p,dir,radii[i]*flute)
      if(move)move(q,p,i,t)
      const n=plus(dir,tangent,slope).normalize()
      const sh=opt.shade?opt.shade(q,dir,t):1
      m.vertex(q,n,uLo+uSpan*(k/sides),-vRun,scale(col,sh),w)
      if(i&&k){
        const b=m.count-1
        m.quad(b-sides-2,b-sides-1,b,b-1)
      }
    }
  }
  if(opt.cap&&!opt.pointed){
    const last=m.count-sides-1
    const normal=path[segs].clone().sub(path[segs-1]).normalize()
    const base=m.count
    const uC=uLo+uSpan*.5,vC=-vRun
    let c0=0,c1=0,c2=0
    const w0=[m.wind[last*4]/255,m.wind[last*4+1]/255,m.wind[last*4+2]/255,m.wind[last*4+3]/255]
    for(let j=0;j<sides;j++){
      const a=TAU*j/sides,k=last+j
      const c=[m.c[k*4]/255,m.c[k*4+1]/255,m.c[k*4+2]/255]
      c0+=c[0]/sides;c1+=c[1]/sides;c2+=c[2]/sides
      const w=[m.wind[k*4]/255,m.wind[k*4+1]/255,m.wind[k*4+2]/255,m.wind[k*4+3]/255]
      m.vertex(point().fromArray(m.p,3*k),normal,uC+.08*Math.cos(a),vC+.08*Math.sin(a),c,w)
    }
    const hub=m.vertex(plus(path[segs],normal,Math.max(.0006,radii[segs]*.35)),normal,uC,vC,[c0,c1,c2],w0)
    for(let j=0;j<sides;j++)m.i.push(hub,base+j,base+((j+1)%sides))
  }
}

// Collared wood stem builder: embeds branch origin inside parent socket(),
// inserts swollen compression-flanged collar rings, blends normals with
// combCollar(), and records verified junctionStats!
function growWoodStem(part,path,radii,sides,strip,opt={},join={}){
  const {parent=null,report=null,detail=false,support=false}=join
  const first=part.i.length,start=part.count
  if(!parent){
    barkTube(part,path,radii,sides,strip,opt)
  }else{
    const origin=path[0],distance=path[1].distanceTo(origin)
    const axis=path[1].clone().sub(origin).normalize()
    const {room,exit,inside}=parent(origin,axis)
    if(report)report.shoots++
    if(!inside||room<1e-5){
      if(report)report.unverified++
      barkTube(part,path,radii,sides,strip,opt)
    }else{
      const r0=radii[0],r1=radii[1]
      const indices=[0],radii0=[Math.min(room*.78,r0*.94)],accent=[0]
      if(report&&r0>room)report.oldOverhangs++
      const neck=Math.min(exit,room+1.85*r0,.62*distance)
      if(detail&&distance>r0*2.0){
        const collars=r0<.006
          ?[[neck+.50*r0,.16]]
          :[[.65*neck,.22],[neck+.62*r0,.24],[neck+2.4*r0,.05]]
        for(const [d,bulge] of collars){
          if(d<indices.at(-1)*distance+r0*.42||d>distance-r0*.55)continue
          const t=d/distance
          indices.push(t)
          radii0.push(mix(r0,r1,t)*(1+bulge))
          accent.push(bulge)
        }
      }
      const extra=indices.length-1
      if(report){
        if(extra)report.collars++
        report.addedRings+=extra
      }
      const points=[...indices.map(t=>origin.clone().lerp(path[1],t)),...path.slice(1)]
      const allRadii=[...radii0,...radii.slice(1)]
      const weight=k=>(k<=extra?indices[k]:k-extra)/(path.length-1)
      const curve={
        ...opt,
        wind:opt.wind&&((_,p,k)=>opt.wind(weight(k),p,Math.max(0,k-extra))),
        color:typeof opt.color==='function'?((_,p,k)=>opt.color(weight(k),p,Math.max(0,k-extra))):opt.color,
        flute:(t,dir,a,k)=>{
          const f=opt.flute?opt.flute(weight(k),dir,a,Math.max(0,k-extra)):1
          // Compression-side downward collar swell (natural branch bark ridge!)
          const bulge=accent[k]??0
          return k===0?1:f*(1+bulge*(dir.y<0?.42:.12))
        }
      }
      barkTube(part,points,allRadii,sides,strip,curve)
      if(extra)combCollar(part,start,first,parent,r0,extra)
      let inset=room
      for(let j=start;j<part.count&&part.uv[2*j+1]===part.uv[2*start+1];j++)
        inset=Math.min(inset,room-origin.distanceTo(point().fromArray(part.p,3*j)))
      if(report&&inset>0)report.smallestInset=Math.min(report.smallestInset??Infinity,inset)
    }
  }
  return support?socket(part,first,part.i.length):null
}

// Compute a clean 4-channel hierarchical wind tuple pinned strictly to 0 at root.
function windTuple(profile,hNorm,branchNorm,flutterNorm,phase){
  const rootPin=ramp(.02,.14,hNorm)
  return [
    clamp(profile.stem*Math.pow(hNorm,1.55)*rootPin),
    clamp(profile.branch*branchNorm*ramp(.04,.22,hNorm)),
    clamp(profile.flutter*flutterNorm*ramp(.04,.18,hNorm+branchNorm)),
    clamp(phase)
  ]
}

// Build a clean orthonormal spray frame from a growth direction and desired up hint.
function sprayFrame(dir,upHint=UP){
  const along=dir.clone().normalize()
  let across=point().crossVectors(along,upHint)
  if(across.lengthSq()<1e-5)across=point().crossVectors(along,point(1,0,0))
  across.normalize()
  const normal=point().crossVectors(across,along).normalize()
  if(normal.y<0){normal.negate();across.negate()}
  return {along,across,normal}
}

// Emit a short 3D woody/herbaceous stalk (petiole or pedicel) connecting an organ
// cleanly to its parent branch/crown so zero leaves/blossoms/berries float!
function emitStalk(wood,from,to,r0,r1,strip,color,wFrom,wTo){
  const d=to.clone().sub(from)
  const root=d.lengthSq()>1e-9?plus(from,d.normalize(),-Math.min(.0015,r0*.75)):from
  barkTube(wood,[root,to],[r0,r1],3,strip,{
    tile:.12,color,wind:t=>t===0?wFrom:wTo
  })
}

function emitCurvedPedicel(wood,p0,p1,p2,r0,r1,strip,color,w){
  const pts=[]
  const rads=[]
  for(let i=0;i<=4;i++){
    const t=i/4,mt=1-t
    pts.push(point(
      mt*mt*p0.x+2*mt*t*p1.x+t*t*p2.x,
      mt*mt*p0.y+2*mt*t*p1.y+t*t*p2.y,
      mt*mt*p0.z+2*mt*t*p1.z+t*t*p2.z
    ))
    rads.push(mix(r0,r1,t))
  }
  barkTube(wood,pts,rads,4,strip,{tile:.10,color,wind:()=>w})
}

// ---------------------------------------------------------------------------
// 1. CONIFERS: Western Redcedar & Western Hemlock (extensible to Spruce, Pine,
//    Cypress, Fir). Real collared trunk-bough joins, continuous bark grain,
//    organic whorl rhythm, and zero bare tip spikes.
// ---------------------------------------------------------------------------
export function growConifer(species,variant,lod=0,env=null){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const r=random('archetype',species.id,variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const leaf=model.part(species.foliageMat)
  const rect=slotRect(species.leafSlot,.5,.96)
  const {height:H,radius:R,reach,crown,rings,lean,droop,sweep=0,nodding=0}=form
  const isCedar=species.id==='cedar'
  const wProf=species.wind
  const joints=junctionStats()

  const leanAz=env?.lightAzimuth??r(0,TAU)
  const leanAmt=env?.leanBoost?lean*env.leanBoost:lean
  const leanX=Math.cos(leanAz)*leanAmt*H,leanZ=Math.sin(leanAz)*leanAmt*H

  // Fluted, buttressed trunk returning a raycast socket() for real branch collars
  const trunkSegs=lod===0?16:lod===1?10:6
  const trunkSides=lod===0?(isCedar?12:10):lod===1?7:5
  const trunkPath=[],trunkRad=[]
  const nodAz=r(0,TAU)
  for(let i=0;i<=trunkSegs;i++){
    const t=i/trunkSegs
    const y=mix(-.08,H,t)
    const sway=Math.pow(t,1.45)
    let x=leanX*sway+r(-.03,.03)*H*.06*Math.sin(t*5+variant)
    let z=leanZ*sway+r(-.03,.03)*H*.06*Math.cos(t*4+variant)
    if(nodding>0&&t>.84){
      const nt=(t-.84)/.16
      const bend=nt*nt*nodding*Math.min(.62,H*.042)
      x+=Math.cos(nodAz)*bend;z+=Math.sin(nodAz)*bend
    }
    trunkPath.push(point(x,y,z))
    const flare=i===0?1.74:i===1?1.32:i===2?1.10:1
    trunkRad.push(Math.max(.008,R*Math.pow(1-t*.95,isCedar?.86:.82)*flare))
  }
  const trunkAt=t=>{
    const f=clamp(t)*trunkSegs,i=Math.min(trunkSegs-1,Math.floor(f)),u=f-i
    return {p:trunkPath[i].clone().lerp(trunkPath[i+1],u),rad:mix(trunkRad[i],trunkRad[i+1],u)}
  }
  const trunkPhase=r(.05,.95)
  const trunkSocket=growWoodStem(wood,trunkPath,trunkRad,trunkSides,species.barkStrip,{
    pointed:true,aspect:2.0,
    flute:(t,dir,a)=>1+(isCedar?.22:.08)*Math.pow(1-t,3.0)*Math.cos(a*(isCedar?5:4)+variant*1.3),
    color:t=>[mix(.82,1,t),mix(.80,.98,t),mix(.78,.96,t)],
    wind:t=>t<=.04?still:windTuple(wProf,t,0,0,trunkPhase)
  },{support:lod<2,report:joints})

  const whorlCount=lod===0?Math.min(18,rings):lod===1?Math.max(6,Math.round(rings*.5)):Math.max(4,Math.round(rings*.3))
  const sprayRows=lod===0?2:1
  const sprayCols=lod===0?2:1
  const boughSides=lod===0?7:lod===1?4:3
  const boughSegs=lod===0?5:lod===1?3:2
  let golden=r(0,TAU)
  let sampleCollar=null,sampleSpray=null

  for(let w=0;w<whorlCount;w++){
    const wt=w/Math.max(1,whorlCount-1)
    const branches=lod===0?(wt<.72?4:3):lod===1?(wt<.65?3:2):2
    golden+=2.39996
    for(let b=0;b<branches;b++){
      // Organic vertical stagger breaks up "artificial Christmas tree" pancake tiers!
      const hT=clamp(mix(crown,.94,wt)+r(-.024,.024),crown*.9,.96)
      const {p:origin,rad:tRad}=trunkAt(hT)
      const envProfile=Math.sin(Math.pow(1-wt,.78)*Math.PI*.74)+.20*(1-wt)
      const az=golden+b*(TAU/branches)+r(-.36,.36)
      const dirX=Math.cos(az),dirZ=Math.sin(az)
      let len=reach*clamp(envProfile,.14,1.12)*r(.76,1.18)
      if(env?.boughScale)len*=env.boughScale(origin.x,origin.y,origin.z,dirX,dirZ,len)
      if(len<.24)continue
      const bPhase=r(.04,.96)

      // Start bough INSIDE trunk axis so socket() verifies interior room & blends collar cleanly!
      const bPath=[],bRad=[]
      const bR0=Math.min(tRad*.40,Math.max(.015,len*.026))
      const pitchJitter=r(-.08,.10)+wt*.14
      // Woody core ends at 84% of full reach; terminal foliage spray clothes the tip (no bare needle spikes!)
      const woodLen=len*.84
      for(let s=0;s<=boughSegs;s++){
        const u=s/boughSegs
        const dist=u*woodLen
        const sag=isCedar
          ?(-droop*Math.sin(u*Math.PI*.90)+sweep*Math.pow(u,2.3)*.75+pitchJitter*u)*woodLen*.52
          :(-droop*Math.pow(u,1.25)+(.14*(1-wt)+pitchJitter)*u)*woodLen*.48
        const q=point(origin.x+dirX*dist,Math.max(.20,origin.y+sag),origin.z+dirZ*dist)
        bPath.push(q)
        bRad.push(Math.max(.005,bR0*Math.pow(1-u*.82,.88)))
      }

      if(lod<2||w%2===0){
        growWoodStem(wood,bPath,bRad,boughSides,species.barkStrip,{
          cap:true,aspect:2.0,
          color:u=>[mix(.84,1,u),mix(.82,.98,u),mix(.78,.95,u)],
          wind:u=>windTuple(wProf,hT,u*.85,0,bPhase)
        },{parent:lod<2?trunkSocket:null,detail:lod===0,report:lod<2?joints:null})
      }

      if(!sampleCollar&&wt>.18&&wt<.36){
        const exitPt=plus(origin,point(dirX,0,dirZ),tRad)
        sampleCollar={name:'branch-collar',point:exitPt.toArray(),
          eye:plus(exitPt,point(dirX*.6-dirZ*.85,-.15,dirZ*.6+dirX*.85),Math.max(.75,tRad*3.8)).toArray(),
          width:Math.max(.6,tRad*3.2),bareWood:true}
      }

      // Layered lateral + terminal foliage sprays clothing the entire bough cleanly
      const pairs=lod===0?Math.max(2,Math.round(len*1.7)):lod===1?Math.max(2,Math.round(len*1.1)):1
      for(let k=0;k<=pairs;k++){
        const terminal=k===pairs
        const u=terminal?1:(pairs===1?.48:mix(.22,.88,k/Math.max(1,pairs-1)))
        const fi=u*boughSegs,si=Math.min(boughSegs-1,Math.floor(fi)),fu=fi-si
        const anchorPt=bPath[si].clone().lerp(bPath[si+1],fu)
        const tang=bPath[si+1].clone().sub(bPath[si]).normalize()
        const sideVec=point(-tang.z,0,tang.x).normalize()
        const sprayLen=clamp(len*(terminal?.36:lod===2?.82:lod===1?.56:.44)*(1-.26*u)*r(.86,1.16),.28,isCedar?1.90:1.62)
        const sprayWid=sprayLen*(isCedar?.82:.76)*(lod===2?1.25:1)
        const sides=terminal||lod===2?[0]:[-1,1]
        for(const sgn of sides){
          const dir=tang.clone().multiplyScalar(sgn===0?1:.62)
            .addScaledVector(sideVec,sgn*.78)
            .addScaledVector(UP,anchorPt.y<.65?.14:(isCedar?-.18+.18*u:-.12-.10*u))
            .normalize()
          const {along,across,normal}=sprayFrame(dir,UP)
          const tint=isCedar
            ?[mix(.76,1.02,wt*.5+u*.5),mix(.84,1.05,wt*.5+u*.5),mix(.72,.92,wt*.5+u*.5)]
            :[mix(.72,.96,wt*.5+u*.5),mix(.82,1.04,wt*.5+u*.5),mix(.74,.96,wt*.5+u*.5)]
          const pt=plus(anchorPt,sideVec,sgn*.004)
          spray(leaf,rect,pt,along.multiplyScalar(sprayLen),across.multiplyScalar(sprayWid),normal,tint,
            ly=>windTuple(wProf,hT,clamp(u*.85+ly*.15),ly,bPhase),
            {arc:lod===2?-sprayLen*.06:(isCedar?-sprayLen*.13:-sprayLen*.09),cup:sprayWid*.09,rows:sprayRows,cols:sprayCols,flip:sgn<0?-1:1,tipLight:.20})
          if(!sampleSpray&&terminal&&wt>.25&&wt<.45){
            sampleSpray={name:'bough-spray',point:anchorPt.toArray(),
              eye:plus(anchorPt,point(dirX*.5-dirZ*.9,.45,dirZ*.5+dirX*.9),sprayLen*1.35).toArray(),
              width:sprayLen*1.3}
          }
        }
      }
    }
  }

  // Lush tiered apex sprays clothing the upper leader cleanly (no bare stick!)
  const spireTiers=lod===0?4:lod===1?2:1
  for(let st=0;st<spireTiers;st++){
    const hT=mix(.88,.99,st/Math.max(1,spireTiers-1))
    const {p:ap}=trunkAt(hT)
    const count=lod===0?4:3
    for(let k=0;k<count;k++){
      const a=k*TAU/count+st*.9+r(-.2,.2)
      const dir=point(Math.cos(a)*.72,nodding>0?.22:.58,Math.sin(a)*.72).normalize()
      const {along,across,normal}=sprayFrame(dir,UP)
      const sl=clamp(reach*(.34-.14*(st/spireTiers)),.34,.95)
      spray(leaf,rect,plus(ap,point(Math.cos(a)*.008,0,Math.sin(a)*.008),1),
        along.multiplyScalar(sl),across.multiplyScalar(sl*.72),normal,white,
        ly=>windTuple(wProf,hT,.6,ly,trunkPhase),{arc:-sl*.09,rows:Math.max(1,sprayRows-1),cols:1})
    }
  }

  const inspect=[
    {name:'root-flare',point:[0,.22,0],eye:[R*5.5,.55,R*5.5],width:R*5,bareWood:true},
    ...(sampleCollar?[sampleCollar]:[]),
    ...(sampleSpray?[sampleSpray]:[])
  ]
  model.tags={
    species:species.id,archetype:'conifer',variant,lod,
    ...(lod<2&&joints.shoots?{junctions:joints}:{}),
    inspect,
    animation:{wind:wProf,touchRadius:0,height:H,reach}
  }
  return model
}

// ---------------------------------------------------------------------------
// 2. BROADLEAF TREES: Red Alder & universal broadleafs (Oak, Birch, Beech,
//    Acacia, Tropical Canopy). Real 3-order collared branching (trunk -> limb
//    -> secondary twig) + LeafSpace-spaced leaves with real 3D petioles!
// ---------------------------------------------------------------------------
export function growBroadleafTree(species,variant,lod=0,env=null){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const r=random('archetype',species.id,variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const leaf=model.part(species.foliageMat)
  const rect=slotRect(species.leafSlot,.5,.86)
  const {height:H,radius:R,reach,trunks=1,tiers=4,lean=.08,spread=.9,crownShape='dome'}=form
  const wProf=species.wind
  const leanAz=env?.lightAzimuth??r(0,TAU)
  const joints=junctionStats()

  const trunkSegs=lod===0?12:lod===1?7:5
  const trunkSides=lod===0?10:lod===1?6:5
  const limbSides=lod===0?7:lod===1?4:3
  const twigSides=lod===0?4:3
  const leafRows=lod===0?2:1
  const leafCols=lod===0?2:1
  let sampleCollar=null,sampleLeafJoin=null

  // Emit an organic layered cluster of leaves connected by real 3D petioles
  // rooted strictly INSIDE the twig centerline (zero floating petiole gaps!).
  function emitLeafCluster(origin,dir,hNorm,bNorm,count,leafSize,phase,twigR){
    const baseW=windTuple(wProf,hNorm,clamp(bNorm*.85),0,phase)
    for(let k=0;k<count;k++){
      const az=k*2.39996+r(-.28,.28)
      const out=dir.clone().multiplyScalar(.42)
        .add(point(Math.cos(az)*.78,r(-.14,.42),Math.sin(az)*.78)).normalize()
      const {along,across,normal}=sprayFrame(out,UP)
      const len=leafSize*r(.82,1.24),wid=len*.74
      const petLen=lod===0?len*.18:len*.12
      const attach=plus(origin,dir,-Math.min(.006,twigR*.8))
      const leafBase=plus(origin,out,petLen)
      if(lod<2){
        emitStalk(wood,attach,leafBase,.0034,.0018,3,[.38,.30,.20],baseW,baseW)
      }
      const tint=[r(.82,1.04),r(.88,1.08),r(.76,.96)]
      spray(leaf,rect,lod<2?leafBase:origin,along.multiplyScalar(len),across.multiplyScalar(wid),normal,tint,
        ly=>windTuple(wProf,hNorm,clamp(bNorm*.85+ly*.12),ly,phase),
        {arc:lod===2?-len*.06:-len*.15,cup:lod===2?0:wid*.10,rows:leafRows,cols:leafCols,flip:k%2?1:-1,tipLight:.18})
      if(!sampleLeafJoin&&lod===0&&k===0&&hNorm>.42){
        sampleLeafJoin={name:'leaf-petiole',point:leafBase.toArray(),
          eye:plus(leafBase,point(across.x*.7+normal.x*.7,across.y*.7+normal.y*.7,across.z*.7+normal.z*.7),len*2.2).toArray(),
          width:len*2.1}
      }
    }
  }

  for(let ti=0;ti<trunks;ti++){
    const subScale=ti===0?1:r(.70,.85)
    const tH=H*subScale,tR=R*subScale
    const tAz=leanAz+(ti===0?0:Math.PI*.72+r(-.5,.5))
    const tLean=lean*(ti===0?1:1.6)
    const baseOff=ti===0?point(0,0,0):point(Math.cos(tAz)*R*.9,0,Math.sin(tAz)*R*.9)
    const tPath=[],tRad=[]
    for(let i=0;i<=trunkSegs;i++){
      const t=i/trunkSegs
      const y=mix(-.06,tH,t)
      const arch=Math.pow(t,1.3)*tLean*tH
      const wobble=.07*tH*Math.sin(t*4.2+ti*2.1)
      tPath.push(point(baseOff.x+Math.cos(tAz)*arch+Math.sin(tAz)*wobble*.3,y,
        baseOff.z+Math.sin(tAz)*arch-Math.cos(tAz)*wobble*.3))
      const flare=i===0?1.45:i===1?1.16:1
      tRad.push(Math.max(.009,tR*Math.pow(1-t*.88,.85)*flare))
    }
    const trunkPhase=r(.05,.95)
    const trunkSocket=growWoodStem(wood,tPath,tRad,trunkSides,species.barkStrip,{
      pointed:true,aspect:2.0,
      color:t=>[mix(.86,1.02,t),mix(.87,1.02,t),mix(.85,1,t)],
      wind:t=>t<=.04?still:windTuple(wProf,t,0,0,trunkPhase)
    },{support:lod<2,report:joints})

    // Primary ascending limbs with real collared forks
    const limbCount=lod===0?tiers*3+2:lod===1?Math.max(5,tiers*2):Math.max(4,tiers)
    let ang=r(0,TAU)
    for(let li=0;li<limbCount;li++){
      const lt=li/Math.max(1,limbCount-1)
      const hT=mix(crownShape==='umbrella'?.56:.26,.92,lt)
      const fi=hT*trunkSegs,si=Math.min(trunkSegs-1,Math.floor(fi)),fu=fi-si
      const p0=tPath[si].clone().lerp(tPath[si+1],fu)
      const parentR=mix(tRad[si],tRad[si+1],fu)
      ang+=2.39996+r(-.24,.24)
      const dx=Math.cos(ang),dz=Math.sin(ang)
      const envW=crownShape==='umbrella'?(.75+.35*lt):(.46+.62*Math.sin(Math.pow(1-lt,.72)*Math.PI*.88))
      let len=reach*spread*envW*subScale*r(.82,1.16)
      if(env?.boughScale)len*=env.boughScale(p0.x,p0.y,p0.z,dx,dz,len)
      if(len<.30)continue
      const bPhase=r(.04,.96)
      const segs=lod===0?5:lod===1?3:2
      const bPath=[],bRad=[]
      const r0=Math.min(parentR*.48,Math.max(.014,len*.034))
      for(let s=0;s<=segs;s++){
        const u=s/segs,dist=u*len
        const rise=(crownShape==='weeping'?(.25*u-.68*u*u):(.52*u-.16*u*u))*len
        bPath.push(point(p0.x+dx*dist,Math.max(.35,p0.y+rise),p0.z+dz*dist))
        bRad.push(Math.max(.005,r0*Math.pow(1-u*.82,.88)))
      }
      let limbSock=null
      if(lod<2||li%2===0){
        limbSock=growWoodStem(wood,bPath,bRad,limbSides,species.barkStrip,{
          cap:true,aspect:2.0,
          wind:u=>windTuple(wProf,hT,u*.85,0,bPhase)
        },{parent:lod<2?trunkSocket:null,support:lod===0,detail:lod===0,report:lod<2?joints:null})
      }
      if(!sampleCollar&&ti===0&&lt>.22&&lt<.48){
        const exitPt=plus(p0,point(dx,0,dz),parentR)
        sampleCollar={name:'branch-collar',point:exitPt.toArray(),
          eye:plus(exitPt,point(dx*.55-dz*.85,-.10,dz*.55+dx*.85),Math.max(.55,parentR*4.5)).toArray(),
          width:Math.max(.45,parentR*3.8),bareWood:true}
      }

      // Order-2 secondary twigs forking off primary limbs (builds lush realistic crown!)
      const twigCount=lod===0?3:lod===1?2:1
      for(let tw=0;tw<twigCount;tw++){
        const su=twigCount===1?.78:mix(.34,.92,tw/(twigCount-1))
        const bfi=su*segs,bsi=Math.min(segs-1,Math.floor(bfi)),bfu=bfi-bsi
        const base=bPath[bsi].clone().lerp(bPath[bsi+1],bfu)
        const limbR=mix(bRad[bsi],bRad[bsi+1],bfu)
        const tang=bPath[bsi+1].clone().sub(bPath[bsi]).normalize()
        const sideSign=tw%2?1:-1
        const subAz=Math.atan2(tang.z,tang.x)+sideSign*r(.52,.98)
        const twLen=len*r(.30,.46)*(1-.25*su)
        const twPath=[
          base,
          plus(base,point(Math.cos(subAz),.36,Math.sin(subAz)).normalize(),twLen*.52),
          plus(base,point(Math.cos(subAz),.26,Math.sin(subAz)).normalize(),twLen)
        ]
        const twRad=[Math.max(.004,limbR*.55),Math.max(.003,limbR*.36),Math.max(.0022,limbR*.22)]
        if(lod<2){
          growWoodStem(wood,twPath,twRad,twigSides,species.barkStrip,{
            cap:true,aspect:2.0,
            wind:u=>windTuple(wProf,hT,clamp(su*.85+u*.15),0,bPhase)
          },{parent:lod===0?limbSock:null,detail:false,report:lod===0?joints:null})
        }
        const leafCount=lod===0?5:lod===1?3:2
        const leafSize=clamp(len*(lod===2?.46:lod===1?.32:.24),.22,.62)
        // Cluster leaves along mid-twig AND terminal twig tip so crown reads lush & layered!
        emitLeafCluster(twPath[1],twPath[2].clone().sub(twPath[0]).normalize(),hT,su*.9,Math.ceil(leafCount*.55),leafSize,bPhase,twRad[1])
        emitLeafCluster(twPath[2],twPath[2].clone().sub(twPath[1]).normalize(),hT,su,leafCount,leafSize*.94,bPhase,twRad[2])
      }
      // Terminal primary-limb leaf cluster
      const endDir=bPath.at(-1).clone().sub(bPath.at(-2)).normalize()
      emitLeafCluster(bPath.at(-1),endDir,hT,1,lod===0?6:lod===1?4:2,clamp(len*(lod===2?.50:.26),.24,.64),bPhase,bRad.at(-1))
    }
    // Full leafy crown apex dome
    emitLeafCluster(tPath.at(-1),UP,1,.92,lod===0?7:lod===1?4:3,lod===2?.54:.34,trunkPhase,tRad.at(-1))
  }

  const inspect=[
    ...(sampleCollar?[sampleCollar]:[]),
    ...(sampleLeafJoin?[sampleLeafJoin]:[]),
    {name:'crown-upper',point:[0,H*.76,0],eye:[reach*1.4,H*.92,reach*1.4],width:reach*1.9}
  ]
  model.tags={
    species:species.id,archetype:'broadleaf-tree',variant,lod,
    ...(lod<2&&joints.shoots?{junctions:joints}:{}),
    inspect,
    animation:{wind:wProf,touchRadius:0,height:H,reach}
  }
  return model
}

// ---------------------------------------------------------------------------
// 3. PALM / ROSETTE TREE: Universal generator for tropical palms, tree ferns,
//    and desert yucca / Joshua trees (ringed curving trunk + crown fronds).
// ---------------------------------------------------------------------------
export function growPalmRosetteTree(species,variant,lod=0){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const r=random('archetype',species.id,variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const leaf=model.part(species.foliageMat)
  const rect=slotRect(species.leafSlot,.5,.96)
  const {height:H,radius:R,fronds=14,frondLen=2.4,frondWidth=.68,lean=.12}=form
  const wProf=species.wind

  const segs=lod===0?14:lod===1?8:5
  const sides=lod===0?9:lod===1?6:5
  const az=r(0,TAU),phase=r(.05,.95)
  const path=[],radii=[]
  for(let i=0;i<=segs;i++){
    const t=i/segs
    const bend=Math.sin(t*Math.PI*.75)*lean*H
    path.push(point(Math.cos(az)*bend,mix(-.08,H,t),Math.sin(az)*bend))
    const bulge=i===0?1.45:i===segs?1.15:1+.05*Math.sin(i*3.1)
    radii.push(Math.max(.03,R*mix(1,.62,t)*bulge))
  }
  barkTube(wood,path,radii,sides,species.barkStrip??0,{
    cap:true,aspect:1.6,
    wind:t=>t<=.04?still:windTuple(wProf,t,0,0,phase)
  })

  const crown=path.at(-1)
  const count=lod===0?fronds:lod===1?Math.max(7,Math.round(fronds*.6)):Math.max(5,Math.round(fronds*.4))
  const rows=lod===0?5:lod===1?3:2
  for(let k=0;k<count;k++){
    const fAz=k*2.39996+r(-.18,.18)
    const tier=k/count
    const pitch=mix(1.05,-.12,tier)
    const dir=point(Math.cos(fAz)*Math.cos(pitch),Math.sin(pitch),Math.sin(fAz)*Math.cos(pitch)).normalize()
    const {along,across,normal}=sprayFrame(dir,UP)
    const len=frondLen*r(.84,1.14),wid=frondWidth*r(.88,1.12)
    const attach=plus(crown,point(Math.cos(fAz)*R*.25,-tier*.16,Math.sin(fAz)*R*.25),1)
    spray(leaf,rect,attach,along.multiplyScalar(len),across.multiplyScalar(wid),normal,white,
      ly=>windTuple(wProf,1,ly*.8,ly,phase),{arc:-len*.34,cup:wid*.14,rows,cols:lod===0?2:1})
  }
  model.tags={
    species:species.id,archetype:'palm-rosette-tree',variant,lod,
    inspect:[{name:'crownshaft',point:crown.toArray(),eye:plus(crown,point(1.4,-.3,1.4),1).toArray(),width:2.2}],
    animation:{wind:wProf,touchRadius:0,height:H,reach:frondLen}
  }
  return model
}

// Fallback 7-row traced leaflet silhouette for 2x2 photographic leaf atlases
// (used in unit tests or headless runs before traceLeafAtlas() runs on disk).
function defaultFourPanelForms(){
  const prof=[[0,.11],[.081,.27],[.29,.40],[.54,.38],[.79,.27],[.94,.12],[1,.025]]
  return [0,1,2,3].map(idx=>{
    const ox=(idx%2)*.5,oy=Math.floor(idx/2)*.5
    return prof.map(([t,hw])=>({
      t,v:oy+mix(.46,.04,t),
      samples:[-hw,0,hw].map(x=>({u:ox+.25+x*.5,x}))
    }))
  })
}

// ---------------------------------------------------------------------------
// 4. WOODY SHRUBS: Salmonberry, Red Huckleberry, Red-osier Dogwood (extensible
//    to Rhododendron, Sagebrush, Chaparral).
//    AAA thicket craft:
//    - Gnarled, sprawling woody stool with low arching sucker canes (lush
//      foliage right down to ground level — zero bare chopstick bases!)
//    - Real collared lateral woody forks via growWoodStem() + socket()
//    - True trifoliate (3-leaflet compound) photographic leaves via
//      sculptTrifoliateLeaf() + LeafSpace anti-collision when compound='trifoliate'
//    - Real 3D sculpted cupped 5-petal blossoms (sculptFlower) & real 3D
//      16-drupelet aggregate berries (sculptAggregateBerry) on 3D pedicels!
// ---------------------------------------------------------------------------
export function growWoodyShrub(species,variant,lod=0,env=null){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const r=random('archetype',species.id,variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const leaf=model.part(species.foliageMat)
  const accent=species.accentMat&&lod<2?model.part(species.accentMat):null
  const isTrifoliate=species.compound==='trifoliate'
  const leafForms=isTrifoliate?(env?.leafForms??defaultFourPanelForms()):null
  const leafRect=species.id==='huckleberry'?slotRect(3,.5,.86):slotRect(species.leafSlot,.5,.86)
  const {height:H,reach,canes,arch,blossom=0,berry=0,woodTint,airy=false,opposite=false}=form
  const wProf=species.wind
  const joints=junctionStats()
  const space=new LeafSpace()

  const caneCount=lod===0?Math.min(7,canes):lod===1?Math.max(4,Math.round(canes*.55)):Math.max(3,Math.round(canes*.38))
  const suckerCount=isTrifoliate?(lod===0?4:lod===1?2:1):0
  const caneSegs=lod===0?9:lod===1?7:5
  const caneSides=lod===0?7:lod===1?6:5
  const twigSides=lod===0?5:lod===1?4:3
  const leafRows=lod===0?2:1
  const leafCols=lod===0?2:1

  // Textured 3D organ fabric UVs inside pnw-forbs.cutout.png slot 5 (col 1, row 1 -> U .25..50, V .50..1.0)
  const PETAL_UV=[.258,.508,.368,.742]
  const GOLD_BERRY_UV=[.258,.758,.368,.870]
  const RUBY_BERRY_UV=[.258,.880,.368,.992]
  const STAMEN_UV=[.382,.758,.492,.868]
  const SEPAL_UV=[.382,.882,.492,.992]
  const dogwoodCymeRect=quarterSlotRect(5,true,false,.5,.92)

  let sampleFork=null,sampleBlossom=null,sampleBerry=null
  const stalkFn=(wPart,from,to,r0,r1,strip,col,w)=>emitStalk(wPart,from,to,r0,r1,strip,col,w,w)

  function emitFoliageOnShoot(path,radii,phase,hBase,nodes,isLateral,isSucker=false){
    const segs=path.length-1
    for(let n=0;n<nodes;n++){
      const uStart=isSucker?.12:(isLateral?.22:.14)
      const uEnd=isTrifoliate?.98:.90
      const u=mix(uStart,uEnd,n/Math.max(1,nodes-1))
      const fi=u*segs,si=Math.min(segs-1,Math.floor(fi)),fu=fi-si
      const p=path[si].clone().lerp(path[si+1],fu)
      const stemR=mix(radii[si],radii[si+1],fu)
      const tang=path[si+1].clone().sub(path[si]).normalize()
      const side=point(-tang.z,0,tang.x)
      if(side.lengthSq()<1e-5)side.set(1,0,0)
      side.normalize()
      const hNorm=clamp(hBase+u*(1-hBase))
      const baseW=windTuple(wProf,hNorm,clamp(u*.7),0,phase)
      const pairSides=isTrifoliate
        ?(n===nodes-1?[0]:(lod===0&&(isSucker||n%2===0)?[-1,1]:[(n%2)?1:-1]))
        :(opposite||lod===0?[-1,1]:[(n%2)?1:-1])

      for(const sgn of pairSides){
        if(isTrifoliate){
          // Outward, sunward-tilted trifoliate compound leaf (3 photographic leaflets!)
          const spreadDir=sgn===0
            ?tang.clone().multiplyScalar(.88).addScaledVector(UP,.16).normalize()
            :tang.clone().multiplyScalar(.34).addScaledVector(side,sgn*.88)
              .addScaledVector(UP,isSucker?.28:mix(.24,-.14,u)+r(-.12,.14)).normalize()
          const sizeScale=mix(1.22,.82,u)*(isSucker?1.12:isLateral?.96:1.04)
          const leafSize=.166*sizeScale*r(.86,1.16)*(lod===2?1.32:lod===1?1.12:1)
          const {along,across,normal}=sprayFrame(spreadDir,UP)
          const placed=lod===0
            ?space.sprout(p,{dir:along,across,face:normal,size:leafSize,curl:-.18,width:.48})
            :{dir:along,across,face:normal,size:leafSize}
          // Natural canopy interior AO shading (richer dark greens low/inside, brighter sunlit flush above!)
          const ao=mix(.74,1.06,clamp(hNorm*.75+Math.hypot(p.x,p.z)/Math.max(.4,reach)*.35))
          const tint=[ao*r(.90,1.04),ao*r(.94,1.08),ao*r(.84,.98)]
          sculptTrifoliateLeaf({
            wood,leaves:leaf,forms:leafForms,origin:p,
            dir:placed.dir,across:placed.across,face:placed.face,size:placed.size,color:tint,
            wind:baseW,r,lod,barkStrip:species.barkStrip,stalkFn
          })
        }else{
          const dir=tang.clone().multiplyScalar(.42)
            .addScaledVector(side,sgn*.84)
            .addScaledVector(UP,airy?.26:.14-u*.18).normalize()
          const {along,across,normal}=sprayFrame(dir,UP)
          const len=(airy?.085:.165)*r(.80,1.22)*(lod===2?1.45:lod===1?1.18:1)
          const wid=len*.68
          const petLen=lod===0?len*.18:len*.10
          const startPt=p.clone()
          const leafBase=plus(p,dir,petLen+stemR*.6)
          if(lod<2){
            emitStalk(wood,startPt,leafBase,Math.max(.0024,stemR*.7),.0013,3,scale(woodTint,1.15),baseW,baseW)
          }
          const tint=airy?[r(.90,1.12),r(1.02,1.18),r(.68,.84)]:[r(.84,1.06),r(.88,1.08),r(.78,.98)]
          spray(leaf,leafRect,lod<2?leafBase:startPt,along.multiplyScalar(len),across.multiplyScalar(wid),normal,tint,
            ly=>windTuple(wProf,hNorm,clamp(u*.7+ly*.15),ly,phase),
            {arc:lod===2?0:-len*.15,cup:lod===2?0:wid*.10,rows:leafRows,cols:leafCols,flip:sgn<0?-1:1,tipLight:.18})
        }
      }

      // Real 3D sculpted blossoms & aggregate berries on graceful curved Bezier pedicels!
      if(accent&&!isSucker&&n>=Math.max(1,nodes-2)&&lod<2){
        const radialOut=point(p.x,0,p.z)
        if(radialOut.lengthSq()<1e-4)radialOut.copy(side)
        else radialOut.normalize()
        if(blossom>0&&r()<blossom*(lod===0?.55:.32)){
          if(species.id==='dogwood'){
            const fDir=point(tang.x*.35+r(-.3,.3),.92,tang.z*.35+r(-.3,.3)).normalize()
            const fPos=plus(p,fDir,.042)
            emitStalk(wood,p,fPos,.0024,.0016,3,[.34,.48,.22],baseW,baseW)
            const {along,across}=sprayFrame(fDir,UP)
            const fs=.095*r(.88,1.18)
            for(let k=0;k<2;k++){
              const a=k===0?along:across,b=k===0?across:along
              const nrm=point().crossVectors(b,a).normalize()
              spray(accent,dogwoodCymeRect,plus(fPos,fDir,k*.002),a.clone().multiplyScalar(fs),b.clone().multiplyScalar(fs),nrm,white,
                ly=>windTuple(wProf,hNorm,clamp(u*.7+ly*.15),ly,phase),{arc:-fs*.06,rows:1,cols:1})
            }
            if(!sampleBlossom&&lod===0){
              sampleBlossom={name:'dogwood-cyme',point:fPos.toArray(),
                eye:plus(fPos,point(.18,.12,.22),1).toArray(),width:.24}
            }
          }else{
            // Salmonberry nodding 3D cupped 5-petal blossom arched cleanly OUTWARD clear of the cane!
            const clearDir=radialOut.clone().multiplyScalar(.82).addScaledVector(side,r(-.35,.35)).addScaledVector(UP,.32).normalize()
            const pCtrl=plus(p,clearDir,.034).addScaledVector(UP,.014)
            const nodDir=radialOut.clone().multiplyScalar(.86).addScaledVector(UP,r(-.18,.28)).normalize()
            const fPos=plus(p,clearDir,.052).addScaledVector(UP,.006)
            emitCurvedPedicel(wood,p,pCtrl,fPos,.0018,.0012,species.barkStrip,[.38,.48,.22],baseW)
            const fRad=.031*r(.90,1.14)
            sculptFlower(accent,fPos,nodDir,{
              petalCount:5,radius:fRad,cupDepth:fRad*.44,petalCurl:.26,
              petalUv:PETAL_UV,sepalUv:SEPAL_UV,stamenUv:STAMEN_UV,
              petalColor:[1,1,1],clawColor:[.72,.62,.70],tipColor:[1.08,1.04,1.06],
              sepalColor:[1,1,1],stamenColor:[1,1,1],
              wind:baseW,lod,phase:r(0,TAU)
            })
            if(!sampleBlossom&&lod===0&&isLateral){
              const viewDir=nodDir.clone().multiplyScalar(.88).addScaledVector(UP,.28).addScaledVector(side,.26).normalize()
              sampleBlossom={name:'3d-blossom',point:plus(fPos,nodDir,fRad*.28).toArray(),
                eye:plus(fPos,viewDir,.115).toArray(),width:.115}
            }
          }
        }else if(berry>0&&r()<berry*(lod===0?.52:.28)){
          // Real 3D sculpted 14-drupelet golden/ruby aggregate berry hanging cleanly on a curved Bezier pedicel!
          const clearOut=radialOut.clone().multiplyScalar(.78).addScaledVector(side,r(-.35,.35)).normalize()
          const pCtrl=plus(p,clearOut,.026).addScaledVector(UP,.008)
          const bTop=plus(p,clearOut,.040).addScaledVector(UP,-.018)
          const hangDir=point(clearOut.x*.22,-.97,clearOut.z*.22).normalize()
          emitCurvedPedicel(wood,p,pCtrl,bTop,.0016,.0011,species.barkStrip,[.38,.48,.22],baseW)
          const isRuby=species.id==='huckleberry'||r()<.42
          const bRad=(species.id==='huckleberry'?.0075:.0155)*r(.90,1.12)
          const bLen=(species.id==='huckleberry'?.010:.025)*r(.90,1.12)
          sculptAggregateBerry(accent,bTop,hangDir,{
            radius:bRad,length:bLen,drupelets:species.id==='huckleberry'?6:14,
            berryUv:isRuby?RUBY_BERRY_UV:GOLD_BERRY_UV,sepalUv:SEPAL_UV,
            baseColor:[1,1,1],tipColor:isRuby?[.86,.74,.78]:[.98,.84,.72],
            sepalColor:[1,1,1],wind:baseW,lod,phase:r(0,TAU)
          })
          if(!sampleBerry&&lod===0&&isLateral){
            const bCenter=plus(bTop,hangDir,bLen*.52)
            const viewDir=clearOut.clone().multiplyScalar(.92).addScaledVector(UP,-.22).normalize()
            sampleBerry={name:'3d-berry',point:bCenter.toArray(),
              eye:plus(bCenter,viewDir,.095).toArray(),width:.095}
          }
        }
      }
    }
  }

  // Build gnarled, slender arching canes + lush low ground-hugging suckers for Rubus thickets
  const totalCanes=caneCount+suckerCount
  for(let c=0;c<totalCanes;c++){
    const isSucker=c>=caneCount
    const isCenter=!isSucker&&isTrifoliate&&c===0
    const az=isSucker
      ?(c-caneCount)*(TAU/Math.max(1,suckerCount))+r(-.45,.45)+.35
      :c*(TAU/caneCount)+r(-.36,.36)
    const cH=isSucker?H*r(.24,.46):isCenter?H*r(.78,.94):H*r(.68,1.12)
    const cR=isSucker?reach*r(.56,.88):isCenter?reach*r(.34,.52):reach*r(.72,1.16)
    // Natural sprawling rhizome stool footprint (crooked root knuckles)
    const stoolR=isSucker?r(.08,.20):isCenter?r(.02,.06):r(.05,.16)
    const bx=Math.cos(az)*stoolR,bz=Math.sin(az)*stoolR
    const dx=Math.cos(az),dz=Math.sin(az)
    const sideX=-dz,sideZ=dx
    const cPhase=r(.05,.95)
    const segs=isSucker?Math.max(4,caneSegs-2):caneSegs
    const cPath=[],cRad=[]
    let gnarl=r(-.09,.09)
    const caneR0=isSucker?(.005+.0018*H):(.0082+.0038*cH)
    for(let s=0;s<=segs;s++){
      const u=s/segs
      const out=cR*Math.pow(u,airy?.82:(isSucker?.74:.94))
      const rise=s===0?-.055:cH*Math.sin(u*Math.PI*(.52+arch*.32))/Math.max(.3,Math.sin(Math.PI*(.52+arch*.32)))
      gnarl+=r(-.05,.05)*(1-u*.35)
      const wobble=s===0||lod===2?0:(airy?(s%2?1:-1)*.04*cR:gnarl*cR*Math.sin(u*Math.PI))
      const yKink=s===0||lod===2?0:r(-.025,.025)*cH*Math.sin(u*Math.PI)
      cPath.push(point(bx+dx*out+sideX*wobble,s===0?-.055:Math.max(.04,rise+yKink),bz+dz*out+sideZ*wobble))
      const flare=s===0?1.32:s===1?1.10:1
      const nodeSwell=lod<2&&s>1&&s<segs&&s%2===0?1.08:1
      cRad.push(Math.max(.0026,caneR0*Math.pow(1-u*.78,.82)*flare*nodeSwell))
    }
    for(let s=1;s<cPath.length;s++)space.path([cPath[s-1],cPath[s]],cRad[s-1]*1.4)
    const ageTint=scale(woodTint,isSucker?1.10:r(.86,1.12))
    const caneSocket=growWoodStem(wood,cPath,cRad,isSucker?twigSides:caneSides,species.barkStrip,{
      cap:true,aspect:1.7,
      color:u=>scale(ageTint,mix(.78,1.16,u)),
      wind:u=>u<=.05?still:windTuple(wProf,u,u*.7,0,cPhase)
    },{support:lod<2&&!isSucker,report:joints})

    if(!isSucker){
      // Collared lateral woody forks along each primary cane (starting low for lush skirt!)
      const forks=lod===0?4:lod===1?2:1
      for(let fk=0;fk<forks;fk++){
        const fu=mix(.18,.74,fk/Math.max(1,forks-1))
        const fi=fu*segs,si=Math.min(segs-1,Math.floor(fi)),ff=fi-si
        const origin=cPath[si].clone().lerp(cPath[si+1],ff)
        const parentR=mix(cRad[si],cRad[si+1],ff)
        const fAz=az+(fk%2?1:-1)*r(.52,1.18)
        const fLen=cR*r(.38,.64)*(1-.20*fu)
        const fRise=cH*r(.14,.30)*(1-fu*.25)
        const midWob=r(-.06,.06)*fLen
        const fPath=[
          origin,
          plus(origin,point(Math.cos(fAz)*fLen*.48-Math.sin(fAz)*midWob,fRise*.72,Math.sin(fAz)*fLen*.48+Math.cos(fAz)*midWob),1),
          plus(origin,point(Math.cos(fAz)*fLen,fRise*(.85-arch*.42),Math.sin(fAz)*fLen),1)
        ]
        const fRad=[Math.max(.0024,parentR*.58),Math.max(.0019,parentR*.40),Math.max(.0015,parentR*.25)]
        growWoodStem(wood,fPath,fRad,twigSides,species.barkStrip,{
          cap:true,aspect:1.7,
          color:u=>scale(ageTint,mix(.86,1.18,u)),
          wind:u=>windTuple(wProf,clamp(fu+u*(1-fu)),clamp(fu*.7+u*.2),0,cPhase)
        },{parent:lod<2?caneSocket:null,detail:lod===0,report:lod<2?joints:null})
        if(!sampleFork&&c===0&&fk===1){
          sampleFork={name:'cane-fork',point:origin.toArray(),
            eye:plus(origin,point(.20,.07,.20),1).toArray(),width:.22,bareWood:true}
        }
        emitFoliageOnShoot(fPath,fRad,cPhase,fu,lod===0?(isTrifoliate?4:airy?5:4):lod===1?3:2,true,false)
      }
    }
    emitFoliageOnShoot(cPath,cRad,cPhase,0,lod===0?(isSucker?5:isTrifoliate?6:airy?6:5):lod===1?3:2,false,isSucker)
  }

  const inspect=[
    ...(sampleFork?[sampleFork]:[]),
    ...(sampleBlossom?[sampleBlossom]:[]),
    ...(sampleBerry?[sampleBerry]:[]),
    {name:'stool-base',point:[0,.10,0],eye:[.42,.22,.42],width:.48,bareWood:true}
  ]
  model.tags={
    species:species.id,archetype:'shrub',variant,lod,
    ...(lod<2&&joints.shoots?{junctions:joints}:{}),
    inspect,
    animation:{wind:wProf,touchRadius:wProf.touchRadius,height:H,reach}
  }
  return model
}

// ---------------------------------------------------------------------------
// 5. FERNS: Lady Fern & Dimorphic Deer Fern — every frond roots cleanly into
//    a sculpted 3D fibrous basal rhizome mound!
// ---------------------------------------------------------------------------
export function growFernArchetype(species,variant,lod=0){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const r=random('archetype',species.id,variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat??'pnwbark')
  const leaf=model.part(species.foliageMat)
  const rect=slotRect(species.leafSlot,.5,.96)
  const {fronds,height:H,width:W,curl,lift,dimorphic=false,fertile=0,tint}=form
  const wProf=species.wind

  // Sculpted 3D fibrous basal rhizome crown anchoring every frond stalk!
  const rScale=.55+H*.45
  barkTube(wood,
    [point(0,-.055*rScale,0),point(0,-.012*rScale,0),point(0,.028*rScale,0)],
    [.038*rScale,.054*rScale,.020*rScale],lod===0?7:5,species.barkStrip??3,{
      cap:true,tile:.16,
      color:t=>[mix(.14,.26,t),mix(.10,.18,t),mix(.06,.11,t)],
      wind:()=>still
    })

  const count=lod===0?fronds:lod===1?Math.max(7,Math.round(fronds*.60)):Math.max(5,Math.round(fronds*.36))
  const rows=lod===0?6:lod===1?4:2
  const cols=lod===0?2:1

  function emitFrond(az,len,wid,pitch0,archCurl,tCol,isFertile){
    const phase=r(.04,.96)
    const ca=Math.cos(az),sa=Math.sin(az)
    const side=point(-sa,0,ca)
    const [u0,v0,u1,v1]=rect
    // Start inside the fibrous rhizome mound (zero floating frond bases!)
    let x=ca*.014*rScale,y=-.005*rScale,z=sa*.014*rScale
    const ds=len/rows
    for(let j=0;j<=rows;j++){
      const t=j/rows
      const pitch=pitch0-archCurl*Math.pow(t,1.35)
      if(j>0){
        const cp=Math.cos(pitch),sp=Math.sin(pitch)
        x+=ca*cp*ds;y+=sp*ds;z+=sa*cp*ds
      }
      const tang=point(ca*Math.cos(pitch),Math.sin(pitch),sa*Math.cos(pitch)).normalize()
      const up=point().crossVectors(side,tang).normalize()
      const halfW=wid*.5*(isFertile?.52:1)*(lod===2?1.22:1)
      const w=j===0?still:windTuple(wProf,clamp(y/H),t,t*t,phase)
      for(let i=0;i<=cols;i++){
        const u=i/cols,sx=(u-.5)*2
        const cup=Math.abs(sx)*halfW*.18
        const q=point(x+side.x*sx*halfW+up.x*cup,y+up.y*cup,z+side.z*sx*halfW+up.z*cup)
        const n=plus(up,side,-sx*.32).normalize()
        const sh=(.82+.24*t)*(isFertile?.84:1)
        leaf.vertex(q,n,mix(u0,u1,u),mix(v1,v0,t),scale(tCol,sh),w)
        if(i&&j){
          const b=leaf.count-1
          leaf.quad(b-cols-2,b-cols-1,b,b-1)
        }
      }
    }
  }

  for(let k=0;k<count;k++){
    const az=k*2.39996+r(-.22,.22)
    const ring=k/count
    const len=H*r(.78,1.16)*mix(.74,1.10,ring)
    const wid=W*r(.86,1.16)
    const pitch=dimorphic?mix(.62,.26,ring):mix(lift,lift*.68,ring)
    const col=[tint[0]*r(.90,1.10),tint[1]*r(.90,1.10),tint[2]*r(.88,1.12)]
    emitFrond(az,len,wid,pitch,curl*r(.86,1.16),col,false)
  }

  if(dimorphic&&fertile>0&&lod<2){
    const fCount=lod===0?fertile:Math.max(2,Math.round(fertile*.55))
    for(let k=0;k<fCount;k++){
      const az=k*(TAU/fCount)+r(-.35,.35)
      emitFrond(az,H*r(1.12,1.34),W*.62,1.38+r(-.1,.1),.35*r(.8,1.2),
        [tint[0]*.86,tint[1]*.90,tint[2]*.72],true)
    }
  }

  model.tags={
    species:species.id,archetype:'fern',variant,lod,
    inspect:[
      {name:'rhizome-crown',point:[0,.02,0],eye:[.24,.16,.24],width:.28},
      {name:'frond-arch',point:[H*.35,H*.28,0],eye:[H*.35,H*.55,H*.65],width:H*.8}
    ],
    animation:{wind:wProf,touchRadius:wProf.touchRadius,height:H,reach:H*.9}
  }
  return model
}

// ---------------------------------------------------------------------------
// 6. HERBACEOUS FORBS & WILDFLOWERS: 100% physically connected 3D stems,
//    arching flower scapes, pedicels, and basal petioles (ZERO floating parts!).
// ---------------------------------------------------------------------------
export function growForbArchetype(species,variant,lod=0){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const r=random('archetype',species.id,variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat??'pnwbark')
  const surf=model.part(species.foliageMat)
  const strip=species.barkStrip??3
  const wProf=species.wind
  const rows=lod===0?3:lod===1?2:1
  const cols=lod===0?2:1
  const stemGreen=[.30,.46,.20],scapeRose=[.46,.28,.30]
  const inspect=[]

  if(form.style==='trillium'){
    const bractRect=slotRect(0,.5,.92)
    const petalRect=slotRect(1,.5,.92)
    const stems=lod===2?1:form.stems
    for(let s=0;s<stems;s++){
      const ox=s===0?0:r(-.07,.07),oz=s===0?0:r(-.07,.07)
      const h=form.height*r(.86,1.12)*(s===0?1:.84)
      const phase=r(.05,.95)
      const leanX=r(-.018,.018),leanZ=r(-.018,.018)
      const top=point(ox+leanX,h,oz+leanZ)
      const flowerBase=plus(top,UP,.028)

      // Continuous solid 3D cylindrical green stem -> receptacle -> flower pedicel!
      const sPath=[point(ox,-.015,oz),point(ox+leanX*.5,h*.5,oz+leanZ*.5),top,flowerBase]
      const sRad=[.0058,.0048,.0042,.0028]
      barkTube(wood,sPath,sRad,lod===0?5:3,strip,{
        cap:true,tile:.25,
        color:t=>t>.8?[mix(.30,.42,t),mix(.46,.54,t),mix(.20,.24,t)]:stemGreen,
        wind:t=>t===0?still:windTuple(wProf,t,t*.5,0,phase)
      })

      // Whorl of 3 broad oval green bracts meeting cleanly at the stem node
      const baseAz=r(0,TAU)
      for(let k=0;k<3;k++){
        const az=baseAz+k*TAU/3+r(-.1,.1)
        const dir=point(Math.cos(az),.16,Math.sin(az)).normalize()
        const {along,across,normal}=sprayFrame(dir,UP)
        const len=form.spread*r(.88,1.12)*(lod===2?1.2:1)
        spray(surf,bractRect,plus(top,dir,-.002),along.multiplyScalar(len),across.multiplyScalar(len*.84),normal,[.88,1.02,.86],
          ly=>windTuple(wProf,1,.5,ly,phase),{arc:-len*.20,cup:len*.10,rows,cols})
      }
      // Whorl of 3 luminous ivory petals rooted directly onto the pedicel apex!
      const petalTint=form.blush>0?[1.0,mix(1,.76,form.blush),mix(1,.84,form.blush)]:[1,1,1]
      for(let k=0;k<3;k++){
        const az=baseAz+k*TAU/3+Math.PI/3+r(-.08,.08)
        const dir=point(Math.cos(az),.42,Math.sin(az)).normalize()
        const {along,across,normal}=sprayFrame(dir,UP)
        const len=form.spread*.58*r(.92,1.08)*(lod===2?1.25:1)
        spray(surf,petalRect,plus(flowerBase,dir,-.002),along.multiplyScalar(len),across.multiplyScalar(len*.62),normal,petalTint,
          ly=>windTuple(wProf,1,.75,ly,phase),{arc:-len*.16,cup:len*.12,rows:Math.max(1,rows-1),cols:1})
      }
      if(s===0)inspect.push({name:'trillium-pedicel',point:top.toArray(),eye:plus(top,point(.18,.04,.18),1).toArray(),width:.22})
    }
  }else if(form.style==='bleedingheart'){
    const leafRect=slotRect(2,.5,.94)
    const flowerRect=slotRect(3,.5,1)
    // Basal crown node where all leaves & arching scapes emerge
    barkTube(wood,[point(0,-.025,0),point(0,.012,0)],[.020,.014],5,strip,{cap:true,tile:.12,color:[.24,.20,.14],wind:()=>still})

    const leafCount=lod===0?form.leaves:lod===1?Math.round(form.leaves*.62):Math.max(4,Math.round(form.leaves*.36))
    for(let k=0;k<leafCount;k++){
      const az=k*2.39996+r(-.22,.22)
      const phase=r(.05,.95)
      const len=form.spread*r(.78,1.20)*(lod===2?1.25:1)
      const dir=point(Math.cos(az),.62+r(-.18,.22),Math.sin(az)).normalize()
      const {along,across,normal}=sprayFrame(dir,UP)
      spray(surf,leafRect,point(0,-.006,0),along.multiplyScalar(len),across.multiplyScalar(len*.88),normal,[.86,1.02,.96],
        ly=>ly===0?still:windTuple(wProf,ly,ly*.7,ly,phase),
        {arc:-len*.38,cup:len*.08,rows,cols})
    }

    // REAL 3D arching scape stems + pedicels carrying every dangling heart blossom!
    const scapes=lod===0?form.scapes:lod===1?Math.max(2,Math.round(form.scapes*.6)):1
    const bloomsPerScape=lod===0?form.blooms:lod===1?3:2
    const scapeSegs=lod===0?8:lod===1?5:4
    for(let s=0;s<scapes;s++){
      const az=s*(TAU/scapes)+r(-.4,.4)
      const phase=r(.05,.95)
      const sH=form.height*r(.88,1.16),sR=form.spread*r(.76,1.08)
      const scapeAt=u=>point(Math.cos(az)*sR*u,u===0?-.012:sH*(Math.sin(u*Math.PI*.74)+.16*u),Math.sin(az)*sR*u)
      const scPath=[],scRad=[]
      for(let i=0;i<=scapeSegs;i++){
        const u=i/scapeSegs
        scPath.push(scapeAt(u))
        scRad.push(mix(.0038,.0016,u))
      }
      barkTube(wood,scPath,scRad,lod===0?4:3,strip,{
        cap:true,tile:.20,color:u=>[mix(stemGreen[0],scapeRose[0],u),mix(stemGreen[1],scapeRose[1],u),mix(stemGreen[2],scapeRose[2],u)],
        wind:u=>u===0?still:windTuple(wProf,clamp(scPath[Math.round(u*scapeSegs)].y/form.height),u,0,phase)
      })

      for(let b=0;b<bloomsPerScape;b++){
        const u=mix(.46,.98,b/Math.max(1,bloomsPerScape-1))
        // Interpolate along actual piecewise scape mesh so pedicel always intersects wood!
        const fi=u*scapeSegs,si=Math.min(scapeSegs-1,Math.floor(fi)),ff=fi-si
        const onScape=scPath[si].clone().lerp(scPath[si+1],ff)
        const pedTip=plus(onScape,point(Math.cos(az)*.012,-.018,Math.sin(az)*.012),1)
        const wNode=windTuple(wProf,clamp(onScape.y/form.height),u,0,phase)
        if(lod<2)emitStalk(wood,onScape,pedTip,.0016,.0011,strip,scapeRose,wNode,wNode)
        const fLen=.078*r(.85,1.15)*(lod===2?1.35:1)
        const down=point(Math.cos(az)*.08,-1,Math.sin(az)*.08).normalize()
        for(let c=0;c<2;c++){
          const a=az+c*Math.PI*.5
          const across=point(Math.cos(a)*fLen*.68,0,Math.sin(a)*fLen*.68)
          const normal=point().crossVectors(across,down).normalize()
          const [u0,v0,u1,v1]=flowerRect
          const i0=surf.count
          const startPt=lod<2?plus(pedTip,UP,.005):onScape
          for(let j=0;j<=1;j++)for(let i=0;i<=1;i++){
            const q=plus(startPt,down,j*fLen).addScaledVector(across,(i-.5))
            const w=windTuple(wProf,clamp(onScape.y/form.height),u,j,phase)
            surf.vertex(q,normal,mix(u0,u1,i),mix(v0,v1,j),white,w)
          }
          surf.quad(i0,i0+1,i0+3,i0+2)
        }
        if(s===0&&b===1)inspect.push({name:'bleedingheart-scape',point:onScape.toArray(),eye:plus(onScape,point(.18,.04,.22),1).toArray(),width:.26})
      }
    }
  }else{
    // Three-leaf foamflower: 3D basal petioles connecting every leaf to the crown + 3D flower stalks!
    const leafRect=halfSlotRect(4,false,.5,.86)
    const spikeRect=halfSlotRect(4,true,.5,.95)
    barkTube(wood,[point(0,-.018,0),point(0,.010,0)],[.018,.012],5,strip,{cap:true,tile:.12,color:[.24,.22,.14],wind:()=>still})

    const leafCount=lod===0?form.leaves:lod===1?Math.round(form.leaves*.62):4
    for(let k=0;k<leafCount;k++){
      const az=k*2.39996+r(-.22,.22)
      const phase=r(.05,.95)
      const len=form.spread*.68*r(.82,1.16)*(lod===2?1.28:1)
      const petLen=form.spread*.38*r(.76,1.14)
      const dir=point(Math.cos(az),.18+r(-.06,.10),Math.sin(az)).normalize()
      const petTip=point(Math.cos(az)*petLen,.035+r(.005,.024),Math.sin(az)*petLen)
      const leafHub=plus(petTip,dir,len*.38)
      const wTip=windTuple(wProf,.25,.35,0,phase)
      if(lod<2)emitStalk(wood,point(0,-.006,0),leafHub,.0022,.0014,strip,stemGreen,still,wTip)
      const {along,across,normal}=sprayFrame(dir,UP)
      spray(surf,leafRect,petTip,along.multiplyScalar(len),across.multiplyScalar(len*.96),normal,[.90,1.02,.88],
        ly=>windTuple(wProf,.25+ly*.35,.35+ly*.4,ly,phase),
        {arc:-len*.20,cup:len*.10,rows:Math.max(1,rows-1),cols:1})
    }
    const spikes=lod===0?form.spikes:lod===1?Math.max(1,Math.round(form.spikes*.6)):1
    for(let s=0;s<spikes;s++){
      const az=s*(TAU/spikes)+r(-.5,.5)
      const phase=r(.05,.95)
      const ox=Math.cos(az)*r(.01,.04),oz=Math.sin(az)*r(.01,.04)
      const h=form.height*r(.86,1.15)
      const top=point(ox+Math.cos(az)*.025,h,oz+Math.sin(az)*.025)
      barkTube(wood,[point(0,-.008,0),point(ox,h*.45,oz),top],[.0026,.0020,.0013],3,strip,{
        cap:true,tile:.20,color:stemGreen,wind:t=>t===0?still:windTuple(wProf,t,t*.7,0,phase)
      })
      for(let c=0;c<2;c++){
        const a=az+c*Math.PI*.5
        const across=point(Math.cos(a)*h*.34,0,Math.sin(a)*h*.34)
        const normal=point(-Math.sin(a),0,Math.cos(a))
        spray(surf,spikeRect,point(ox,h*.28,oz),top.clone().sub(point(ox,h*.28,oz)),across,normal,white,
          ly=>windTuple(wProf,.3+.7*ly,ly*.8,ly,phase),{arc:-h*.06,rows:Math.max(1,rows-1),cols:1})
      }
    }
    inspect.push({name:'foamflower-crown',point:[0,.05,0],eye:[.22,.16,.24],width:.28})
  }

  model.tags={
    species:species.id,archetype:'forb',variant,lod,inspect,
    animation:{wind:wProf,touchRadius:wProf.touchRadius,height:form.height,reach:form.spread}
  }
  return model
}

// ---------------------------------------------------------------------------
// 7. GRAMINOIDS: Universal generator for marsh reeds, sedges, prairie grass,
//    savanna tussocks, and bamboo (rooted sheath + arching tapered blades).
// ---------------------------------------------------------------------------
export function growGraminoid(species,variant,lod=0){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const r=random('archetype',species.id,variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const leaf=model.part(species.foliageMat)
  const rect=slotRect(species.leafSlot,.5,.96)
  const {blades=24,height:H=.75,width:W=.022,arch=.65,spread=.12}=form
  const wProf=species.wind
  const count=lod===0?blades:lod===1?Math.round(blades*.55):Math.max(5,Math.round(blades*.32))
  const rows=lod===0?5:lod===1?3:2
  const [u0,v0,u1,v1]=rect

  for(let k=0;k<count;k++){
    const az=k*2.39996+r(-.25,.25)
    const phase=r(.04,.96)
    const rad=spread*Math.sqrt(k/count)*r(.6,1.1)
    let x=Math.cos(az)*rad,y=-.015,z=Math.sin(az)*rad
    const len=H*r(.65,1.25),ds=len/rows
    const ca=Math.cos(az),sa=Math.sin(az)
    const side=point(-sa,0,ca)
    for(let j=0;j<=rows;j++){
      const t=j/rows
      const pitch=mix(1.42,1.42-arch*1.6,Math.pow(t,1.25))
      if(j>0){x+=ca*Math.cos(pitch)*ds;y+=Math.sin(pitch)*ds;z+=sa*Math.cos(pitch)*ds}
      const tang=point(ca*Math.cos(pitch),Math.sin(pitch),sa*Math.cos(pitch)).normalize()
      const up=point().crossVectors(side,tang).normalize()
      const hw=W*.5*(1-.78*t)*(lod===2?1.4:1)
      const w=j===0?still:windTuple(wProf,clamp(y/H),t,t*t,phase)
      for(let i=0;i<=1;i++){
        const sx=(i-.5)*2
        const q=point(x+side.x*sx*hw,y,z+side.z*sx*hw)
        leaf.vertex(q,up,mix(u0,u1,.35+.3*i),mix(v1,v0,t),scale(white,.76+.28*t),w)
        if(i&&j){const b=leaf.count-1;leaf.quad(b-3,b-2,b,b-1)}
      }
    }
  }
  model.tags={
    species:species.id,archetype:'graminoid',variant,lod,
    inspect:[{name:'sheath-base',point:[0,.08,0],eye:[.35,.22,.35],width:.45}],
    animation:{wind:wProf,touchRadius:wProf.touchRadius,height:H,reach:H*.6}
  }
  return model
}

// ---------------------------------------------------------------------------
// 8. SUCCULENTS: Universal generator for agave, desert aloe, barrel/columnar
//    cacti, and volcanic rosettes (solid sculpted 3D fleshy blades).
// ---------------------------------------------------------------------------
export function growSucculent(species,variant,lod=0){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const r=random('archetype',species.id,variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const surf=model.part(species.foliageMat)
  const [u0,v0,u1,v1]=slotRect(species.leafSlot,.5,1)
  const {blades=16,height:H=.42,width:W=.095,thick=.024}=form
  const wProf=species.wind
  const count=lod===0?blades:lod===1?Math.round(blades*.6):Math.max(5,Math.round(blades*.38))
  const rows=lod===0?5:lod===1?3:2

  for(let k=0;k<count;k++){
    const az=k*2.39996+r(-.12,.12),tier=k/count
    const ca=Math.cos(az),sa=Math.sin(az),side=point(-sa,0,ca)
    const len=H*mix(.48,1.08,tier),pitch0=mix(1.32,.36,tier)
    let x=ca*.01,y=-.01,z=sa*.01
    const ds=len/rows
    for(let j=0;j<=rows;j++){
      const t=j/rows
      const pitch=pitch0-.35*t*t
      if(j>0){x+=ca*Math.cos(pitch)*ds;y+=Math.sin(pitch)*ds;z+=sa*Math.cos(pitch)*ds}
      const tang=point(ca*Math.cos(pitch),Math.sin(pitch),sa*Math.cos(pitch)).normalize()
      const up=point().crossVectors(side,tang).normalize()
      const hw=W*.5*Math.sin(Math.max(.08,1-t*.88)*Math.PI*.85)
      const th=thick*(1-.82*t)
      const w=j===0?still:windTuple(wProf,clamp(y/H),t*.2,t*.1,tier)
      for(let i=0;i<=2;i++){
        const sx=i-1
        const q=point(x+side.x*sx*hw+up.x*(1-Math.abs(sx))*th,y+up.y*(1-Math.abs(sx))*th,z+side.z*sx*hw+up.z*(1-Math.abs(sx))*th)
        const n=plus(up,side,sx*.45).normalize()
        surf.vertex(q,n,mix(u0,u1,.25+.25*i),mix(v1,v0,t),scale(white,.78+.24*t),w)
        if(i&&j){const b=surf.count-1;surf.quad(b-4,b-3,b,b-1)}
      }
    }
  }
  model.tags={
    species:species.id,archetype:'succulent',variant,lod,
    inspect:[{name:'rosette-core',point:[0,.12,0],eye:[H*1.2,H*.9,H*1.2],width:H*1.4}],
    animation:{wind:wProf,touchRadius:0,height:H,reach:H}
  }
  return model
}

// ---------------------------------------------------------------------------
// 9 & 10. DEADWOOD FUNGI & BRYOPHYTES:
//   - Polypore: Rounded kidney-shaped solid bracket shelves with rolled white
//     rim and flat rear wood-embedded face (no pinched pizza wedges!).
//   - Cushion moss: Organic multi-lobed velvety hummocks.
// ---------------------------------------------------------------------------
export function growDeadwoodAndBryophyte(species,variant,lod=0){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const r=random('archetype',species.id,variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const surf=model.part(species.foliageMat)
  const [u0,v0,u1,v1]=slotRect(species.leafSlot,.5,1)

  if(species.archetype==='fungi'){
    // Rounded kidney-shaped hoof brackets with thick rolled outer rim!
    const shelves=lod===0?form.shelves:lod===1?Math.max(2,Math.ceil(form.shelves*.6)):Math.max(1,Math.ceil(form.shelves*.4))
    const segU=lod===0?14:lod===1?9:6
    const rings=lod===0?5:lod===1?3:2
    for(let s=0;s<shelves;s++){
      const sc=s===0?1:r(.55,.88)
      const W=form.width*sc,D=form.depth*sc,T=form.thick*sc
      const oy=s===0?0:r(-.018,.032)*(s%2?1:-1),ox=s===0?0:r(-.05,.05)
      const yaw=r(-.32,.32)
      const cy=Math.cos(yaw),sy=Math.sin(yaw)

      // Smooth rounded kidney profile: top dome & cream pore underside meet cleanly at rv=1!
      const shelfPt=(rv,ang,top)=>{
        const theta=ang*1.12
        const lobe=1+.14*Math.sin(Math.abs(ang)*2)
        const lx=Math.sin(theta)*W*.52*rv*lobe
        const lz=(Math.cos(theta)*D*.86+D*.14)*rv-.022*sc
        const dome=Math.sqrt(Math.max(0,1-rv*rv))
        const yOff=top
          ?T*(.22+.78*dome*(.86+.14*Math.cos(ang)))
          :T*(.22-.22*dome)
        return {
          x:ox+lx*cy-lz*sy,y:oy+yOff,z:lx*sy+lz*cy,
          nx:(Math.sin(theta)*rv*.65)*cy-(Math.cos(theta)*rv*.65)*sy,
          ny:top?Math.max(.28,dome):-.95,
          nz:(Math.sin(theta)*rv*.65)*sy+(Math.cos(theta)*rv*.65)*cy,
          u:mix(u0,u1,.5+.46*rv*Math.sin(ang)),
          v:mix(v0,v1,.5+.46*rv*Math.cos(ang))
        }
      }
      const emitFace=(top)=>{
        const cPt=shelfPt(0,0,top)
        const cN=point(0,top?1:-1,0)
        const center=surf.vertex(point(cPt.x,cPt.y,cPt.z),cN,mix(u0,u1,.5),mix(v0,v1,.5),top?[1,1,1]:[.86,.82,.72],still)
        let prevStart=-1
        for(let j=1;j<=rings;j++){
          const rv=j/rings
          const ringStart=surf.count
          for(let i=0;i<=segU;i++){
            const ang=mix(-Math.PI*.5,Math.PI*.5,i/segU)
            const q=shelfPt(rv,ang,top)
            const n=point(q.nx,q.ny,q.nz).normalize()
            const col=top?[r(.95,1.03),r(.95,1.02),r(.93,1)]:[.86,.82,.72]
            surf.vertex(point(q.x,q.y,q.z),n,q.u,q.v,col,still)
            if(i){
              const b=surf.count-1
              if(j===1){
                if(top)surf.i.push(center,b-1,b)
                else surf.i.push(center,b,b-1)
              }else{
                const a=prevStart+i
                if(top)surf.quad(a-1,b-1,b,a)
                else surf.quad(a-1,a,b,b-1)
              }
            }
          }
          prevStart=ringStart
        }
      }
      emitFace(true)
      if(lod<2)emitFace(false)
    }
  }else{
    const lobes=lod===0?form.lobes:lod===1?Math.max(2,Math.ceil(form.lobes*.6)):Math.max(2,Math.ceil(form.lobes*.4))
    const segA=lod===0?10:lod===1?7:5
    const rings=lod===0?4:lod===1?3:2
    for(let l=0;l<lobes;l++){
      const rad=form.radius*(l===0?1:r(.54,.84))
      const h=form.height*(l===0?1:r(.62,.92))
      const ang0=l*2.39996+r(-.3,.3)
      const dist=l===0?0:form.radius*r(.32,.68)
      const cx=Math.cos(ang0)*dist,cz=Math.sin(ang0)*dist
      const squash=r(.78,1.22)
      const seedOff=r(0,10)
      const center=surf.vertex(point(cx,h,cz),UP,mix(u0,u1,.5),mix(v0,v1,.5),[1.02,1.10,.92],still)
      let prevStart=-1
      for(let j=1;j<=rings;j++){
        const rv=j/rings
        const ringStart=surf.count
        for(let i=0;i<=segA;i++){
          const a=(i%segA)/segA*TAU
          const wave=1+.12*Math.sin(a*3+seedOff)+.06*Math.cos(a*5-seedOff)
          const rr=rad*rv*wave
          const lx=Math.cos(a)*rr,lz=Math.sin(a)*rr*squash
          const y=j===rings?-.012:h*Math.cos(rv*Math.PI*.48)*(1+.08*Math.sin(a*4+rv*4))
          const radialSlope=Math.sin(rv*Math.PI*.48)*(h/rad)
          const n=point(Math.cos(a)*radialSlope,1,Math.sin(a)*radialSlope/squash).normalize()
          const u=mix(u0,u1,.5+.46*rv*Math.cos(a))
          const v=mix(v0,v1,.5+.46*rv*Math.sin(a))
          const col=[mix(.76,1.04,1-rv*.45),mix(.86,1.12,1-rv*.38),mix(.70,.94,1-rv*.45)]
          surf.vertex(point(cx+lx,y,cz+lz),n,u,v,col,still)
          if(i){
            const b=surf.count-1
            if(j===1)surf.i.push(center,b,b-1)
            else{const aIdx=prevStart+i;surf.quad(aIdx-1,aIdx,b,b-1)}
          }
        }
        prevStart=ringStart
      }
    }
  }

  model.tags={
    species:species.id,archetype:species.archetype,variant,lod,
    inspect:[{name:species.archetype==='fungi'?'bracket-rim':'cushion-edge',
      point:[0,.03,.04],eye:[.18,.14,.24],width:.26}],
    animation:{wind:species.wind,touchRadius:0}
  }
  return model
}

// Shared low-level helpers passed to per-species custom grow() overrides under
// species/<id>.mjs so bespoke species can reuse collared stems, Bezier pedicels,
// wind tuples, and UV helpers without duplicating code or editing archetypes.mjs.
export const SHARED_HELPERS={
  barkTube,growWoodStem,emitStalk,emitCurvedPedicel,sprayFrame,windTuple,
  slotRect,halfSlotRect,quarterSlotRect,defaultFourPanelForms
}

// Share growth decisions only within one build of one plant. Callers
// requesting a single level keep the same deterministic, stateless path.
export function growLevels(id,variant,env=null){
  const sp=SPECIES[id]
  if(sp?.grow&&sp.generators?.some(f=>f==='canes'||f==='thin-sprays')){
    const helpers={...SHARED_HELPERS,growth:{}}
    return [0,1,2].map(lod=>sp.grow(sp,variant,lod,env,helpers))
  }
  return [0,1,2].map(lod=>growSpecies(id,variant,lod,env))
}

// Unified dispatcher for any declarative species across all 10 biome archetypes
export function growSpecies(id,variant,lod=0,env=null){
  const species=SPECIES[id]
  assert(species,'Unknown botanical species '+id)
  if(typeof species.grow==='function')return species.grow(species,variant,lod,env,SHARED_HELPERS)
  switch(species.archetype){
    case 'conifer':return growConifer(species,variant,lod,env)
    case 'broadleaf-tree':return growBroadleafTree(species,variant,lod,env)
    case 'palm-rosette-tree':return growPalmRosetteTree(species,variant,lod,env)
    case 'shrub':return growWoodyShrub(species,variant,lod,env)
    case 'fern':return growFernArchetype(species,variant,lod,env)
    case 'forb':return growForbArchetype(species,variant,lod,env)
    case 'graminoid':return growGraminoid(species,variant,lod,env)
    case 'succulent':return growSucculent(species,variant,lod,env)
    case 'fungi':
    case 'bryophyte':return growDeadwoodAndBryophyte(species,variant,lod,env)
    default:throw Error('Unsupported botanical archetype '+species.archetype)
  }
}
