// A shrub is one set of canes, suckers and leafy side shoots. Keep
// their node positions and bend through distance changes. The species
// controls the phyllotaxy and can add flowers and fruit at those nodes.
import assert from 'node:assert/strict'
import {Model,spray} from './mesh.mjs'
import {junctionStats} from './shoot-junction.mjs'
import {bramble} from './organ-mesh.mjs'
import {pinnateRect} from './pinnate-atlas.mjs'
import {thinSprays} from './thin-sprays.mjs'
import {ringSides} from './branch-family.mjs'
import {fineShoot} from './fine-shoot.mjs'
import {LeafSpace} from './leaf-space.mjs'
import {clamp,mix,ramp,point,polar,plus,scale,blend,UP,TAU,random,still} from './math.mjs'

const focus=(name,p,normal,width,bareWood=false)=>({
  name,point:p.toArray(),eye:plus(p,normal.clone().normalize(),width*2.35).toArray(),width,bareWood
})

// The buried runner bends through the soil between two stools. Short
// links have no room to fork. On longer ones the feeder roots trail
// away from the node, always beneath the sampled ground.
function runner(s,a,b,radius,index){
  const {wood,lod,helpers,form,soil,strip}=s
  const length=a.distanceTo(b)
  if(length<.0005)return
  const r=form.stream('runner',index)
  const width=Math.min(.18*length,radius*.81)
  const side=point().crossVectors(a.clone().sub(b),UP).normalize()
  const swing=r(-.16,.16)*length
  const path=[a],radii=[width*1.25]
  const steps=length<radius*6?1:lod===0?5:lod===1?3:1
  for(let i=1;i<steps;i++){
    const t=i/steps
    const arc=Math.sin(t*Math.PI)
    const p=a.clone().lerp(b,t).addScaledVector(side,(swing+i%2*.022*length)*arc)
    p.y=Math.min(soil(p.x,p.z)-.04,p.y-arc*Math.min(.066,.16*length)*r(.76,1))
    path.push(p)
    radii.push(width*r(.78,1.3))
  }
  path.push(b)
  radii.push(width)
  const opt={color:form.woodTint,wind:()=>still,pointed:lod===2}
  helpers.barkTube(wood,path,radii,lod?3:6,strip,opt)
  if(lod||steps===1)return
  for(let i=1;i<steps;i+=2){
    const p=path[i]
    const direction=polar(r(0,TAU)),reach=Math.min(length*.6,r(.04,.142))
    const elbow=plus(p,direction,.41*reach)
    elbow.y-=.53*reach
    const end=plus(p,direction,reach).addScaledVector(side,.29*reach)
    end.y=Math.min(soil(end.x,end.z)-.064,elbow.y-.27*reach)
    helpers.barkTube(wood,[p,elbow,end],[width*.52,width*.31,0],4,strip,{...opt,pointed:true})
  }
}

// A trailing cane can make a new plant where it first touches the bank.
// A stem hanging out over a cut bank has no such root. Sample actual
// substrate heights, then bisect the first crossing on the growing arc.
function trailingStem(origin,az,span,soil,r){
  const length=span*r(.35,.68)
  const side=polar(az+Math.PI/2),along=polar(az)
  const drift=r(-.14,.14),rise=r(.14,.28),drop=r(.12,.23)
  function sample(t){
    const arc=Math.sin(t*Math.PI)
    const p=plus(origin,along,t*length).addScaledVector(side,length*drift*arc)
    p.y+=length*(rise*arc-drop*t*t)
    return p
  }
  const buried=t=>{
    const p=sample(t)
    return p.y<=soil(p.x,p.z)
  }
  let end=1
  for(let i=1;i<=16;i++)if(buried(i/16)){
    let a=(i-1)/16,b=i/16
    for(let k=0;k<15;k++){
      const m=(a+b)*.5
      if(buried(m))b=m
      else a=m
    }
    end=b
    break
  }
  const landed=buried(end)&&length*end>.07
  const steps=Math.max(2,Math.ceil(7*end))
  const knots=Array.from({length:steps+1},(_,i)=>sample(end*i/steps))
  return {knots,landed}
}

function leafPlane(stream,key,i){
  return stream('pair',key)(0,Math.PI)+i*Math.PI*.5+stream('plane',key,i)(-.13,.13)
}

function framework(sp,form,env,helpers){
  const {height:H,reach,arch,canes,suckers=0,forks=4,woodTint,stream}=form
  const {growWoodStem,windTuple}=helpers
  const space=new LeafSpace(),shoots=[],supports=[],draws=[]
  const draw=stream('stool'),aim=env?.lightAzimuth??draw(0,TAU)
  const crowd=env?.boughScale,soil=env?.supportFloor??(()=>0)
  const lean=(env?.leanBoost??1)*.063*H
  const base=stream('aspect')(0,TAU)
  let summit
  function pin(p,phase){
    if(p.y<.03||env?.supportFloor&&p.y-soil(p.x,p.z)<.038)return still
    const t=clamp(p.y/H)
    const arm=clamp(Math.hypot(p.x,p.z)/reach)
    return windTuple(sp.wind,t,arm*ramp(.09,.28,t),0,phase)
  }
  function grow(key,path,radii,phase,tint,young,parent){
    const lateral=!!parent
    // The last green internode ends in a bud just past the leaf.
    if(form.bud){
      const tip=path.at(-1),node=path.at(-2),span=node.distanceTo(tip)
      const gap=Math.min(form.bud,span*.48)
      tip.lerp(node,.31)
      node.lerp(tip,1-gap/(span*.69))
    }
    if(!summit||path.at(-1).y>summit.y)summit=path.at(-1)
    const stem=path.map(p=>pin(p,phase))
    const strip=sp.barkStrip??3
    const item={key,path,radii,phase,young,lateral,stem}
    draws.push(({model,wood,lod,joints,sockets})=>{
      const joint=sockets.get(parent)
      // End distant shoots at the last leaf-bearing knot. No bud or
      // flower remains beyond it. Keep every node which carries a fork.
      const last=path.length-(lod===2&&path.at(-1)!==summit?2:1)
      if(lod===2&&lateral&&form.midvein){
        fineShoot(model.part(sp.foliageMat),form.midvein,path.slice(0,last+1),radii,stem,tint,joint,joints,{twig:true})
      }else{
        const line=lod===2?path.slice(0,last+1):path
        const widths=lod===2?[...radii.slice(0,last),0]:radii
        // The second knot on alternate canes carries no leaves or forks.
        if(lod===2&&!young&&!lateral&&form.leafStart!==2&&Number(key.slice(1))%2){
          line.splice(2,1);widths.splice(2,1)
        }
        const sides=lod===1&&!lateral?ringSides(5,radii[0],.00065*form.height):(lateral?[4,3,3]:[7,5,3])[lod]
        const socket=growWoodStem(wood,line,widths,sides,strip,{
          pointed:true,tile:lateral?.16:.28,vStart:stream(key,'veins')(),
          color:t=>blend(tint,form.flush??tint,ramp(lateral?.01:form.cork??.55,1,t)),
          wind:(_,p)=>pin(p,phase)
        },{parent:joint,support:!lateral&&!young,report:joints,detail:lod===0})
        if(socket)sockets.set(item,socket)
      }
    })
    space.path(path,radii[0]*1.18)
    shoots.push(item)
    return item
  }
  // New canes emerge along perennial runners below grade. Connect to
  // the closest older stool. Crossing leaves in wind must not be the
  // only bridge between two stems of the same plant.
  const runners=[],parents=[],layers=[]
  function tie(start,radius){
    const from=start.clone().addScaledVector(UP,.016)
    if(runners.length){
      const closest=runners.reduce((a,b)=>a.distanceToSquared(from)<b.distanceToSquared(from)?a:b)
      const index=runners.length
      draws.push(s=>runner({...s,soil,strip:sp.barkStrip??3},closest,from,radius,index))
    }
    runners.push(from)
  }
  for(let c=0;c<canes+suckers;c++){
    const r=stream('cane',c),young=c>=canes,inner=!young&&c%4===0
    const az=base+2.39996323*c+r(-.48,.48)
    const root=polar(az,(young?r(.23,.54):inner?r(.044,.109):r(.094,.23))*(form.stool?form.stool/.23:reach))
    if(young&&form.layer){
      const parent=parents[(c-canes)%parents.length],gauge=parent.radii[1]*.5
      const {knots,landed}=trailingStem(parent.path[1],az,reach,soil,stream('layer',c))
      const radii=knots.map((_,i)=>gauge*(1-.38*i/(knots.length-1)))
      if(!landed)radii[radii.length-1]=0
      draws.push(({wood,lod,sockets,joints})=>{
        const pick=lod===2&&knots.length>3?[0,Math.floor(knots.length/2),knots.length-1]:null
        growWoodStem(wood,pick?pick.map(i=>knots[i]):knots,pick?pick.map(i=>radii[i]):radii,lod?3:6,
          sp.barkStrip??3,{color:form.flush,wind:()=>still,pointed:!landed},
          {parent:sockets.get(parent),report:joints,detail:!lod})
      })
      space.path(knots,gauge)
      if(!landed)continue
      root.copy(knots.at(-1))
      layers.push(root.toArray())
    }
    const ground=soil(root.x,root.z)
    root.y=Math.min(ground-.073,-.026)
    supports.push(root.toArray())
    const h=H*(young?r(.24,.57):inner?r(.89,1.05):r(.54,.96))
    const radius=(form.gauge??.0088)*(young?.53:1)*r(.74,1.2)
    if(!young||!form.layer)tie(root,radius)
    const side=polar(az+Math.PI/2),dir=polar(az)
    let run=reach*(young?r(.16,.42):inner?r(.24,.43):r(.67,.96))
    run*=Math.max(.14,crowd?.(root.x,ground,root.z,dir.x,dir.z,run)??1)
    // Keep an arch growing forward when light pulls against a short
    // shaded cane. The tip can still turn down under its own weight.
    const seek=polar(aim,Math.min(run*.38,lean*(young?.35:1)))
    const turn=r(-.27,.25),sweep=inner||young?r(.77,.96):.93+arch*r(.52,1.11)
    const tilt=mix(.73,sweep,clamp(run/h*1.54))*Math.PI*.5
    const path=[root],radii=[radius*1.35],segs=young?6:11
    const zig=r(.008,.021),phase=r()
    for(let i=1;i<=segs;i++){
      const t=((i-1)/(segs-1))**(form.sideSpray?1.14:1),arc=Math.sin(t*Math.PI)
      const p=plus(root,dir,run*t**1.42).addScaledVector(seek,t*t)
        .addScaledVector(side,run*arc*(turn+(i%2?zig:-zig)+r(-.009,.009)))
      p.y=ground+.021+h*(Math.sin(t*tilt)+r(-.007,.007)*arc)
      path.push(p)
      radii.push(i===segs?0:radius*(1-.78*t**1.3)*(i%2?.97:1.04))
    }
    const age=scale(young?(form.flush??woodTint):woodTint,r(.8,1.06))
    const cane=grow('c'+c,path,radii,phase,age,young)
    if(young){
      if(form.layer){
        const gauge=radius*.81
        for(let i=0;i<4;i++){
          const direction=polar(az+1.57*i,r(.038,.11))
          const elbow=plus(path[0],direction,.42).addScaledVector(UP,r(-.018,.018))
          const end=plus(path[0],direction).addScaledVector(UP,r(-.104,-.055))
          draws.push(({wood,lod})=>!lod&&helpers.barkTube(wood,[path[0].clone().lerp(path[1],.41),elbow,end],[gauge,gauge*.58,0],4,
            sp.barkStrip??3,{color:woodTint,wind:()=>still,pointed:true}))
        }
      }
      continue
    }
    parents.push(cane)
    const pairs=form.opposite?2:1
    for(let branch=0;branch<forks*pairs;branch++){
      const key=cane.key+'/'+branch,b=stream('twig',key)
      const j=Math.floor(branch/pairs)
      const k=2+(c%2)+Math.round(j*6/Math.max(1,forks-1))
      const sign=(j+c)%2?1:-1
      const yaw=form.opposite?leafPlane(stream,cane.key,k)+(branch%2)*Math.PI:az+sign*b(.67,1.64)
      const start=path[k],yawDir=polar(yaw),bow=b(-.093,.093)
      let span=reach*b(.21,.39)*(1-k*.018)
      span*=crowd?.(start.x,start.y,start.z,yawDir.x,yawDir.z,span)??1
      if(span<.032)continue
      const lift=h*b(.024,.209)*(1-.4*k/segs)
      const across=polar(yaw+Math.PI/2)
      const twig=[start],widths=[],gauge=radii[k]*b(.51,.8),n=form.internodes??4
      for(let i=1;i<=n;i++){
        const t=i/n,arc=Math.sin(Math.PI*t)
        const p=plus(start,yawDir,span*t).addScaledVector(across,span*arc*(bow+b(-.038,.038)))
        p.y+=lift*t+arc*span*(.19*arch+b(-.029,.025))
        twig.push(p)
      }
      for(let i=0;i<=n;i++)widths.push(i===n?0:gauge*(1-.68*i/n))
      grow(key,twig,widths,phase,scale(form.fineTint??age,1.12),false,cane)
    }
  }
  return {shoots,supports,layers,aim,space,draws}
}

// The atlas trace identifies the base and full span of each blade. Crop
// the four cutouts independently so no extra petiole appears above a twig.
function bladeRect(trace,slot){
  const u=(slot%2)*.5
  const center=trace[0].samples[1].u
  const side=Math.min(center-u,u+.5-center)-.002
  return [center-side,trace.at(-1).v,center+side,trace[0].v]
}

// Short, leafy branches near the base fill out a mature stool. Choose
// the same knot, lighting and curl for all tiers. Keep both the wood pin
// and the whole spread below the leader, including the two low-LOD edges.
function sideShoots(sp,form,helpers,{shoots,aim},highest,env){
  const cards=[],{stream,height,blade,opposite,leafTint}=form
  if(!form.sideSpray)return cards
  const rect=pinnateRect(3)
  for(const {path,stem,key,young,lateral} of shoots){
    const first=lateral?1:young?2:3,last=lateral?1:young?3:8
    for(let i=first;i<=last;i++){
      const origin=path[i],pin=stem[i]
      if(stream('break',key,i)()>(lateral?.69:1))continue
      const outward=path[i+1].clone().sub(path[i-1])
      const yaw=Math.atan2(outward.z,outward.x)
      const bearing=opposite?leafPlane(stream,key,i):yaw+Math.PI*(i%2?.37:-.37)
      const sign=i%2?1:-1
      for(const side of opposite&&!lateral?[1,-1]:[sign]){
        const r=stream('short-shoot',key,i,side)
        const az=bearing+(opposite&&side<0?Math.PI:0)+r(-.27,.27)
        const dir=polar(az,1,r(.12,.96)+(young?.26:0)).addScaledVector(polar(aim),.21)
        const {along,across,normal}=helpers.sprayFrame(dir)
        const roll=r(-1.04,1.04)
        across.applyAxisAngle(along,roll)
        normal.applyAxisAngle(along,roll)
        const length=blade*(opposite?3.22:3.14)*r(.78,1.18)*(lateral?.8:1)
        const room=env?.boughScale?.(origin.x,origin.y,origin.z,along.x,along.z,length)??1
        const len=length*clamp(room)
        const lift=origin.y-(env?.supportFloor?.(origin.x,origin.z)??0)
        const width=Math.min(len*r(.92,1.19),2*(lift-.015)/Math.max(.001,Math.abs(across.y)))
        if(len<.08||width<.62*len)continue
        const arc=len*r(-.34,-.16),cup=width*r(.08,.14),turn=r(-.11,.11)
        const rise=.5*width*Math.abs(across.y)+Math.max(0,len*along.y)
          +Math.max(0,arc*normal.y+turn*width*across.y)+cup*Math.abs(normal.y)
        if(origin.y+rise>highest-.012)continue
        along.multiplyScalar(len)
        across.multiplyScalar(width)
        const tip=plus(origin,along).addScaledVector(normal,arc).addScaledVector(across,turn)
        if(tip.y-.5*Math.abs(across.y)<(env?.supportFloor?.(tip.x,tip.z)??0)+.015)continue
        const phase=r(),flutter=sp.wind.flutter*r(.23,.48)
        const motion=t=>t?[pin[0],pin[1],t*flutter,phase]:pin
        const tint=scale(leafTint,r(.8,1.11)*(.78+.27*clamp(origin.y/height)))
        cards.push({rect,origin,along,across,normal,tint,motion,options:{arc,cup,turn,flip:side}})
      }
    }
  }
  return cards
}

function planBlades(sp,form,helpers,{shoots,space},leafForms){
  const {stream,height:H,reach,opposite=false,airy=false}=form
  const triple=sp.compound==='trifoliate'
  const color=form.leafTint??[.85,.94,.87]
  const length=form.blade??(triple?.113:airy?.051:.105)
  const leaves=[],axils=[]
  let crest,highest=-Infinity,sample
  function blade(root,dir,across,normal,len,tint,pin,r,side,sprig=false){
    const slot=Math.floor(sprig?r(4,15):r(0,form.sideSpray?3:4))
    const rect=form.cell?form.cell(slot):leafForms?bladeRect(leafForms[slot],slot):helpers.slotRect(sp.leafSlot,.5,.86)
    const along=dir.clone().multiplyScalar(len)
    const width=len*(form.width??1.07)*r(.89,1.07)
    const arc=len*r(-.34,-.065),cup=width*r(.037,.101),turn=r(-.093,.093)
    const phase=r(),flutter=sp.wind.flutter*r(.39,.91)
    const options={arc,cup,turn,cols:2,flip:side,tipLight:.15}
    const motion=t=>t?[pin[0],pin[1],t*flutter,phase]:pin
    const item={slot,sprig,root,rect,along,across:across.clone().multiplyScalar(width),normal,tint,motion,options}
    leaves.push(item)
    // The highest rail can be on a curled mid-blade. Keep that real
    // blade in full at every tier to retain the exported sway period.
    for(let j=0;j<=4;j++){
      const t=j/4
      const y=root.y+along.y*t+(turn*width*across.y+arc*normal.y)*t*t+
        Math.abs(.5*width*across.y)+cup*normal.y
      if(y>highest){highest=y;crest=item}
    }
    return item
  }
  for(const shoot of shoots){
    const {path,stem,lateral,young,key}=shoot
    const last=path.length-2,first=lateral?1:young?2:form.leafStart??4
    for(let i=first;i<=last;i++){
      const p=path[i],pin=stem[i],u=i/last
      const tangent=path[i+1].clone().sub(path[i-1])
      const yaw=Math.atan2(tangent.z,tangent.x)
      const sign=i%2?1:-1
      const axis=opposite?leafPlane(stream,key,i):0
      if(opposite&&i!==last&&stream('node',key,i)()>(form.retention??1))continue
      for(const side of opposite?[-1,1]:[sign]){
        const r=stream('blade',key,i,side)
        if(!opposite&&i!==last&&r()>(form.retention??1))continue
        const a=opposite?axis+(side<0?Math.PI:0):yaw+side*r(.73,1.86)
        const dir=polar(a,1,r(-.37,.61)+(young?.36:.22)*(1-u))
        const {along,across,normal}=helpers.sprayFrame(dir)
        const roll=r(-.68,.68)
        across.applyAxisAngle(along,roll)
        normal.applyAxisAngle(along,roll)
        const size=length*r(.77,1.21)*(1.13-.22*u)*(young?1.12:1)
        const free=space.sprout(p,{dir:along,across,face:normal,size,curl:-.19,width:triple?.78:.41})
        const ambient=clamp(p.y/H*.59+Math.hypot(p.x,p.z)/reach*.35,.17,1)
        const tint=scale(color,(.69+.38*ambient)*r(.84,1.13))
        const pt=free.size*Math.max(free.reach,(form.petiole??(triple?.32:.19))*r(.81,1.21))
        const root=plus(p,free.dir,pt)
        const gauge=clamp(.013*size,.00052,.00161)
        const main=blade(root,free.dir,free.across,free.face,free.size,tint,pin,r,side)
        axils.push({shoot,i,p,root,main,free,gauge,pin})
        if(opposite||triple)main.bud=p
        if(form.sprig){
          const tip=stream('sprig',key,i,side)
          const axis=plus(tangent.clone().normalize(),free.dir,tip(.95,1.58)).normalize()
          axis.y=clamp(axis.y+tip(-.33,.25),-.67,.82)
          const {along,across,normal}=helpers.sprayFrame(axis)
          const roll=tip(-.84,.84)
          across.applyAxisAngle(along,roll)
          normal.applyAxisAngle(along,roll)
          const len=form.sprig*tip(.74,1.12)*(1-.09*u)
          const sprig=blade(p,along,across,normal,len,scale(tint,1.09),pin,tip,side,true)
          sprig.lock=i===last
        }
        if(!sample||p.lengthSq()>sample.p.lengthSq())sample={p,root,main}
        if(triple)for(const flank of [-1,1]){
          const lateral=free.dir.clone().applyAxisAngle(free.face,flank*r(.93,1.27))
          const edge=point().crossVectors(lateral,free.face).normalize()
          const face=point().crossVectors(edge,lateral).normalize()
          blade(root,lateral,edge,face,free.size*r(.64,.82),scale(tint,r(.9,1.13)),pin,r,flank).bud=p
        }
      }
    }
  }
  return {leaves,axils,sample,crest,highest}
}

// The large secondary sprays can overlap deep in a stool. Keep all
// terminal shoots and paired or three-part leaves. Select from the same
// plant once for both cheaper tiers, leaving the full mesh intact.
function thinFoliage(plan){
  const {form,leaves,crest}=plan
  if(form.sprig)thinSprays(leaves.filter(b=>b.sprig),{protect:crest,mid:.04,far:.085})
  else if(plan.cards.length)thinSprays(plan.cards,form.opposite?{mid:.16,far:.33}:{mid:.11,far:.22})
  plan.thinned=true
}

// On a two-row blade, the middle of the curl misses its chord by a
// quarter of the quadratic displacement. Keep that row when the bend
// shows or a wider cutout would buy triangles with extra empty pixels.
function straightBlade(height,item,edges,ends){
  const {arc,cup,turn}=item.options
  if(Math.hypot(arc+cup,turn*item.across.length())>.008*height)return false
  if(!edges||!ends)return true
  const width=edge=>edge[1]-edge[0]
  return 2*(width(ends[0])+width(ends[1]))<=1.02*(width(edges[0])+2*width(edges[1])+width(edges[2]))
}

function blades(s,plan){
  const {sp,form,model,wood,lod,helpers}=s
  const {leaves,axils,sample,crest,highest}=plan
  const leaf=model.part(sp.foliageMat)
  if(lod&&!plan.thinned)thinFoliage(plan)
  // At long range the small leaves already carried by a side spray
  // replace a separate leaf and stalk at the same node.
  const keep=item=>lod!==2||!form.sprig||item.sprig||item===crest||item===sample?.main
  for(const {p,root,main,free,gauge,pin} of axils){
    if(!keep(main)||lod===2&&main.bud&&main.root!==crest?.root)continue
    if(lod&&form.midvein){
      // A single tapered sliver of two-sided midrib, still tied
      // to the exact joint and blade at its two ends.
      const b=leaf.count,[a,c,d]=form.midvein.samples
      const v=form.midvein.v
      leaf.vertex(p,free.face,c.u,v,[.68,.64,.37],pin)
      leaf.vertex(plus(p,free.across,1.98*gauge),free.face,mix(a.u,c.u,.9),v,[.65,.64,.35],pin)
      leaf.vertex(root,free.face,mix(c.u,d.u,.1),v+.017,[.91,.86,.54],pin)
      leaf.i.push(b,b+1,b+2)
    }else{
      // On broad, opposite leaves the petiole continues into the midrib.
      // A point ending at the cutout boundary disappears against a bright
      // sky. Carry the taper through the blade with the same three faces.
      const tip=form.opposite?plus(root,main.along,.13):root
      const radius=form.opposite?1.6*gauge:gauge
      helpers.barkTube(wood,[p,tip],[radius,0],3,sp.barkStrip??3,
        {pointed:true,color:form.stalkTint??[.46,.63,.24],wind:()=>pin})
    }
  }
  function draw(item){
    const {rect,across,normal,tint,motion,options}=item
    // Fold a tiny petiole into a distant, opposite blade. Keep its wind
    // pin on the twig and its outer edge at the original curled tip.
    const short=lod===2&&item.bud&&item.root!==crest?.root
    const root=short?item.bud:item.root
    const along=short?plus(item.root,item.along).sub(root):item.along
    let rows=item===crest?4:!lod?form.rows??4:lod===1?2:1
    if(rows===1&&!item.sprig){
      const half=across.clone().multiplyScalar(.58*options.flip)
      const tip=plus(root,along).addScaledVector(normal,options.arc*.48)
        .addScaledVector(across,options.turn)
      if(tip.y+Math.abs(half.y)<highest){
        const [u0,v0,u1,v1]=rect
        const base=leaf.count
        leaf.vertex(root,normal,(u0+u1)/2,v1,scale(tint,.88),motion(0))
        leaf.vertex(plus(tip,half),normal,u1,v0,tint,motion(1))
        leaf.vertex(plus(tip,half,-1),normal,u0,v0,tint,motion(1))
        if(options.flip<0)leaf.i.push(base,base+2,base+1)
        else leaf.i.push(base,base+1,base+2)
        return
      }
    }
    let edges=item===crest?undefined:form.margins?.(item.slot,rect,rows)
    if(lod===1&&rows===2&&item!==sample?.main){
      const ends=form.margins?.(item.slot,rect,1)
      if(straightBlade(form.height,item,edges,ends)){
        edges=ends
        rows=1
      }
    }
    spray(leaf,rect,root,along,across,normal,tint,motion,{...options,edges,rows,cols:rows===4?2:lod?1:2,
      arc:options.arc+(lod&&rows!==4?options.cup:0),simpleTip:rows<4})
  }
  let emitted=0,shortShoots=0
  for(const item of leaves){
    if(!keep(item)||lod>=(item.dropAt??3))continue
    emitted++
    const first=leaf.i.length/3
    draw(item)
    if(item===sample?.main)s.subject={material:leaf.material,first,count:leaf.i.length/3-first}
  }
  for(const {rect,origin,along,across,normal,tint,motion,options,dropAt=3} of plan.cards){
    if(lod>=dropAt)continue
    shortShoots++
    const rows=lod?1:2
    const edges=form.margins?.(3,rect,rows)
    spray(leaf,rect,origin,along,across,normal,tint,motion,{...options,edges,rows,cols:lod===2?1:2,
      arc:options.arc+(lod===2?options.cup:0),simpleTip:true})
  }
  return {leaflets:emitted,shortShoots}
}

export function growCanes(sp,variant,lod,env,helpers,recipe,adorn=bramble){
  const stock=sp.forms[variant]
  assert(stock,'Missing '+sp.id+' form '+variant)
  const stream=(...keys)=>random(sp.id,variant,sp.family?.seed??0,...keys)
  // The plan holds no surfaces, sockets or random cursors. Only the
  // emission pass depends on detail. Its bearings are recomputed against
  // the actual rings of each LOD, never a denser parent's cached hull.
  let plan=helpers.growth?.canes
  if(!plan){
    const habit=recipe??{stream,arch:.54,canes:5,woodTint:[.66,.53,.42],...stock}
    const leafForms=env?.leafForms??(sp.compound==='trifoliate'||habit.traced?helpers.defaultFourPanelForms():null)
    let midvein=leafForms?.[0]?.[3]
    if(habit.cell){
      const [u0,v0,u1,v1]=habit.cell(0)
      midvein={samples:[.35,.5,.65].map(t=>({u:mix(u0,u1,t)})),v:mix(v0,v1,.5)}
    }
    const form={...habit,midvein,margins:env?.margins}
    const canes=framework(sp,form,env,helpers)
    plan={...canes,form,...planBlades(sp,form,helpers,canes,leafForms)}
    plan.cards=sideShoots(sp,form,helpers,canes,plan.highest,env)
    if(helpers.growth)helpers.growth.canes=plan
  }
  const {form,shoots,space,supports,layers,axils,aim,sample}=plan
  const model=new Model([sp.id,variant,lod].join('-')),wood=model.part(sp.woodMat)
  const joints=junctionStats(),sockets=new Map()
  const s={sp,form,model,helpers,wood,lod,joints,shoots,axils,aim,highest:plan.highest,focus,sockets,inspect:[]}
  for(const draw of plan.draws)draw(s)
  const primary=shoots.find(t=>t.lateral)
  if(primary){
    const toward=primary.path[1].clone().sub(primary.path[0]).setY(.01).normalize()
    s.inspect.push(focus('cane-fork',primary.path[0],toward.applyAxisAngle(UP,1.15),.19,true))
  }
  const {leaflets,shortShoots}=blades(s,plan)
  adorn(s)
  if(sample){
    const {root,main}=sample
    s.inspect.push({...focus(form.opposite?'opposite-leaves':sp.compound==='trifoliate'?'trifoliate':'leaf-and-petiole',
      plus(root,main.along,.3),main.normal,main.along.length()*(form.opposite?3.5:2.4)),subject:s.subject})
  }
  if(layers.length)s.inspect.push(focus('layer',point(...layers[0]),point(-.43,.39,.61),.38,true))
  s.inspect.push(focus('stool-base',point(0,.085,0),point(.6,.27,1),form.reach*.64,true))
  model.tags={species:sp.id,archetype:sp.archetype,variant,lod,junctions:joints,supports:supports.map(p=>[...p]),inspect:s.inspect,
    growth:{role:form.role,seed:form.seed,canes:form.canes,suckers:supports.length-form.canes,shoots:shoots.length,...(form.layer?{layers:layers.map(p=>[...p])}:{}),
      leaflets,...(form.sideSpray?{shortShoots}:{}),...s.organs,leaves:space.stats.leaves,turned:space.stats.turns},
    animation:{wind:sp.wind,touchRadius:sp.wind.touchRadius,height:form.height,reach:form.reach}}
  return model
}
