// A divided crown for open-grown trees. Each branch has a permanent identity
// and *knots*, shared by its parent surface, daughter branches and wind. Detail
// can change ring widths and collars but never the location of a fork.
import assert from 'node:assert/strict'
import {Model} from './mesh.mjs'
import {ringSides} from './branch-family.mjs'
import {growStem,junctionStats} from './shoot-junction.mjs'
import {arr,clamp,mix,noise,point,polar,plus,ramp,scale,still,TAU,UP} from './math.mjs'

const fullSides=[[104,31,14],[18,10,7],[9,6,4],[5,4,3],[4,3,3]]
const lightSides=[[28,13,7],[11,7,5],[7,4,3],[5,4,3],[4,3,3]]
const gold=2.39996323

// Start with the bearings of the shoot. Between them restore the knot
// with the largest combined error in the centreline and taper until
// both fit the allowance. An attached twig keeps its exact wind pin.
function stemKnots(path,radii,pins,tolerance){
  const keep=[...pins].sort((a,b)=>a-b)
  const line=point(),offset=point()
  for(let n=1;n<keep.length;){
    const a=keep[n-1],b=keep[n]
    let worst=tolerance,cut
    if(b>a+1){
      line.subVectors(path[b],path[a])
      const squared=line.lengthSq()
      for(let j=a+1;j<b;j++){
        offset.subVectors(path[j],path[a])
        const t=squared?clamp(offset.dot(line)/squared):0
        const loss=offset.addScaledVector(line,-t).length()+Math.abs(mix(radii[a],radii[b],t)-radii[j])
        if(loss>worst){worst=loss;cut=j}
      }
    }
    if(cut)keep.splice(n,0,cut)
    else n++
  }
  return keep.length===path.length?null:keep
}

const fanKnot=(i,count)=>2+Math.floor(i*5/count)

export function spreadingCrown(sp,form,variant,lod,env,{growWoodStem,windTuple}){
  const {height:H,radius:R,reach,stream,stems,branches,roots,lean,sweep,depth,fork,breakage}=form
  assert(H>R*12&&reach>R*6,'Check crown height, trunk radius and reach in metres')
  const sides=form.slender?lightSides:fullSides
  const distant=form.slender&&lod===2
  const model=new Model([sp.id,variant,lod].join('-')),wood=model.part(sp.woodMat)
  const report=junctionStats(),supports=[],tips=[],wounds=[],leaders=[],arms=[]
  const whorl=form.whorl??0,rootPin=form.rootPin??.12
  const layered=form.crownBase!==undefined
  assert(!layered||!whorl,'Choose either spiral branch levels or whorls')
  const shade=stream('crown')
  const axis=env?.lightAzimuth??(sweep==null?shade(0,TAU):sweep*TAU/360)
  const offset=polar(axis,H*lean*(env?.leanBoost??1))
  const floor=env?.supportFloor??(()=>0)
  const phase=stream('bend')()
  // Branch weights are spatial so adjoining knots coincide in *all* four
  // channels. The thicker a shaft is for its height, the less it heaves.
  const stiffness=clamp(.029*H/R,.52,1.3)
  function wind(p){
    const t=p.y/H
    if(t<=rootPin)return still
    const arm=Math.hypot(p.x-t*offset.x,p.z-t*offset.z)/reach
    return windTuple(sp.wind,clamp((t-rootPin)/(1-rootPin))*stiffness**.5,
      clamp(arm*1.11)*ramp(.14,.55,t),0,phase)
  }
  function stem(key,path,radii,order,parent,{dead=false,buried=false,broken=false}={}){
    if(form.tipRadius&&order>=2&&!dead&&!buried&&!broken){
      // Reserve a small cross-section for the shoot carrying the leaves.
      // Taper the remaining area normally. The fork, its parent socket
      // and the order of the radii stay fixed.
      const base=radii[0],core=Math.min(.52*base,form.tipRadius)
      const share=1-(core/base)**2
      for(let j=1;j<radii.length;j++)radii[j]=Math.sqrt(share*radii[j]**2+core**2)
    }
    const r=stream('grain',key),groove=r(0,TAU)
    const coarse=order<2||buried
    const color=dead?[.42,.41,.38]:order<3?sp.woodTint:[.89,.94,.98]
    const strip=dead||order<3?3:sp.barkStrip
    const fluted=order<3
    const join={parent:parent?.socket,report,support:order<4&&!buried&&!broken,detail:lod===0&&order<4}
    const start=wood.count
    const grooved=order===0&&lod===0&&form.fissures>0
    // Irregular furrows run with the long axis. Their depth eases out
    // above the upper fork. Darken the actual indent, including its seam.
    function cleft(a,t){
      const warp=noise(Math.cos(a)*5+3,Math.sin(a)*5+t*4,291)
      return (.5+.5*Math.sin(29*a+warp*5+t+groove))**2.5
    }
    const light=form.slender&&lod===1&&!dead&&!broken&&!buried&&order>=2
    const pointed=order===4||light||distant&&order>=2&&!broken&&!buried
    const ring=sides[order][lod]
    const steps=lod&&form.slender&&!broken?ringSides(ring,radii[0],H*(distant?.002:.00065),order===0):ring
    const options={
      color:scale(color,r(.77,1.05)),vStart:r(),cap:!buried&&!pointed,pointed,
      wind:buried?()=>still:(_,p)=>wind(p),
      flute:fluted?(t,d,a)=>1+(.057+(buried?.043:.16)*(1-t)**5)*Math.sin(4*a+groove+1.4*t)
        +.043*Math.sin(7*a-2*t+groove)+(grooved?form.fissures*(.031-.086*cleft(a,t)*(1-t*.58)):0):undefined,
      shade:fluted?(p,d,t)=>.66+.11*d.y+.58*noise(p.x*19+p.z*21,p.y*2.7,832)
        -form.fissures*(.24*Math.abs(Math.sin(9*Math.atan2(d.z,d.x)+groove+t*4))**6
        +(grooved?.33*cleft(Math.atan2(-d.z,d.x),t):0)):undefined
    }
    if(broken){
      const axis=path.at(-1).clone().sub(path.at(-2)).normalize()
      options.move=(q,p,i,t)=>{
        if(t!==1)return
        const grain=noise(q.x*63-q.z*71,q.y*57,925)
        q.addScaledVector(axis,(grain-.5)*radii.at(-1)*1.6)
      }
    }
    // Preserve every bearing. Add bark sampling rows only in the close
    // model. New rows interpolate the same centreline and bend field.
    let socket
    if(coarse){
      // A few long, shallow ridges at the base need true contour normals.
      // Keep their grain in one shared bark strip for all cambium sizes.
      const rings=[],widths=[]
      for(let j=0;j<path.length;j++){
        if(distant&&buried&&j%2)continue
        rings.push(path[j]);widths.push(radii[j])
        if(!grooved||j===path.length-1)continue
        const n=Math.ceil(path[j].distanceTo(path[j+1])/.35)
        for(let k=1;k<n;k++){
          rings.push(path[j].clone().lerp(path[j+1],k/n))
          widths.push(mix(radii[j],radii[j+1],k/n))
        }
      }
      socket=growStem(wood,rings,widths,steps,{
        ...options,pith:true,contour:true,repeats:1,tile:clamp(radii[0]*9,.7,2.4),v:options.vStart
      },join)
      for(let j=start;j<wood.count;j++)wood.uv[j*2]=strip*.25+.008+.234*wood.uv[j*2]
    }else{
      // Collapse only an unbranched final internode. Keep both of its
      // bearings. At larger shoots place the cap hub exactly on the bud.
      // Preserve the nodes that carry laterals, even on a distant
      // stem. Only a terminal twig can be reduced to a straight line.
      let pick
      if(light){
        const pins=new Set([0,path.length-1])
        // The two twigs on a fan start at knots 1 and 2. Fans on an
        // arm start where the growth loop below placed them.
        if(order===3){pins.add(1);pins.add(2)}
        if(order===2)for(let i=0;i<form.fans;i++)pins.add(fanKnot(i,form.fans))
        pick=stemKnots(path,radii,pins,H*.002)
      }
      else if(order===4&&lod===2)pick=[0,path.length-1]
      else if(distant&&order===3)pick=[0,1,2,4]
      else if(distant&&order===2){
        const keep=new Set([0,2,path.length-1])
        if(buried)keep.add(path.length-3)
        if(!dead&&!broken)for(let i=0;i<form.fans;i++)keep.add(fanKnot(i,form.fans))
        pick=[...keep].sort((a,b)=>a-b)
      }
      socket=growWoodStem(wood,pick?pick.map(j=>path[j]):path,
        pick?(order===4?[radii[0],0]:pick.map(j=>radii[j])):radii,steps,strip,options,join)
      if(!pointed&&!dead&&!broken)path.at(-1).toArray(wood.p,3*(wood.count-1))
    }
    if(broken)for(let k=wood.count-1-steps;k<wood.count;k++){
      wood.c.splice(k*4,3,200,138,84)
    }
    return {path,radii,socket,key}
  }

  // Submerged base, flaring first internodes, then an upright primary shaft.
  const h0=H*(whorl?.9-.18*depth:layered?.79-.17*depth:.78-.3*depth),forkAt=H*fork
  const main=[-Math.max(.22,1.61*R),0,.7*R,1.8*R,...arr(8,i=>mix(1.8*R,h0,(i+1)/8))]
    .map((y,i)=>{
      const t=Math.max(0,y/h0)
      const p=point(0,y,0).addScaledVector(offset,t*t*.72)
      if(i>=3)p.addScaledVector(polar(axis+1.6),H*.026*t*Math.sin(t*7))
      return p
    })
  // Species may turn the bole before roots and forks take their sockets.
  form.bole?.(main)
  const trunk=stem('shaft',main,[1.34,1.38,1.24,1.09,1,.96,.93,.91,.86,.69,.5,.21].map(x=>R*x),0)
  supports.push(main[0])
  for(let i=0;i<roots;i++){
    const r=stream('root',i),a=axis+i*TAU/roots+r(-.22,.22)
    const length=R*r(3.64,5.22),bow=r(-.26,.26)
    const bury=Math.max(.194,1.2*R)
    const path=[main[3],...[.22,.34,.47,.59,.78,1].map((t,j)=>{
      const q=polar(a+bow*Math.sin(4*t)+r(-.054,.054),length*t)
      q.y=floor(q.x,q.z)+[.78*R,.42*R,.14*R,.024*R,-.44*bury,-bury][j]
      return q
    })]
    stem('root'+i,path,[.68,.56,.47,.36,.25,.13,.06].map(x=>R*x),2,trunk,{buried:true})
    supports.push(path.at(-1))
  }

  // A leader supplies a sector of the upper canopy. Fork height and crown
  // depth change independently. A young round tree and an old flat one can
  // have the same rooting habit.
  const bearing=stream('orientation')(0,TAU)
  const forkIndex=clamp(main.findIndex(p=>p.y>=forkAt),4,whorl?10:8)
  for(let i=0;i<stems;i++){
    const r=stream('leader',i),az=bearing+i*TAU/stems+r(-.19,.19)
    if(i===0){
      leaders.push({az,stem:trunk,start:Math.max(forkIndex,6)})
      continue
    }
    const start=main[forkIndex+(i-1)%2],run=reach*r(.23,.39)
    const rise=Math.max(H*.17,h0-start.y+r(-.065,.047)*H)
    const path=arr(7,k=>{
      const t=k/6
      return plus(start,polar(az),run*t*(1+.11*Math.sin(6*t)))
        .addScaledVector(UP,rise*t).addScaledVector(offset,.42*t*t)
        .addScaledVector(polar(az+1.57),run*.086*Math.sin(7*t))
    })
    const shaft=stem('leader'+i,path,[.67,.63,.54,.48,.42,.3,.11].map(x=>R*x),1,trunk)
    leaders.push({az,stem:shaft,start:2})
  }

  const gap=axis+TAU*.5
  const distance=a=>Math.abs(Math.atan2(Math.sin(a),Math.cos(a)))
  const ceiling=(p,az)=>{
    const f=Math.hypot(p.x-offset.x,p.z-offset.z)/reach
    return H*clamp(.911-depth*f*f+.038*Math.sin(az*3+bearing)+.024*Math.cos(az*7),.43,1)
  }
  // Old scars and dead laterals remain below the live crown. Breakage
  // clips entire boughs on one side of the tree, including their daughters.
  function stub(parent,start,az,run,width,key,broken=false){
    const r=stream('scar',key)
    const altitude=r(-.24,.39),sag=r(-.19,.17)
    // Let the first internode emerge straight from its compression collar,
    // then kink. A sharp turn at the shoulder can fold its underside in.
    const path=[start,...[.21,.39,.61,.8,1].map(t=>plus(start,polar(az+sag*t+r(-.045,.045)),run*t)
      .addScaledVector(UP,run*(altitude*t+r(-.039,.039)+.051*Math.sin(t*7))))]
    path[1].lerpVectors(start,path[2],.54)
    const radii=(broken?[1,.97,.92,.86,.75,.64]:[1,.82,.71,.53,.42,.29]).map(x=>width*x)
    const snag=stem(key,path,radii,2,parent,{dead:!broken,broken})
    if(broken)wounds.push(snag)
    else if(!distant)for(const sign of [-1,1]){
      const root=path[sign<0?2:4],direction=az+sign*r(.49,1.35),pitch=r(-.56,.36)
      stem(key+sign,[root,...[.12,.19,.28,.37].map(t=>plus(root,polar(direction+r(-.12,.12),1,pitch+r(-.11,.11)),run*t))],
        [width*.41,width*.31,width*.18,width*.13,width*.057],3,snag,{dead:true})
    }
  }
  for(let i=0;i<form.dead;i++){
    const r=stream('dead',i)
    const long=i%3===2
    const run=reach*(long?r(.35,.47):r(.09,.29))
    const thickness=R*(long?r(.34,.48):r(.19,.37))
    stub(trunk,main[Math.max(4,forkIndex-1)+i%4],bearing+gold*i,run,thickness,'old'+i)
  }

  for(const [i,{stem:shaft,az}] of leaders.entries()){
    tips.push({at:shaft.path.at(-1),az,key:'apex'+i})
  }
  for(let b=0;b<branches;b++){
    const key='arm'+b,r=stream(key)
    // Whorled axes radiate in staggered groups up a clear bole. Successive
    // groups reach less far. Lower branches sweep out almost horizontally.
    const group=whorl?Math.floor(b/whorl):0
    // A long unbrowsed skirt starts below the division of the leaders.
    // Order arms by height and spiral their azimuth to avoid shelves.
    const rank=layered?(b+r(.05,.95))/branches:group/Math.max(1,Math.ceil(branches/(whorl||1))-1)
    const az=whorl?bearing+TAU*(b/whorl)+group*gold+r(-.14,.14):
      layered?bearing+b*gold+r(-.49,.49):bearing+TAU*(b+r(-.28,.28))/branches
    const host=leaders.reduce((best,q)=>distance(q.az-az)<distance(best.az-az)?q:best)
    const liftOff=layered?mix(Math.max(H*form.crownBase,1.9*R),h0,rank**1.18):0
    const shaft=layered&&liftOff<host.stem.path[0].y+R?trunk:host.stem
    let slot
    if(layered){
      const first=shaft===trunk?3:0,y0=shaft.path[first].y
      const t=clamp((liftOff-y0)/(shaft.path.at(-1).y-y0))
      slot=mix(first,shaft.path.length-1.08,t)
    }else if(whorl)slot=mix(host.start,shaft.path.length-1.31,rank)+r(-.16,.16)
    else slot=r(host.start,shaft.path.length-1.08)
    const j=Math.floor(slot)
    const base=shaft.path[j].clone().lerp(shaft.path[j+1],slot-j)
    const woodRadius=Math.min(mix(shaft.radii[j],shaft.radii[j+1],slot-j)*r(.63,.91),.49*R)
    const extent=reach*r(.61,.84)*(whorl?1.12-.46*rank:layered?.47+.62*Math.sin(Math.PI*(.17+.8*rank)):1)
    const factor=env?.boughScale?.(base.x,base.y,base.z,Math.cos(az),Math.sin(az),extent)??1
    if(distance(az-gap)<breakage*Math.PI||factor<.2){
      stub(shaft,base,az,reach*r(.18,.31),woodRadius,key,true)
      continue
    }
    const target=plus(offset,polar(az),extent*factor)
    target.y=whorl?mix(base.y,ceiling(target,az),rank*.73)+H*r(-.031,.057):
      layered?mix(base.y,H,.09+.58*rank+r(-.071,.074)):ceiling(target,az)-H*r(.036,.122)
    const delta=target.clone().sub(base)
    // A crowded tip may be only centimetres from a wide leader. Bend
    // perpendicular to its *remaining* arm and scale thickness with growth.
    if(delta.length()<R)delta.addScaledVector(polar(az),2*R)
    const travel=delta.length(),width=Math.min(woodRadius,.067*travel)
    const across=delta.clone().cross(UP).normalize()
    const lift=across.clone().cross(delta).normalize()
    const bend=r(-.19,.19),bow=r(-.23,.22)
    const path=arr(8,k=>{
      const t=k/7
      const wave=Math.sin(t*Math.PI)*travel
      return plus(base,delta,t).addScaledVector(lift,wave*(bow*delta.y/travel+r(-.034,.034)))
        .addScaledVector(across,wave*(bend+r(-.039,.039)))
    })
    const radii=[1,.91,.78,.62,.52,.39,.24,.073].map(x=>width*x)
    form.bough?.(key,path,radii)
    const arm=stem(key,path,radii,2,shaft)
    arms.push(arm)
    tips.push({at:path.at(-1),az,key})
    // Split each arm into a fan. Follow the shared ceiling, with its own
    // pockets, low runners and occasional inner gaps.
    for(let i=0;i<form.fans;i++){
      const branch=key+'/'+i,pick=stream('fan',branch)
      const side=i%2?1:-1,k=fanKnot(i,form.fans)
      const at=path[k],yaw=az+side*pick(.66,1.54)
      const run=reach*factor*pick(.17,.33)
      const end=plus(at,polar(yaw),run)
      end.y=ceiling(end,az)-H*pick(.04,.116)
      if(layered)end.y=at.y+run*pick(-.21+rank*.45,1.14+rank*.61)
      if(whorl)end.y=clamp(end.y,at.y-.21*run,at.y+run*pick(.27,.97))
      const rise=end.y-at.y
      const axial=polar(yaw+TAU/4)
      const fan=arr(5,l=>{
        const t=l/4
        return plus(at,polar(yaw),run*t).addScaledVector(UP,rise*t+run*.066*Math.sin(5.5*t))
          .addScaledVector(axial,run*pick(-.13,.13)*Math.sin(t*Math.PI))
      })
      if(whorl||layered)fan[1].lerp(fan[0].clone().lerp(fan[2],.5),.74)
      const width=Math.min(arm.radii[k]*pick(.6,.81),run*.086)
      const shoot=stem(branch,fan,[1,.8,.58,.34,.104].map(x=>width*x),3,arm)
      tips.push({at:fan[4],az:yaw,key:branch})
      for(let n=0;n<2;n++){
        const key=branch+'/'+n,draw=stream('twig',key)
        const azimuth=yaw+(n%2?side:-side)*draw(.77,1.94)
        const root=fan[n+1],length=reach*factor*draw(.072,.18)
        const high=clamp(ceiling(root,az)-root.y+H*draw(-.079,.024),-.17*length,1.1*length)
        const out=polar(azimuth,length,high)
        const twig=[root,plus(root,out,.47).addScaledVector(UP,-.12*length),plus(root,out)]
        const tall=shoot.radii[n+1]*draw(.53,.71)
        stem(key,twig,[tall,tall*.56,tall*.17],4,shoot)
        tips.push({at:twig[2],az:azimuth,key})
      }
    }
  }
  return {model,wood,report,tips,arms,wind,supports:supports.map(p=>p.toArray()),wounds,trunk,fork:main[forkIndex]}
}
