import {spray3d,simplified,silhouette} from './shoot.mjs'
import {Model,limb} from './mesh.mjs'
import {point,arr,line,polar,random,mix,UP,plus,scale,blend,clamp,walkPath,TAU,ramp} from './math.mjs'

// A terminal represents the newest run of growth along its bough.
// A bare sub-pixel tip leaves an island in backlight once the simpler
// crown sheds the neighbouring sprays. Start this run in live wood,
// preserving its outer endpoint, turn and parent at every resolution.
function terminal(sh,path,length,height){
  const reach=sh.along.length()
  const back=Math.min(reach*.81,length*.66,Math.max(0,1.86-reach))
    *Math.max(.7*ramp(6,1.8,height),ramp(.7,.89,sh.t)*ramp(3,8,height))
  if(!back)return
  const a=1-back/length,base=walkPath(path,a)
  const extension=sh.base.clone().sub(base)
  const along=sh.along.clone().add(extension),axis=along.clone().normalize()
  const across=sh.across.clone(),width=across.length()+.42*extension.length()
  across.addScaledVector(axis,-across.dot(axis)).setLength(width)
  const normal=point().crossVectors(across,axis).normalize()
  Object.assign(sh,{a,base,along,across,normal,small:along.length()<.58})
}

// A persistent skeleton. Ring and bough IDs survive density changes and
// reduction. The harvestable dead branches follow the same parent frame.
export function growFir(profile,variant){
  const form=profile.forms[variant],{height:H,radius:R,reach,crown,rings,lean,gaps}=form
  const stream=(...args)=>random(profile.seed,variant,...args)
  const r=stream('stem'),sun=r(0,TAU),bend=sun+r(-.63,.63)
  const broken=form.role==='snag'
  // A whorl has had one more season of lateral growth than the next one.
  // Change the taper and response to weight with the growth form. Older
  // exposed trees can keep a high shoulder. A slender shaded stem grows
  // a narrow spire. The trunk and dead stubs keep their original axes.
  const habit=stream('habit')
  const old=form.role==='veteran',narrow=form.role==='shade'
  const taper=old?.655:narrow?.98:habit(.77,.94)
  const weight=old?.24:narrow?.18:habit(.09,.24)
  const center=t=>polar(bend,H*lean*(t*t*.77+.23*t),t*H)
    .add(polar(bend+1.57,R*(.25*Math.sin(t*7)+.39*Math.sin(t*2.7)),0))
  const maturity=ramp(4.5,12,H)
  const width=t=>R*(.008+Math.pow(Math.max(.001,1-(broken?.66:1)*t),.68)+mix(.3,.54,maturity)*Math.exp(-t*H/(R*1.65)))
  // Continue the flare into a narrower buried core. The uphill and
  // downhill faces of a thick trunk meet a bank at different heights.
  // Leave the origin, crown, branches and collision body in place.
  const heights=[-2.04*R/H,0,...[.32,.82,1.52,2.52,3.8].map(v=>v*R/H)]
  for(let i=1;i<=rings;i++)if(i/rings>heights.at(-1)+.0001)heights.push(i/rings)
  const stem=heights.map(t=>center(Math.max(0,t)).setY(t*H)),radii=heights.map(t=>t<0?1.09*R:width(t))
  const limbs=[],shoots=[]
  for(let j=0;j<rings;j++){
    const ring=stream('ring',j),frac=(j+.46+ring(-.31,.31))/rings
    const count=Math.floor(ring(3.95,7.15)),azimuth=ring(0,TAU)
    const v=clamp((frac-crown)/(1-crown))
    // A year's growth is shared around the stem, with some persistence
    // from one tier to the next. Keep light between the fuller shelves.
    const flush=.886+.167*ring()+.078*Math.cos(2.36*j+bend)
    // Older, crowded branches die in contiguous sectors low in the crown.
    const sector=sun+Math.PI+.54*Math.sin(j*.74)
    for(let i=0;i<count;i++){
      const id=j+'-'+i,b=stream(id)
      const t=clamp(frac+b(-.25,.25)/rings,.018,.994)
      const angle=azimuth+TAU*(i+b(-.31,.31))/count
      const shade=.5+.5*Math.cos(angle-sector)
      const bare=broken||t<crown || b()<gaps*(.48+.82*shade)*(1-.66*v)+.14*shade*(1-v)
      if(bare&&(t*H<Math.max(R*3,.45)||b()<(broken?.38:.51)))continue
      const root=center(t)
      const power=(1-.31*shade*form.sun)*b(.73,1.2)
      const spread=bare?reach*(.96+.12*Math.sin(v*Math.PI))*(1-v**1.45)**(old?.51:.70)
        :reach*(1-v**1.16)**taper*(1+.045*Math.sin(2*Math.PI*v))*flush*(.93+.14*(1-shade))
      // A lateral at the top has had less time to extend than the
      // central leader. Shorten it before growing its side shoots. A
      // mature fork may still approach the leader from one side.
      const run=Math.max(.098,spread*power*(bare?b(.073,broken?1.18:.64):1))
      const remaining=H*(1-t),limit=.045+remaining*.73*mix(1.12,.88,shade)
      const length=bare?run:mix(run,Math.min(run,Math.max(.061,limit)),ramp(.42,.85,t))
      const support=.013*length+.018*R
      const girth=Math.min(width(t)*.43,Math.max(R*.033,support*(bare?1:1+.45*ramp(7,1.8,H))))*b(.69,1.14)
      const ground=ramp(1.42,.24,t*H)
      const loaded=bare?0:weight*(1-v)*(1-ground)
      const pitch=b(-.24,.11)+(bare?.54:.28)*v*v+.24*ground-loaded
      const hook=b(.06,.32)*(bare?1:.76)+.34*loaded,turn=b(-.28,.28)
      // Old limbs retain a few changes in direction where a side shoot
      // took over the tip. Their forks get a separate random stream.
      const segments=bare?Math.ceil(clamp(length*4.8,4,11)):7
      const kink=stream(id,'reaction wood')
      const crook=kink(-.17,.23),shelf=kink(.23,.71),warp=kink(-.09,.12)
      const path=arr(segments+1,k=>{
        const s=k/segments
        const rise=s*pitch+s**3*hook-.155*Math.sin(s*Math.PI)*(1-v)*(1-ground)
        const lateral=(.09*Math.sin(s*5.7)+crook*ramp(shelf-.18,shelf+.13,s))*(bare?1:.36)
        const lift=(warp*Math.sin(s*4.1)+kink(-.022,.025))*(bare?1:.42)*s
        return root.clone().add(polar(angle+turn*s*s+lateral,s*length,length*(rise+lift)))
      })
      const phase=b(),collar=width(t)
      // A broken stub swallowed by later growth is part of the bole.
      // Compare against the axis at its tip, including the bark ridges
      // and the stub radius. Retire it once for all representations.
      if(bare){
        const tip=path.at(-1),v=clamp(tip.y/H)
        if(tip.distanceTo(center(v))<=width(v)*1.065+girth)continue
      }
      limbs.push({id,path,girth,bare,t,phase,collar,length})
      if(bare)continue
      const points=Math.max(2,Math.ceil(length*(H>8?2.45:4.7)))
      const sag=b(.07,.48)*(1-v)*(1-ground)+.87*loaded
      for(let k=0;k<points*2+1;k++){
        const splay=k===points*2?0:(k%2?1:-1)
        const f=stream(id,'spray',k)
        const a=splay===0?1:mix(.14,.86,(k+f(-.5,.5))/(points*2))
        const nominal=Math.max(.16,Math.min(H<4?.54:H<9?.88:1.47,
          length*f(.41,.70)*(1-.37*a)+(splay?.12:.21)))
        const yaw=angle+turn*a*1.58+splay*f(.42,1.26)
        const slope=pitch*.68+f(-.56,.36)+a*(hook+.15)-sag+.3*ground
        const start=walkPath(path,a)
        const size=Math.min(nominal,Math.max(Math.min(.078,H*.02),(H-start.y)*.88+.026))
        const dir=polar(yaw,1,slope).normalize()
        if(!splay)dir.lerp(path.at(-1).clone().sub(path.at(-2)).normalize(),.54).normalize()
        const side=point().crossVectors(dir,UP).normalize().applyAxisAngle(dir,f(-1.04,1.04)*(1-ground*.67))
        const normal=point().crossVectors(side,dir).normalize()
        shoots.push({id:id+'/'+k,parent:id,base:start,along:dir.multiplyScalar(size),across:side.multiplyScalar(size*f(.68,1.06)),normal,
          tint:f(.75,1.12)*(.72+.23*v+.17*(1-shade)),tip:f(-.09,.21)*size,phase,a,t,
          flip:f()<.5?-1:1,small:size<.54,roll:f(-.12,.12),rank:splay===0?0:1+(k+2*j+i)%4})
        if(!splay&&length>.095)terminal(shoots.at(-1),path,length,H)
      }
    }
  }
  if(!broken){
    // Overlapping younger whorls close around the stem. Let the
    // oldest sprays lean away from it as their reach increases.
    const count=Math.round(mix(7,11,ramp(3,10,H))),len=Math.min(.76,H*.14)
    for(let k=0;k<count;k++){
      const r=stream('crown',k),az=k*2.4
      const dir=polar(az,(.09+.106*k)*r(.72,1.32),1).normalize()
      const side=polar(az+Math.PI*.5),size=len*(.81+.037*k)
      shoots.push({id:'crown/'+k,base:center(1-len/H*(1.06+.27*k)),normal:point().crossVectors(side,dir).normalize(),
        along:dir.multiplyScalar(size*1.55),across:side.multiplyScalar(size*(.68+.021*k)),tint:1,tip:.017,phase:.7,a:.26,t:.99,flip:k%2?1:-1,small:true,roll:0,rank:0})
    }
  }
  return {variant,form,stem,radii,limbs,shoots,broken,sun}
}

export function treeMesh(graph,level,atlas){
  const {variant,form,stem,radii,limbs,shoots,broken}=graph
  const {height:H,radius:R}=form
  const tree=new Model('fir-'+variant+'-'+level)
  const bark=tree.part('bark'),needles=tree.part('fir')
  const stemWeight=p=>clamp((Math.max(0,p.y)/H)**1.85)
  // A leaning snag has no crown to conceal the offset of crossed cards.
  // Keep the wood solid even in the final tier to avoid a split trunk.
  if(level===3&&!broken)throw Error('Only snags use a solid distant trunk')
  const sides=[broken?24:H>11?18:14,broken?12:8,broken?7:5,6][level]
  const wood=broken?[.63,.63,.58]:[.86,.77,.71]
  const flare=H<6?.9:1.22
  // Vary the buttress by physical height. The first rings sit centimetres
  // apart, while crown segments can be metres long. Suppress harmonics
  // before they collapse into a zig-zag on the more distant tiers.
  const ridge=(t,dir,a,i,width)=>{
    const y=stem[indices[i]].y
    const flute5=ramp(10,24,width),flute9=ramp(19,48,width)
    const base=1-ramp(0,3.35*R,y)
    const plate=.64*flute5*Math.sin(5*a+variant)+.18*flute9*Math.cos(9*a)+.18*ramp(6,11,width)*Math.cos(3*a-variant)
    return 1+(y<0?.111:.041+mix(.112,.174,ramp(4.5,12,H))*base)*plate
  }
  // Keep the shoulder at grade even on a distant snag. The first
  // (buried) ring alone cannot carry the silhouette from above.
  const indices=stem.map((_,i)=>i).filter(i=>!level||i<=(level===3?1:2)||i%[1,2,4,5][level]===0||i===stem.length-1)
  const fracture=arr(sides,k=>{
    const f=random('fracture',variant,k)
    const a=TAU*k/sides
    const fault=Math.cos(a+.842)
    return R*(.41*fault+.083*Math.cos(3*a-.28)+f(-.13,.098)+
      (k%4===2?f(.048,.36):0)+(k===sides-2?.41:0))
  })
  limb(bark,indices.map(i=>stem[i]),indices.map(i=>radii[i]*(level===3?1.09:1)),sides,{
    cap:level===3,
    tile:flare,taperUV:true,repeats:Math.max(1,Math.round(TAU*R/flare)),u:variant*.138,
    contour:true,flare:level===0?{rings:6,factor:!broken&&H>11?3:2}:null,
    flute:ridge,
    shade:(q,d)=>.84+.13*Math.cos(q.z*7+d.y)*Math.sin(q.x*8),
    color:(t,p)=>blend([.25,.31,.14],wood,ramp(-.1,1.9*R,p.y)),
    wind:(t,p)=>[stemWeight(p),0,0,.5],
    move:(p,i,k)=>{if(broken&&i===indices.length-1)p.y+=fracture[k]}})
  if(level===3){
    // A few long spars carry the outline against the sky. Retain the
    // farthest-reaching limb in each quarter of the original crown, with
    // its actual tip and a root anchored on the simplified centreline.
    const spars=new Map()
    for(const limb of limbs){
      const offset=limb.path.at(-1).clone().sub(limb.path[0])
      const sector=Math.floor((Math.atan2(offset.x,offset.z)/TAU+1)*4)%4
      const area=Math.hypot(offset.x,offset.z)*limb.girth
      if(area>(spars.get(sector)?.area??0))spars.set(sector,{area,limb})
    }
    for(const {limb:branch} of spars.values()){
      const {path,girth,phase}=branch
      const root=trunk(path[0].y)
      limb(bark,[root.p,path.at(-1)],[1.44*girth,.38*girth],3,{
        tile:clamp(7.5*girth,.158,.68),taperUV:true,color:scale(wood,.76),
        wind:(u,p)=>[mix(root.weight,stemWeight(p),u),u*.62,0,phase],cap:true})
    }
    tree.tags={level,source:'fir-'+variant+'-0',representation:'solid snag',spars:spars.size}
    return tree
  }
  if(broken){
    for(let i=0;i<=sides;i++)bark.uv[(bark.count-sides-1+i)*2+1]-=fracture[i%sides]/flare
    brokenEnd(tree,bark,stem,sides,R,level,variant)
  }
  const frames=new Map()
  // Snap joints to the axis of this representation. Skipping trunk rings
  // on a leaning tree can leave the original root outside the reduced stem.
  function trunk(y){
    const j=indices.findIndex(i=>stem[i].y>=y)
    const p=stem[indices[j-1]],q=stem[indices[j]]
    const f=(y-p.y)/(q.y-p.y)
    return {p:line(p,q,f),weight:mix(stemWeight(p),stemWeight(q),f)}
  }
  for(const branch of limbs){
    const {path,bare,phase,girth,t}=branch
    if(level>1&&bare&&!broken)continue
    const {length:L,collar:c}=branch
    const cross=c/L,reach=girth/L
    const detailed=level===0&&t<.66&&cross<.87
    // Bark swells around a low union, carrying further down the trunk on
    // the compression side. Carry weights in branch coordinates even where
    // extra rings are inserted to catch the lip.
    const steps=level===2?(bare?2:1):level?(bare?4:2):path.length-1
    let along=arr(steps+1,k=>k/steps)
    if(detailed){
      // Keep enough distance for the frame to turn without folding the bark
      // back on itself, even when a station almost coincides with a collar.
      const spacing=reach*.6
      const blend=[-.61,.12,.87,2.1,3.8].map(g=>cross+g*reach).filter(a=>a>spacing&&a<1-spacing)
      along=along.filter(a=>a===0||a===1||!blend.some(b=>Math.abs(a-b)<spacing)).concat(blend).sort((a,b)=>a-b)
    }
    const root=trunk(path[0].y)
    const delta=root.p.clone().sub(path[0])
    const axis=along.map(v=>plus(walkPath(path,v),delta,1-v))
    const flange=u=>detailed?1-ramp(-.79,2.44,(u-cross)/reach):0
    const rad=along.map(v=>girth*mix(1.055,bare?.16:.084,v)*(1+1.12*flange(v))*(1+.047*Math.sin(12*v+phase*6)))
    const flex=u=>u*u*.62*ramp(cross,cross+.12,u)
    const wind=along.map((u,j)=>[mix(root.weight,stemWeight(axis[j]),ramp(cross,cross+.23,u)),flex(u),0,phase])
    frames.set(branch.id,{axis,along,wind})
    const pointed=level>0&&!bare&&rad.at(-1)<.008&&rad.at(-1)<rad.at(-2)*.21
    // Keep an under-pixel upper spar visible between clusters. A
    // pointed tip still ends on the true shoot, in the same budget.
    if(level&&!bare&&t>.68){
      const half=Math.min(R*.047,L*.065)*ramp(.68,.92,t)
      for(let k=0;k<rad.length;k++)rad[k]=Math.hypot(rad[k],half*(1-.41*along[k]))
    }
    if(pointed)rad[rad.length-2]+=rad.at(-1)*.49
    limb(bark,axis,rad,detailed?9:level===0?4:3,{
      pointed,
      // Preserve the nine-sided collar. Thin wood out towards the tips
      // can use fewer facets without moving any branch or spray pivot.
      radialError:detailed?.00225:undefined,minSides:4,
      tile:clamp(7.5*girth,.158,.68),taperUV:true,repeats:1,u:phase,
      color:(v,p,i)=>scale(wood,mix(bare?.73:.61,.88,flange(along[i]))),
      flute:(u,n,a)=>1+.068*Math.cos(a*4+phase*6+u*1.52),
      move:(p,i)=>{
        const rim=flange(along[i])
        if(!rim)return
        const local=p.y-axis[i].y
        p.y+=local*rim*(local<0?.42:.155)
      },
      wind:(u,p,j)=>wind[j],cap:bare&&level===0})
    if(bare&&level===0&&L>c+.34){
      const offset=branch.path.at(-1).clone().sub(branch.path[0])
      const theta=Math.atan2(offset.z,offset.x)
      const r=random('spur',variant,branch.id)
      const tips=Math.floor((L-c)*3.1+r(0,.84))
      for(let j=0;j<tips;j++){
        const f=mix(cross,.998,(j+r(.44,.94))/tips)
        const i=along.findIndex(s=>s>=f),u=(f-along[i-1])/(along[i]-along[i-1])
        const base=line(axis[i-1],axis[i],u),az=theta+(j%2?1:-1)*r(.36,1.56)
        const span=clamp((L-c)*r(.14,.46)*(1.26-f),.051,.66)
        const slope=r(-.48,.46),turn=r(-.34,.38)
        const path=arr(4,k=>{
          const v=k/3
          return plus(base,polar(az+turn*v,span*v,span*v*(slope+.46*v*v)))
        })
        const w=wind[i-1].map((x,k)=>mix(x,wind[i][k],u))
        const R0=mix(rad[i-1],rad[i],u)*r(.32,.54)
        limb(bark,path,[R0,.69*R0,.41*R0,.21*R0],4,{tile:.139,taperUV:true,color:scale(wood,.63),
          wind:(v,p)=>[mix(w[0],stemWeight(p),v),w[1]+.077*v,0,phase],cap:true})
      }
    }
  }
  const keep=level?silhouette(graph,atlas)[level===1?'medium':'far']:null
  let buds=0,attached=0
  for(const sh of shoots){
    const {phase,base,tint,small,a}=sh
    if(keep&&!keep.has(sh))continue
    const shade=small?[.92,1,.95]:[.83,.98,.92]
    const branches=small?'fan':'bough'
    const parent=frames.get(sh.parent)
    let rest,w0,w1
    if(sh.parent!=null){
      if(!parent)throw Error('Missing fir branch '+sh.id)
      attached++
      const {along:keys,axis,wind}=parent
      const j=keys.findIndex(x=>x>=a),f=(a-keys[j-1])/(keys[j]-keys[j-1])
      rest=line(axis[j-1],axis[j],f)
      w0=mix(wind[j-1][0],wind[j][0],f)
      w1=mix(wind[j-1][1],wind[j][1],f)
    }else{
      const root=trunk(base.y)
      rest=root.p;w0=root.weight;w1=0
    }
    const wind=(s,x,p)=>[mix(w0,stemWeight(p),s),w1+.25*s,s*.42,phase]
    if(!level)buds+=spray3d(needles,atlas,variant,sh,rest,scale(shade,tint),wind,level)
    else simplified(needles,atlas[branches],sh,rest,scale(shade,tint),wind,level,form,variant)
  }
  const inspect=[]
  const aim=(name,p,off,width,requires)=>inspect.push({name,point:p.toArray(),eye:plus(p,off).toArray(),width,requires})
  aim('flare',stem[3],polar(.57,5.9*R,-.41*R),4.34*R,['bark'])
  // Sight along a low attachment from below, then approach an outer spray
  // from outside the outline. Both are selected from this growth graph.
  const longest=list=>list.reduce((a,b)=>a.path.at(-1).distanceTo(a.path[0])>b.path.at(-1).distanceTo(b.path[0])?a:b)
  const low=limbs.filter(l=>l.bare&&l.t<.55)
  const branch=longest(low.length?low:limbs)
  const dir=branch.path.at(-1).clone().sub(branch.path[0])
  const p=walkPath(branch.path,clamp((branch.collar+branch.girth*.53)/branch.length))
  const az=Math.atan2(dir.z,dir.x)
  aim('branch-collar',p,polar(az+1.01,2.98*R,-.9*R),Math.max(1.85*R,branch.girth*12),['bark'])
  Object.assign(inspect.at(-1),{requires:['bark'],tolerance:R*.45,search:true})
  if(shoots.length){
    const outside=shoots.filter(s=>s.rank===0&&s.t<.79)
    const spray=(outside.length?outside:shoots).reduce((a,b)=>Math.hypot(a.base.x,a.base.z)>Math.hypot(b.base.x,b.base.z)?a:b)
    const a=Math.atan2(spray.base.z,spray.base.x),size=spray.along.length()
    aim('needle-spray',plus(spray.base,spray.along,.49),polar(a+.8,size*1.17,size*.87),size*1.21,['fir'])
    aim('bough-underside',spray.base,polar(a-.53,size*.43,-size*.73),size*.88,['fir'])
  }
  aim('leader',stem.at(-1),polar(2.31,R*6,R*4),Math.max(R*5.64,.72),[broken?'bark':'fir'])
  if(broken){
    const c=stem.at(-1)
    aim('exposed-core',c,polar(.5,1.49*R,2.4*R),R*1.94,['bark','heartwood'])
    Object.assign(inspect.at(-1),{search:true,tolerance:R*.66})
    aim("fracture-above",c,polar(-1.28,R*.62,3.98*R),R*1.89,["heartwood"])
  }
  tree.tags={growth:form.role,level,variant,height:H,radius:R,root:[0,0,0],axes:limbs.length,shoots:shoots.length,buds,attached,inspect}
  return tree
}


// Reuse the transported and torn rim exactly, including its deformation
// weights. A narrow sapwood lip turns into a recessed, fractured radial cap.
function brokenEnd(tree,bark,stem,sides,radius,level,variant){
  const face=tree.part('heartwood'),center=stem.at(-1)
  const first=bark.count-sides-1
  const p=arr(sides,k=>point().fromArray(bark.p,(first+k)*3))
  const origin=plus(center,UP,-radius*.281)
  const layers=level===0?[1,.92,.73,.32,0]:[1,.76,0]
  const rings=layers.map((gain,i)=>arr(sides,k=>{
    const r=random('core',variant,i,k)
    const v=line(origin,p[k],gain)
    if(i>0&&gain>0)v.y+=radius*(i===1?r(.014,.081):r(-.125,.015))
    return v
  }))
  const root=arr(4,n=>bark.wind[first*4+n]/255)
  const colour=[[.34,.33,.31],[.73,.76,.82],[.51,.53,.58],[.45,.44,.42],[.28,.25,.22]]
  const vertex=(i,k,n)=>{
    const a=TAU*k/sides,t=layers[i]
    const axis=center.clone().sub(stem.at(-2)).normalize()
    const l=rings[i][(k+sides-1)%sides],r=rings[i][(k+1)%sides]
    const inner=rings[Math.min(layers.length-1,i+1)][k],outer=rings[Math.max(0,i-1)][k]
    const normal=t>0?point().crossVectors(r.clone().sub(l),inner.clone().sub(outer)).normalize():axis
    normal.lerp(axis,.26+.52*(1-t)).normalize()
    if(t>.72)normal.lerp(n,.21).normalize()
    return face.vertex(rings[i][k],normal,.5+.481*t*Math.cos(a),.5+.481*t*Math.sin(a),
      colour[t===0?4:i],root)
  }
  for(let i=0;i<rings.length-1;i++)for(let k=0;k<sides;k++){
    const j=(k+1)%sides
    const a=rings[i][k],b=rings[i][j],c=rings[i+1][k]
    const normal=point().crossVectors(b.clone().sub(a),c.clone().sub(a)).normalize()
    const l=vertex(i,k,normal),r=vertex(i,j,normal),inner=vertex(i+1,k,normal)
    face.i.push(l,r,inner)
    if(layers[i+1]>0)face.i.push(r,vertex(i+1,j,normal),inner)
  }
}
