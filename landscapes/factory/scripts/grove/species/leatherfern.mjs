// Acrostichum danaeifolium. Broad leathery pinnae alternate along each
// stout arching rachis. The terminal pinna and the central unfurling
// fiddleheads keep their own silhouettes even in the far representation.
import {join} from 'node:path'
import {Model,limb} from '../mesh.mjs'
import {bladeAtlas} from '../blade-atlas.mjs'
import {leaf} from '../broadleaf.mjs'
import {bladeProfile,foldedBlade} from '../blade-profile.mjs'
import {bladeReach,rib} from '../leaf-axis.mjs'
import {detail} from '../strap-leaf.mjs'
import {arr,blend,clamp,mix,plus,point,polar,random,ramp,scale,still,TAU,UP,walkPath} from '../math.mjs'

const file='leatherfern.cutout.png'
// The narrow rounded shoulder, blunt tip and shallow waves distinguish
// these from toothed temperate fern pinnae and from elliptical leaves.
const oblong=(width,bow)=>t=>({
  half:width*(1+.036*Math.cos(t*22+bow*91))*(.91+.14*t)
    *Math.pow(ramp(0,.114,t)*(1-ramp(.827,1,t)),.31),
  bend:bow*Math.sin(Math.PI*t)*(.68+.59*t)
})
const blades=[
  {source:'salal',gain:[.91,1.19,.9],form:oblong(.137,.024),midrib:[153,175,81],vein:.63,wear:.056},
  {source:'flush',gain:[1.03,1.18,.74],form:oblong(.11,-.028),midrib:[200,207,122],wear:.017},
  {source:'patina',gain:[1.13,1.13,.81],form:oblong(.14,-.024),midrib:[194,185,93],vein:.7,wear:.12},
  {source:'patina',gain:[1.72,.69,.52],form:oblong(.121,.011),midrib:[189,130,67],vein:.51,wear:.31}
]
export const atlasGroups={
  'leatherfern-pinnae':{file,width:512,height:512,rgba8Mips:1398101,blockMips:349525,
    cutout:true,windGrid:0,sources:['salal','flush','patina'],compile:dir=>bladeAtlas(join(dir,file),blades)}
}
export const spec={
  id:'leatherfern',label:'Giant leather fern',scientific:'Acrostichum danaeifolium',
  biome:'wetland',biomes:['tropical'],archetype:'fern',layer:'ground',
  variants:[0,1,2],atlas:['leatherfern-pinnae'],foliageMat:'leatherfern',leafSlot:0,
  ranges:[6,17,50],pitch:1.04,crownRadius:.84,stemRadius:.095,soilDepth:.12,
  niche:{dy:[-.24,1.71],slope:[0,.48],moisture:[.51,1],sun:[.13,.91],shade:[.14,.91],trail:.47,affinity:'marsh-bank'},
  wind:{stem:.49,branch:.64,flutter:.8,gust:.76,touchRadius:.51},
  transmission:[.32,.56,.67,.26],roughness:{foliage:.49},
  forms:[
    {role:'rosette',height:.72,spread:.055,fronds:8,pairs:8},
    {role:'bank',height:1.28,spread:.092,fronds:12,pairs:10},
    {role:'thicket',height:1.91,spread:.14,fronds:16,pairs:12}
  ],
  generators:['blade-atlas','blade-profile','leaf-fit','leaf-axis','broadleaf','strap-leaf','specimen-sheet'],estMeshKiB:752,libraryMeshKiB:1344
}

const growth=2.39996323
// Stipes use the pale part of the young leaf scan. Keep all geometry on
// one material and draw, including the cinnamon sheaths around the crown.
function stalk(surface,path,radii,sides,weight,color,scaleLeaf=false){
  const first=surface.count
  let length=0
  for(let i=1;i<path.length;i++)length+=path[i].distanceTo(path[i-1])
  limb(surface,path,radii,sides,{wind:weight,color,pointed:true,tile:length,repeats:1})
  for(let i=first*2;i<surface.uv.length;i+=2){
    const t=i===surface.uv.length-2?1:clamp(-surface.uv[i+1])
    surface.uv[i]=.733+surface.uv[i]*.024
    surface.uv[i+1]=(scaleLeaf?.87:.37)-.21*t
  }
}

function crozier(surface,height,angle,lod,wind,phase,shapes){
  const side=polar(angle)
  const radius=.036*height
  const head=plus(point(0,height*.89,0),side,height*.12)
  const steps=[23,15,11][lod]
  const path=[point(0,-.053,0),plus(point(0,height*.26,0),side,height*.042),head]
  for(let k=1;k<=steps;k++){
    const a=TAU*1.25*k/steps
    const r=radius*(1-.79*k/steps)
    path.push(plus(head,side,radius-r*Math.cos(a)).addScaledVector(UP,r*Math.sin(a)))
  }
  const widths=path.map((_,i)=>height*mix(.009,.0045,ramp(1,steps+2,i)))
  const motion=p=>wind(clamp(p.y/height),phase)
  const colour=t=>blend([.47,.53,.26],[1,.84,.42],ramp(0,.2,t))
  if(lod===2){
    const edges=path.map((_,k)=>{
      const run=path[Math.min(path.length-1,k+1)].clone().sub(path[Math.max(0,k-1)])
      return point().crossVectors(polar(angle+TAU/4),run).normalize()
    })
    rib(surface,path,widths,edges,[.733,.16,.757,.37],(_,p)=>motion(p),colour)
  }else stalk(surface,path,widths,lod?4:6,(_,p)=>motion(p),colour)
  // Tiny still-folded pinnae spiral around the fresh growth. Alternate
  // sides and keep their wind phase on the host's tightly coiled tip.
  if(lod===0){
    const r=random('coiled-pinnae',angle)
    const axis=polar(angle+TAU/4)
    for(let i=2;i<path.length-1;i++){
      const start=path[i],sign=i%2?1:-1
      const forward=path[i+1].clone().sub(path[i-1]).normalize()
      const out=point().crossVectors(axis,forward).normalize()
      const direction=plus(forward,axis,sign*.56).addScaledVector(out,.53).normalize()
      const across=point().crossVectors(direction,out).normalize()
      const normal=point().crossVectors(across,direction)
      const size=radius*mix(1.34,.34,i/steps)*r(.83,1.14)
      leaf(surface,shapes[r()<.85?1:2],start,direction.multiplyScalar(size),across,normal,
        [1,.94,.71],motion(start),-.21,.19,r(-.23,.23))
    }
  }
  return detail('fiddlehead',plus(head,side,radius),polar(angle+TAU/4,1,.05),radius*5.8)
}

export function grow(sp,variant,lod=0,env,helpers){
  const {height,spread,fronds,pairs}=sp.forms[variant]
  const model=new Model([sp.id,variant,lod].join('-'))
  const part=model.part(sp.foliageMat)
  const az=random('acrostichum',variant)(0,TAU)+(env?.lightAzimuth??0)
  const shapes=bladeProfile(blades,lod)
  // The terminal frond defines the top of the animated bounds. Share its
  // outline and the final rachis station even when reducing the other pairs.
  const summit=bladeProfile(blades,1)
  const wind=(t,p)=>helpers.windTuple(sp.wind,t,t*t,.24*t*t,p)
  // The crozier stands at the centre, but each frond rises from mud
  // at a separate point on the creeping rhizome.
  const inspect=[],supports=[[0,-.053,0]]
  let close,ankle,best=-Infinity
  for(let i=0;i<fronds;i++){
    const r=random('acrostichum-frond',variant,i)
    const age=i/(fronds-1),phase=r(.06,.94)
    const angle=az+growth*i+r(-.18,.18)
    const root=polar(angle,spread*(.17+.83*age),-.053)
    supports.push(root.toArray())
    const reach=bladeReach(env,angle,height*r(.79,.98)*mix(1,.79,ramp(.7,1,age)))
    const lean=age*r(.54,.91)+.027
    const bend=r(.14,.46)+ramp(.3,1,age)*r(.74,1.1)
    const curve=r(-.24,.24),roll=r(-.64,.64)
    const radius=height*r(.007,.01)
    const segs=[12,8,5][lod]
    const axis=t=>{
      const a=lean+bend*t*t
      return polar(angle+curve*t,Math.sin(a),Math.cos(a))
    }
    const full=[root]
    for(let k=0;k<36;k++)full.push(plus(full[k],axis((k+.5)/36),reach/36))
    const path=arr(segs+1,k=>walkPath(full,k/segs))
    const widths=path.map((_,k)=>radius*mix(1.7,.52,(k/segs)**.51))
    // Keep an entire cross section still if its lowest edge meets mud.
    const motion=t=>{
      const k=Math.round(t*segs)
      return path[k].y<=widths[k]+.001?still:wind(t,phase)
    }
    const stipe=t=>blend([.36,.27,.12],[.99,.84,.47],ramp(0,.41,t))
    if(lod===2){
      const sides=path.map((_,k)=>polar(angle+curve*k/segs+TAU/4).applyAxisAngle(axis(k/segs),roll*k/segs))
      rib(part,path,widths,sides,[.733,.16,.757,.37],motion,stipe)
    }else stalk(part,path,widths,lod?3:5,motion,stipe)
    // The annular bases of old fronds remain on the damp bank.
    if(lod===0){
      const shoe=plus(root,polar(angle),radius*2.7).addScaledVector(UP,height*.096)
      const sheath=random('acrostichum-sheath',variant,i)
      const tip=plus(shoe,polar(angle),radius*5).addScaledVector(UP,height*sheath(.023,.11))
      stalk(part,[root,shoe,tip],[radius*2.31,radius*1.78,0],4,
        ()=>still,[.78,.53,.25],true)
    }

    const n=pairs-(i%3===0?1:0)
    for(let j=0;j<=2*n;j++){
      const terminal=j===2*n
      const t=terminal?1:.235+.701*(j+r(-.27,.27))/(2*n-1)
      const origin=walkPath(path,t)
      const tangent=axis(t)
      const across=polar(angle+curve*t+TAU/4).applyAxisAngle(tangent,roll*t)
      const face=point().crossVectors(across,tangent)
      const sign=j%2?1:-1
      const dir=terminal?tangent:plus(across.clone().multiplyScalar(sign),tangent,.27+t*t*.53+r(-.11,.16))
        .addScaledVector(face,r(-.14,.24)).normalize()
      const side=point().crossVectors(dir,face).normalize().applyAxisAngle(dir,r(-.27,.27))
      const normal=point().crossVectors(side,dir)
      const size=reach*(terminal?.214:.251*r(.88,1.11)*(1-.4*ramp(.68,1,t))*(.81+.19*ramp(.22,.38,t)))
      const slot=age<.13?1:i===fronds-2?3:age>.84||r()<.16?2:0
      const tint=scale([.93,1,.88],r(.82,1.1)*(.78+.22*ramp(.18,.63,t)))
      const arch=r(-.21,.062),cup=r(.14,.27),twist=r(-.36,.36)
      // Interpolate the actual supporting rings, so leaf bases, phase and
      // stem still agree after simplifying the rachis at each distance.
      const k=Math.min(segs-1,Math.floor(t*segs))
      const a=motion(k/segs),b=motion((k+1)/segs)
      const weight=a.map((c,m)=>mix(c,b[m],t*segs-k))
      foldedBlade(part,(terminal?summit:shapes)[slot],origin,{along:dir,across:side,normal},size,tint,weight,{
        curl:arch,cup,roll:twist,flutter:sp.wind.flutter,flatTip:!terminal
      })
      const p=plus(origin,dir,size*.58)
      if(!terminal&&slot===0&&p.z>best){
        best=p.z
        close=detail('pinnae',p,plus(normal,dir,.38),size*1.61)
        ankle=detail('rachis',origin,plus(normal,across,sign*.71),size*.87)
      }
    }
  }
  inspect.push(close,ankle,crozier(part,height,az+.13,lod,wind,.45,shapes))
  model.tags={species:sp.id,archetype:sp.archetype,variant,lod,inspect,supports,
    animation:{wind:sp.wind,touchRadius:sp.wind.touchRadius,height,reach:height}}
  return model
}
