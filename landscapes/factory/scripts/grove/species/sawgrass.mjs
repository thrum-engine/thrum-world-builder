// Cladium jamaicense (sawgrass). Each spreading rhizome supports several
// fans of folded, stiffly upright blades. Older leaves crease over halfway
// up. The taller fertile culms end in tiers of sprays of rusty spikelets.
import {Model} from '../mesh.mjs'
import {culm,detail,strap,strapAtlas} from '../strap-leaf.mjs'
import {arr,blend,clamp,mix,plus,point,polar,random,ramp,scale,TAU,UP,walkPath} from '../math.mjs'

export const atlasGroups={
  'sawgrass-blades':strapAtlas('sawgrass',[
    {source:0,gain:[1,1,.95]}, {source:1,gain:[1.25,1.16,1.1]},
    {source:2,gain:[1.16,1.08,.88]}, {source:3,gain:[1,1.05,1]},
    {source:4,gain:[1.04,1.03,1]}, {source:5,gain:[1.01,1.11,1.23]},
    {source:2,gain:[.95,.99,.78],flip:true}, {source:5,gain:[.96,.79,.64],flip:true}
  ])
}
export const spec={
  id:'sawgrass',label:'Sawgrass',scientific:'Cladium jamaicense',
  biome:'wetland',biomes:['tropical'],archetype:'graminoid',layer:'ground',
  variants:[0,1,2],atlas:['sawgrass-blades'],foliageMat:'sawgrass',leafSlot:0,
  ranges:[5,14,42],pitch:.55,crownRadius:.54,stemRadius:.085,soilDepth:.051,
  niche:{dy:[-.42,.63],slope:[0,.39],moisture:[.59,1],sun:[.36,1],shade:[0,.66],trail:.31,affinity:'emergent'},
  wind:{stem:.65,branch:.72,flutter:.9,gust:.92,touchRadius:.37},
  transmission:[.28,.6,.79,.31],roughness:{foliage:.56},
  forms:[
    {role:'sod',height:.59,spread:.14,tillers:4,blades:13,panicles:0},
    {role:'stand',height:1.04,spread:.19,tillers:5,blades:16,panicles:1},
    {role:'flowering',height:1.57,spread:.24,tillers:7,blades:17,panicles:2}
  ],
  generators:['strap-leaf','specimen-sheet'],estMeshKiB:562,libraryMeshKiB:880
}

const growth=2.39996323
function stations(lod,bend){
  // Concentrate the short edges around the weight-bearing crease.
  if(lod===2)return [0,bend-.08,bend+.08,1]
  if(lod===1)return [0,bend*.52,bend-.11,bend+.02,bend+.14,1]
  return [0,.084,.37*bend,.61*bend,bend-.11,bend-.048,bend+.015,bend+.077,bend+.134,.908+.049*bend,1]
}

// Integrate a centreline once, then decimate it at stable fractions of
// the arc. Crooks, tips and wind phases survive a switch of distance.
function blade(surface,lod,base,age,length,az,phase,weight,r){
  const dry=age>.79
  const tile=dry?(r()>.26?5:7):age<.13?0:age>.63?4:[1,2,3,6][Math.floor(r()*4)]
  const arch=age*r(.55,.78)
  const crook=age>.58?r(.7,1.81):r(.16,.54)
  const crease=r(.46,.79)
  const lean=r(.018,.19)+.17*age
  const twist=r(-.94,.94),swivel=r(-.41,.41)
  const c=scale(dry?[.91,.86,.78]:[.9,1,.87],r(.82,1.07))
  const width=r(.006,.011)*(dry?.89:1)
  const path=[base]
  const angle=t=>lean+arch*t+crook*ramp(crease-.112,crease+.14,t)
  const dir=t=>polar(az+swivel*t,Math.sin(angle(t)),Math.cos(angle(t)))
  for(let i=0;i<28;i++)path.push(plus(path[i],dir((i+.5)/28),length/28))
  const rows=stations(lod,crease).map(t=>{
    const p=walkPath(path,t),axis=dir(t)
    const side=polar(az+swivel*t+TAU/4).applyAxisAngle(axis,twist*t)
    const keel=point().crossVectors(side,axis)
    const w=width*(1+.07*lod*(1-t))*(.93+.14*ramp(0,.27,t))*(1-.96*ramp(.49,1,t))
    const fold=w*mix(.83,.15,ramp(.2,.8,t))
    const color=scale(c,.23+.77*ramp(.01,.68,t))
    return {t,rails:[plus(p,side,-w),plus(p,keel,fold),plus(p,side,w)],color,wind:weight(t,phase)}
  })
  strap(surface,tile,rows,{fold:lod===0})
  return path
}

function flower(surface,lod,base,height,a,phase,weight,r){
  const count=10
  const lean=polar(a,r(.045,.15)*height)
  const axis=arr(count+1,i=>plus(base,UP,(height-base.y)*i/count).addScaledVector(lean,(i/count)**2))
  const motion=t=>weight(t,phase,.28)
  culm(surface,4,axis,axis.map((_,i)=>mix(.0058,.0027,i/count)),[6,4,3][lod],{
    color:t=>blend([.43,.57,.27],[.95,.72,.44],t),wind:motion
  })
  // Each flower fork shares a ring and phase with its supporting culm.
  // Keep the main branch and last seed case even in the far silhouette.
  for(let i=6;i<=count;i++){
    const t=i/count
    const spread=height*mix(.152,.022,(i-6)/4)
    const branches=i===count?1:r()>.5?3:2
    for(let j=0;j<branches;j++){
      const az=a+i*growth+j*TAU/branches+r(-.32,.32)
      const reach=spread*r(.71,1.16)*(i===count?.23:1),lift=r(.48,1.18)*spread
      const path=arr(4,k=>plus(axis[i],polar(az,reach,lift),k/3).addScaledVector(UP,reach*k*(3-k)*.08))
      const weightAt=u=>motion(t+(1-t)*u*.27)
      culm(surface,7,path,[.0022,.002,.00165,.0012],3,{
        wind:weightAt,color:[1,.94,.75],pointed:true
      })
      for(let k=1;k<=3;k++){
        const tip=path[k]
        const length=r(.013,.029),radius=r(.003,.0056)
        const d=polar(az+r(-.93,.93),r(.21,.88),r(.31,.97)).normalize()
        if(k<=lod)continue
        const hue=scale([1,.83,.68],.67+.1*k)
        const seeds=lod===0?3:1
        for(let l=0;l<seeds;l++){
          const dir=d.clone().applyAxisAngle(UP,l===0?0:(l===1?1.18:-1.3))
          const s=l===0?1:.7
          const bulb=[tip,plus(tip,dir,length*.49*s),plus(tip,dir,length*s)]
          const girth=radius*s*(1+lod*.25)
          culm(surface,7,bulb,[girth*.41,girth,0],lod===0?4:3,{
            wind:()=>weightAt(k/3),color:scale(hue,1-.085*l),pointed:true
          })
        }
      }
    }
  }
  return detail('spikelets',axis[8],point(.16,.2,1),height*.41)
}

export function grow(sp,variant,lod=0,env,helpers){
  const {height,spread,tillers,blades,panicles}=sp.forms[variant]
  const model=new Model([sp.id,variant,lod].join('-'))
  const surface=model.part(sp.foliageMat)
  const az=random('cladium',variant)(0,TAU)+(env?.lightAzimuth??0)
  const inspect=[],supports=[]
  let best=-Infinity,close,foot
  for(let i=0;i<tillers;i++){
    const r=random('tiller',variant,i)
    const angle=az+i*growth
    const base=polar(angle,spread*Math.sqrt(i/tillers),-.042)
    // The outer tillers can stand more than 20 cm from the origin.
    // Test the shared foot of each tuft, including non-flowering ones.
    supports.push(base.toArray())
    const phase=r(.07,.93)
    const peak=height*(panicles?.805:1)*r(.74,1.03)
    const weight=(t,p,f=1)=>helpers.windTuple(sp.wind,t,t*t,f*t**2.5,mix(phase,p,ramp(.1,.44,t)))
    if(i<panicles){
      const panicle=flower(surface,lod,base,height*(1-.09*i),angle,phase,weight,r)
      if(!i)inspect.push(panicle)
    }
    for(let j=0;j<blades;j++){
      const rng=random('cladium-leaf',variant,i,j)
      const age=j/(blades-1)
      const a=angle+growth*j+rng(-.4,.4)
      const len=peak*rng(.89,1.07)*mix(1,.69,ramp(.5,1,age))+.04
      const origin=plus(base,polar(a),.008+.017*age)
      const path=blade(surface,lod,origin,age,len,a,clamp(phase+rng(-.29,.29)),weight,rng)
      const p=walkPath(path,.55)
      if(p.z>best&&age<.78){
        best=p.z
        close=detail('folded-blades',p,point(.21,.19,1),Math.min(.33,height*.39))
        foot=detail('basal-sheaths',plus(base,UP,.153),point(.09,.24,1),.29)
      }
    }
  }
  inspect.push(close,foot)
  if(!panicles)inspect.push(detail('fan',point(0,height*.4,0),point(.11,1,.24),.47))
  model.tags={species:sp.id,archetype:sp.archetype,variant,lod,inspect,supports,
    animation:{wind:sp.wind,touchRadius:sp.wind.touchRadius,height,reach:spread}}
  return model
}
