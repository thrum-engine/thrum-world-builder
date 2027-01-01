// Sabal palmetto. The costa curves through the fan. Pleats remain fused
// near the petiole, then split at different lengths into hanging ribbons.
// Old petiole bases cross under the crown as paired, upward-facing boots.
import {Model} from '../mesh.mjs'
import {junctionStats} from '../shoot-junction.mjs'
import {strap,strapAtlas,detail} from '../strap-leaf.mjs'
import {arr,blend,clamp,mix,plus,point,polar,random,ramp,scale,still,TAU,UP} from '../math.mjs'

export const atlasGroups={
  'palmetto-fans':strapAtlas('palmetto',[
    {source:0,gain:[1.05,1,1.32]}, {source:1,gain:[1.46,1.32,1.78]},
    {source:2,gain:[1.11,1.12,.91]}, {source:3,gain:[1.1,1.05,1.39]},
    {source:4,gain:[1.13,1.1,1.29]}, {source:5,gain:[1.05,1.23,1.48]},
    {source:2,gain:[.92,1.02,.95],flip:true}, {source:5,gain:[.81,.91,1.03],flip:true}
  ])
}
export const spec={
  id:'palmetto',label:'Cabbage palm',scientific:'Sabal palmetto',
  biome:'tropical',biomes:['wetland'],archetype:'palm-rosette-tree',layer:'tree',
  variants:[0,1,2],atlas:['palmetto-fans','pnw-bark'],foliageMat:'palmetto',woodMat:'pnwbark',
  barkStrip:1,leafSlot:0,ranges:[15,42,180],pitch:4.7,crownRadius:2.16,stemRadius:.184,soilDepth:.14,
  niche:{dy:[.15,32],slope:[0,.8],moisture:[.19,.88],sun:[.36,1],shade:[0,.67],trail:1.04,affinity:'coastal-hammock'},
  wind:{stem:.42,branch:.72,flutter:.88,gust:.82,touchRadius:0},
  transmission:[.31,.58,.64,.34],roughness:{foliage:.62,wood:.86},
  forms:[
    {role:'juvenile',height:4.35,radius:.156,reach:1.86,stem:2.33,lean:.19,leaves:23,skirt:4,boots:18},
    {role:'shore',height:7.85,radius:.192,reach:2.4,stem:5.45,lean:.123,leaves:31,skirt:7,boots:29},
    {role:'skyline',height:12.45,radius:.18,reach:2.53,stem:9.91,lean:.065,leaves:34,skirt:6,boots:22}
  ],
  generators:['strap-leaf','specimen-sheet','shoot-junction'],estMeshKiB:2540,libraryMeshKiB:3730
}

const golden=2.39996323
const knots=[[.005,.29,.52,.71,.874,1],[.005,.52,.71,.874,1],[.005,.71,1]]

// The far canopy keeps every petiole and the same arch. Group adjacent
// pleats only when the projected width of a single fold drops below a pixel.
function fan(part,h,base,heading,side,length,age,dry,lod,phase,key,wind){
  const r=random('costapalmate',key)
  const tilt=r(-.92,.92)
  const across=side.clone().applyAxisAngle(heading,tilt)
  const normal=point().crossVectors(across,heading).normalize()
  // Still-closed spears have fewer visible pleats. Keep all of them at
  // distance, since the youngest fronds set the crest and gust period.
  const count=age<.13?9:[21,13,7][lod]
  const angle=(dry?r(.63,1.18):r(1.27,1.53))*(.41+.59*ramp(.02,.19,age))
  const drop=dry?.33:mix(.085,.5,age)
  const tile=dry?(r()<.63?5:7):age<.13?0:age>.88?4:[1,2,3,6][Math.floor(r()*4)]
  const pale=dry?[1,.89,.81]:age<.14?[.96,1,.84]:[.91,.96,.85]
  const curl=r(-.116,.075)
  for(let i=0;i<count;i++){
    // Group by angular position, retaining the representative rib's
    // gravity, hue, split length and wind instead of reseeding the fan.
    const rib=Math.floor(21*(i+.5)/count)
    const blade=random('palmetto-pleat',key,rib)
    const index=2*(i+.5)/count-1
    const split=blade(.39,.66)
    const fray=blade(.065,.31)*(dry?1.41:1)
    const tip=blade(.83,1.15)
    const fold=blade(.009,.021)
    const swing=blade(-.75,.75)
    const gravity=drop*blade(.57,1.38)
    const hue=scale(pale,blade(.83,1.14))
    const rows=knots[lod].map(t=>{
      const free=ramp(split,1,t)
      const half=(1-fray*free)*(1-.96*ramp(.72,1,t))/count
      const s=length*t*(1+(tip-1)*free)
      const rails=[-1,0,1].map(k=>{
        const u=index+half*k+swing*free/count
        const a=u*angle
        const reach=.17+.83*Math.cos(a)
        const width=.89*Math.sin(a)
        const crease=(k?0:-fold)*Math.min(t*2.8,1)*(1-.97*free)
        const camber=(-.185*u*u+.035-.193*t+curl*u*t)*s+crease
        const sag=(.06*t+gravity*free)*s*(1-.39*Math.abs(u))
        return plus(base,heading,s*reach).addScaledVector(across,s*width)
          .addScaledVector(normal,camber).addScaledVector(UP,-sag)
      })
      const shade=(.53+.47*ramp(0,.63,t))*(1-.2*age)
      return {t,rails,color:scale(hue,shade),wind:wind(h,.54+.46*t,t*t,phase)}
    })
    strap(part,tile,rows,{fold:lod===0})
  }
  return detail('costapalmate-fan',plus(base,heading,.43*length),plus(normal,heading,.16),1.25*length)
}

export function grow(sp,variant,lod=0,env,helpers){
  const form=sp.forms[variant]
  const {height,radius,reach,stem,leaves,skirt,lean,boots}=form
  const {growWoodStem,windTuple}=helpers
  const model=new Model([sp.id,variant,lod].join('-'))
  const wood=model.part(sp.woodMat),foliage=model.part(sp.foliageMat)
  const report=junctionStats()
  const r=random('palmetto',variant)
  const direction=r(0,TAU)
  const az=env?.lightAzimuth??direction
  const axis=polar(az,stem*lean*(env?.leanBoost??1))
  const side=polar(az+TAU/4,stem*r(-.035,.035))
  const phase=r(.05,.95)
  const wind=(h,b=0,f=0,p=phase)=>h<=.055?still:windTuple(sp.wind,clamp(h/stem),b,f,p)
  const core=h=>{
    const t=clamp(h/stem)
    return point(0,h,0).addScaledVector(axis,t*(1.09+.18*Math.sin(t*4.4)))
      .addScaledVector(side,t*Math.sin(6.6*t))
  }
  const rings=[Math.ceil(stem*4.3),Math.ceil(stem*2.3),8][lod]
  const trunk=[-.38,0,.068,.18,.39,...arr(rings,i=>mix(.39,stem,(i+1)/rings))].map(core)
  const sizes=trunk.map(({y},i)=>radius*(1.03+.49*(1-ramp(-.07,.51,y))-.13*ramp(.8,2,y)
        +.285*ramp(stem-.91,stem,y)+.026*Math.cos(4.74*i)))
  const sides=[13,8,5]
  const flute=(t,d,a)=>1+(.029+.11*(1-ramp(.14,.66,t)))*Math.cos(7*a+.28*t)
  // The buried segment is upright. Include the rim of all three
  // resolutions so switching detail cannot reveal a foot over a ledge.
  const supports=[trunk[0].toArray()]
  for(const n of sides)for(let k=n===sides[0]?0:1;k<n;k++){
    const a=TAU*k/n
    supports.push(polar(-a,sizes[0]*flute(0,null,a),trunk[0].y).toArray())
  }
  const socket=growWoodStem(wood,trunk,sizes,sides[lod],1,{
    cap:true,tile:2.17,flute,
    color:(_,p)=>blend([.25,.18,.13],[.93,.75,.49],ramp(-.055,.7,p.y)),
    shade:q=>.89+.107*Math.cos(q.y*32+.48*Math.sin(q.x*13+q.z*8)),
    wind:(_,p)=>wind(p.y)
  },{support:true,report})
  const attach={parent:socket,report,detail:lod===0}
  // Split leaf scars rise in two directions and clasp the next spiral.
  for(let i=0;lod<2&&i<boots;i++){
    const rng=random('boot',variant,i)
    const h=stem-.54-i*Math.min(.058,(stem-.76)/boots)
    const a=az+(i+.73)*golden+rng(-.16,.16)
    const origin=core(h)
    const tip=plus(origin,polar(a),radius*rng(1.47,1.98)).addScaledVector(UP,rng(.235,.34))
    for(const sign of [-1,1]){
      const root=plus(origin,polar(a+sign*1.37),radius*.58)
      const shoulder=plus(origin,polar(a+sign*.91),radius*1.21).addScaledVector(UP,.076)
      const collar=plus(origin,polar(a+sign*.36),radius*1.38).addScaledVector(UP,.182)
      const outer=plus(tip,polar(a+sign*TAU/4),rng(.006,.019))
      const folded=lod?[root,shoulder,outer]:[root,shoulder,collar,outer]
      const cut=polar(a,.85,-.6).normalize()
      growWoodStem(wood,folded,lod?[.039,.054,.032]:[.039,.054,.044,.032],lod?3:6,1,{
        tile:.65,cap:true,color:t=>blend([.36,.21,.08],[.92,.75,.49],t),wind:(_,p)=>wind(p.y),
        move:(q,p)=>q.addScaledVector(cut,-.67*cut.dot(q.clone().sub(p))),
        shade:(_,dir)=>.82+.17*dir.y
      },{...attach,detail:false})
      if(lod===0){
        const tuft=plus(outer,polar(a+sign*.66),rng(.042,.1)).addScaledVector(UP,rng(-.08,.12))
        const rails=[root,shoulder,collar,outer,tuft].map((p,j)=>{
          const w=[.023,.073,.052,.044,.002][j]
          const q=plus(p,cut,j===0?0:.01)
          return {t:j/4,rails:[plus(q,UP,-w),plus(q,cut,.014),plus(q,UP,w)],
            color:scale([1,.95,.9],.37+.144*j),wind:wind(p.y)}
        })
        strap(foliage,rng()>.3?7:5,rails,{fold:false})
      }
    }
  }
  let close,ankle,best=-Infinity
  const count=leaves+skirt
  for(let i=0;i<count;i++){
    const rng=random('sabal',variant,i)
    const dry=i>=leaves,age=dry?1:i/(leaves-1)
    const a=az+i*golden+rng(-.34,.34)
    const cross=polar(a+TAU/4)
    const h=stem-.13-.38*i/count
    const root=core(h)
    const p=clamp(phase+rng(-.24,.24))
    const direction=dry?rng(-1.15,-.45):mix(1.44,-.48,Math.pow(age,.82))+rng(-.26,.26)
    const aim=polar(a,Math.cos(direction),Math.sin(direction))
    const length=reach*(dry?rng(.28,.44):rng(.32,.54))
    const flex=(dry?.49:.27)*length
    const torsion=rng(-.056,.056)
    const path=[0,.33,.72,1].map(t=>plus(root,aim,length*t)
      .addScaledVector(UP,flex*t*(1-t)).addScaledVector(cross,t*t*torsion))
    const weight=t=>wind(h,.54*ramp(.09,1,t),0,mix(phase,p,ramp(.09,1,t)))
    const distant=lod===2
    growWoodStem(wood,distant?[root,path.at(-1)]:path,distant?[.067,0]:[.049,.038,.023,.017],[6,4,3][lod],1,{
      color:t=>dry?blend([.43,.25,.13],[.95,.68,.39],t):blend([.54,.46,.22],[.55,.76,.23],t),
      tile:.52,cap:!distant,pointed:distant,wind:weight
    },attach)
    // Broad clasping sheaths over the round woody core. Use the same
    // stations, growth phase and centre as the petiole all the way up.
    if(lod<2){
      const normal=point().crossVectors(cross,aim).normalize()
      const rows=path.map((c,j)=>{
        const w=[.122,.095,.044,.017][j],d=[.046,.042,.026,.018][j]
        return {t:j/3,rails:[plus(c,cross,-w),plus(c,normal,d),plus(c,cross,w)],
          color:scale(dry?[.95,.74,.62]:[1,.89,.53],.52+.16*j),wind:weight(j/3)}
      })
      strap(foliage,dry?7:4,rows,{fold:lod===0})
    }
    // On a short palm the outer, drooping fans shorten as the skirt
    // wears. Leave headroom for the bend and the lowest free ribbons.
    const full=reach*rng(.53,.69)
    const blade=aim.y<0?Math.min(full,(path.at(-1).y-.18)*.46):full
    const hinge=dry?-.74:rng(-.71,.075)*ramp(.1,.43,age)
    const heading=plus(aim,UP,hinge).normalize()
    const cam=fan(foliage,h,plus(path.at(-1),heading,-.013),heading,cross,blade,age,dry,lod,p,variant+'-'+i,wind)
    if(!dry&&age>.22&&age<.74&&path.at(-1).z>best){
      best=path.at(-1).z
      close=cam
      ankle=detail('petiole-heel',plus(root,aim,radius*1.18),plus(cross,aim,.87),.83)
    }
  }
  model.tags={species:sp.id,archetype:sp.archetype,variant,lod,junctions:report,supports,
    inspect:[close,detail('boots',core(stem-1.15),point(.29,-.38,1),1.1,true),ankle],
    growth:{role:form.role,radius},animation:{wind:sp.wind,touchRadius:0,height,reach}}
  return model
}
