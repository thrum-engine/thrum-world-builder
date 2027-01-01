// Cornus sericea. Paired blades and branches change planes at each node.
// Low arching stems take root on contact with a moist bank.
import {oppositeShoot} from '../shrub-spray.mjs'
import {growCanes} from '../canes.mjs'
import {familyForm} from '../branch-family.mjs'
import {bladeChart} from '../blade-atlas.mjs'
import {axisFrame,emitOvoid,emitFilament} from '../organ-mesh.mjs'
import {point,plus,ramp,TAU,UP} from '../math.mjs'

const cream=[.34,.17,.41,.36],pollen=[.388,.764,.486,.862],calyx=[.388,.888,.486,.986]
function blade(source,gain,width,phase,red){
  return {source,gain,vein:.63,midrib:[157,178,109],
    form(t){
      const shape=Math.sin(Math.pow(t,.736)*Math.PI)**.88
      const half=width*(.045+.955*shape)*(1-.18*t**3)
      return {half,bend:.012*Math.sin(5.3*t+phase)*shape}
    },
    tissue(t,s,shade){
      // Six pairs of secondary veins bend towards the tip.
      const x=Math.abs(s)
      const band=(t-.52*x**1.25*(1-.45*t)+.006*(shade-.5))*6*Math.PI
      const mask=ramp(.032,.15,x)*(1-ramp(.86,.99,x))*ramp(.04,.18,t)*(1-ramp(.78,.97,t))
      const rib=Math.exp(-((Math.sin(band)/.14)**2))*.48*mask
      const lift=1+.1*Math.sin(band*2-.45)*mask
      const blush=red*ramp(.69,1.03,t*.63+x*.4+.1*shade)
      return {rib,gain:[lift+blush*1.63,lift-.43*blush,lift-.23*blush]}
    }
  }
}

export const atlasGroups={
  'dogwood-leaves':bladeChart('dogwood',[
    blade('salal',[.86,1.13,.91],.339,1.6,.03),
    blade('flush',[.96,1.16,.83],.31,2.4,.09),
    blade('patina',[.83,1.08,.9],.35,4.7,.76),
    blade('notch',[.86,1.08,.84],.33,1.1,.26)
  ],oppositeShoot)
}

const stock=[
  {role:'pioneer',height:1.04,reach:.68,canes:5,suckers:3,arch:.48,bloom:.52,fruit:0},
  {role:'flowering',height:1.54,reach:.86,canes:6,suckers:4,arch:.56,bloom:.84,fruit:0},
  {role:'fruiting',height:1.98,reach:1.01,canes:7,suckers:4,arch:.63,bloom:0,fruit:.79}
]

export const spec={
  id:'dogwood',label:'Red-osier dogwood',scientific:'Cornus sericea',biome:'temperate',
  archetype:'shrub',layer:'shrub',variants:[0,1,2],
  atlas:['dogwood-leaves','pnw-forbs','pnw-bark'],
  foliageMat:'dogwood',accentMat:'pnwforbs',woodMat:'pnwbark',
  barkStrip:3,leafSlot:0,accentSlot:5,
  ranges:[4.0,12,48],pitch:1.67,crownRadius:.86,stemRadius:.045,soilDepth:.22,
  niche:{dy:[.06,2.1],slope:[0,.76],moisture:[.62,1],sun:[.30,1],shade:[0,.58],trail:.68,affinity:'waterline'},
  wind:{stem:.42,branch:.11,flutter:.80,gust:.78,touchRadius:.55},
  transmission:[.30,.64,.82,.28],roughness:{foliage:.75,accent:.64,wood:.50},
  forms:stock.map(v=>({...v})),family:{},generators:['shrub-spray','pinnate-atlas','branch-family','blade-atlas','thin-sprays','canes','fine-shoot','organ-mesh'],
  estMeshKiB:1930,libraryMeshKiB:2960
}

function floret(part,end,axis,r,phase,wind,detail){
  const {a,u,v}=axisFrame(axis)
  const white=[1,1,.97],ivory=[.86,.94,.74]
  const throat=plus(end,a,r*.215)
  emitOvoid(part,end,a,r*.29,r*.215,4,2,calyx,ivory,wind)
  // Each folded, four-point corolla begins at the ovary's upper pole.
  for(let k=0;k<4;k++){
    const angle=phase+k*Math.PI*.5
    const dir=u.clone().multiplyScalar(Math.cos(angle)).addScaledVector(v,Math.sin(angle))
    const across=point().crossVectors(a,dir)
    const mid=plus(throat,dir,r*.56).addScaledVector(a,r*.168)
    const tip=plus(throat,dir,r*(.99+.09*Math.sin(phase+k))).addScaledVector(a,r*.085)
    const b=part.vertex(throat,a,.37,.31,ivory,wind)
    part.vertex(plus(mid,across,-r*.257),a,.349,.26,white,wind)
    part.vertex(tip,a,.37,.21,white,wind)
    part.vertex(plus(mid,across,r*.257),a,.396,.26,white,wind)
    part.quad(b,b+1,b+2,b+3)
    if(detail){
      const axis=plus(dir,across,.8).normalize().addScaledVector(a,1.46).normalize()
      const apex=plus(throat,axis,.75*r)
      emitFilament(part,end,apex,.043*r,.026*r,cream,white,wind)
      emitOvoid(part,apex,axis,r*.082,r*.094,3,2,pollen,[.98,.93,.8],wind)
    }
  }
  if(detail)emitOvoid(part,throat,a,r*.178,r*.106,4,2,pollen,[.85,.99,.73],wind)
}

function drupe(part,end,axis,r,wind,detail,tint){
  const center=plus(end,axis,r*.76)
  emitOvoid(part,center,axis,r,r*1.05,detail?9:5,detail?5:3,cream,tint,wind)
  emitOvoid(part,plus(center,axis,r*1.015),axis,r*.21,r*.082,detail?5:3,2,
    cream,[.066,.034,.027],wind)
}

function cyme(s,shoot,fruit,detail,r){
  const {path,stem}=shoot
  const {sp,model,helpers,wood,lod}=s
  const index=path.length-2,p=path[index],wind=stem[index]
  const part=model.part(sp.accentMat)
  const out=p.clone().sub(path[0]).setY(0).normalize()
  const {a,u,v}=axisFrame(plus(UP,out,r(.32,.68)))
  const size=r(.015,.019)
  const hub=plus(p,out,.026).addScaledVector(UP,r(.028,.046))
  const tint=fruit?[.69,.061,.095]:[.56,.76,.32]
  const phase=r(0,TAU)
  const rays=detail?6:4
  helpers.barkTube(wood,[p,hub],[.00131,.00093],lod?3:5,sp.barkStrip,{color:tint,wind:()=>wind})
  const joint=(node,radius)=>emitOvoid(part,node,a,radius,radius,4,2,cream,tint,wind)
  if(lod){
    // At a few metres the flowers occupy a handful of pixels. Preserve
    // the flattened cyme and warm/cool variation on the same peduncle.
    const tip=plus(hub,a,size*.63)
    emitFilament(part,hub,tip,.00093,.00078,cream,tint,wind)
    emitOvoid(part,tip,a,.68*size,.29*size,6,3,cream,[.86,.89,.76],wind)
    for(let i=0;i<6;i++){
      const angle=phase+i*TAU/6
      const side=plus(u.clone().multiplyScalar(Math.cos(angle)),v,Math.sin(angle))
      const q=plus(tip,side,size*.72).addScaledVector(a,size*r(-.14,.055))
      emitOvoid(part,q,a,.36*size,size*(fruit?.28:.18),4,2,cream,[r(.85,1),.98,r(.73,1)],wind)
    }
    return {point:tip,eye:plus(out,UP,1.38),width:size*3.89}
  }
  joint(hub,.00174)
  for(let i=0;i<rays;i++){
    const angle=phase+i*TAU/rays+r(-.1,.1)
    const radial=u.clone().multiplyScalar(Math.cos(angle)).addScaledVector(v,Math.sin(angle))
    const side=point().crossVectors(a,radial)
    const fork=plus(hub,radial,size*r(.4,.55)).addScaledVector(a,size*r(.23,.36))
    emitFilament(part,hub,fork,.00064,.00045,cream,tint,wind)
    joint(fork,.00118)
    const count=detail?fruit?i%2?4:3:6:2
    for(let j=0;j<count;j++){
      const rank=j===0?i%2?.18:.47:j===1||j===2?.84:j<5?.51:.91
      const lateral=(j<1||j===5?0:j%2?.25:-.25)+r(-.082,.082)
      const distance=rank*r(.87,1.1)
      const end=plus(hub,radial,size*distance)
        .addScaledVector(side,lateral*size)
        .addScaledVector(a,size*(.92-.26*distance+r(-.09,.09)+(fruit?j%2?.12:-.14:0)))
      const axis=plus(a,radial,.62*distance).addScaledVector(side,lateral).normalize()
      emitFilament(part,fork,end,.00043,.00027,cream,tint,wind)
      if(fruit)drupe(part,end,axis,r(.00355,.00437),wind,detail,[r(.85,1),r(.88,1),r(.49,1)])
      else floret(part,end,axis,r(.00358,.0048),r(0,TAU),wind,detail)
    }
  }
  return {point:plus(hub,a,size*.66),eye:plus(out,UP,1.38),width:size*3.89}
}

function heads(s){
  if(s.lod===2)return
  // Load the outer side shoots. Keep the leader vegetative so dropping
  // a fruit head at distance cannot change the whole shrub's sway rate.
  const crown=Math.max(...s.shoots.flatMap(t=>t.path.map(p=>p.y)))
  const shoots=s.shoots.filter(t=>t.lateral&&t.path.at(-2).y<crown-.076)
    .sort((a,b)=>b.path.at(-2).lengthSq()-a.path.at(-2).lengthSq())
  const fruit=s.form.fruit>0
  const amount=fruit?s.form.fruit:s.form.bloom
  if(!amount)return
  let heads=0
  for(const shoot of shoots){
    const r=s.form.stream('cyme',shoot.key)
    if(heads&&r()>.32*amount)continue
    const part=s.model.part(s.sp.accentMat),first=part.i.length/3
    const view=cyme(s,shoot,fruit,!s.lod&&heads===0,r)
    if(!heads++)s.inspect.push({...s.focus(fruit?'white-drupes':'dogwood-cyme',view.point,view.eye,view.width),
      subject:{material:part.material,first,count:part.i.length/3-first}})
    if(heads===6)break
  }
}

export function grow(sp,variant,lod,env,helpers){
  const form=familyForm(sp,variant,stock,{blade:.106,gauge:.0105,retention:.974},{
    height:[.63,3.8],reach:[.42,1.91],canes:[3,11,true],suckers:[0,7,true],arch:[.17,.82],
    bloom:[0,1],fruit:[0,1],blade:[.043,.113],gauge:[.005,.014],retention:[.59,1]
  })
  return growCanes(sp,variant,lod,env,helpers,{...form,opposite:true,sideSpray:sp.atlas[0]==='dogwood-leaves',layer:true,traced:true,
    forks:3,internodes:4,rows:3,bud:.008,woodTint:[.73,.26,.23],flush:[1,.13,.16],
    fineTint:[.88,.18,.18],cork:.21,
    stalkTint:[.64,.52,.21],leafTint:[.9,1,1],width:1.16},heads)
}
