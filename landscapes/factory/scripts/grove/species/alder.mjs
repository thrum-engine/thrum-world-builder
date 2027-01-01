// Red alder at four light levels along a stream. The thin exposed twigs
// carry buds, blades on petioles and the previous season's woody strobiles.
import {familyForm} from '../branch-family.mjs'
import {spreadingCrown} from '../spreading-crown.mjs'
import {pinnateRect} from '../pinnate-atlas.mjs'
import {singleBlade} from '../leaf-cluster.mjs'
import {alderAtlas} from '../alder-atlas.mjs'
import {strobiles} from '../alder-cones.mjs'
import {thinSprays} from '../thin-sprays.mjs'
import {spray} from '../mesh.mjs'
import {clamp,mix,ramp,point,polar,plus,scale,noise,UP,TAU} from '../math.mjs'

const file='alder.cutout.png'
export const atlasGroups={
  'alder-leaves':{file,width:1024,height:1024,rgba8Mips:5592405,blockMips:1398101,
    cutout:true,traceGrid:2,windGrid:2,sources:['salal','flush','patina','notch'],compile:dir=>alderAtlas(dir,file)}
}
const stock=[
  {role:'sapling',height:3.75,radius:.051,reach:1.21,stems:1,branches:8,fork:.24,crownBase:.25,lean:.058},
  {role:'bank',height:8.2,radius:.129,reach:2.44,stems:2,branches:12,fork:.11,crownBase:.35,lean:.132},
  {role:'canopy',height:15.8,radius:.226,reach:3.64,stems:1,branches:16,fork:.36,crownBase:.46,lean:.043},
  {role:'gap',height:10.1,radius:.17,reach:3.88,stems:2,branches:15,fork:.27,crownBase:.225,lean:.088}
]
const limits={height:[2.6,22],radius:[.031,.41],reach:[1,6],stems:[1,3,true],branches:[6,19,true],
  fork:[.07,.42],crownBase:[.16,.58],lean:[0,.18],density:[.55,1.3],breakage:[0,.25]}
export const spec={
  id:'alder',label:'Red alder',scientific:'Alnus rubra',biome:'temperate',
  archetype:'broadleaf-tree',layer:'tree',variants:[0,1,2,3],
  atlas:['alder-leaves','pnw-bark'],foliageMat:'alder',woodMat:'pnwbark',barkStrip:1,leafSlot:0,
  woodTint:[.98,.97,.99],ranges:[12,32,140],pitch:5.2,crownRadius:2.85,stemRadius:.19,soilDepth:.18,
  niche:{dy:[.14,4.8],slope:[0,.88],moisture:[.42,1],sun:[.35,1],shade:[0,.68],trail:1.5,affinity:'riparian-pioneer'},
  wind:{stem:.49,branch:.26,flutter:.65,gust:.82,touchRadius:0},
  transmission:[.36,.68,.88,.26],roughness:{foliage:.74,wood:.80},
  forms:stock.map(form=>({...form})),family:{},
  generators:['branch-family','spreading-crown','alder-atlas','leaf-cluster','pinnate-atlas','shoot-junction',
    'alder-cones','organ-mesh','thin-sprays'],
  estMeshKiB:1620,libraryMeshKiB:2580
}

const focus=(name,p,normal,width,bareWood=false)=>({
  name,point:p.toArray(),eye:plus(p,normal.clone().normalize(),width*2.7).toArray(),width,bareWood
})
const tint=(channel,value)=>clamp(Math.round(channel*value),0,255)

// Keep a roughly metre-wide sample of the bark on each face of a giant
// tree. Reverse direction at a whole column to stay inside the atlas band.
function barkBand(i,intervals,repeats){
  const band=Math.min(repeats-1,Math.ceil((i+.5)*repeats/intervals)-1)
  const lo=Math.round(band*intervals/repeats),hi=Math.round((band+1)*intervals/repeats)
  const u=(i-lo)/(hi-lo)
  return .758+.234*(band%2?1-u:u)
}

function silver({wood},env){
  const floor=env?.supportFloor??(()=>0)
  const {p,n,c,uv}=wood
  // Repeat the silver field on the thicker bole, with the same seam
  // on every ring. A band turns at an existing vertex.
  const stride=uv.findIndex((v,i)=>i%2===1&&v!==uv[1])>>1
  for(let first=0;first+stride<=wood.count&&uv[2*first+1]===uv[2*first+3];first+=stride){
    for(let i=0;i<stride;i++)uv[2*(first+i)]=barkBand(i,stride-1,2)-.5
  }
  for(let i=0;i<wood.count;i++){
    const x=p[3*i],y=p[3*i+1],z=p[3*i+2]
    if(uv[i*2]>.75)uv[i*2]-=.5
    const base=1-ramp(.14,1.32,y<2?y-floor(x,z):y)
    const crust=noise(x*11+z*13,y*8-z*6,327)
    const shade=noise(x*4.6-z*3.4,y*2.8+z*5.7,197)+.38*(crust-.5)
    const olive=ramp(.1,.73,1-shade+.16*n[i*3+1])
    const value=(1-.31*base)*(.79+.28*crust+.26*ramp(.68,.92,shade))
    c[4*i]=tint(c[4*i],value*(1-.09*olive))
    c[4*i+1]=tint(c[4*i+1],value*(1+.022*olive))
    c[4*i+2]=tint(c[4*i+2],value*(1-.16*olive))
  }
}

function spraysOn(tree,form,helpers,margins){
  const {height:H,reach,density,stream}=form
  const span=clamp(.359*reach,.71,1.45)
  const list=[]
  for(const {at,az,key} of tree.tips){
    const pin=tree.wind(at),r=stream('bud',key)
    const count=Math.round(density*r(4,5.6))
    const bright=r(.81,1.07)*mix(.8,1.13,clamp(at.y/H))
    for(let i=0;i<count;i++){
      const leaf=stream('flush',key,i)
      const yaw=az+i*2.4+leaf(-.6,.6)
      const {along,normal,across}=helpers.sprayFrame(polar(yaw,1,leaf(-.48,1.33)))
      const angle=leaf(-.91,.91)
      const len=span*leaf(.68,1.21),width=len*leaf(.81,1.22),phase=leaf()
      const lock=at.y+len+width*.62>H
      // Rising shoots carry leaves on more sides than horizontal ones.
      // Keep the crown outline fixed where a spray can set the height.
      const roll=angle*(1+(lock?0:.35*Math.max(0,along.y)))
      normal.applyAxisAngle(along,roll)
      across.applyAxisAngle(along,roll)
      const pigment=scale([.78,.91,.98],bright*leaf(.84,1.14))
      const slot=Math.floor(leaf(0,3)),uv=pinnateRect(slot)
      // Share the tight tip across all levels. The uppermost point also
      // sets the native sway period.
      const end=margins?.(slot,uv,1)
      const edges=end&&[end[0],end[0].map((x,i)=>(x+end[1][i])*.5),end[1]]
      const arc=len*leaf(-.19,.084),cup=width*.063,turn=leaf(-.18,.18)
      // Give a side-on spray two readable faces. Offset the bend by
      // the extra fold so the tip stays put when the fold disappears.
      const fold=lock?cup:width*.15
      list.push({origin:at,along:along.multiplyScalar(len),across:across.multiplyScalar(width),normal,
        pigment,pin,phase,uv,lock,end,edges,options:{arc:arc+(cup-fold),cup:fold,turn}})
    }
  }
  return list
}

// A curled midrib can sit above either end, especially on a shoot
// deflected by its neighbours. The highest tip is a lower bound for
// the crest. Keep every fold or bend that can reach it, including a
// flat base that would rise above it if its cup were removed.
function protectCrest(list){
  let high=-Infinity,leader
  for(const item of list){
    const {origin,along,across,normal,end,options:{turn,arc,cup}}=item
    const edge=(end?.[1][across.y>0?1:0]??(across.y>0?1:0))-.5
    const tip=origin.y+along.y+across.y*(turn+edge)+normal.y*(arc+cup)
    if(tip>high){high=tip;leader=item}
  }
  if(leader)leader.lock=true
  for(const item of list){
    const {origin,along,across,normal,options:{turn,arc,cup}}=item
    const edge=origin.y+.5*Math.abs(across.y)+Math.max(0,normal.y*cup)
    const bend=.5*along.y+.25*(across.y*turn+normal.y*arc)
    if(edge+Math.max(0,bend)>=high)item.crest=item.lock=true
  }
}

function crown(tree,sp,form,helpers,foliage,lod,margins){
  // Score one rest shape for both reductions. Measuring a different
  // fold at each level can bring a retired spray back into the crown.
  const list=helpers.growth?.sprays??spraysOn(tree,form,helpers,margins)
  if(helpers.growth)helpers.growth.sprays=list
  if(lod&&!helpers.growth?.thinned){
    protectCrest(list)
    thinSprays(list,{perTip:2,mid:.19,far:.35,folds:{mid:.26,far:.07}})
    if(helpers.growth)helpers.growth.thinned=true
  }
  let sprays=0
  for(const {origin:at,along,across,normal,pigment,pin,phase,uv,options,dropAt=3,flatAt=3,end,edges,crest} of list){
    if(lod>=dropAt)continue
    const coarse=lod&&!crest,flat=coarse&&lod>=flatAt
    const cup=flat?across.length()*.063:options.cup
    spray(foliage,uv,at,along,across,normal,
      pigment,t=>t?[pin[0],pin[1],t*sp.wind.flutter,phase]:pin,
      {...options,cup,arc:options.arc+(flat?options.cup:0),rows:coarse?1:2,
        edges:coarse?end:edges,cols:flat?1:2,simpleTip:true})
    sprays++
  }
  return sprays
}

// The outer shoots of the lowest living limbs receive separate petioles,
// pleated blades and fruit. Keep their attachment points inside the limb.
function flush(tree,form,helpers,foliage,inspect){
  const {arms,wood,wind,report}=tree
  for(const [index,arm] of arms.slice(0,4).entries()){
    const r=form.stream('twigs',arm.key)
    const p=arm.path[5],pin=wind(p)
    const out=arm.path[7].clone().sub(arm.path[0]).setY(0).normalize()
    const side=point().crossVectors(UP,out)
    // Drop beneath the lower canopy before turning towards the light.
    const length=clamp(form.reach*.248,.38,.96)
    const lobe=plus(out,side,r(.63,1.14)*(index%2?-1:1)).normalize()
    const path=[p]
    for(let i=1;i<=9;i++){
      const t=1-((9-i)/9)**1.35
      path.push(plus(p,lobe,t*length).addScaledVector(UP,(-.97*t+.57*t*t)*length)
        .addScaledVector(side,(.031*Math.sin(t*7)+r(-.011,.011))*length))
    }
    const base=clamp(.65*arm.radii[5],.0024,.0068)
    const radii=path.map((_,j)=>mix(base,.0016,j/9))
    helpers.growWoodStem(wood,path,radii,6,1,{
      color:t=>[.69,.55+.13*t,.41],wind:()=>pin,cap:true,tile:.21
    },{parent:arm.socket,detail:true,report})
    const left=point().crossVectors(UP,lobe).normalize()
    for(let i=3;i<=9;i++){
      if(i===7&&form.role!=='sapling')continue
      const sign=i%2?1:-1
      const dir=plus(lobe,left,sign*(i===9?.42:r(.84,1.72))).normalize()
      const origin=path[i]
      const root=plus(origin,dir,r(.014,.028)).addScaledVector(UP,r(.005,.019))
      helpers.barkTube(wood,[i<9?origin:origin.clone().lerp(path[i-1],.036),root],
        [.00113,0],4,1,{pointed:true,color:[.64,.77,.31],wind:()=>pin})
      const {along,normal,across}=helpers.sprayFrame(plus(dir,UP,r(-.23,.57)))
      const roll=r(-.39,.39)
      across.applyAxisAngle(along,roll)
      normal.applyAxisAngle(along,roll)
      const len=r(.079,.128),width=len*r(.74,.97),phase=r()
      const tile=singleBlade(i%4)
      if(!index&&i===9)inspect.push(focus('leaf-petiole',plus(root,along,.35*len),
        plus(normal,dir,.44),.196))
      const arc=r(-.38,-.16)*len
      spray(foliage,tile,root,along.multiplyScalar(len),across.multiplyScalar(width),normal,
        [.83,.93,1],t=>t?[pin[0],pin[1],.073*t,phase]:pin,
        {arc,cup:width*.12,turn:r(-.053,.066),rows:5,cols:4})
    }
    if(!index&&form.role!=='sapling'){
      const cluster=strobiles(wood,path[7],lobe,left,pin,r,helpers)
      inspect.push(focus('strobile-cluster',cluster,plus(left,lobe,.47),.099))
    }
    if(!index)inspect.push(focus('crown-shoot',path[6],plus(out,UP,-.13),.71))
  }
}

export function grow(sp,variant,lod=0,env,helpers){
  const form=familyForm(sp,variant,stock,{density:1,breakage:0},limits)
  const {height,radius,reach,role,seed}=form
  const habit={...form,roots:role==='sapling'?3:5,dead:role==='canopy'?2:0,
    fans:1,slender:true,fissures:0,depth:.29,tipRadius:.00125*height}
  const tree=spreadingCrown(sp,habit,variant,lod,env,helpers)
  const {model,report,trunk,supports,arms}=tree
  const foliage=model.part(sp.foliageMat)
  silver(tree,env)
  const sprays=crown(tree,sp,form,helpers,foliage,lod,env?.margins)
  const collar=arms[0]?.path[0]??tree.fork
  const inspect=[
    focus('branch-collar',collar,polar(1.61,1,.29),radius*4.9,true),
    focus('silver-bark',trunk.path[4],polar(-.51,1,.1),radius*2.35,true),
    focus('crown-upper',point(0,height*.74,0),point(1,.26,.4),reach*1.98)
  ]
  if(!lod)flush(tree,form,helpers,foliage,inspect)
  model.tags={species:sp.id,archetype:sp.archetype,variant,lod,junctions:report,inspect,supports,
    animation:{wind:sp.wind,touchRadius:0,height,reach},growth:{role,seed,radius,
      arms:arms.length,sprays,shoots:tree.tips.length,breaks:tree.wounds.length}}
  return model
}
