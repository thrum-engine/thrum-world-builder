// Rhizophora mangle. A divided, wind-swept crown on uneven knee roots.
// Leaf pairs, root sockets and the leading shoots have identities at each
// distance. Every submerged bearing survives even on the last mesh.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {Model,Surface} from '../mesh.mjs'
import {junctionStats} from '../shoot-junction.mjs'
import {familyForm} from '../branch-family.mjs'
import {shootCell,shootMesh} from '../shoot-atlas.mjs'
import {bladeAtlas} from '../blade-atlas.mjs'
import {bladeProfile,foldedBlade} from '../blade-profile.mjs'
import {fineShoot} from '../fine-shoot.mjs'
import {fitStilt,stiltScars} from '../mangrove-stilts.mjs'
import {supportArches} from '../support-arches.mjs'
import {arr,blend,clamp,line,mix,noise,plus,point,polar,ramp,scale,still,TAU,UP} from '../math.mjs'

const file='mangrove.cutout.png'
const ellipse=(span,twist)=>t=>({
  half:span*Math.sin(t*Math.PI)**.64*(.77+.39*t)*(1+.018*Math.sin(19*t+twist)),
  bend:twist*Math.sin(Math.PI*t)*(.6+t)
})
const blades=[
  {source:'salal',gain:[.83,1.05,.82],form:ellipse(.232,.015),wear:.053},
  {source:'flush',gain:[1.12,1.23,.72],form:ellipse(.188,-.012),wear:.025},
  {source:'patina',gain:[1.39,1.06,.59],form:ellipse(.243,-.018),wear:.19},
  {source:'salal',gain:[.75,.95,.87],form:ellipse(.218,.02),wear:.09}
]
export const atlasGroups={
  'mangrove-leaves':{file,width:512,height:512,rgba8Mips:1398101,blockMips:349525,
    windGrid:2,cutout:true,sources:['salal','flush','patina'],compile:async dir=>{
      const result=await bladeAtlas(join(dir,file),blades)
      await shootCell(join(dir,file))
      return result
    }}
}
const stock=[
  {role:'pioneer',height:3.45,radius:.087,reach:1.46,span:1.18,roots:5,lean:.19,branches:8},
  {role:'fringe',height:5.42,radius:.164,reach:2.37,span:1.85,roots:8,lean:.24,branches:14},
  {role:'canopy',height:7.45,radius:.231,reach:3.3,span:2.37,roots:10,lean:.075,branches:19}
]
const controls={tidemark:.42,leafLength:.154,density:1,sweep:undefined}
const limits={height:[2.2,12],radius:[.05,.42],reach:[.8,5],span:[.6,4],roots:[3,16,true],
  lean:[0,.48],branches:[5,28,true],tidemark:[-.5,1.5],leafLength:[.075,.20],density:[.45,1.35],sweep:[-360,360]}

export const spec={
  id:'mangrove',label:'Red mangrove',scientific:'Rhizophora mangle',biome:'tropical',biomes:['wetland'],
  archetype:'broadleaf-tree',layer:'tree',variants:[0,1,2],atlas:['mangrove-leaves','pnw-bark'],
  foliageMat:'mangrove',woodMat:'pnwbark',barkStrip:3,leafSlot:0,
  ranges:[11,32,156],pitch:3.7,crownRadius:2.1,stemRadius:.16,soilDepth:.1,
  niche:{dy:[-.83,1.7],slope:[0,.54],moisture:[.24,1],sun:[.1,1],shade:[0,.95],trail:1.75,affinity:'tidal-fringe'},
  wind:{stem:.28,branch:.64,flutter:.68,gust:.74,touchRadius:0},
  transmission:[.32,.56,.67,.29],roughness:{foliage:.46,wood:.86},
  forms:stock.map(form=>({...form})),family:{...controls},
  generators:['fine-shoot','mangrove-stilts','blade-atlas','shoot-atlas','blade-profile','leaf-fit','branch-family','support-arches','shoot-junction'],
  // The palette reserves the three primary meshes. The library cap
  // includes all nine meshes. The SDK counts actual additional models.
  estMeshKiB:2048,libraryMeshKiB:2960
}

const focus=(name,pt,direction,width,bareWood=false)=>({
  name,point:pt.toArray(),eye:plus(pt,direction.clone().normalize(),width*2.7).toArray(),width,fov:21,bareWood
})
const gold=2.39996323
// The base of the inner shoot is a narrow opaque rachis. Its centre
// supplies the pigment on two-sided, subpixel woody rails at distance.
const rachis={v:.946,samples:[.742,.75,.758].map(u=>({u}))}
const bark=[.29,.17,.12]

// Smoothly stained at a common water line rather than a fixed distance
// along each root. Variation is in model space, so LODs share the same tide.
function rind(part,first,level){
  for(let i=first;i<part.count;i++){
    const x=part.p[3*i],y=part.p[3*i+1],z=part.p[3*i+2]
    const damp=y-level+.18*(noise(x*5,z*5,73)-.5)
    const crust=noise(x*11+y*3,z*11-y*8,733)
    const wet=blend([.031,.029,.026],[.115,.123,.065],ramp(-.32,.05,damp))
    const dry=blend([.155,.10,.079],[.37,.32,.282],crust)
    const tint=blend(wet,dry,ramp(-.046,.125,damp))
    const salt=ramp(.43,.88,crust)*(1-ramp(.025,.16,Math.abs(damp-.058)))
    for(let k=0;k<3;k++)part.c[4*i+k]=Math.round(part.c[4*i+k]*mix(tint[k],.67,salt))
  }
}

export function grow(sp,variant,lod=0,env,helpers){
  const form=familyForm(sp,variant,stock,controls,limits)
  const {height,radius,reach,span,roots,lean,branches,stream,seed,role,tidemark}=form
  const {growWoodStem,barkTube,windTuple,sprayFrame}=helpers
  const model=new Model([sp.id,variant,lod].join('-'))
  const wood=model.part(sp.woodMat),foliage=model.part(sp.foliageMat)
  const report=junctionStats(),strip=sp.barkStrip
  const wrap=(parent,support=true)=>({parent,report,support,detail:lod===0})
  const rng=stream('leader')
  const defaultAzimuth=rng(0,TAU)
  const azimuth=env?.lightAzimuth??(form.sweep!=null?form.sweep*TAU/360:defaultAzimuth)
  const axis=polar(azimuth,lean*height*(env?.leanBoost??1))
  const side=polar(azimuth+TAU/4,height*rng(.053,.108))
  const phase=rng(),kink=rng(0,TAU)
  // A local single-tree fit can supply metres relative to the planting
  // point. Stock kit instances expose support ends for the SDK seat pass.
  const floor=env?.supportFloor??(()=>0)
  const wind=(p,beat=phase)=>{
    const rel=p.y/height
    if(rel<=.285)return still
    const arm=Math.hypot(p.x-axis.x*rel,p.z-axis.z*rel)
    return windTuple(sp.wind,clamp((rel-.285)/.715),clamp(arm/reach),0,beat)
  }
  const bury=.54
  const main=[0,.087,.15,.224,.28,.353,.406,.509,.585,.705,.775,.855,.92,.952].map((t,i)=>{
    const foot=(1-ramp(0,.35,t))*.074
    const p=point(0,i===0?-bury-.01:height*t,0)
      .addScaledVector(axis,t-.117*Math.sin(t*7.6)-foot)
      .addScaledVector(side,t*Math.sin(11*t+kink)+foot)
    if(i===0)p.y+=floor(p.x,p.z)
    return p
  })
  // Keep the leader's branching knots fixed. The buried stem widens and
  // twists into the silt below them, even on a sloping local bearing.
  const stem=main.slice()
  const girth=[.27,.33,.41,.8,1.15,1.02,.91,.72,.57,.42,.3,.22,.11,.041].map(r=>radius*r)
  const rise=main[1].y-main[0].y
  if(lod<2&&rise>bury+.14){
    const toe=bury/rise
    stem.splice(1,0,line(main[0],main[1],toe),line(main[0],main[1],toe+(1-toe)*.47))
    girth.splice(1,0,radius*.61,radius*.37)
  }
  const trunk=growWoodStem(wood,stem,girth,[12,7,3][lod],strip,{
    color:[.93,.89,.86],wind:(_,p)=>wind(p),
    flute:(t,d,a,i)=>1+(.05+.086*(1-t))*Math.sin(5*a+2.7*t)
      +(i===1&&stem.length>main.length?.23*Math.sin(3*a+kink):0),cap:true,vStart:rng()
  },wrap(null))
  rind(wood,0,tidemark)

  const paths=[]
  let shells=0
  function bearing(parent,options){
    const ribs=supportArches({...options,floor,bury,detail:lod,level:tidemark})
    const joints=[]
    for(const [j,{path,radii,parent:index,depth}] of ribs.entries()){
      const first=wood.count
      const socket=index==null?parent:joints[index]
      // Spend the smaller roots' extra facets on the bend out of the
      // socket. Keep the primary arches round in walking-distance views.
      const sides=lod===0?[9,6,4][depth]:lod===1&&!depth?5:3
      const direction=stream('flute',options.seed,j)()
      const facet=wood.i.length
      // Widen the foot from its own soil height on a sloping bank.
      const soil=path.at(-1).y+bury
      // Close each stilt at its buried endpoint so a shallow seat can
      // never expose a hollow rim. Keep a shoulder on the longest toes.
      if(!lod&&!depth&&path.at(-2).y>soil+.03){
        const t=(path.at(-2).y-soil+.094)/(path.at(-2).y-path.at(-1).y)
        path.splice(-1,0,line(path.at(-2),path.at(-1),t))
        radii.splice(-1,0,mix(radii.at(-2),radii.at(-1),t))
      }
      const broad=stream('toe',options.seed,j)(.32,.68)
      const foot=path.map((p,i)=>i===0?0:1-ramp(-.04,.28,p.y-soil))
      const widths=radii.map((r,i)=>r*(1+foot[i]*broad))
      const joint=growWoodStem(wood,path,widths,sides,strip,{
        pointed:true,color:[.97,.92,.89],vStart:direction,wind:(_,p)=>wind(p),fitRings:lod?undefined:fitStilt,
        flute:(t,d,a,i)=>1+(.165-.066*t)*Math.cos(2*a+direction*TAU+1.4*t)
          +(.111+foot[i]*.152)*Math.sin(3*a+2.6*t+direction)+.043*Math.cos(7*a-8*t),
        shade:(q,d)=>.86+.12*d.y+.052*Math.sin(q.x*13+q.z*17)+.038*Math.cos(q.y*13+q.x*5)
      },{...wrap(socket,depth<2),detail:lod===0&&depth===0})
      rind(wood,first,tidemark)
      if(!lod&&!depth)shells+=stiltScars(wood,facet,stream('shells',options.seed,j),tidemark,wind)
      joints.push(joint)
    }
    paths.push(...ribs)
  }
  // Neighbours head out in radial order. Stagger their collars so that
  // two adjacent arches don't start as one doubled cylinder.
  const sockets=[]
  for(let i=0;i<roots;i++){
    const pick=stream('knee',i)
    let best,space=-1
    for(let k=0;k<6&&space<1.6*radius;k++){
      const j=2+Math.floor(pick(0,3.35))
      const q=line(main[j],main[j+1],pick(.05,.95))
      const gap=Math.min(i?Math.abs(sockets.at(-1).y-q.y):Infinity,
        i===roots-1?Math.abs(sockets[0].y-q.y):Infinity)
      if(gap>space){best=q;space=gap}
    }
    sockets.push(best)
  }
  bearing(trunk,{seed:seed+'-knee',sockets,reach:span,radius:radius*.71,
    count:roots,forks:2,fan:{heading:azimuth,bias:.21}})

  const shapes=bladeProfile(blades,lod)
  let fruitFocus,shootFocus
  let bestFruit=-Infinity,bestShoot=-Infinity,leaves=0
  function propagule(at,az,r){
    const length=r(.235,.415)
    const along=polar(az,r(.06,.22),-1).normalize()
    const hook=polar(az+.6,.029,-.035)
    const stalk=plus(at,hook)
    const path=[at,stalk,...[.07,.15,.44,.74,.96,1].map(t=>plus(stalk,along,t*length).addScaledVector(hook,Math.sin(t*4.8)*.21))]
    const radii=[.003,.004,.014,.006,.007,.009,.006,.0028]
    const paint=wind(at)
    barkTube(wood,path,radii,lod?3:6,1,{color:t=>t<.39?[.93,.54,.2]:[.30,.55,.13],
      wind:()=>paint,tile:.26,cap:true})
    if(at.z>bestFruit){
      bestFruit=at.z
      fruitFocus=focus('hanging-propagule',line(at,path.at(-1),.47),polar(az,.92,-.17),length*1.52)
    }
  }

  // The top controls the sway period. Start at the permanent leader and
  // compare each potential high point with the ones already retained.
  const crown={top:main.at(-1).y}
  let sprays=0
  function innerShoot(at,angle,key,side,scaleLeaf=1,keep='all'){
    // At most 3.54 leaf lengths times 1.3 for the bank and cup.
    if(keep==='crest'&&at.y+4.62*form.leafLength*scaleLeaf<=crown.top)return
    const r=stream('inside',key,side)
    const forward=polar(angle+r(-.48,.46)+side*1.42,1,r(-.48,1.37)).normalize()
    const outward=(at.x-main[6].x)*forward.x+(at.z-main[6].z)*forward.z>0
    const show=keep==='all'||(keep==='rim'&&outward)
    const frame=sprayFrame(forward)
    const bank=r(-.88,.88)
    frame.across.applyAxisAngle(forward,bank)
    frame.normal.applyAxisAngle(forward,bank)
    if(shootMesh(foliage,at,frame,form.leafLength*r(2.42,3.54)*scaleLeaf,scale([.87,.98,.89],r(.78,1.07)),
      wind(at),lod,r(-.28,.25),r(.21,.57),r(-.61,.61),sp.wind.flutter,crown,show))sprays++
  }

  // Only a few blades can reach the crest. Check the same fitted vertices
  // that will be emitted, including any extra width needed at a coarse tip.
  function bladeRows(blade,apex,frame,length,colour,w,shape,show){
    const rows=shapes[blade]
    if(lod&&apex.y+1.48*length>crown.top){
      function high(profile){
        const probe=new Surface(sp.foliageMat)
        foldedBlade(probe,profile,apex,frame,length,colour,w,shape)
        let y=-Infinity
        for(let i=1;i<probe.p.length;i+=3)y=Math.max(y,probe.p[i])
        return y
      }
      const full=bladeProfile(blades,0)[blade]
      const top=high(full)
      if(top>crown.top){crown.top=top;return full}
      if(show&&high(rows)>crown.top)return full
    }
    return show?rows:null
  }

  function flush(parent,origin,angle,key,{fruit=false,leader=false,apexWhorl=false,show=true}={}){
    if(!show&&!leader&&origin.y+5*form.leafLength<=crown.top)return
    const r=stream('whorl',key)
    const pitch=r(.06,1.09)
    const size=form.leafLength*r(.8,1.18)
    const length=size*r(1.11,1.96)
    const along=polar(angle,1,pitch).normalize()
    const east=polar(angle+TAU/4)
    const arc=r(-.14,.14),beat=r()
    const knots=[0,.44,.67,.846,1].map(t=>plus(origin,along,t*length)
      .addScaledVector(east,length*arc*Math.sin(t*3))
      .addScaledVector(UP,length*(.33*t*t)))
    const radii=[.034,.024,.021,.017,.013].map(r=>r*size)
    // Keep a solid stem up to the fruit, even at middle distance. Beyond
    // that knot the tiny stalks and their host share a two-sided midrib.
    const pod=fruit&&lod<2
    if(!lod||pod){
      const end=lod?2:knots.length
      growWoodStem(wood,knots.slice(0,end),radii.slice(0,end),lod?3:4,strip,{
        color:t=>blend([.39,.227,.098],[.63,.69,.19],t),wind:(_,p)=>wind(p),tile:.25,cap:true
      },wrap(parent,false))
    }
    if(pod)propagule(knots[1],angle,stream('fruit',key))
    // Even when the flush retires, both shoots start at the first knot,
    // with the same four wind bytes as their high-detail counterparts.
    if(leader)for(const sign of [-1,1])innerShoot(knots[1],angle,key,sign)
    let last=leader?1:0
    const first=r(-.6,.6)
    for(let i=1;i<=4;i++){
      if(!show&&knots[i].y+1.9*form.leafLength<=crown.top)continue
      const az=angle+first+i*TAU/4
      for(const sign of [-1,1]){
        const draw=stream('pair',key,i,sign)
        const rise=mix(-.27,1.24,(i-1)/3)+draw(-.32,.51)
        const forward=polar(az+draw(-.16,.16),sign,rise)
          .addScaledVector(along,.25+i*.12).normalize()
        const frame=sprayFrame(forward)
        const roll=draw(-.52,.52)
        frame.across.applyAxisAngle(forward,roll)
        frame.normal.applyAxisAngle(forward,roll)
        const base=knots[i]
        const length=size*draw(.87,1.13)*(i===4?.87:1)
        const baseLength=length*draw(.082,.154)
        const apex=plus(base,forward,baseLength)
        const age=i===4&&draw()<.62?1:draw()<.074?2:0
        // Newest leaves show the flush. Older pairs carry the pigment
        // change even when only a few exposed whorls remain.
        const blade=apexWhorl&&sign<0?(i===4?1:i===1?2:0):age
        const w=wind(apex,(beat+i*.12+sign*.042+1)%1)
        const tint=[.48,.65,.14]
        const colour=scale([.92,.98,.89],draw(.81,1.13)*(.69+.35*base.y/height))
        const shape={curl:draw(-.29,-.026),cup:draw(.15,.43),roll:draw(-.34,.34),flutter:sp.wind.flutter,flatTip:true}
        const rows=bladeRows(blade,apex,frame,length,colour,w,shape,show)
        if(!rows)continue
        last=i
        if(lod)fineShoot(foliage,rachis,[base,apex],[length*.011,0],
          [wind(base),w],tint,null,report,{twig:true})
        else barkTube(wood,[base,apex],[length*.011,0],3,1,{
          color:tint,tile:.08,pointed:true,wind:t=>t===0?wind(base):w
        })
        foldedBlade(foliage,rows,apex,frame,length,colour,w,shape)
        leaves++
        const score=apex.z+.38*apex.x+.25*forward.z+.27*frame.normal.z+.35*frame.normal.y+.27*forward.y
        if(score>bestShoot){
          bestShoot=score
          shootFocus=focus('opposite-leaves',plus(apex,forward,length*.28),
            plus(plus(frame.normal,forward,.31),point(.29,.51,.89)),length*2.83)
        }
      }
    }
    const firstRail=pod?1:0
    if(lod&&last>firstRail){
      const rail=knots.slice(firstRail,last+1)
      fineShoot(foliage,rachis,rail,radii.slice(firstRail),rail.map(p=>wind(p)),
        bark,pod?null:parent,report,{twig:true})
    }
  }

  // Split above the oldest knees. Each leader owns a few primary
  // boughs, grouped in staggered fans rather than horizontal whorls.
  const leaders=[{path:main.slice(6),socket:trunk,heading:azimuth}]
  for(let i=0;i<(role==='pioneer'?1:2);i++){
    const r=stream('leader',i)
    const heading=azimuth+(i===0?1:-1)*r(1.47,2.38)
    const base=main[i===0?5:7],extent=reach*r(.31,.53)
    const top=height*r(.68,.89)
    const path=arr(8,j=>{
      const t=j/7
      return plus(base,polar(heading),extent*(1-(1-t)**1.8))
        .addScaledVector(UP,(top-base.y)*t).addScaledVector(axis,.23*t*t)
        .addScaledVector(polar(heading+TAU/4),extent*(.15*Math.sin(t*7)))
    })
    const socket=growWoodStem(wood,path,[.62,.49,.39,.33,.23,.17,.1,.036].map(k=>radius*k),
      [8,5,3][lod],strip,{color:[.27,.178,.128],wind:(_,p)=>wind(p),cap:true,vStart:r()},wrap(trunk))
    leaders.push({path,socket,heading})
  }
  for(const [i,{path,socket,heading}] of leaders.entries()){
    // A lower flush softens the shoulders of tall, exposed leaders.
    // These knots survive budget cuts along with their wind phase.
    for(let n=0;n<6;n++)innerShoot(path.at(-3-(n%2)),heading+gold*n,'shelf-'+i+'-'+n,0,1.54)
    for(const n of [-1,0,1]){
      const at=n===0?line(path.at(-2),path.at(-1),.68):path.at(-2)
      const show=!lod||n===0||leaders.length===2&&!i&&n===-1
      flush(socket,at,heading+n*1.83,'tip-'+i+'-'+n,{leader:true,apexWhorl:!i&&!n,show})
    }
  }

  for(let b=0;b<branches;b++){
    const r=stream('bough',b)
    const rank=b/(branches-1)
    const tree=leaders[b%leaders.length]
    const slot=Math.floor(rank*5)
    const start=line(tree.path[slot],tree.path[slot+1],r(.05,.81))
    const angle=tree.heading+gold*Math.floor(b/leaders.length)+r(-.6,.6)
    const inward=polar(angle).dot(start.clone().sub(main[6]))
    const radial=Math.max(.56,reach*(.67+.26*Math.sin(rank*Math.PI)-.34*rank**4)-.39*inward)*r(.74,1.02)
    const length=radial*(env?.boughScale?.(start.x,start.y,start.z,Math.cos(angle),Math.sin(angle),radial)??1)
    const rise=Math.min(height-start.y-.38,height*(r(-.048,.128)+.09*rank))
    const bow=r(-.26,.26)
    const path=[0,.24,.46,.66,.83,1].map(t=>plus(start,polar(angle),length*t)
      .addScaledVector(UP,rise*t+length*(.158*t*t-.074*Math.sin(Math.PI*t)))
      .addScaledVector(polar(angle+TAU/4),length*bow*Math.sin(t*4.14)))
    const width=radius*r(.24,.43)*(1-.46*rank)
    const brace=rank<.195&&role!=='pioneer'
    const sizes=[1,.78,.58,.41,.26,.092].map(s=>width*s)
    const flat=lod===2&&!brace
    if(flat)fineShoot(foliage,rachis,path,sizes,path.map(p=>wind(p)),bark,tree.socket,report,{twig:true})
    const stem=flat?null:growWoodStem(wood,path,sizes,[6,4,3][lod],strip,{
      color:t=>blend([.34,.213,.178],[.45,.31,.16],t),wind:(_,p)=>wind(p),cap:true,vStart:r()
    },wrap(tree.socket))
    if(brace){
      bearing(stem,{seed:seed+'-brace-'+b,sockets:[path[2]],reach:span*.49,
        radius:width*.83,count:1,forks:1,fan:{heading:angle,arc:1.75}})
    }
    innerShoot(path[5],angle,'bough'+b,0,1.31)
    for(const j of [2,4]){
      const keep=lod===2&&j===4?'rim':'all'
      for(const sign of [-1,1])innerShoot(path[j],angle,'shade'+b+'-'+j,sign,j===2?1.32:.86,keep)
    }
    const fans=Math.round(3*form.density)
    for(let j=0;j<fans;j++){
      const branch=stream('twig',b,j)
      const outer=j===fans-1
      const sign=j%2===0?-1:1
      const u=outer?4:Math.max(1,Math.floor(1+j*3/(fans-1)))
      const at=path[u]
      const dir=angle+(outer?0:sign*branch(.52,1.65))
      const size=length*branch(.23,.48)
      const rise=branch(-.16,.65)
      const sub=[at,...[.42,.74,1].map(t=>plus(at,polar(dir,1,rise+.29*t),size*t))]
      const key=b+'/'+j,fruit=b%4===0&&outer
      const bud=outer&&(fruit||b%4===1)
      const exposed=bud&&(fruit?lod<2:!lod)
      const widths=[.48,.29,.2,.08].map(k=>width*k)
      // Keep the intermediate pin if even a shaded pair could set the crest.
      const shade=lod!==2||sub[outer?1:2].y+4*form.leafLength>crown.top
      let socket
      if(lod===2||lod&&!fruit){
        const knots=shade?sub:[at,sub[3]]
        fineShoot(foliage,rachis,knots,widths,knots.map(p=>wind(p)),bark,stem,report)
      }else socket=growWoodStem(wood,sub,widths,lod?3:4,strip,{
        color:[.41,.295,.185],wind:(_,p)=>wind(p),cap:true,vStart:branch()
      },{parent:stem,report,support:exposed,detail:exposed&&!lod})
      // Keep the twig and its wind pin. Shaded pairs share the short-shoot
      // cell. The exposed growing points and fruit get individual blades.
      const keep=lod===2?'crest':'all'
      if(!outer)innerShoot(sub[3],dir,key,0,1,keep)
      for(const sign of [-1,1]){
        if(shade&&outer)innerShoot(sub[1],dir,key+'-under',sign,.78,keep)
        if(shade&&!outer)innerShoot(sub[2],dir,key+'-side',sign,.81,keep)
        innerShoot(sub[3],dir,key+'-end',sign,1.58)
      }
      if(bud)flush(socket,sub[3],dir,key,{fruit,show:exposed})
    }
  }
  const front=paths.filter(p=>p.depth===0).sort((a,b)=>b.path.at(-1).z-a.path.at(-1).z)[0]
  const fork=front.knee
  const inspect=[focus('tidal-root-fork',fork,point(.46,.22,1),span*.72,true),shootFocus,
    fruitFocus??focus('leader',main[9],point(.5,.4,1),reach)]
  assert(paths.length>=roots&&leaves,'A bearing crown needs rooted wood and attached leaves')
  model.tags={species:sp.id,archetype:sp.archetype,variant,lod,junctions:report,inspect,
    supports:[main[0].toArray(),...paths.map(p=>p.path.at(-1).toArray())],animation:{wind:sp.wind,touchRadius:0,height,reach},
    growth:{role,seed,radius,shells,leaves,sprays,tidemark,leafLength:form.leafLength,primaryFeet:[0,...paths.flatMap((p,i)=>p.depth?[]:[i+1])]}}
  return model
}

