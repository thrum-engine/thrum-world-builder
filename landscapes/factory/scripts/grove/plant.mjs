import {trailEdge,layoutFor,hasLayout,featureDistance} from './layout.mjs'
import {wallBodies} from './foundation.mjs'
import {collar,wallCollar} from './collar.mjs'
import {random,noise,rounded,seed,ramp,mix,TAU,clamp} from './math.mjs'
import {establishment,floodHistory,floodProfiles,strandBanks,viableForm} from './flood-ecology.mjs'
import {strandWood} from './stranded-wood.mjs'
import {strandline} from './strandline.mjs'
import {planPlates} from './plate-plan.mjs'
import {formation,mineral} from './formation.mjs'
import {outcrop} from './outcrop.mjs'
import {bankTalus} from './bank-talus.mjs'
import {seedbed} from './land.mjs'
import {clastPacking} from './stone-hull.mjs'
import {armour,exposedSize} from './shoal.mjs'
import {exposure} from './jointing.mjs'
import {weatherScars} from './wind-history.mjs'
import {fitGrowth,rooting} from './rooting.mjs'
import {habitat,crownRadius} from './ecology.mjs'
import {SPECIES,suitability} from './species-registry.mjs'
import {artDirection} from './zones.mjs'
import {disturbance} from './disturbance.mjs'
import {fernHabit,forestFloor} from './forest-floor.mjs'
import {cohorts,localAge} from './cohorts.mjs'
import {sample,section} from './survey.mjs'
import {distanceTo,keyForStem} from '../world/habitat.mjs'
import assert from 'node:assert/strict'

// Grid cells own stable candidates. Changing a density exposes the next ranks
// of one stream. Species and cosmetic draws never advance a neighbour's stream.
export function candidates(bounds,step,seed,kind,visit){
  for(const [x0,z0,x1,z1] of bounds){
    for(let i=Math.floor(x0/step);i*step<x1;i++)for(let j=Math.floor(z0/step);j*step<z1;j++){
      const id=kind+'/'+i+'/'+j
      const r=random(seed,id)
      const x=(i+r(.04,.96))*step,z=(j+r(.04,.96))*step
      if(x<x0||x>=x1||z<z0||z>=z1)continue
      visit({id,x,z,r,rank:r(),i,j})
    }
  }
}
function field(seed,spec,x,z){
  return .72*noise(x/spec,z/spec,seed)+.28*noise(x*.79,z*.79,seed+57)
}
export function recruitmentMoisture(seed,x,z,context){
  return clamp(.24*field(seed+100,7.53,x,z)+.76*context.at(x,z,0))
}
export function grow(spec,world,data,kit,logs,works){
  const {forest,understory,floor,canopy}=spec
  // Change a generation without relocating the valley. Keep geology, river
  // deposits and the climate field on their original independent streams.
  const treeSeed=forest.seed??spec.seed,floorSeed=floor.seed??spec.seed
  assert(Number.isSafeInteger(treeSeed)&&Number.isSafeInteger(floorSeed),'Forest and floor seeds must be integers')
  // Light and drainage vary over several metres. The thin cover of
  // decaying litter on top varies much faster. Reuse it across species.
  const floorPatch=forestFloor(spec)
  const duff=(x,z)=>field(floorSeed+383,1.64,x+.18*z,.85*z)
  const gravel=understory.rock?.filter(i=>i<6)??[]
  const breaks=understory.rock?.filter(i=>i>=6)??[]
  const {grid:{origin:[x0,z0],width,length,step}}=world
  const ground=(x,z)=>sample(data,world,x,z)
  const history=floodHistory(world,data),profiles=floodProfiles(floor.inundation)
  const forms=Object.fromEntries(Object.entries(kit.registry).filter(([,e])=>e.canopy))
  const layout=hasLayout(world)?layoutFor(world):null
  const art=artDirection(spec.zones)
  if(layout?.sites.some(f=>f.kind==='meadow')){
    const density=art.density
    art.density=(kind,x,z)=>density(kind,x,z)*(1+layout.cover(x,z).meadow*
      (kind==='tuft'||kind==='flower'?.55:kind==='salal'||kind==='willow'?-.85:0))
  }
  const storm=weatherScars(world,data,disturbance(treeSeed,forest.disturbance))
  const sites=[],solids=[]
  const map=[x0,z0,x0+width,z0+length]
  const owned=(x,z,[a,b,c,d])=>x>=a&&x<c&&z>=b&&z<d
  const held=new Set()
  let output=sites,owner=map
  const grid=new Map(),crowns=new Map()
  const bank=(x,z)=>{
    const y=ground(x,z),row=section(world,z)
    const clearance=trailEdge(world,row,x,z,true)
    const dy=y-row.stage
    const dx=(ground(x+.5,z)-ground(x-.5,z)),dz=(ground(x,z+.5)-ground(x,z-.5))
    const slope=Math.hypot(dx,dz)
    const shore=Math.abs(x-row.center)-row.half
    return {y,clearance,dy,slope,shore,dx,dz}
  }
  const groundCell=(x,z)=>Math.floor(x)+'/'+Math.floor(z)
  function occupied(x,z,radius){
    for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++){
      for(const q of crowns.get(groundCell(x+i,z+j))||[]){
        if(Math.hypot(x-q.x,z-q.z)<radius+q.r)return true
      }
    }
    return false
  }
  // An optional art exclusion has no dependency on observers or routes.
  const hero=(x,z,r)=>works?.blocked(x,z,r)||layout?.reserved(x,z,r)||
    (spec.reserved||[]).some(([a,b,radius])=>Math.hypot(x-a,z-b)<r+radius)
  function obstacle(p){
    solids.push(p)
    const {x,z,endX=x,endZ=z,radius}=p
    const margin=radius+3.1
    for(let i=Math.floor((Math.min(x,endX)-margin)/4);i<=Math.floor((Math.max(x,endX)+margin)/4);i++){
      for(let j=Math.floor((Math.min(z,endZ)-margin)/4);j<=Math.floor((Math.max(z,endZ)+margin)/4);j++){
        const key=i+','+j
        if(!grid.has(key))grid.set(key,[])
        grid.get(key).push(p)
      }
    }
  }
  function nearest(x,z,skipStone=false){
    let d=99
    for(const obj of grid.get(keyForStem(x,z))||[]){
      if(skipStone&&mineral(obj))continue
      const clearance=obj.endX==null?Math.hypot(x-obj.x,z-obj.z)-obj.radius:distanceTo(obj,x,z)
      d=Math.min(d,clearance)
    }
    assert(Number.isFinite(d),'Invalid obstacle distance')
    return d
  }
  // The footprint used for terrain fit, the walking collider and the rendered
  // silhouette are deliberately independent of the selected display tier.
  // A nominal crown radius describes growth. Use the actual swept
  // silhouettes and a small sway allowance at rigid walls and ceilings.
  const extent=new Map()
  if(works||layout?.embeds.length||layout?.lines.length||layout?.walkways.length)for(const [id,e] of Object.entries(kit.registry)){
    let span=0
    for(const {bounds:[a,b]} of e.levels){
      const x=Math.max(Math.abs(a[0]),Math.abs(b[0])),z=Math.max(Math.abs(a[2]),Math.abs(b[2]))
      span=Math.max(span,Math.hypot(x,z))
    }
    extent.set(id,span*1.075)
  }
  const clasts=clastPacking(kit.registry)
  function plant(id,asset,x,z,s,yaw,options={}){
    const {y=ground(x,z),sy=s,sz=s,range=1,tone=1,tilt=[0,0]}=options
    const q={id,asset,x:rounded(x,4),y:rounded(y,4),z:rounded(z,4),yaw:rounded(yaw),
      scale:[s,sy,sz].map(v=>rounded(v,4)),range:rounded(range,3),tone:rounded(tone,3),tilt:tilt.map(v=>rounded(v,4))}
    assert(kit.registry[asset],asset)
    if(!owned(q.x,q.z,owner)||!owned(q.x,q.z,map))return
    const info=kit.registry[asset]
    if(layout){
      const tree=info.canopy||asset.startsWith('maple-')||SPECIES[asset.split('-')[0]]?.layer==='tree'
      const radius=tree?info.radius*s*1.16:asset.startsWith('rock')?s*.72:asset.startsWith('column')?s*.89:asset.startsWith('stump')?s*.4:0
      const authored=held.has(id)||spec.anchors?.some(a=>id===a[0])
      const route=layout.nearest(q.x,q.z,true)
      // Only fine grit, leaf litter and short fringe growth can overlap
      // the worn margin. Keep an uninterrupted strip through a junction.
      const reach=options.swept&&(s<.06||asset.startsWith('litter-'))?.43:asset.startsWith('tuft-')?.14:0
      const cover=layout.cover(q.x,q.z)
      // Keep the full foliage silhouette clear of walls and aprons, even
      // for small species which have no player collision volume.
      const spread=(extent.get(asset)??0)*Math.max(s,sz)
      const conflict=layout.embeds.find(f=>featureDistance(f,q.x,q.z)<=spread)?.id??
        layout.lineHit?.({x:q.x,z:q.z,radius:spread})
      if(conflict){
        assert(!authored,conflict+' conflicts with authored placement '+id+' at ['+q.x+', '+q.z+
          ']. Leave '+Math.ceil(spread*100)/100+' m for the full silhouette.')
        return
      }
      if(route&&route.edge<radius-Math.min(reach,route.path.width/2-.35)||!cover.floor||
        radius>0&&layout.reserved(q.x,q.z,radius)){
        assert(!authored,'Layout conflicts with authored placement '+id)
        return
      }
      const weight=tree?cover.canopy:cover.floor
      if(!authored&&!options.collar&&weight<1&&random(spec.seed,'feature',id)()>=weight)return
    }
    if(works&&works.blocked(q.x,q.z,Math.max(.15,info.canopy?info.reach*s:Math.max(s,sz)),.15+extent.get(asset)*Math.max(s,sz))){
      assert(!held.has(id)&&!spec.anchors?.some(a=>id===a[0]),'Authored plant conflicts with construction '+id)
      return
    }
    if(options.loose){
      const fit=clasts(q)
      if(!fit)return
      if(fit<1){
        const surface=ground(q.x,q.z)
        q.y=rounded(surface+fit*(q.y-surface),4)
        q.scale=q.scale.map(n=>rounded(n*fit,4))
        s=q.scale[0]
        q.range=rounded(clamp(Math.sqrt(s)*1.18,.5,1.55),3)
      }
    }
    output.push(q)
    // Give contact, competition and growth exactly the same scale a game can
    // pick and retain. Never re-round a held tree at a different precision.
    const spTree=SPECIES[asset.split('-')[0]]?.layer==='tree'
    if(info.canopy||asset.startsWith('maple-')||spTree){
      q.scale=[s,sy,sz].map(v=>Math.round(v*4096)/4096)
      s=q.scale[0]
      q.tone=Math.round(tone*128)/128
      q.range=Math.round(range*128)/128
    }
    if(info.canopy||asset.startsWith('maple')||spTree||asset.startsWith('column')||asset.startsWith('stump')||asset.startsWith('rock')&&s>.61){
      const radius=info.canopy||asset.startsWith('maple')||spTree?info.radius*s:asset.startsWith('rock')?s*.72:asset.startsWith('column')?s*.89:s*.4
      const cylinder=rounded(info.canopy?radius*1.16:radius,4)
      obstacle({id,x:q.x,z:q.z,radius:cylinder,asset})
    }
    return q
  }
  for(const log of logs){
    const {start:[x,z],end:[endX,endZ],radius,id}=log
    if(works){
      const samples=Math.ceil(Math.hypot(x-endX,z-endZ))+1
      for(let j=0;j<=samples;j++)assert(!works.blocked(mix(x,endX,j/samples),mix(z,endZ,j/samples),radius+.5),'Construction conflicts with '+id)
    }
    if(layout){
      const hit=layout.blocker({x,z,endX,endZ,radius})
      assert(!hit,'Layout '+hit+' conflicts with log '+id)
    }
    obstacle({id,x,z,endX,endZ,radius,asset:'fall'})
  }
  function anchors(stone,land){
    for(const [id,asset,x,z,s,yaw] of spec.anchors||[]){
      if(mineral({asset})!==stone)continue
      const info=kit.registry[asset]
      assert(info,'Unknown specimen '+asset)
      const radius=(info.radius||.38)*s
      assert(bank(x,z).clearance>radius,'Anchor blocks path '+id)
      if(!stone&&(info.canopy||asset.startsWith('maple-'))){
        const plate=land.at.plates?.id(x,z)
        assert(!plate,'Older stone '+plate+' conflicts with anchored tree '+id)
        const hit=land.at.nearest?.(x,z)
        assert(!hit||hit.distance>=radius*(info.canopy?1.16:1),'Older stone '+hit?.id+' conflicts with anchored tree '+id)
      }
      assert(plant(id,asset,x,z,s,yaw,{range:info.canopy?Math.sqrt(s):1}),'Anchor outside map '+id)
    }
  }
  for(const f of layout?.embeds??[])for(const wall of wallBodies(f))obstacle(wall)
  for(const f of layout?.lines??[])for(const body of f.bodies)obstacle(body)
  for(const f of layout?.walkways??[])for(const edge of f.guards?.bodies??[])obstacle(edge)
  anchors(true)
  const bed=spec.ground
  const jointing=bed?.jointing?exposure(spec.seed,bed.jointing):null
  const pitches={maple:2.33,willow:.86,sorrel:.259,column:1.68,stump:5.4,rock:.154,salal:1.06,fern:.746,flower:.682,glass:.513,tuft:.263,litter:.413,
    ...Object.fromEntries(Object.values(SPECIES).map(s=>[s.id,s.pitch]))}
  const conifer=understory.litter?.filter(v=>v<9)
  const residue=conifer?.length&&understory.maple?conifer:understory.litter
  // Each field below is a design handle, in addition to the local moisture,
  // accessible path, coarse rock sorting and shade under established trees.
  function sow(kind,bounds){
    const pitch=pitches[kind],density=floor.density[kind],ids=kind==='litter'?residue:understory[kind]
    if(!density||!ids?.length)return
    const sp=SPECIES[kind]
    if(sp){
      const isTree=sp.layer==='tree'
      const radius=isTree?0:1.6
      const [a,b,c,d]=bounds
      const search=[Math.max(x0,a-radius-.002),Math.max(z0,b-radius-.002),Math.min(x0+width,c+radius+.002),Math.min(z0+length,d+radius+.002)]
      const generation=isTree?treeSeed:floorSeed
      const speciesSeed=seed(kind,generation)
      const height=i=>kit.registry[kind+'-'+i].levels[0].bounds[1][1]
      const order=isTree?ids.map((_,i)=>i).sort((a,b)=>height(ids[a])-height(ids[b])):null
      function recruit({id,x,z,r,rank},round=0){
        const gain=art.density(kind,x,z)
        if(round&&gain<=round)return
        const {y,clearance,dy,slope,dx,dz}=bank(x,z)
        const p=clearance+(bed?.drift||0)*((noise(x*.51,z*.61,8231)-.5)*.81+(noise(x*.19,z*.23,349)-.5)*1.33+.14)
        const dist=nearest(x,z)
        if(dist<(isTree?1.65:sp.layer==='shrub'?.42:.12))return
        if(hero(x,z,isTree?2.1:sp.layer==='shrub'?1.1:.65))return
        const sun=context.at(x,z,1),shade=context.at(x,z,2),food=context.at(x,z,3)
        const damp=recruitmentMoisture(spec.seed,x,z,context)
        const profile=profiles[kind]
        const site=profile?history?.at(x,z,y):null
        const fitScore=suitability(sp,{dy,slope,moisture:damp,sun,shade,clearance:p})*establishment(site,profile)
        if(fitScore<=.02)return
        if(sp.archetype==='fungi'&&food<.42)return
        const cluster=field(speciesSeed,sp.archetype==='forb'?2.4:5.2,x,z)
        const probability=fitScore*(.25+1.45*ramp(.26,.72,cluster))*(sp.archetype==='fungi'?(.4+1.2*food):1)
        const scar=data.weatherReport&&isTree?storm?.(x,z):null
        const potential=density*pitch*pitch*probability*(gain-round)*(scar?.density??1)
        if(rank>=potential)return
        if(!isTree&&sp.soilDepth>0){
          if(rank>=potential*seedbed(context.land.at(rounded(x,4),rounded(z,4)),sp.soilDepth))return
        }
        // A zone ages a cohort on its existing sites. Measure the actual
        // forms rather than assuming variant order expresses age. Keep
        // individual variation, storm damage and the minimum flood height.
        const age=isTree?2*art.maturity(.5,x,z)-1:0
        const u=r()
        const pick=age===0?Math.floor(u*ids.length):
          order[Math.floor(mix(u,age>0?.99:.01,Math.abs(age)*.89)*ids.length)]
        const size=isTree?mix(.76+age*.39,1.22+age*.22,r())*Math.max(.63,scar?.ageMultiplier??1):sp.layer==='shrub'?r(.72,1.24):r(.74,1.22)
        const choice=viableForm(ids,pick,site,profile,i=>height(i)*size*.92)
        if(choice===null)return
        if(isTree){
          const site=support(x,z,slope)
          if(site.survival===0)return
          const h=kit.registry[`${kind}-${choice}`].levels[0].bounds[1][1]*size
          const collar=sp.stemRadius*1.35*size
          if(site.limit<h||site.rock&&site.rock.distance<collar+.06)return
        }else if(sp.crownRadius>.08){
          const rad=size*sp.crownRadius
          if(dist<rad*.65)return
          const blocked=occupied(x,z,rad)
          const key=groundCell(x,z)
          if(!crowns.has(key))crowns.set(key,[])
          crowns.get(key).push({x,z,r:rad})
          if(blocked)return
        }
        const tone=r(.84,1.16)*(.88+.18*sun+.06*damp)
        const yaw=r(0,TAU)
        const sy=isTree?size*r(.92,1.10):size*r(.86,1.12)
        const tilt=sp.archetype==='bryophyte'||sp.archetype==='fungi'?[-dz*.75,dx*.75]:[0,0]
        plant(id,`${kind}-${choice}`,x,z,size,yaw,{y,tone,sy,sz:size,range:clamp(Math.sqrt(size),.6,1.35),tilt})
      }
      candidates([search],pitch,generation,kind,recruit)
      // One candidate per cell otherwise saturates long before an artist's
      // requested density. Seed extra cohorts only after the parent stand,
      // and only within the affected area. All still compete for room.
      if(isTree){
        const extra=(spec.zones??[]).reduce((max,z)=>max*(Math.max(1,z.density?.[kind]??z.density?.all??1)),1)
        for(let round=1;round<Math.min(4,extra);round++)
          candidates([search],pitch,generation,kind+'/fill'+round,c=>recruit(c,round))
      }
      return
    }
    const radius=['willow','salal','fern','flower','glass'].includes(kind)?1.8:0
    const [a,b,c,d]=bounds
    const search=[Math.max(x0,a-radius-.002),Math.max(z0,b-radius-.002),Math.min(x0+width,c+radius+.002),Math.min(z0+length,d+radius+.002)]
    const generation=kind==='column'||kind==='rock'?spec.seed:kind==='maple'||kind==='stump'?treeSeed:floorSeed
    const speciesSeed=seed(kind,generation)
    const mixed=kind==='tuft'&&ids.some(k=>k>=3)
    candidates([search],pitch,generation,kind,({id,x,z,r,rank})=>{
      if(kind==='maple'&&held.has(id))return
      if(kind==='rock'&&rank>.02&&ground(x,z)+z*world.river.fall-(world.river.datum??0)>1.3)return
      const {y,clearance,dy,slope,dx,dz}=bank(x,z)
      const p=clearance+(bed?.drift||0)*((noise(x*.51,z*.61,8231)-.5)*.81+(noise(x*.19,z*.23,349)-.5)*1.33+.14)
      if(slope>(kind==='column'?1.92:1.1)||dy<(kind==='column'?-.91:-.47)||kind==='rock'&&dy>1.3&&rank>.02)return
      const verge=ramp(-.24,.39,p),d=nearest(x,z)
      const vegetation=kind!=='column'&&kind!=='stump'&&kind!=='rock'
      const sun=vegetation?context.at(x,z,1):1
      const shade=vegetation?context.at(x,z,2):0
      const food=vegetation?context.at(x,z,3):0
      const soil=field(spec.seed+117,3.8,x,z)
      const damp=vegetation?recruitmentMoisture(spec.seed,x,z,context):field(spec.seed+100,7.53,x,z)
      const edge=1-ramp(.38,.84,dy+.39*(damp-.5))
      const cluster=field(speciesSeed,kind==='flower'?2.24:4.64,x,z)
      let choice=ids[Math.floor(r()*ids.length)],probability=1,size=1,offset=0,yaw=r(0,TAU),sy=1,sz=1,tilt=[0,0]
      let tone=r(.68,1.19),range=1
      if(kind==='column'){
        if(clearance<1.54||hero(x,z,2)||!jointing&&dy<.14&&rank>.019)return
        if(jointing){
          const q=jointing(x,z,dy,slope),h=q.exposed
          probability=q.intensity
          const type=clamp(h+r(-.231,.173))
          const form=type>.86?2:type>.643?1:type>.386?0:3
          if(ids.includes(form))choice=form
          size=(.56+.85*h)*r(.74,1.18)
          // Joint faces can abut. The actual outline remains clear of the
          // nearest other obstacle. The receiving game keeps uniform scale.
          if(d<size*1.03)return
          offset=-size*mix(.47,.051,h)
          yaw=q.yaw
          tone=mix(.76,1.09,h)
        }else{
          if(d<1.28)return
          const rise=ramp(.22,.91,slope),joint=field(spec.seed+821,8,x,z)
          probability=(.048+.91*rise+.088*edge)*ramp(.3,.61,joint)
          size=r(.49,1.29)*(.64+.82*joint)
          sy=r(.67,1.35)
          offset=-.09
          yaw=soil*.71+.31*joint
        }
        range=clamp(Math.sqrt(size),.7,1.4)
      }else if(kind==='maple'){
        // Discontinuous stands on damp shelves. Shade encourages spreading
        // shoots, and the exposed tips of open crowns begin to turn first.
        if(d<1.38||dy<.394||p<1.6||hero(x,z,1.93))return
        const shelf=1-ramp(1.46,6.4,dy)
        const moisture=.23+.94*ramp(.36,.79,damp)
        probability=ramp(.42,.79,dy)*(1-ramp(.45,1.1,slope))*(.06+shelf*1.03)*moisture*ramp(.36,.72,cluster)*1.46
        const form=r()<.17?0:shade>r(.19,.71)?1:sun>.72&&r()<.69?2:3
        if(ids.includes(form))choice=form
        size=r(.77,1.31)
        tone=r(.86,1.18)
        range=Math.sqrt(size)
      }else if(kind==='rock'){
        const piles=ramp(.42,.72,cluster)
        const exposed=1-ramp(.61,1.36,dy)
        // Streamwise bands interrupt the grain sorting, with adjacent pockets
        // of finer fill. The fine base tile covers the submesh fraction.
        const streaks=ramp(.34,.8,noise(x*1.14+z*.31,z*.24,spec.seed+132))
        const vein=1-ramp(.14,.81,Math.abs(Math.sin(dy*19+soil*5.2+streaks*2.7)))
        const bar=ramp(.23,.66,noise(x*.33+z*.095,z*.14,spec.seed+129))
        const channel=clamp(.012+edge*(.078+.59*streaks+.36*vein)*(.22+.92*bar)+.38*piles)
        if(gravel.length&&choice>=6)choice=gravel[choice%gravel.length]
        const shoal=field(spec.seed+893,1.14,x,z)+.24*vein
        const packet=.14+.9*ramp(.455,.802,shoal)
        const sort=floor.sediment
        const lag=sort==='lag'?1.06:sort==='wash'?.32:mix(.33,.99,(piles+.88*streaks)*.54)
        probability=mix(.005+.006*(1-forest.maturity),channel*packet,exposed)*(d>.034?1:0)
        const sizeClass=r()
        size=(r(.017,.046)+sizeClass**2*r(.063,.132)*lag)*(1+.14*edge)
        if(sizeClass>.9963&&p>1.8&&d>1.2&&!hero(x,z,1.4))size=r(.19,.49)*lag
        if(clearance<.02)size=r(.01,.041)
        if(!exposed)size*=.81
        if(size>.17&&(d<size||hero(x,z,.83)))size=.072
        if(dy<-.29&&size<.1)return
        if(dy<-.07&&d<.8&&size>.32)return
        sy=r(.67,1.07);sz=r(.72,1.16);offset=-size*r(.023,.22)
        yaw=mix(yaw,TAU*.22+soil*1.4,.42*edge)
        tone=r(.53,1.28)
        range=clamp(size*1.58+.081,.112,1.38)
        tilt=[-dz*.61,dx*.61]
      }else if(kind==='sorrel'){
        // Separate clonal carpets from individual shrub competition. A patch
        // colonises the humus between stems and trails off at the dry edge.
        if(dy<.18||d<.051||clearance<-.32||slope>.9)return
        const local=field(speciesSeed+151,.91,x,z)
        const mat=floorPatch?.(x,z,damp,shade,food)??0
        const canopyShade=clamp(.17+.86*shade+.33*food+.21*(1-sun))
        const dampness=ramp(.21,.76,damp+.15*food)
        const colonised=ramp(.526,.69,.27*cluster+.43*local+.13*soil+.17*duff(x,z)+.125*(canopyShade-.28))
        probability=colonised*(.19+1.47*canopyShade+.62*food)*(.32+.73*dampness)*verge*ramp(.18,.68,dy)
        // Larger rosettes leave less room for neighbours. Only extend a
        // carpet onto a steep shoulder if the living mat can hold it.
        const rooted=mat*ramp(.9,.65,slope)
        probability*=slope>.69?rooted:1-.14*mat
        probability+=.105*rooted*mat*verge*ramp(.16,.69,dy)
        const flower=r()<.04+.26*sun*colonised
        const groups=flower?[1,2]:[0,3]
        const clonal=local+.067*(r()-.5)>.556?groups[1]:groups[0]
        if(ids.includes(clonal))choice=clonal
        size=r(.79,1.27)*mix(.92,1.23,dampness)*(.9+.28*colonised)
        size*=1+.33*mat
        sy=r(.65,.94)+.29*mat
        tone*=1.24+.19*sun+.29*shade
        range=clamp(Math.sqrt(size),.64,1.25)
      }else if(kind==='litter'){
        probability=(.12+.6*soil)*ramp(.33,1.22,dy)*(.28+1.65*food+.23*shade)
        size=r(.49,1.33)
        if(world.river.enabled!==false&&dy<.74&&dy>-.036&&ids.includes(1)){
          const terrace=.18+.17*(2*field(spec.seed+413,8.52,x,z)-1)
          const line=1-ramp(.019,.128,Math.abs(terrace-dy))
          const drift=ramp(.31,.71,cluster+.19*noise(x*1.79,z*1.51,spec.seed)-.07)
          probability+=line*drift*(1.16+1.67*ramp(.46,.79,soil))
          if(r()<.73)choice=1
          size*=r(.57,1.11)
          yaw=-Math.atan2(dz+world.river.fall,dx)-Math.PI/2+r(-.71,.71)+(r()<.5?Math.PI:0)
          tone*=r(.61,1.15)
        }
        if(ids.includes(4)){
          const mat=ramp(.34,.72,(canopy==='fir'?.66*cluster+.34*duff(x,z):cluster)+.11*food)
          probability*=.47+2.35*mat
          if(ids.includes(5)&&r()<.32+.25*food)choice=5
          // Blown-down twigs follow a local drift, cones roll to its edge.
          if(choice!==0)yaw+=r(-.47,.47)+.68*mat
          size*=choice===5?1.18:.98
        }
        offset=choice===5?.0008:-.0013
        tilt=[-dz,dx]
      }else{
        if(dy<.055||d<.033||p<-.31||clearance<-.65)return
        if(kind==='stump'){
          if(d<1.47||clearance<.92||slope>.69||hero(x,z,1.95))return
          probability=.64*ramp(.68,1.41,dy)
          size=r(.45,.99);offset=-.02
        }else if(kind==='willow'){
          if(world.river.enabled===false||p<.42||d<.27||dy>1.8||slope>.83||hero(x,z,.94))return
          // New shoots are numerous on fresh gravel but only a few meet
          // a lasting moisture band and clear sky. Inland or under closed
          // canopies they cede ground to shade-tolerant understorey.
          const strip=field(speciesSeed+39,7.77,x+z*.13,z*.63)
          const light=clamp(.24+sun-.48*shade)
          const flood=ramp(.09,.27,dy)*(1-ramp(.62,1.56,dy))
          const colony=ramp(.47,.67,strip*.6+cluster*.4)
          probability=flood*(.009+colony*(.41+1.57*light))*ramp(.3,.72,damp+.16*flood)
          const sheltered=field(speciesSeed+887,2.1,x,z)
          const mature=clamp(.17+.49*colony+.43*sheltered-.13*flood)
          choice=r()<.27||dy<.22?0:strip>.69&&r()<.32?3:mature>.67&&r()<.56?2:1
          if(!ids.includes(choice))choice=ids[Math.floor(r()*ids.length)]
          size=mix(.42,1.12,mature)*r(.74,1.21)
          sy=r(.83,1.18);sz=r(.88,1.09)
          const bend=section(world,z)
          yaw=choice===3?(x<bend.center?0:Math.PI)+r(-.6,.6):yaw
          tone*=r(.87,1.28)
        }else if(kind==='salal'){
          if(d<.41||p<.61||hero(x,z,1.27))return
          probability=ramp(.19,.62,dy)*ramp(.23,.72,cluster)*1.42*(.79+.41*sun+.34*food)
          size=r(.61,1.48)*mix(.72,1.08,soil)
        }else if(kind==='fern'){
          if(p<.21||d<.09)return
          const humus=duff(x,z)
          const dampBed=clamp(.24*food+.69*damp+.27*shade)
          const vigour=ramp(.445,.68,.43*humus+.32*cluster+.25*soil+.16*(dampBed-.5))
          // Spores can establish beyond the colony. The biggest crowns and
          // the most fronds persist on the sheltered, damp part of the bank.
          probability=ramp(.25,.78,dy)*(.044+1.95*vigour)*(.43+1.2*dampBed)*ramp(.09,.66,p)
          const mat=floorPatch?.(x,z,damp,shade,food)??0
          const habit=fernHabit(r,vigour,dampBed,sun,slope,mat)
          if(ids.includes(habit.form))choice=habit.form
          size=habit.size
          if(hero(x,z,.94))size*=.53
          sy=habit.sy
          sz=habit.sz
          if(slope>.16&&choice>=2&&r()<.54+.43*habit.cascade)
            yaw=choice*1.52-Math.atan2(-dz,-dx)+r(-.91,.91)
          tone*=r(.77,1.14)*(.86+.26*sun+.08*damp)
        }else if(kind==='flower'){
          if(d<.23||p<.27||hero(x,z,.82))return
          probability=ramp(.22,.58,dy)*ramp(.48,.71,cluster)*2.12*ramp(.17,.8,sun)*(1-.66*shade)
          choice=ids[damp>.53?0:1]??ids[0]
          size=r(.62,1.13)
        }else if(kind==='glass'){
          if(d<.24||p<.23||hero(x,z,.82))return
          probability=ramp(.11,.42,dy)*(.013+2.46*ramp(.46,.713,cluster))*(.21+1.26*ramp(.26,.64,soil))*(.61+.62*damp+.26*shade)
          size=mix(.17,1.22,r()**1.55)*mix(.73,1.24,damp)*mix(.63,1.33,cluster)
          if(clearance<.15)size*=.47
          const small=ids.filter(i=>i>=3)
          if(small.length){
            // Distinct age patches interrupt the run of equally tall,
            // brightly coloured rosettes. Small offsets tolerate basalt
            // cracks and shade where a mature crown has little room.
            const family=field(speciesSeed+881,1.79,x-.21*z,z)
            const drought=clamp(.65*(1-damp)+.54*sun-.29*food)
            const exposed=ramp(.23,.77,family+.2*drought)
            const young=clamp(.48+.19*shade+.083*(1-edge)+.21*exposed)
            const juvenile=r()<young
            if(juvenile){
              const index=family<.39?3:family<.62?5:4
              choice=small.includes(index)?index:small[Math.floor(r()*small.length)]
              size=mix(.48,1.23,r())*mix(.79,1.22,soil)
              sy=r(.71,1.11);sz=r(.83,1.18)
            }else{
              const adults=ids.filter(i=>i<3)
              const index=family>.66?1:drought>.39?0:2
              if(adults.length)choice=adults.includes(index)?index:adults[Math.floor(r()*adults.length)]
              size=clamp(size+.11,.41,1.25)
            }
            probability*=.44+1.17*ramp(.23,.68,family+.22*edge)
            tone*=r(.71,1.07)*(.76+.24*sun)
            offset=-.009
          }
        }else{
          probability=ramp(.12,.45,dy+.17*(damp-.52))*(.103+1.63*ramp(.32,.68,cluster))*(.71+.18*edge+.66*sun-.31*shade)
          size=r(.39,1.26)*mix(.54,1.33,soil)*mix(.68,1.08,cluster)
          if(p<.23)size*=.41
          choice=dy<.63||damp>.739?(soil>.27?2:1):r()+.46*cluster+.37*(.49-damp)>1.16?1:r()<.19?2:0
          if(mixed){
            // Short grass spreads laterally on worn margins. Larger sedges
            // gather in wet pockets. A shared lean runs along each patch.
            const colony=field(speciesSeed+71,1.54,x+z*.32,z*.78)
            const spread=ramp(.272,.71,colony)
            const wet=ramp(.54,.91,damp+.29*edge)
            const mat=floorPatch?.(x,z,damp,shade,food)??0
            const short=p<.24||colony<.36||r()<.18+.35*shade
            const chance=r()
            if(short)choice=3
            else if(wet>.41)choice=chance<.22?2:chance<.83?5:3
            else if(colony>.57&&sun>.32)choice=chance<.21?1:chance<.81?4:0
            else choice=chance<.22?0:chance<.58?3:chance<.73?5:4
            // Low, seeded and rush families can each supply a folded
            // counterpart for the same ecological niche as a cutout tuft.
            if(choice<3&&ids.includes(choice+6))choice+=6
            if(!ids.includes(choice))choice=ids[Math.floor(r()*ids.length)]
            // Fill the middle of a patch and leave mostly bare gravel
            // between patches. Never condition density on the viewpoint.
            probability*=.29+1.53*spread
            size*=mix(.89,1.3,spread)*(choice===3?1.18:choice===5?.94:.97)
            const margin=mat*ramp(.18,.67,p)*ramp(.14,.72,dy)
            // Individual flowering stems remain accents above the mat.
            // Short grass needs more lateral spread in the shade.
            if(margin>0){
              size*=1+margin*(short?.62:.28)
              // Shift growth into runners together instead of charging
              // every fertile square metre for another layer of plants.
              probability*=1+margin*(spread-.77)*.42
            }
            tone*=mix(.84,1.14,soil)*r(.89,1.16)
            yaw=-1.38+1.76*(field(speciesSeed+32,4.27,x,z)-.5)+r(-1,1)*(choice===3?2.91:1.04)
          }
          if(!ids.includes(choice))choice=ids[0]
          sy=r(.72,1.12)
          offset=-.006
        }
        if(vegetation)tone*=.86+.25*sun+.08*damp
        probability*=verge
        if(clearance<-.27&&kind!=='tuft')return
        range=clamp(Math.sqrt(size),.55,1.4)
      }
      if(storm&&kind==='maple')probability*=storm(x,z)?.pioneer??1
      if(storm&&kind==='stump')probability*=1+1.57*(storm(x,z)?.wood??0)
      const potential=density*pitch*pitch*probability*art.density(kind,x,z)
      if(rank>=potential)return
      if(vegetation&&kind!=='maple'&&kind!=='litter'){
        const depth=kind==='willow'||kind==='salal'?.32:kind==='tuft'||kind==='glass'?.1:.18
        if(rank>=potential*seedbed(context.land.at(rounded(x,4),rounded(z,4)),depth))return
      }
      if(kind==='maple'||kind==='stump'){
        const site=support(x,z,slope)
        if(site.survival===0)return
        // A stump implies the former presence of a much larger tree.
        const h=kind==='stump'?12:kit.registry['maple-'+choice].levels[0].bounds[1][1]*Math.max(1,sy)
        const collar=kind==='stump'?.47:kit.registry['maple-'+choice].radius*1.35
        if(site.limit<h*size||site.rock&&site.rock.distance<collar*size+.06)return
      }
      if(['willow','salal','flower','fern','glass'].includes(kind)){
        const radius=size*crownRadius(kind,choice)
        if(d<radius*.71)return
        // Every higher-priority candidate casts its own exclusion zone, even
        // when crowded. Only direct neighbours matter at a page boundary.
        const blocked=occupied(x,z,radius)
        const key=groundCell(x,z)
        if(!crowns.has(key))crowns.set(key,[])
        crowns.get(key).push({x,z,r:radius})
        if(blocked)return
      }
      if(kind==='litter'&&d<.09)return
      plant(id,kind+'-'+choice,x,z,size,yaw,{y:y+offset,tone,sy:sy*size,sz:sz*size,range,tilt})
    })
  }
  // Deliberate stones have priority over procedural scree and columns.
  // Respect held trunks before they enter the competition field.
  if(layout?.sites.some(f=>f.kind==='boulders'||f.kind==='embed'&&f.talus!==0)){
    const saved=[]
    function protect(asset,x,z,scale){
      const e=kit.registry[asset]
      assert(e,'Missing held asset '+asset)
      saved.push({x,z,r:(e.radius??.55)*scale*(e.canopy?1.16:1)+.09})
    }
    for(const p of spec.decisions??[])if(p.action==='keep')protect(p.asset,p.x,p.z,p.scale[0])
    for(const [,asset,x,z,s] of spec.anchors??[])protect(asset,x,z,s)
    const free=(x,z,r)=>x-r>x0&&x+r<x0+width&&z-r>z0&&z+r<z0+length&&
      !hero(x,z,r)&&nearest(x,z)>r&&art.density('rock',x,z)>0&&
      !saved.some(p=>Math.hypot(x-p.x,z-p.z)<r+p.r)
    for(const f of layout.sites)if(f.kind==='boulders')
      outcrop(f,{seed:spec.seed,registry:kit.registry,variants:understory.rock,bank,free,place:plant})
    if(floor.density.rock)for(const f of layout.embeds)
      bankTalus(f,{seed:spec.seed,registry:kit.registry,variants:understory.rock,bank,free,place:plant,
        density:(x,z)=>art.density('rock',x,z)*Math.min(1,floor.density.rock)})
  }
  // The rock predates this forest. Establish columnar bedrock, then
  // talus and alluvial deposits, before a seed can claim a location.
  sow('column',map)
  if(bed?.outcrops&&understory.rock?.length)candidates([map],3.54,spec.seed,'scree',({id,x,z,r,rank})=>{
    const {clearance,dy,slope}=bank(x,z)
    if(clearance<1.12||dy<-.48||hero(x,z,1.08)||nearest(x,z)<.69)return
    const fold=field(spec.seed+77,9,x,z)
    // Eroded ledges can retain rubble. A near-vertical face sheds most
    // of it. Keep occasional angular intrusions on the steeper bands.
    // On exposed columnar walls the coherent bed is supplied by the
    // jointing field. Loose stones accumulate at the toe and on shelves.
    const retain=jointing?1-.996*ramp(.31,.77,slope):1-.94*ramp(.53,1.12,slope)
    const amount=(.093+.63*(1-ramp(.03,1.6,dy))+.69*ramp(.28,.99,slope))*ramp(.29,.69,fold)*retain
    if(rank>=amount*bed.outcrops*art.density('rock',x,z))return
    const heading=(jointing?.88:1.39)+(fold-.5)*1.3+r(-.22,.22)
    const size=Math.min(clearance*.66,r(.29,1.18)*mix(.77,1.22,fold))
    const pieces=Math.ceil(r(5,14))
    for(let j=0;j<pieces;j++){
      const f=random(spec.seed,id,j),az=heading+(j%2?Math.PI:0)+f(-.92,.92)
      const d=j===0?0:size*f(.78,2.38)
      let dx=x+d*Math.cos(az),dz=z+d*Math.sin(az)
      let s=j===0?size:size*f(.108,.79)*Math.min(1,d/size)
      let k=bank(dx,dz)
      // Let loose fragments roll downslope. A short deterministic walk
      // follows the fall line until the stone reaches a ledge or leaves.
      // Fragments on a steep face end up in the run-out. Large slabs can
      // remain keyed into that face, so move only the broken-off clasts.
      const mobile=j>0&&(s<.63||jointing&&k.slope>.51)
      if(mobile&&k.slope>.61){
        for(let slide=0;slide<10&&k.slope>.53;slide++){
          const speed=(.29+s*.56)/k.slope
          const a=dx-speed*k.dx,b=dz-speed*k.dz,next=bank(a,b)
          if(next.y>=k.y-.02)break
          dx=a;dz=b;k=next
        }
        if(k.slope>.68)continue
      }
      if(data.substrate)s=exposedSize(s,k.y-sample(data.substrate,world,dx,dz))
      if(jointing&&k.slope>.55){
        const ridge=jointing(dx,dz,k.dy,k.slope)
        if(k.slope>.81||ridge.exposed<.5||s<.76)continue
      }
      if(!owned(dx,dz,map)||k.slope>1.72||k.clearance<s+.19||nearest(dx,dz)<.33*s||k.dy<-.72||hero(dx,dz,s+.42))continue
      let idx=understory.rock[Math.floor(f()*understory.rock.length)]
      if(k.slope>1.02&&understory.rock.includes(2))idx=understory.rock.includes(5)&&idx>2?5:2
      // A jointed outcrop sheds a family of pieces. Local geology biases
      // the larger faces while small mobile stones lose their sharp edges.
      if(gravel.length&&s<.19)idx=gravel[idx%gravel.length]
      if(breaks.length&&s>.235){
        const shape=random(spec.seed,id,j,'bedding')
        const layer=Math.floor(noise(x*.068,z*.041,spec.seed+18)*breaks.length)
        if(shape()<mix(.93,.65,1-ramp(-.4,.08,k.dy))){
          idx=breaks[(layer+Math.floor(shape()*breaks.length*.8))%breaks.length]
        }else if(gravel.length)idx=gravel[idx%gravel.length]
      }
      // Bedding gives an axis, not a preferred face. Pieces can settle
      // either way. Low, mobile fragments turn more than a keyed ledge.
      const turn=random(spec.seed,id,j,'turnover')
      const axis=heading+(turn()<.5?Math.PI:0)
      const tumble=(.15+.66*(1-ramp(.1,1.42,k.dy))+.33*Number(mobile))*(1-.82*ramp(.37,1.04,k.slope))
      plant(id+'/'+j,'rock-'+idx,dx,dz,s,axis+f(-.48,.48)+turn(-1,1)*tumble,{loose:true,sy:s*f(.76,1.53),sz:s*f(.82,1.34),
        tone:f(.67,1.16),tilt:[f(-.17,.23)-.36*k.dz,f(-.21,.17)+.36*k.dx],range:clamp(Math.sqrt(s)*1.18,.5,1.55),
        y:k.y-s*(f(.025,.16)+.354*ramp(.46,1.28,k.slope))})
    }
  })
  if(spec.shallows&&bed?.armour&&gravel.length){
    armour(world,spec.shallows.edits,bed.armour,{
      bank,allowed:(x,z)=>owned(x,z,map)?art.density('rock',x,z):0,
      occupied:(x,z,s)=>hero(x,z,s+.31)||nearest(x,z)<s+.16||bank(x,z).clearance<s+.29,
      rock:(id,x,z,s,angle,opt,r)=>plant(id,'rock-'+gravel[Math.floor(r()*gravel.length)],x,z,s,angle,opt)
    })
  }

  const rocks=formation(sites,kit.registry)
  const plates=planPlates(bed?.plates,world,ground,sites)
  const context=habitat(spec,world,data,rocks,plates)
  anchors(false,context.land)
  const support=rooting(context.land.at,canopy)
  // A maple is a tree for collision, editing and leaf fall. Let it
  // reserve its place early, but light the younger storey in its own pass.
  const savedMaples=[]
  for(const p of spec.decisions||[]){
    const maple=p.id.startsWith('maple/')
    assert(maple||p.id.startsWith(canopy+'/'),'Choice belongs to a different canopy '+p.id)
    held.add(p.id)
    if(p.action==='omit')continue
    const info=kit.registry[p.asset],{x,z,scale:[s,sy,sz],tone,range}=p
    assert(info&&p.asset.startsWith((maple?'maple':canopy)+'-')&&(maple||info.canopy),'Keep the held family available in the kit: '+p.asset)
    assert(owned(x,z,map),'Held tree outside current map '+p.id)
    const {dy,clearance}=bank(x,z)
    const radius=info.radius*s*(maple?1:1.16)
    const plate=plates?.id(x,z)
    assert(!plate,'Older stone '+plate+' conflicts with held tree '+p.id)
    const stone=context.land.at.nearest?.(x,z)
    assert(!stone||stone.distance>=radius,'Older stone '+stone?.id+' conflicts with held tree '+p.id)
    assert(dy>0&&clearance>radius&&nearest(x,z,true)>=radius&&!hero(x,z,radius),'Terrain or gameplay conflict with held tree '+p.id)
    const q=plant(p.id,p.asset,x,z,s,p.yaw,{tone,range,sy,sz})
    assert(q,'Missing held tree '+p.id)
    if(maple){savedMaples.push(q);sites.pop()}
  }
  const recruitment=cohorts(treeSeed,forest.spacing,forest.cohorts)
  if(canopy)candidates([[x0+2,z0+2,x0+width-2,z0+length-2]],forest.spacing,treeSeed,canopy,({id,x,z,r,rank})=>{
    if(held.has(id))return
    const {dy,slope,clearance}=bank(x,z)
    if(dy<.49||slope>1.91||clearance<.96||hero(x,z,2))return
    const near=nearest(x,z,true)
    if(near<1.46)return
    const patch=field(treeSeed,30,x,z)
    let available=forest.density*(.28+1.47*patch)*ramp(1.95,.42,slope)*ramp(.42,.93,dy)
    for(const c of forest.clearings||[])available*=ramp(.65*c.radius,c.radius,Math.hypot(x-c.x,z-c.z))
    for(const e of world.edits??[]){
      available*=mix(1,e.planting??1,1-ramp(0,e.radius,Math.hypot(x-e.x,z-e.z)))
    }
    const patchAge=storm?.(x,z),history=recruitment(x,z)
    if(rank>=available*history.space*(patchAge?.density??1)*art.density(canopy,x,z))return
    // The seed reached this point. Establishment and attainable size
    // are separate questions. Keep cosmetic random streams unchanged.
    const site=support(rounded(x,4),rounded(z,4),slope)
    if(!site.survival||random(treeSeed,id,'purchase')()>=site.survival)return
    const maturity=forest.maturity*Math.max(0,patchAge?.ageMultiplier??1)
    const age=localAge(history,r(),art.maturity(maturity,x,z))
    const low=near<2.1||clearance<1.5||dy<.91
    let variant=low?(r()<.62?4:5):age<.068?5:age<.16?4:age<.28?3:age<.53?0:age<.75?1:age<.89?7:r()<.25?6:2
    if(spec.variants&&!spec.variants.includes(variant)){
      const available=spec.variants.filter(i=>kit.registry[canopy+'-'+i].role!=='snag')
      const pool=available.length?available:spec.variants
      const desired=kit.profile.forms[variant].height
      variant=pool.reduce((a,b)=>Math.abs(kit.profile.forms[a].height-desired)<=Math.abs(kit.profile.forms[b].height-desired)?a:b)
    }
    const s=r(.76,1.21)*mix(1,.67,ramp(52,164,dy))
    const sy=s*r(.9,1.18)
    const fit=fitGrowth(forms,canopy+'-'+variant,s,sy,site.limit)
    if(!fit)return
    if(site.rock&&site.rock.distance<forms[fit.asset].radius*fit.s*1.42+.06)return
    plant(id,fit.asset,x,z,fit.s,r(0,TAU),{sy:fit.sy,tone:r(.62,1.24),range:Math.sqrt(fit.s)})
  })
  sow('stump',map)
  // Large deadwood competes with the living stand. Child vegetation uses
  // the whole swept capsule for exclusion, including across chunk boundaries.
  const fallen=understory.windthrow?.filter(i=>!kit.registry['windthrow-'+i].bole.washed)
  const washed=understory.windthrow?.filter(i=>kit.registry['windthrow-'+i].bole.washed)
  if(fallen?.length&&floor.density.windthrow>0)candidates([map],7.28,treeSeed,'windthrow',({id,x,z,r,rank})=>{
    const damage=storm?.(x,z)
    if(rank>=art.density('windthrow',x,z)*floor.density.windthrow*7.28**2*mix(.51,1.62,field(treeSeed+823,31,x,z))*(1+3.1*(damage?.wood??0)))return
    const asset='windthrow-'+fallen[Math.floor(r()*fallen.length)],{bole}=kit.registry[asset]
    const terrain=bank(x,z)
    if(terrain.dy<.26||terrain.slope>.66||nearest(x,z)<.69)return
    const down=r()<.45?Math.atan2(-terrain.dz,-terrain.dx)+r(-.86,.86):r(0,TAU)
    const gust=random(treeSeed,id,'wind direction')
    const bearing=damage&&gust()<damage.wood?damage.angle+gust(-.34,.34):down
    const s=r(.74,1.17),span=bole.length*s*.5,radius=bole.radius*s
    const u=span*Math.cos(bearing),v=span*Math.sin(bearing)
    const A=ground(x-u,z-v),B=ground(x+u,z+v)
    if(Math.abs(A-B)>span*.86)return
    for(let i=0;i<=16;i++){
      const t=i/16,px=x+u*(2*t-1),pz=z+v*(2*t-1)
      if(!owned(px,pz,map)||hero(px,pz,radius+.6)||nearest(px,pz)<radius*1.35+.24)return
      const {clearance,y,dy}=bank(px,pz)
      if(clearance<radius+.54||dy<.11||Math.abs(y-mix(A,B,t))>.26)return
    }
    const p=plant(id,asset,x,z,s,-bearing,{tone:r(.61,.97),range:Math.sqrt(s)})
    if(p)obstacle({id,x:p.x-u,z:p.z-v,endX:p.x+u,endZ:p.z+v,radius:radius*1.13,asset})
  })
  // Trace the recent waterline from inside the channel. The river can
  // deposit wood high on a bar, at an angle to the local contour. Test the
  // full projected log against terrain and solid neighbours before seating.
  if(history&&washed?.length&&floor.density.windthrow>0){
    strandWood({history,seed:spec.seed,ground,bank,nearest,bounds:map,
      assets:washed.map(i=>({asset:'windthrow-'+i,bole:kit.registry['windthrow-'+i].bole})),
      density:(x,z)=>floor.density.windthrow*art.density('windthrow',x,z),
      allowed:(x,z,r)=>owned(x,z,map)&&!hero(x,z,r),
      put:({id,asset,x,z,s,yaw,tone,u,v,radius})=>{
        const p=plant(id,asset,x,z,s,yaw,{tone,range:Math.sqrt(s)})
        if(p)obstacle({id,x:p.x-u,z:p.z-v,endX:p.x+u,endZ:p.z+v,radius:radius*1.32,asset})
      }
    })
  }else if(washed?.length&&floor.density.windthrow>0&&world.river.enabled!==false){
    const pitch=3.45
    for(const side of [-1,1])for(let row=Math.floor(z0/pitch);row*pitch<z0+length;row++){
      const id='strand/'+side+'/'+row
      const r=random(spec.seed,id),z=(row+r(.12,.88))*pitch
      if(z<z0+3||z>z0+length-3)continue
      const river=section(world,z)
      const terrace=r(.015,.265)
      let x=river.center,trace=0
      if(ground(x,z)>river.stage)continue
      while(trace<world.river.width*1.35&&ground(x,z)-river.stage<terrace){
        trace+=.118;x=river.center+side*trace
      }
      if(!owned(x,z,map)||trace>=world.river.width*1.35)continue
      const h=bank(x,z),shelter=ramp(.23,.7,field(spec.seed+352,12,x,z))
      if(h.slope>.54||h.clearance<.71||nearest(x,z)<.31)continue
      const chance=(.18+.82*shelter)*(1-.68*ramp(.19,.52,h.slope))
      if(r()>=floor.density.windthrow*art.density('windthrow',x,z)*pitch*13.9*chance)continue
      const flow=section(world,z+2).center-section(world,z-2).center
      const curve=Math.atan2(4,flow)
      const normalAngle=Math.atan2(side*h.dx,-side*(h.dz+2*world.river.fall))
      const bearing=curve+.72*Math.atan2(Math.sin(normalAngle-curve),Math.cos(normalAngle-curve))
        +r(-.38,.38)+(r()<.21?Math.PI:0)
      const asset='windthrow-'+washed[Math.floor(r()*washed.length)],{bole}=kit.registry[asset]
      const s=r(.71,1.21),span=bole.length*s*.5,radius=s*bole.radius
      const u=Math.cos(bearing)*span,v=Math.sin(bearing)*span
      const A=ground(x-u,z-v),B=ground(x+u,z+v)
      if(Math.abs(A-B)>span*.63)continue
      let free=true
      for(let j=0;j<=16;j++){
        const t=j/16,px=x+u*(2*t-1),pz=z+v*(2*t-1)
        const zone=radius*(bole.fan&&j<3?2.54:1.18)+.096
        const reach=bank(px,pz)
        if(!owned(px,pz,map)||hero(px,pz,zone)||nearest(px,pz)<zone||
          reach.clearance<zone+.19||reach.dy<-.22||reach.dy>.68||Math.abs(reach.y-mix(A,B,t))>.29){free=false;break}
      }
      if(!free)continue
      const p=plant(id,asset,x,z,s,-bearing,{tone:r(.61,.93),range:Math.sqrt(s)})
      if(p)obstacle({id,x:p.x-u,z:p.z-v,endX:p.x+u,endZ:p.z+v,radius:radius*1.32,asset})
    }
  }
  for(const p of sites)context.nurse(p,kit.registry[p.asset])
  const extraTrees=Object.keys(SPECIES).filter(k=>SPECIES[k].layer==='tree'&&understory[k]?.length&&floor.density[k])
  if(savedMaples.length||understory.maple?.length&&floor.density.maple||extraTrees.length){
    const first=sites.length
    context.resolve()
    sites.push(...savedMaples)
    sow('maple',map)
    for(const kind of extraTrees)sow(kind,map)
    for(let i=first;i<sites.length;i++)context.nurse(sites[i],kit.registry[sites[i].asset])
  }
  context.close()
  // Leaves are a consequence of a tree and local slope. Removing the
  // parent changes only its own drift and the openings it leaves behind.
  const deciduous=understory.litter?.filter(v=>v>=9)
  const parents=deciduous?.length?sites.filter(p=>p.asset.startsWith('maple-')):[]
  function leafFall(bounds){
    if(!parents.length||!floor.density.litter)return
    const [l,t,right,b]=bounds
    for(const tree of parents){
      if(tree.x<l-11||tree.x>right+11||tree.z<t-11||tree.z>b+11)continue
      const {dx,dz}=bank(tree.x,tree.z)
      const down=Math.atan2(-dz,-dx)
      const weight=clamp(1.71*Math.hypot(dx,dz),.18,.78)
      const scale=tree.scale[0]
      const count=Math.floor((6+8*scale)*clamp(floor.density.litter,0,3))
      for(let j=0;j<count;j++){
        const key='shed/'+tree.id+'/'+j,r=random(floorSeed,key)
        const angle=(r()<weight?down:.61)+r(-1.28,1.28)+(j%4===0?Math.PI:0)
        const along=clamp(r(.31,8.17)*r(.36,1.04)*scale,.46,9.23)
        const cx=tree.x+Math.cos(angle)*along,cz=tree.z+Math.sin(angle)*along
        const leaves=Math.floor(r(1.84,8.64))
        for(let k=0;k<leaves;k++){
          const id=key+'/'+k,f=random(floorSeed,id)
          const axis=angle+f(-1.1,1.1)
          const x=cx+Math.cos(axis)*f(0,.82),z=cz+Math.sin(axis)*f(0,.67)
          if(!owned(x,z,bounds)||!owned(x,z,map))continue
          const h=bank(x,z)
          if(h.slope>.57||h.dy<.09||nearest(x,z)<.07)continue
          const fringe=1-ramp(.25,1.18,Math.abs(h.clearance+.16))
          const shade=.29+.5*field(spec.seed+911,3.8,x,z)+.27*fringe
          if(f()>art.density('litter',x,z)*shade*(h.clearance<-.82?.43:1))continue
          const idx=deciduous[Math.floor(f()*deciduous.length)]
          const s=f(.69,1.02)
          plant(id,'litter-'+idx,x,z,s,axis+f(-.66,1.24),
            {y:h.y+.0018,tone:f(.51,1.16),range:.93,tilt:[-h.dz,h.dx]})
        }
      }
    }
  }
  // Foot traffic clears the centre and pushes detritus into leeward
  // pockets. Sweep the entire authored trail independently of playtests.
  // Stable transverse rows and overlapping source halos conserve clusters
  // when an edge changes page or the build order is reversed.
  function drift(bounds){
    const [l,t,right,b]=bounds
    const step=.37,half=world.trail.width/2
    const sideCount=Math.ceil((half+1.24)/step)
    const leaves=residue
    function pocket(key,r,x,z,margin,strength,bearing){
      const patch=ramp(.27,.73,field(spec.seed+477,1.46,x,z)+.19*noise(x*5,z*5,711)-.093)
      const fringe=1-ramp(.021,.89,Math.abs(margin+.175+.34*(patch-.5)))
      if(r()>=strength*(.083+fringe*.51)*(.27+1.02*patch))return
      const count=Math.floor(r(2,7+5*fringe))
      const scatter=r(-1.6,-1.03)+bearing
      const bankSide=margin>-.57+.19*(bed.weathering??0)*(patch-.6)
      const source=leaves?.length&&r()<.49+.24*fringe
      for(let k=0;k<count;k++){
        const id=key+'/'+k,f=random(spec.seed,id)
        const axis=scatter+f(-.92,.92)+(k%2?Math.PI:0)
        const distance=k?f(.04,.64)*f(.27,1):0
        const a=x+Math.cos(axis)*distance,c=z+Math.sin(axis)*distance
        if(!owned(a,c,bounds)||!owned(a,c,map))continue
        const h=bank(a,c)
        if(h.slope>.74||h.dy<.037||nearest(a,c)<.061)continue
        const litter=source&&f()<.79
        const kind=litter?'litter':'rock',ids=litter?leaves:gravel
        if(!ids.length||!floor.density[kind]||f()>art.density(kind,a,c))continue
        let idx=ids[Math.floor(f()*ids.length)]
        if(litter&&ids.includes(5)&&f()<.53)idx=5
        const large=k===0&&bankSide
        const size=1+(bed.weathering??0)*(bankSide?.28:.34)
        const s=litter?f(.47,1.28)*(bankSide?1:.66)*size:f(.014,.047)*(large?2.36:1.04)*size
        const sy=litter?s:s*f(.61,.97)
        const y=h.y+(litter?(idx===5?.0008:-.001):s*f(-.146,-.01))
        const range=litter?.9:clamp(.05+s*1.78,.112,.44)
        plant(id,kind+'-'+idx,a,c,s,axis+f(-.63,.67),{y,sy,sz:s*f(.86,1.19),tone:f(.61,1.24),range,
          swept:true,tilt:[-h.dz,h.dx]})
      }
    }
    if(bed?.sweep>0)for(let i=Math.floor((t-.8)/step);i*step<b+.8;i++){
      const centre=section(world,i*step).path
      if(centre<l-half-3||centre>right+half+3)continue
      for(let j=-sideCount;j<sideCount;j++){
        const key='sweep/'+i+'/'+j
        const r=random(spec.seed,key),z=(i+r())*step
        const x=section(world,z).path+(j+r())*step
        const margin=Math.abs(x-section(world,z).path)-half
        pocket(key,r,x,z,margin,bed.sweep,0)
      }
    }
    const strength=bed?.sweep??.74
    if(!layout?.routes.length||!(strength>0)||!gravel.length&&!leaves?.length)return
    const windows=layout.windows([l-.8,t-.8,right+.8,b+.8])
    candidates(windows,step,spec.seed,'verge',({id,r,x,z})=>{
      const hit=layout.nearest(x,z,true)
      if(!hit||hit.edge<-.69||hit.edge>1.24)return
      if(world.trail.enabled!==false&&Math.abs(x-section(world,z).path)-half<hit.edge)return
      const {dx,dz}=hit.segment
      const sign=dx<0||dx===0&&dz<0?-1:1
      pocket(id,r,x,z,hit.edge,strength,Math.atan2(sign*dx,sign*-dz))
    })
  }
  const walls=layout?.lines.filter(f=>f.wall)??[]
  const dressing={seed:floorSeed,stock:{...understory,rock:gravel,litter:residue},bank,put:plant,
    density:(kind,x,z)=>art.density(kind,x,z)*Math.min(1,floor.density[kind]??0),
    margin:asset=>extent.get(asset),soil:context.land.at}
  const detail=bounds=>{
    output=[];owner=bounds;crowns.clear()
    for(const f of layout?.embeds??[])collar(f,bounds,dressing)
    for(const f of walls)wallCollar(f,bounds,dressing)
    drift(bounds)
    if(bed?.wrack!=null&&floor.density.litter&&(history||world.river.enabled!==false)){
      strandline({
        strength:bed.wrack,seed:spec.seed,litter:understory.litter,bank,nearest,put:plant,
        bands:strandBanks(history,ground,bank),
        level:z=>{const {stage}=section(world,z);return x=>ground(x,z)-stage},
        allowed:(x,z,r)=>owned(x,z,map)&&!hero(x,z,r),
        density:(x,z)=>art.density('litter',x,z)*Math.min(1,floor.density.litter)
      },bounds)
    }
    leafFall(bounds)
    const extraFloor=Object.keys(SPECIES).filter(k=>SPECIES[k].layer!=='tree'&&understory[k]?.length&&floor.density[k])
    for(const kind of ['rock','willow','salal','fern','flower','glass','tuft','litter','sorrel',...extraFloor])sow(kind,bounds)
    return output
  }
  return {sites,solids,detail,context,works,terrain:data}
}
