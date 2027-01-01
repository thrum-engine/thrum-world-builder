// A named growth recipe is the unit of authoring. Its members can be supplied
// by any signed kit with measured roots, canopy and level-of-detail meshes.
import assert from 'node:assert/strict'
import {sha} from '../files.mjs'
import {clamp,noise,TAU} from '../math.mjs'
import {zoneEdge} from '../zones.mjs'
import {candidates} from '../plant.mjs'
import {surveyQuery} from '../survey-query.mjs'
import {blocked} from './staging.mjs'
import {symbol} from './syntax.mjs'
import {publishedPlants} from './published-plants.mjs'
import {usefulMesh} from '../plant-lod.mjs'
import {patchHabitat} from './patch-habitat.mjs'
import {fitSupports} from './seat.mjs'

function occupancy() {
  const bins=new Map(),cell=3
  const visit=(x,z,r,fn)=>{
    for(let i=Math.floor((x-r)/cell);i<=Math.floor((x+r)/cell);i++)
      for(let j=Math.floor((z-r)/cell);j<=Math.floor((z+r)/cell);j++)
        if(fn(i+','+j))return true
    return false
  }
  return {
    occupy(x,z,r){
      assert(r>=0&&r<=128,'Invalid occupied radius '+r)
      if(!r)return
      const item={x,z,r}
      visit(x,z,r,key=>{
        if(!bins.has(key))bins.set(key,[])
        bins.get(key).push(item)
      })
    },
    full(x,z,r){
      return visit(x,z,r,key=>bins.get(key)?.some(b=>(b.x-x)**2+(b.z-z)**2<(r+b.r)**2))
    }
  }
}

function specimens(stock,patch,libraries) {
  const {kit:id,lod='auto'}=patch
  const kit=stock.kit(id)
  if(kit.manifest.kind==='species') {
    if(!libraries.has(id))libraries.set(id,publishedPlants(kit))
    return libraries.get(id)(patch)
  }
  assert(!patch.habitat,'Habitat requires a published species')
  assert(!patch.bendAway,'Body contact needs a published species with wind paint')
  assert(!patch.shelter,'Wind shelter needs a published species')
  assert(!patch.gust,'Gust clearance needs a published species with wind paint')
  const {members}=kit.scene??{}
  assert(members,'Expected a kit with scene members for '+patch.id)
  const names=patch.members??Object.keys(members).filter(n=>members[n].growth).sort()
  assert(names.length,'No plant members in '+id)
  return names.map(member=>{
    symbol(member)
    const m=members[member]
    assert(m?.growth&&m.pivot==='ground'&&m.root_radius_m>0&&m.radius_m>=m.root_radius_m,
      'Missing growth, ground pivot, root and crown radii for '+id+'/'+member)
    const files=[m.model,...m.lods??[]]
    const source=level=>{
      const file=files[level],triangles=kit.manifest.budgets?.models?.[file]?.triangles
      assert(file&&triangles>0,'Missing measured LOD '+level+' of '+id+'/'+member)
      return {file,level,triangles,model:()=>kit.model(file),glb:()=>kit.file(file),bytes:()=>kit.file(file).length}
    }
    const first=source(lod==='auto'?0:lod),distant=[]
    if(lod==='auto')for(let level=1;level<files.length&&distant.length<2;level++){
      const triangles=kit.manifest.budgets?.models?.[files[level]]?.triangles
      if(usefulMesh((distant.at(-1)??first).triangles,triangles))distant.push(source(level))
    }
    const solid=patch.solid??m.growth==='tree'
    const tag=sha(JSON.stringify([id,member,lod,solid])).slice(0,12)
    return {asset:'grove-'+tag,kit:id,member,...first,distant,
      canopy:m.growth==='tree',height:m.height_m??m.radius_m*2,root:m.root_radius_m,crown:m.radius_m,radius:solid?m.root_radius_m:0,feet:m.bearings_m}
  })
}

// A ground mat has a shallow skirt, no rigid trunk and no collider. Test the
// actual rim in the delivered transform. Do not sink a rigid patch through
// an uphill bank just to reach the downhill edge.
function fitMat(plant,x,z,scale,yaw,ground,grid,check) {
  const quantize=n=>Math.round(n*1e4)/1e4
  const s=quantize(scale),a=quantize(yaw*180/Math.PI)*Math.PI/180
  const c=s*Math.cos(a),r=s*Math.sin(a)
  const east=quantize(x-grid.x)+grid.x,south=quantize(z-grid.z)+grid.z
  const base=ground(east,south)
  let low=base,high=base
  for(const [u,w] of plant.mat.rim) {
    const i=east+u*c+w*r,j=south+w*c-u*r
    const reason=check(i,j)
    if(reason)return {reason}
    const y=ground(i,j)
    low=Math.min(y,low)
    high=Math.max(y,high)
  }
  const y=quantize(Math.min(base,low+s*plant.mat.skirt-.0002))
  if(!Number.isFinite(y+high)||high-y>plant.height*s*.22)return {reason:'relief'}
  return {y}
}

// Density cuts the sorted stream, so increasing it never displaces a plant
// that was already accepted in that patch. Population order between layers
// is explicit, e.g. canopy first and understory second.
export function growPatches(patches,{source,kept,stock,clear,paved,ground,study,grid={x:0,z:0}}) {
  const report=[],models=new Map(),instances=[]
  if(!patches?.length)return {report,models,instances}
  const {spec,world}=source.physical
  const {why,probe,data}=study??surveyQuery(source.physical)
  const cover=patches.some(p=>p.habitat)?patchHabitat(source,data,kept):null
  const {origin:[x0,z0],width,length}=world.grid
  const used=occupancy(),names=new Set(),libraries=new Map()
  for(const p of kept) {
    const radius=source.registry[p.asset]?.radius??0
    used.occupy(p.x,p.z,radius*p.scale[1])
  }
  for(const patch of patches) {
    const {id,bounds:[a,b,c,d],spacing,clumps,density=1,scale=[.82,1.15],clearance=.08,
      ranges={},flood='dry',minimum=0,maximum=Infinity,seed=spec.seed}=patch
    assert(!names.has(id),'Duplicate patch '+id)
    names.add(id)
    assert(a<c&&b<d&&a>=x0&&b>=z0&&c<=x0+width&&d<=z0+length,'Outside the surveyed area for '+id)
    assert((Math.ceil((c-a)/spacing)+1)*(Math.ceil((d-b)/spacing)+1)<=500000,'Subdivide patch '+id)
    assert(scale[1]>=scale[0]&&minimum<=maximum,'Reversed patch range in '+id)
    const palette=specimens(stock,patch,libraries)
    const choose=patch.habitat?cover.prepare(patch,palette):null
    const gust=patch.gust??0
    assert(Number.isFinite(gust)&&gust>=0&&gust<=150,'Invalid gust in '+id)
    const breeze=palette.map(p=>gust?p.sway(gust):0)
    const allowance=palette.map((p,i)=>p.brush?p.sway(gust,true):breeze[i])
    const checks=Object.entries(ranges)
    const check=why((a+c)/2,(b+d)/2)
    for(const [key,[lo,hi]] of checks)
      assert(lo<=hi&&Object.hasOwn(check,key)&&Number.isFinite(check[key]),'Unavailable or reversed field '+id+'.'+key)
    const fields=new Set([...Object.keys(ranges),'storm_damage'])
    if(choose)fields.add('slope')
    if(patch.shelter){
      assert(spec.weatherHistory?.gust&&Number.isFinite(check.wind_exposure),
        'Wind shelter needs a weatherHistory gust and wind_exposure survey for '+id)
      fields.add('wind_exposure')
    }
    const depth=flood==='dry'?'highDepth':flood==='periodic'?'meanDepth':null
    if(depth)fields.add(depth)
    const query=probe?probe(fields):why
    function limit(at) {
      for(const [name,[lo,hi]] of checks)
        if(!Number.isFinite(at[name])||at[name]<lo||at[name]>hi)return name
      if(depth&&(at[depth]??-at.shore)>0)return 'inundation'
    }
    function rim(i,j) {
      if(i<x0||j<z0||i>x0+width||j>z0+length)return 'outside'
      if(paved?.at(i,j)>160)return 'paving'
      return limit(query(i,j))
    }
    const supported=(i,j)=>!rim(i,j)
    const row={id,kit:patch.kit,sampled:0,placed:0,members:{},rejected:{},examples:[]}
    if(choose)row.habitat=true
    if(patch.shelter)row.shelter=true
    if(patch.bendAway)row.bendAway={radius:Math.max(...palette.map(p=>p.brush)),maximumSway:0}
    if(gust)row.gust={metresPerSecond:gust,maximumSway:0}
    const reject=(reason,n=1)=>{row.rejected[reason]=(row.rejected[reason]??0)+n}
    const queue=[]
    const edge=patch.corridor?zoneEdge(patch.corridor):null
    candidates([patch.bounds],spacing,seed,'patch/'+id,p=>{
      row.sampled++
      if(edge&&edge(p.x,p.z)>0)return reject('extent')
      const weight=clumps?1+clumps.contrast*(noise(p.x/clumps.size,p.z/clumps.size,seed)*2-1):1
      const order=p.rank/Math.max(.0001,weight)
      if(order>=density)return reject('density')
      // Consume each independent stream here. The queue retains neither
      // the generator closure nor a second copy of the position record.
      const index=Math.min(palette.length-1,Math.floor(p.r()*palette.length))
      // Use a separate survival draw so a density increase still only
      // extends the accepted prefix of a directed patch.
      queue.push({x:p.x,z:p.z,i:p.i,j:p.j,index,order,size:p.r(...scale),yaw:p.r(0,TAU),chance:choose?p.r():0})
    })
    queue.sort((p,q)=>p.order-q.order||p.i-q.i||p.j-q.j)
    for(let n=0;n<queue.length;n++) {
      if(row.placed>=maximum){reject('maximum',queue.length-n);break}
      const {x,z,i,j,size,yaw,chance}=queue[n]
      let {index}=queue[n]
      const at=query(x,z),reason=limit(at)
      if(reason){reject(reason);continue}
      const s=size*(1-.32*clamp(at.storm_damage??0))
      if(choose){
        const fit=choose(x,z,ground(x,z),at.slope,s,index,chance)
        if(fit.reason){reject(fit.reason);continue}
        index=fit.index
      }
      const pick=palette[index]
      const trunk=pick.root*s,sway=s*allowance[index]
      const spread=Math.max(trunk,pick.crown*s*.37)+clearance
      // Crowns may intermingle. Protect structures with the full radial
      // extent, including movement at the requested peak wind speed.
      const safe=pick.sway?Math.max(trunk,pick.crown*s)+clearance+sway:spread
      assert(safe<=128,'Invalid plant scale for '+id)
      if(blocked(clear,x,z,safe)){reject('reserved');continue}
      if(paved?.at(x,z)>160){reject('paving');continue}
      if(used.full(x,z,spread)){reject('overlap');continue}
      const key='patch/'+id+'/'+i+'/'+j
      let y
      if(pick.mat) {
        const fit=fitMat(pick,x,z,s,yaw,ground,grid,rim)
        if(fit.reason){reject(fit.reason);continue}
        y=fit.y
      } else {
        const inset=Math.min(.09,Math.max(.018,trunk*.42))
        y=ground(x,z)-inset
        if(!Number.isFinite(y)){reject('relief');continue}
      }
      const {asset,member}=pick
      let placement={id:key,asset,x,y,z,yaw,scale:[s,s,s],tilt:[0,0]}
      if(pick.sway&&pick.feet?.length){
        const result=fitSupports(placement,pick.feet,ground,grid,false,supported)
        if(!result.pose){reject('supports');continue}
        placement=result.pose
        if(result.change)row.adjusted=(row.adjusted??0)+1
      }
      if(row.bendAway)row.bendAway.maximumSway=Math.max(row.bendAway.maximumSway,sway)
      if(patch.shelter){
        assert(Number.isFinite(at.wind_exposure),'Missing wind_exposure for '+key)
        placement.windExposure=at.wind_exposure
      }
      if(gust)row.gust.maximumSway=Math.max(row.gust.maximumSway,s*breeze[index])
      used.occupy(x,z,spread)
      cover?.plant(placement,pick)
      assert(!source.registry[asset],'An installed plant collides with '+asset)
      models.set(asset,pick)
      instances.push(placement)
      row.members[member]=(row.members[member]??0)+1
      row.placed++
      if(row.examples.length<3)row.examples.push({id:key,member,at:[x,placement.y,z].map(v=>+v.toFixed(3))})
    }
    assert(row.placed>=minimum,'Patch '+id+' placed '+row.placed+' of '+minimum+' required. Rejections '+JSON.stringify(row.rejected))
    report.push(row)
  }
  return {report,models,instances}
}
