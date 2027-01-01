import {pathProfiles,waterProfiles} from './path-profile.mjs'
import {verifySettlement} from './settlement.mjs'
import {hasLayout,layoutFor} from './layout.mjs'
import {bearing,wallBodies,foundationDistance} from './foundation.mjs'
import {measurePads} from './support.mjs'
import {verifyLine} from './line-seat.mjs'
import {checkWalkway,checkPiles} from './walkway-check.mjs'
import {lineConflict} from './line-clearance.mjs'
import {distanceTo} from '../world/habitat.mjs'
import {rigidProp} from './prop-fit.mjs'
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {verify,save,json} from './files.mjs'
import {read} from './read.mjs'
import {assemblyFor} from './structures.mjs'
import {sample} from './survey.mjs'
import {canopyProbe} from './grounding.mjs'
import {clusterBase,clusterGap} from './emergence.mjs'
import {footprint,gaps} from './foot.mjs'
import {topology} from './topology.mjs'
import {boundaries,stitching} from './edges.mjs'
import {instanceKey} from './probe.mjs'
import {verifyChoices} from './choices.mjs'
import {stride} from './stream.mjs'
import {standReview} from './stand-review.mjs'
import {cellAt,cellKey} from './pages.mjs'

const MiB=1024**2
const sum=(list,field)=>list.reduce((v,r)=>v+r[field],0)
const highest=(values,field)=>values.reduce((p,c)=>c[field]>p[field]?c:p)
const limits=['maxInstances','maxPlacementKiB','maxShapes']
export function budget(metrics,delivery,format='blocks'){
  assert(['blocks','rgba8'].includes(format))
  const failures=[]
  const map={maxInstances:'instances',maxPlacementKiB:'bytes',maxShapes:'shapes'}
  for(const name of limits){
    const metric=map[name],peak=metrics.peak[metric],cap=delivery[name]*(name==='maxPlacementKiB'?1024:1)
    if(peak[metric]>cap)failures.push({kind:metric,actual:peak[metric],limit:cap,cell:peak.cell,examples:peak.examples})
  }
  const devices={}
  for(const [id,profile] of Object.entries(delivery.devices)){
    const mesh=metrics.shared.meshBytes,texture=metrics.shared[format]
    const upload=profile.uploadMiBPerFrame*MiB
    devices[id]={meshBytes:mesh,textureBytes:texture,rgbaFallbackExceeds:metrics.shared.rgba8>profile.textureMiB*MiB,
      minColdFrames:Math.ceil((mesh+texture)/upload),maxUploadBytesPerFrame:upload}
    if(mesh>profile.meshMiB*MiB)failures.push({kind:'mesh',id,actual:mesh,limit:profile.meshMiB*MiB})
    if(texture>profile.textureMiB*MiB)failures.push({kind:format,id,actual:texture,limit:profile.textureMiB*MiB,largest:metrics.shared.largest})
  }
  return {format,devices,failures,ok:failures.length===0}
}
function verifyMeshes(source){
  const stats={triangles:0,levels:0,closed:0,open:0,degenerate:0,windMismatches:0,UVZero:0,opposing:0,inverted:0}
  for(const [key,model] of Object.entries(source.models)){
    const t=topology(model)
    if(model.tags?.shells||model.tags?.closed)stats.closed++
    if(t.boundary>0)stats.open++
    stats.triangles+=t.triangles;stats.levels++;stats.windMismatches+=t.inconsistentWind
    stats.degenerate+=t.degenerate;stats.UVZero+=t.uvZero
    stats.opposing+=t.shading.opposing;stats.inverted+=t.shading.inverted
    assert(!t.degenerate,'Zero-area face in '+key)
    assert(!t.shading.inverted,'Shading normals point through '+key+' '+JSON.stringify(t.shading))
  }
  for(const [id,definition] of Object.entries(source.registry)){
    assert.equal(definition.ranges.length,definition.levels.length,id)
    for(const [i,tier] of definition.levels.entries()){
      assert(source.models[tier.name]&&definition.ranges[i]>(definition.ranges[i-1]??0),id)
      assert(tier.triangles>0,id)
    }
  }
  return stats
}
function supportCheck(source){
  const probes={}
  for(const [asset,e] of Object.entries(source.registry)){
    const m=source.models[e.levels[0].name]
    probes[asset]=footprint(asset,m.parts[0].attributes.POSITION)
    if(e.foot)assert.deepEqual(probes[asset],e.foot)
    const cluster=clusterBase(asset,e,source.models)
    if(cluster)probes[asset]=cluster
  }
  const trunks=canopyProbe(source)
  const fits=trunks.reports
  function check(p){
    if(source.registry[p.asset].canopy)return trunks.check(p)
    const points=probes[p.asset]
    if(!points||p.scale[0]<.19)return
    const name=p.asset.split('-')[0]
    const sorted=points.xyz?null:gaps(p,points,source.ground).sort((a,b)=>a-b)
    const gap=points.xyz?clusterGap(points,p,source.scene.ground,source.ground):
      name==='rock'?sorted[Math.ceil(sorted.length*.82)-1]:sorted.at(-1)
    const row=fits[name]??={tested:0,exposed:0,suspended:0,worst:0}
    row.tested++
    if(gap>.003)row.exposed++
    if(gap>.003){
      const samples=sorted??gaps(p,Array.from({length:points.xyz.length/3},(_,i)=>points.xyz.slice(3*i,3*i+3)),source.ground)
      if(samples.every(v=>v>.003))row.suspended++
    }
    if(gap>row.worst){row.worst=gap;row.where={id:p.id,x:p.x,z:p.z}}
  }
  return {check,probes,fits}
}
export function census(source,{full=true}={}){
  const {scene,detail,registry,siteReport}=source
  const {layout,world,stream}=scene
  const {origin:[ax,az],width,length}=world.grid
  const edge=scene.game?.delivery.qualityCellMetres??16
  const cols=Math.ceil(width/edge),rows=Math.ceil(length/edge)
  const cells=Array.from({length:cols*rows},(_,i)=>({cell:[i%cols,Math.floor(i/cols)],instances:0,shapes:0,bytes:0,examples:[]}))
  const keys=new BigUint64Array(siteReport.instances)
  const counts={},populations={},solids=[]
  const design=hasLayout(world)?layoutFor(world):null
  const groups=new Map(design?.sites.filter(f=>f.kind==='boulders').map(f=>[f.id,{...f,placed:0,talus:0}]))
  const foundations=new Map(design?.embeds.map(f=>[f.id,{f,collar:{},skirt:{blocks:0,fragments:0}}]))
  const abutments=new Map(design?.lines.filter(f=>f.wall).map(f=>[f.id,{f,collar:{}}]))
  let next=0,shapes=0,samples=0,maxError=0
  const cell=(x,z)=>cells[Math.floor((z-az)/edge)*cols+Math.floor((x-ax)/edge)]
  const {check,probes,fits}=supportCheck(source)
  function count(x,z,name,id,bits){
    assert(x>=ax&&z>=az&&x<ax+width&&z<az+length&&registry[name]&&id,'Outside world or unknown asset '+id)
    const c=cell(x,z),kind=name.split('-')[0]
    c.instances++;c.bytes+=stride
    if(c.examples.length<3)c.examples.push({name,id})
    counts[kind]=(counts[kind]||0)+1
    populations[name]=(populations[name]||0)+1
    if(id.startsWith('abutment/')){
      const [,owner,index]=id.split('/'),group=abutments.get(owner)
      const body=group?.f.bodies[index],d=body&&distanceTo(body,x,z)
      assert(d>0&&d<=2.001,'Misplaced wall cover '+id)
      group.collar[kind]=(group.collar[kind]??0)+1
    }
    if(foundations.size&&id.startsWith('collar/')){
      const {f,collar}=foundations.get(id.split('/')[1])
      const d=foundationDistance(f,x,z)
      assert(d>0&&d<=1.05,'Misplaced foundation cover '+id)
      collar[kind]=(collar[kind]??0)+1
    }
    if(id.startsWith('scree/foundation/')){
      const {f,skirt}=foundations.get(id.split('/')[2])??{}
      assert(f&&f.talus!==0&&kind==='rock'&&foundationDistance(f,x,z)>0,'Misplaced bank stone '+id)
      if(id.includes('/toe/'))skirt.fragments++
      else skirt.blocks++
    }
    if(groups.size&&id.startsWith('scree/boulders/')){
      const [,,key,,part]=id.split('/')
      const f=groups.get(key)
      assert(f&&kind==='rock'&&Math.hypot(x-f.center[0],z-f.center[1])<=f.radius,'Misplaced boulder '+id)
      if(part==null)f.placed++
      else f.talus++
    }
    keys[next++]=bits
    if(full&&BigInt(instanceKey(id))!==bits)throw Error('Incorrect placement ID '+id)
  }
  // With empty read bounds only horizon objects are in source.instances.
  assert.equal(stream.count,source.instances.length,'Use read(out,id,[0,0,0,0]) for a whole-map scan')
  for(const p of source.instances){count(p.x,p.z,p.asset,p.id,BigInt(p.key));check(p)}
  for(const [key,row] of Object.entries(layout.index)){
    const page=detail.page(key),{meta,points}=page
    assert.equal(row.count,meta.ids.length)
    assert.equal(row.solids,meta.solids.length)
    assert.equal(key,meta.key)
    const view=new DataView(points.buffer,points.byteOffset,points.byteLength)
    for(let i=0;i<row.count;i++){
      const b=i*stride,name=stream.names[view.getUint16(b+28,true)]
      const x=view.getFloat32(b,true),z=view.getFloat32(b+8,true)
      if(!Number.isFinite(view.getFloat32(b+4,true))||!Number.isFinite(view.getFloat32(b+12,true))||
        !view.getUint16(b+16,true)||!view.getUint16(b+18,true)||!view.getUint16(b+20,true)||!view.getUint8(b+27))throw Error('Invalid transform in '+key+' '+meta.ids[i])
      if(x<row.x||x>=row.x+row.w||z<row.z||z>=row.z+row.h)throw Error('Wrong page '+key+' '+meta.ids[i])
      count(x,z,name,meta.ids[i],view.getBigUint64(b+32,true))
      if(probes[name]&&view.getUint16(b+16,true)>=.19*4096)check(page.records(stream.names,i,1)[0])
    }
    for(const s of meta.solids){
      const [x,z]=s.root??[s.x,s.z]
      assert(s.radius>0&&Number.isFinite(s.radius)&&s.id&&[s.x,s.z,s.endX??s.x,s.endZ??s.z,x,z].every(Number.isFinite)
        &&x>=ax&&z>=az&&x<ax+width&&z<az+length&&cellKey(...cellAt(layout,x,z))===key,'Collision '+s.id)
      if(design){
        const hit=design.blocker(s)
        assert(!hit,'Solid '+s.id+' blocks layout '+hit)
      }
      solids.push(s)
      cell(x,z).shapes++;shapes++
    }
    // Validate every protected perimeter knot, or the complete surface for an
    // imported heightfield. Every detailed tile uses the same triangle split.
    const locked=scene.ground.contact?.max===0&&scene.ground.contact?.min===0
    const k=1/meta.step
    for(let j=0;j<=meta.h*k;j++)for(let i=0;i<=meta.w*k;i++){
      const x=row.x+i/k,z=row.z+j/k
      if(!locked&&x>ax&&z>az&&x<ax+width&&z<az+length)continue
      // Match the exact interpolation order used by the frozen SDK survey,
      // including its clamped normalisation on non-power-of-two grids.
      const h=sample(source.data,world,x,z)
      const value=page.heights[(j+1)*meta.nx+i+1]
      maxError=Math.max(maxError,Math.abs(value-Math.fround(h)))
      samples++
    }
  }
  assert.equal(maxError,0,'Changed protected terrain')
  assert.equal(next,siteReport.instances)
  assert.deepEqual(counts,scene.counts)
  assert.equal(next*stride,siteReport.bytes)
  keys.sort()
  for(let i=1;i<keys.length;i++)assert(keys[i]!==keys[i-1],'Duplicate instance key '+keys[i])
  const peak=Object.fromEntries(['instances','shapes','bytes'].map(k=>[k,highest(cells,k)]))
  const boulders=[]
  for(const {id,count,placed,talus} of groups.values()){
    assert.equal(placed,count,'Lost boulders from '+id)
    boulders.push({id,placed,talus})
  }
  const rails=new Map(solids.filter(s=>s.asset==='rail'||s.asset==='post'||s.asset==='panel').map(p=>[p.id,p]))
  for(const f of design?.walkways??[])for(const edge of f.guards?.bodies??[]){
    assert.deepEqual(rails.get(edge.id),edge,'Missing walkway guard '+edge.id)
    rails.delete(edge.id)
  }
  for(const line of design?.lines??[])for(const body of line.bodies){
    assert.deepEqual(rails.get(body.id),body,'Missing or changed line collision '+body.id)
    assert(!lineConflict(world,design,body),'Line blocks a route '+body.id)
    rails.delete(body.id)
  }
  assert.equal(rails.size,0,'Unexpected line collision')
  const embeds=[]
  if(foundations.size){
    const walls=new Map(solids.filter(s=>s.asset==='wall').map(s=>[s.id,s]))
    for(const [id,{f,collar,skirt}] of foundations){
      for(const wall of wallBodies(f)){
        assert.deepEqual(walls.get(wall.id),wall,'Missing or changed wall '+wall.id)
        walls.delete(wall.id)
      }
      const level=source.ground(...f.center)
      const support=bearing(f,source.ground,level,world.grid,1/scene.ground.step)
      embeds.push({id,level,collar,skirt,checks:support.checks.length,maxError:support.maxError,
        ...(support.terraces?{terraces:support.terraces}:{})})
    }
    assert.equal(walls.size,0,'Unexpected walls in the delivered collision pages')
  }
  return {stand:standReview(source,solids),edge,cells:cells.length,peak,shapes,count:next,counts,populations,fits,samples,maxError,verifiedAllKeys:full,
    ...(embeds.length?{embeds}:{}),
    ...(abutments.size?{wallCover:Object.fromEntries([...abutments].map(([key,v])=>[key,v.collar]))}:{}),
    ...(boulders.length?{boulders}:{})}
}
export function preflight(out,id,{full=true,format='blocks'}={}){
  const s=read(out,id,[0,0,0,0]),area=verify(s.area),{scene,descriptor,siteReport,kitReport}=s
  assert.equal(area.key,descriptor.area)
  assert.equal(siteReport.heights,area.files['heights.f32'])
  const settings=json(join(s.site,'inputs.json'))
  const grading=settings.spec.grading
  if(grading)assert.equal(grading.result,siteReport.heights,'The graded elevations differ from the design')
  const {erosionReport:erosion,hydrologyReport:flood,shallows,strata,geology}=settings.spec
  const original=grading?.source??settings.spec.courseSource??siteReport.heights
  const banks=flood?.beforeFill??original
  if(flood){
    assert.equal(flood.result,siteReport.heights,'The flood fields differ from the delivered terrain')
    assert.equal(flood.shaped,shallows?.source??banks,'The terrain differs from the declared bank result')
    if(flood.earthwork)assert.equal(flood.afterFill,original,'The dry access fill differs from the design')
  }
  if(erosion){
    assert.equal(erosion.result,siteReport.heights,'The physical fields differ from the delivered terrain')
    assert.equal(erosion.eroded,flood?.parent??shallows?.source??original,'The terrain differs from the declared storm result')
  }
  if(settings.spec.course){
    assert(settings.spec.construction&&scene.construction===settings.spec.construction,'Missing engineered surface')
    assert.equal(settings.spec.graded,siteReport.heights,'The graded elevations differ from the design')
  }else if(settings.spec.surface)assert.equal(settings.spec.surface.sha256,erosion?.parent??original)
  else {
    if(shallows){
      assert.deepEqual(scene.shallows,shallows,'The bed recipe differs from the delivered shallows')
      assert.equal(shallows.result,banks,'The riverbed differs from the declared shoal result')
    }
    if(strata)assert.equal(geology.result,erosion?.parent??shallows?.source??original,'The relief differs from the declared erosion result')
  }
  const choices=verifyChoices(s,settings.spec.decisions)
  const metrics=census(s,{full})
  const textures=Object.entries(s.maps.textures).map(([name,map])=>({name,...map}))
  const works=assemblyFor(s)
  let structureBytes=0,structureTriangles=0
  const {lines,walkways}=hasLayout(scene.world)?layoutFor(scene.world):{lines:[],walkways:[]}
  if(metrics.embeds||lines.length||walkways.length){
    assert(scene.embeds&&scene.embeds===settings.embeds,'Missing structure inputs')
    const {assets,images,placements}=json(join(s.site,'embeds.json'))
    const buildings=placements.filter(p=>!p.line&&p.kind!=='walkway')
    assert.equal(buildings.length,metrics.embeds?.length??0)
    assert(placements.every(p=>assets[p.asset]),'Unregistered game mesh')
    const shapes=new Map(placements.map(p=>[scene.game?.engine==='thrum'?rigidProp(p).key:p.asset,assets[p.asset]]))
    for(const {file,sha256,meshBytes,triangles} of shapes.values()){
      assert.equal(siteReport.files[file],sha256,'Changed game mesh '+file)
      structureBytes+=meshBytes
      structureTriangles+=triangles
    }
    for(const [i,p] of buildings.entries()){
      const entry=metrics.embeds[i]
      assert.equal(p.id,entry.id)
      assert.equal(p.level,entry.level)
      assert.deepEqual(p.support.terraces,entry.terraces,'Changed terrace support on '+p.id)
      assert(p.support.maxError<=.001&&p.contact.feet>0&&assets[p.asset],'Invalid support on '+p.id)
      entry.maxError=Math.max(entry.maxError,p.support.maxError)
      Object.assign(entry,p.contact)
    }
    if(lines.length)metrics.lines=lines.map(f=>verifyLine(f,placements.filter(p=>p.line===f.id),
      s.ground,scene.world.grid,1/scene.ground.step))
    if(walkways.length)metrics.walkways=walkways.map(f=>{
      const p=placements.find(q=>q.kind==='walkway'&&q.id===f.id)
      assert(p&&p.support.maxError<=.001,f.id+' is missing or has an uneven walking surface')
      assert.deepEqual(p.runs,f.runs,'Changed walkway profile '+f.id)
      const [x,z]=f.points[0],pivot=assets[p.asset].pivot
      assert(p.piles.length>=4&&p.piles.length%2===0,f.id+' needs pairs of supports')
      for(const [i,v] of [x,0,z].entries()){
        assert(Math.abs(p.matrix[3][i]-v)<1e-6&&Math.abs(p.at[i]-pivot[i]-v)<1e-6,
          f.id+' walkway moved away from its supports')
      }
      const resolution=1/scene.ground.step
      const support={...checkWalkway(f,scene.world,s.ground,scene.game?.player,resolution),
        ...checkPiles(f.id,p.piles,scene.world.grid,s.ground,resolution),maxError:p.support.maxError}
      assert.deepEqual(p.support,support,'Changed support on '+f.id)
      return support
    })
    assert.equal(placements.length,buildings.length+walkways.length+(metrics.lines??[]).reduce((n,f)=>n+f.posts+f.rails+(f.panels??0),0))
    for(const [name,map] of Object.entries(images))textures.push({name,...map})
  }
  for(const model of works?.models??[])for(const surface of model.parts()){
    // The Godot adapter widens indices and stores four extra bytes per vertex.
    structureBytes+=surface.count*40+surface.i.length*4
    structureTriangles+=surface.i.length/3
  }
  const meshBytes=structureBytes+Object.values(s.registry).flatMap(d=>d.levels).reduce((a,l)=>a+l.bytes,0)
  const shared={meshBytes,structureBytes,structureTriangles,files:textures.length,blocks:sum(textures,'bc7Estimate'),rgba8:sum(textures,'rgba8Mips'),disk:sum(textures,'stored'),
    largest:textures.sort((a,b)=>b.rgba8Mips-a.rgba8Mips).slice(0,3).map(({name})=>name)}
  const meshes=verifyMeshes(s)
  assert.equal(kitReport.verification.errors,0)
  assert.equal(siteReport.verification?.errors??0,0)
  const surface=boundaries(s.area,scene.world,scene.layout)
  const result={descriptor,choices,heights:siteReport.heights,game:scene.game?.name,engine:scene.game?.engine,meshes,shared,
    ...metrics,surface,stitching:stitching(),pages:Object.keys(scene.layout.index).length,
    packedBytes:siteReport.packedBytes,roamMetres:scene.roam?.metres,checkedCanopy:scene.roam?.checkedCanopy,
    description:'Compressed profile and cold upload frames are estimates. The payload excludes runtime overhead and local root attachments.'}
  if(grading)result.earthwork=grading.earthwork
  if(erosion)result.erosion=erosion
  if(flood)result.hydrology=flood
  if(settings.spec.settlementReport)result.settlement=verifySettlement(settings.spec.settlementReport,scene.world,
    s.ground,scene.game?.player,settings.spec.ground.resolution)
  if(settings.spec.geology?.incision)result.incision=settings.spec.geology.incision
  if(scene.world.features?.length){
    const pads=measurePads(layoutFor(scene.world).footprints,scene.world.grid,
      (x,z)=>sample(s.data,scene.world,x,z),s.ground,settings.spec.ground.resolution)
    if(pads.length)result.pads=pads
  }
  if(scene.world.features?.length&&layoutFor(scene.world).water.length){
    result.waterProfiles=waterProfiles(scene.world,s.data,{height:s.ground,resolution:settings.spec.ground.resolution})
  }
  if(scene.world.paths?.length){
    result.paths=pathProfiles(scene.world,s.data,scene.game?.player,{
      includeTrail:false,height:s.ground,resolution:settings.spec.ground.resolution
    }).map(p=>p.summary)
  }
  if(scene.game?.delivery)result.budget=budget(result,scene.game.delivery,format)
  result.ok=!result.paths?.some(p=>p.issues.length)&&!result.waterProfiles?.some(p=>!p.wet)
    &&!result.settlement?.issues.length
    &&!result.pads?.some(p=>p.maxError>.001)
    &&(result.budget?.ok??true)&&!Object.values(metrics.fits).some(s=>s.exposed||s.suspended)
    &&!metrics.stand?.collisions&&!metrics.stand?.overLimit
  return result
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [out,id,dest]=process.argv.slice(2)
  const report=preflight(resolve(out),id)
  if(dest)save(dest,report)
  console.log(JSON.stringify(report))
  if(!report.ok)process.exitCode=1
}
