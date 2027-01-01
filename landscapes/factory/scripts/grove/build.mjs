import {gradeLayout,layoutFor,hasLayout,walkingSurface} from './layout.mjs'
import {earthwork} from './landforms.mjs'
import {join,resolve,dirname} from 'node:path'
import {fileURLToPath} from 'node:url'
import {writeFileSync,renameSync,readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {attach,survey,sample} from './survey.mjs'
import {admit} from './production.mjs'
import {catalog,register,fingerprint,hashes,inspect} from './catalog.mjs'
import {grow} from './plant.mjs'
import {canopyLevels} from './grounding.mjs'
import {clusterBase} from './emergence.mjs'
import {library} from './read.mjs'
import {strata} from './strata.mjs'
import {erode,measureErosion} from './erosion.mjs'
import {evolveBanks,measureHydrology} from './hydrology.mjs'
import {windHistory} from './wind-history.mjs'
import {raiseDry} from './dry-access.mjs'
import {planSettlement,inspectSettlement} from './settlement.mjs'
import {transects} from './transects.mjs'
import {shoals} from './shoal.mjs'
import {shape} from './earthworks.mjs'
import {familySpec} from './recipe.mjs'
import {scout} from './scout.mjs'
import {lineOfSight} from './sight.mjs'
import {fall} from './wood.mjs'
import {instanceKey} from './probe.mjs'
import {json,save,stamp,publish,sha} from './files.mjs'
import {Document} from './gltf.mjs'
import {basis} from './basis.mjs'
import {distribute} from './pack.mjs'
import {choices} from './choices.mjs'
import {previous} from './regions.mjs'
import {zonesFor} from './zones.mjs'
import {combineLayout,layoutFile,readLayout} from './layout-file.mjs'
import {worldData,planWorldPalette} from './game-data.mjs'
import {SPECIES} from './species-registry.mjs'

// A colour edit or a new camera must not regenerate millions of placements.
export function geography(spec,world,study,kit,stepHeight=.23){
  const {name,views,...survey}=world
  const {seed,canopy,understory,forest,floor,anchors,reserved,ground,climate}=spec
  const recipe={seed,canopy,understory,forest,floor,anchors,reserved,ground,climate,stepHeight,surface:spec.surface?.sha256,decisions:spec.decisions,zones:spec.zones,corridor:spec.corridor}
  // Site selection depends on the niche and spacing even if mesh bounds
  // stay byte-identical. An atlas repaint alone must leave pages reusable.
  for(const id of Object.keys(understory??{})){
    const sp=SPECIES[id]
    if(!sp?.gameModule)continue
    const {archetype,layer,pitch,crownRadius,stemRadius,soilDepth,niche}=sp
    ;(recipe.species??={})[id]={archetype,layer,pitch,crownRadius,stemRadius,soilDepth,niche}
  }
  if(spec.shallows)recipe.shallows=spec.shallows.edits
  if(spec.strata)recipe.strata={...spec.strata,heights:spec.geology.result}
  if(spec.erosionReport)recipe.erosion={heights:spec.erosionReport.result,fields:spec.erosionReport.hashes}
  if(spec.hydrologyReport)recipe.hydrology={controls:spec.hydrologyReport.controls,fields:spec.hydrologyReport.hashes}
  if(spec.weatherReport)recipe.wind=spec.weatherReport
  if(spec.settlementReport)recipe.streets=spec.grading?.result
  // Page culling only depends on the maximum reach. A new intermediate
  // level still invalidates the render product and route bounds below.
  const sizes=Object.entries(kit.registry).map(([id,e])=>[id,e.ranges.at(-1),e.canopy,e.radius,e.reach,e.height,e.role,e.baseEdges?stamp(e.baseEdges):null,e.cluster?stamp(e.cluster):null,e.foot,e.bole,e.twig?stamp(e.twig):null,id.startsWith('rock-')?[e.levels[0].bounds,stamp(e.hull??null)]:id.startsWith('maple-')?e.levels[0].bounds[1][1]:null])
  const foundations=world.features?.some(f=>f.kind==='embed')
  const lines=world.features?.some(f=>f.kind==='line')
  const decks=world.features?.some(f=>f.kind==='walkway')
  if(spec.corridor||foundations||lines||decks)recipe.silhouettes=stamp(Object.entries(kit.registry).map(([id,e])=>[id,e.levels.map(l=>l.bounds)]))
  const tools=fingerprint(['plant.mjs','wind-history.mjs','flood-ecology.mjs','stranded-wood.mjs','outcrop.mjs','cohorts.mjs','forest-floor.mjs','balance.mjs',...(forest?.disturbance?['disturbance.mjs']:[]),...(ground?.wrack?['strandline.mjs']:[]),...(ground?.jointing?['jointing.mjs']:[]),...(spec.shallows?['shoal.mjs']:[]),'zones.mjs','survey.mjs','layout.mjs','landforms.mjs','ecology.mjs','land.mjs',...(ground?.plates?['bedrock.mjs','plate-plan.mjs']:[]),'rooting.mjs','formation.mjs','mineral-footing.mjs','patch.mjs','neighbours.mjs','embed.mjs',...(spec.strata?.fracture?['fracture.mjs']:[]),'grounding.mjs','emergence.mjs','sediment.mjs','stone-hull.mjs','foot.mjs','windthrow.mjs','pack.mjs','regions.mjs','pages.mjs','../../viewers/grove/relief.js',
    'stream.mjs','probe.mjs','math.mjs','files.mjs','../world/habitat.mjs',...(spec.corridor?['route.mjs','earthworks.mjs']:[]),
    ...(spec.settlementReport?['approach.mjs','elevated.mjs','settlement.mjs','parcels.mjs','pavement.mjs','street-profile.mjs','foundation.mjs']:[]),
    ...(world.transects?['transects.mjs']:[]),
    ...(foundations?['foundation.mjs','bank-talus.mjs']:[]),...(foundations||lines?['collar.mjs']:[]),
    ...(lines?['dresser.mjs']:[]),...(decks?['walkway.mjs','../world/deck.mjs']:[]),
    ...(lines||decks||world.features?.some(f=>f.terraces)?['line-clearance.mjs']:[])])
  return {survey,logs:study.logs,recipe,sizes,tools,node:process.version,zlib:process.versions.zlib}
}
function logPrototype(log,ground){
  const [x,z]=log.start,y=ground(x,z)
  const models=[0,1].map(level=>fall(log,ground,level))
  for(const model of models)for(const s of model.parts())for(let i=0;i<s.p.length;i+=3){
    s.p[i]-=x;s.p[i+1]-=y;s.p[i+2]-=z
  }
  for(const model of models){
    const {start,end,inspect}=model.tags
    for(const v of [start,end,...inspect.flatMap(q=>[q.point,q.eye])]){
      v[0]-=x;v[1]-=y;v[2]-=z
    }
  }
  return {models,p:{id:log.id,key:instanceKey(log.id),x,z,y,asset:'fall-'+log.id,yaw:0,scale:[1,1,1],range:1,tone:1,tilt:[0,0]}}
}
// The original terrain fixture always has a path. Its survey generator is
// frozen for the SDK hand-off. A disabled path is placed wholly outside the
// survey, including the widest possible cubic overshoot and feather.
export function landscape(config,{wild=false,trial=false,profile,root,layoutDraft,surveyDraft}={}){
  const spec=worldData(root,json(config)),base=dirname(config)
  let world=json(join(base,spec.terrain))
  if(surveyDraft){
    // Merge only physical controls. File names, site IDs, grid
    // registration and authored layout remain fixed in a comparison.
    const {terrain,erosion,hydrology,weatherHistory}=surveyDraft
    if(weatherHistory)spec.weatherHistory={...spec.weatherHistory,...weatherHistory}
    if(terrain?.river)world.river={...world.river,...terrain.river}
    if(terrain?.transects)world.transects=terrain.transects
    if(erosion)spec.erosion={...spec.erosion,...erosion}
    spec.hydrology={...spec.hydrology,...hydrology}
  }
  combineLayout(spec,world,layoutDraft??readLayout(layoutFile(config,spec.id,root),spec.id))
  if(spec.canopyBrief){
    const settings=familySpec(json(join(base,spec.canopyBrief)))
    assert(settings.canopy&&(spec.canopy===undefined||settings.canopy===spec.canopy),'Canopy brief mismatch')
    spec.canopy=settings.canopy
    spec.growth=settings.growth
    spec.variants=settings.variants
  }
  if(profile)spec.ground.resolution=profile.delivery.terrainSamplesPerMetre
  assert(!(wild&&trial))
  let fixtures
  if(trial){
    assert(spec.trial,'No test landmarks supplied by this game')
    fixtures=json(join(base,spec.trial))
    spec.anchors=fixtures.anchors||[]
    spec.forest.clearings=fixtures.clearings||[]
    spec.protected=fixtures.protected||[]
    spec.cut=fixtures.cut
    spec.id+='-trial';spec.name+=' · SDK trial'
  }
  delete spec.trial
  if(wild){
    spec.id+='-wild';spec.name+=' · Wild'
    spec.anchors=[];spec.forest.clearings=[]
    delete spec.cut;delete spec.study;delete spec.reserved
    world.trail=false;delete world.paths
    // Drop attached fixtures with the paths they follow. Independent
    // contour lines still belong to the game in this revision.
    if(world.features)world.features=world.features.filter(f=>!['line','walkway'].includes(f.kind)||f.path===undefined)
  }
  if(!world.trail||world.trail.enabled===false){
    world.trail={width:1,side:1,offset:world.grid.width*3+32,enabled:false}
    spec.walk=null
    world.views=(world.views??[]).filter(v=>v.name!=='Trail')
  }
  spec.zones=zonesFor(config,spec,root)
  const {trees}=choices(config,spec.id)
  if(trees.length){
    spec.decisions=trees
    spec.protected=[...new Set([...(spec.protected||[]),...trees.filter(e=>e.action==='keep').map(e=>e.id)])]
  }
  let source=attach(spec,world,base),works
  if(world.transects!==undefined){
    assert(!source,'Keep the imported survey intact. Use transects only on generated terrain.')
    source=transects(world)
  }
  if(spec.strata){
    assert(!spec.surface,'Keep the imported survey intact. Apply strata to generated terrain.')
    source=strata(world,survey(world,source),spec.strata)
    spec.geology=source.geology
  }
  let erosion,banks,minima
  if(spec.erosion!==undefined||spec.hydrology!==undefined||spec.weatherHistory!==undefined){
    if(spec.erosion!==undefined)assert(!spec.surface||spec.surface.detail,'Enable surface.detail before weathering imported heights')
    const data=survey(world,source)
    erosion=erode(world,data,spec.erosion===undefined?{passes:0}:spec.erosion,spec)
    if(spec.hydrology!==undefined){
      banks=evolveBanks(world,data,erosion,spec,surveyDraft?.previous)
      spec.hydrology=banks.report.controls
    }
    source={...source,h:erosion.h}
  }
  if(spec.shoals?.length){
    assert(!spec.surface,'Keep imported terrain intact. Apply shoals to generated riverbeds.')
    const result=shoals(world,survey(world,source),spec.shoals,profile?.player)
    spec.shallows=result.relief
    source={...source,...result}
  }
  if(spec.hydrology?.raise){
    const hash=h=>sha(Buffer.from(h.buffer,h.byteOffset,h.byteLength))
    banks.report.beforeFill=hash(source.h)
    const lifted=raiseDry(world,survey(world,source),spec.hydrology)
    minima=lifted.minima
    world=lifted.world
    source={...source,h:lifted.h}
    banks.report.afterFill=hash(lifted.h)
    banks.report.earthwork=lifted.report
  }
  if(spec.course){
    const definition=json(join(base,spec.course))
    const {h}=survey(world,source)
    if(erosion)spec.courseSource=sha(Buffer.from(h.buffer,h.byteOffset,h.byteLength))
    works=shape(definition,profile?.handling,world.grid,h,spec.seed)
    spec.corridor=works.key
    spec.graded=sha(Buffer.from(works.h.buffer,works.h.byteOffset,works.h.byteLength))
    spec.construction=stamp([definition,works.track,works.plots])
    source={h:works.h}
    spec.ground.locked=true
  }
  let settlement
  if(spec.settlement!==undefined&&!wild){
    assert(!works,'Use separate surveys for streets and racing courses.')
    settlement=planSettlement(world,survey(world,source),spec,profile?.player)
    world=settlement.world
  }
  if(world.paths!==undefined||world.features!==undefined){
    const layout=layoutFor(world)
    if(hasLayout(world)){
      assert(!works,'Keep racing courses and open layouts in separate surveys')
      if(layout.grades){
        assert(!spec.surface||spec.surface.detail,'Enable surface.detail before grading imported heights')
        const base=survey(world,source)
        source={...source,h:gradeLayout(world,base,settlement?.profiles,minima)}
        const hash=h=>sha(Buffer.from(h.buffer,h.byteOffset,h.byteLength))
        spec.grading={source:hash(base.h),result:hash(source.h),earthwork:earthwork(base,source.h,world.grid.step)}
      }
    }
  }
  if(settlement){
    spec.settlementReport=inspectSettlement(settlement,survey(world,source),profile?.player)
    source.settlementReport=spec.settlementReport
  }
  if(erosion){
    Object.assign(source,measureErosion(world,source,erosion))
    spec.erosionReport=source.erosionReport
  }
  if(banks){
    const {fields,hydrologyReport}=measureHydrology(world,source,banks)
    Object.assign(source.fields,fields)
    spec.hydrologyReport=source.hydrologyReport=hydrologyReport
  }
  if(spec.weatherHistory!==undefined){
    const measured=windHistory(world,{h:source.h,nx:world.grid.width+1,nz:world.grid.length+1,fields:source.fields},
      spec.weatherHistory,spec.settlementReport?.lots)
    Object.assign(source.fields,measured.fields)
    spec.weatherReport=source.weatherReport=measured.report
  }
  const study=spec.study?json(join(base,spec.study)):{sites:[],logs:fixtures?.logs||[]}
  const views=[...world.views,...study.sites,...spec.marks||[]]
  return {spec,world,views,study,source,works,...(surveyDraft?{banks}:{})}
}
export async function make(config,out,options={}){
  const {withWorldSpecies}=await import('./game-species.mjs')
  return withWorldSpecies(options.root,config,()=>buildWorld(config,out,options))
}
export async function buildWorld(config,out,options={}){
  const {spec,world,study,views,source,works}=landscape(config,options)
  const palette=planWorldPalette(spec)
  assert(/^[a-z][a-z0-9-]+$/.test(spec.id))
  const embeds=world.features?.some(f=>['embed','line','walkway'].includes(f.kind))?await import('./embed-plan.mjs'):null
  const plan=await embeds?.planEmbeds(resolve(dirname(config),spec.terrain),options.root??dirname(config),world,
    options.profile?.player,options.profile?.delivery?.devices)
  const kit=await catalog(out,spec,options.root??dirname(config))
  admit(kit,options.profile?.delivery?.families)
  admit(kit,spec.familyBudgets)
  // A change in the ring at the base can affect contact. Texture, branch
  // and normal changes should leave the placement cache intact.
  const shapes=library(kit.dir,'library')
  for(const [id,e] of Object.entries(kit.registry)){
    if(e.canopy)e.baseEdges=canopyLevels(shapes,e)
    else e.cluster=clusterBase(id,e,shapes)
  }
  const input=geography(spec,world,study,kit,options.profile?.player?.stepHeight)
  const region='area-'+stamp(input),area=join(out,region)
  const territory=await publish(area,async path=>{
    const data=survey(world,source),coarse=(x,z)=>sample(data,world,x,z)
    const stand=grow(spec,world,data,kit,study.logs,works)
    const heights=Buffer.from(data.h.buffer,data.h.byteOffset,data.h.byteLength)
    writeFileSync(join(path,'heights.f32'),heights)
    writeFileSync(join(path,'surface.u32'),Buffer.from(data.surface.buffer))
    // Only the static obstacles join the census. Art state replacements are
    // resolved by the adapter against stable IDs.
    const all={...kit.registry}
    for(const log of study.logs){
      const {p}=logPrototype(log,coarse)
      all[p.asset]={ranges:[12,56]}
      stand.sites.push(p)
    }
    const old=options.cold?undefined:previous(out,spec.id)
    const {layout,stream,counts,total,placementBytes,packedBytes,ground}=distribute(path,spec,world,all,stand,coarse,{...options,input,old})
    save(join(path,'recipe.json'),input)
    save(join(path,'manifest.json'),{layout,stream,ground,counts})
    return {key:region,counts,instances:total,bytes:placementBytes,packedBytes,heights:sha(heights),files:hashes(path)}
  })
  const inputs={spec,world,study,game:options.profile,kit:kit.key,region,tools:fingerprint(['build.mjs','scout.mjs','sight.mjs','read.mjs','land.mjs','wood.mjs','buttress.mjs','basis.mjs'])}
  if(plan)inputs.embeds=plan.key
  const key='site-'+stamp(inputs),dir=join(out,key)
  const report=await publish(dir,async dir=>{
    const {layout,stream,counts,ground}=json(join(area,'manifest.json'))
    const registry={},doc=new Document({processPart:basis})
    const {terrainAccess}=await import('./read.mjs')
    const terrain=terrainAccess(area,world,layout),{height}=terrain
    const surface={...terrain,height:walkingSurface(world,height)}
    const observer=scout(world,layout,surface,spec.seed,options.profile?.player,lineOfSight(kit,area,stream.names),works?.blocked)
    const roam=observer.traverse()
    const state=spec.cut?{...spec.cut}:null
    for(const log of [...study.logs,...(state?[state.log]:[])]){
      const {models,p}=logPrototype(log,height)
      register(doc,registry,p.asset,models,[12,56])
      if(state&&log.id===state.log.id)state.replacement=p
    }
    let verification=null
    if(doc.size){
      for(const img of doc.g.images)img.uri='../'+kit.key+'/'+img.uri
      doc.write(dir,'attachments')
      verification=await inspect(join(dir,'attachments.gltf'))
    }
    if(works)save(join(dir,'construction.json'),{track:works.track,plots:works.plots,work:works.work})
    if(plan)embeds.saveEmbeds(dir,plan,embeds.seatEmbeds(plan,world,height,spec.ground.resolution))
    const scene={id:spec.id,name:spec.name,strata:spec.ground.locked?undefined:spec.strata,shallows:spec.shallows,construction:spec.construction,game:options.profile,protected:spec.protected||[],world,kit:kit.key,region,views:views.map(observer.reframe),stream,layout,ground,roam,
      embeds:plan?.key,state,hinterland:spec.hinterland,sky:spec.sky,patch:spec.patch,walk:spec.walk,canopy:spec.canopy,counts,attachments:doc.size>0}
    save(join(dir,'inputs.json'),inputs)
    save(join(dir,'registry.json'),registry)
    writeFileSync(join(dir,'scene.json'),JSON.stringify(scene))
    const {instances,bytes,packedBytes,heights}=territory
    return {key,kit:kit.key,region,counts,instances,bytes,packedBytes,heights,verification,files:hashes(dir)}
  })
  const descriptor={id:spec.id,kit:kit.key,site:key,area:region}
  const temp=join(out,'.'+spec.id+'-'+process.pid+'.json')
  save(temp,descriptor);renameSync(temp,join(out,spec.id+'.json'))
  if(options.receiveSurvey)options.receiveSurvey({world,spec,source})
  return {descriptor,dir,report,kit,...(spec.biome||spec.paletteBudget||palette.admitted.length?{palette}:{})}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  assert(process.argv.length>=4,'Usage: node build.mjs <world/stand.json> <output>')
  const {descriptor,report,kit}=await make(resolve(process.argv[2]),resolve(process.argv[3]),{wild:process.argv.includes('--wild'),trial:process.argv.includes('--trial')})
  console.log(descriptor,report.counts,report.instances,'instances,',report.packedBytes,'bytes compressed;',kit.report.meshes,'meshes')
}
