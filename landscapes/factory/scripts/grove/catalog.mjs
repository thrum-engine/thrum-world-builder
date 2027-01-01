import {join,dirname} from 'node:path'
import {readFileSync,readdirSync,statSync} from 'node:fs'
import assert from 'node:assert/strict'
import validator from 'gltf-validator'
import sharp from 'sharp'
import {json,save,tools,family,sources as inputs,inputChecks,publish,fileHash,stamp} from './files.mjs'
import {localLayer,publishLayer,groundRoles} from './layers.mjs'
import {material,writeTile,stumpMaps,tileSizes,conifers,coneTile} from './materials.mjs'
import {swordAtlas,vergeAtlas,bladeAtlas} from './leaves.mjs'
import {vista,maskMips} from './atlas.mjs'
import {Document} from './gltf.mjs'
import {inspectProduction} from './production.mjs'
import {fitFallen} from './petiole.mjs'
import {chooseTier} from './tier-choice.mjs'
import {alignNormals,temperNormals} from './normal-fit.mjs'
import {finish} from './geometry-finish.mjs'
import {basis,checkBasis} from './basis.mjs'
import {growFir,treeMesh} from './fir.mjs'
import {masks as loadMasks} from './outline.mjs'
import {pruneCrown} from './crown-prune.mjs'
import {fitCrown,fitSprigs} from './card-width.mjs'
import {weave} from './fibres.mjs'
import {parasol} from './cinder.mjs'
import {column} from './column.mjs'
import {fern} from './fern.mjs'
import {swordPigment} from './rachis.mjs'
import {shield} from './shield.mjs'
import {mapleStand,mapleAtlas,fallenMaple} from './maple.mjs'
import {willowStand,caneMap} from './willow.mjs'
import {settle} from './posture.mjs'
import {broadleaf,fallenSalal} from './broadleaf.mjs'
import {salal,tuft,sward} from './verge.mjs'
import {flower,flowerMap} from './flowers.mjs'
import {glass} from './rosette.mjs'
import {sorrel,sorrelMap,sorrelTrials} from './sorrel.mjs'
import {litter} from './wood.mjs'
import {stoneSupport} from './stone.mjs'
import {stoneAtlas,writeStoneMaps} from './alluvium.mjs'
import {stampKinds,stampRanges} from './stamp-source.mjs'
import {cachedStamps,appendStamps} from './stamp-cache.mjs'
import {roundDirections} from './packed-document.mjs'
import {windbreak,distantStump} from './windbreak.mjs'
import {boles,washedTiers,windthrow} from './windthrow.mjs'
import {twigFoot,branchAsset} from './balance.mjs'
import {footprint} from './foot.mjs'
import {supportVertices} from './stone-hull.mjs'
import {assembly,familySpec} from './recipe.mjs'
import {catalogFiles,combine,requests,speciesRegistration} from './components.mjs'
import {dependencyHash} from './deps.mjs'
import {SPECIES,ATLAS_GROUPS} from './species-registry.mjs'
import {compilePnwAtlases} from './botanical-atlas.mjs'
import {growLevels} from './archetypes.mjs'
import {loadPrebuiltSpecies,optimizeLosslessPng} from './thrum-assets.mjs'

export function fingerprint(names,digest=fileHash){
  return {...Object.fromEntries([...names,'../world/terrain.mjs'].map(f=>[f,digest(join(tools,f))])),dependencies:dependencyHash}
}
export function hashes(folder){
  return Object.fromEntries(readdirSync(folder).sort().filter(f=>f!=='product.json').map(f=>[f,fileHash(join(folder,f))]))
}
export async function inspect(file,resources=dirname(file)){
  const {issues}=await validator.validateBytes(new Uint8Array(readFileSync(file)),{
    maxIssues:0,externalResourceFunction:async name=>new Uint8Array(readFileSync(join(resources,name)))})
  const fatal=issues.messages.filter(x=>x.severity===0)
  assert.equal(issues.numErrors,0,JSON.stringify(fatal.slice(0,4)))
  const counts={}
  for(const x of issues.messages)counts[x.code]=(counts[x.code]||0)+1
  return {errors:issues.numErrors,warnings:issues.numWarnings,counts}
}
export function register(doc,registry,id,models,ranges,attrs={}){
  assert.equal(models.length,ranges.length,id)
  assert(!Object.hasOwn(registry,id))
  const levels=models.map((model,index)=>{
    if(index&&/^(rock|glass|column|stump)-/.test(id)){
      const [reference]=models[index-1].parts(),[current]=model.parts()
      assert(models[index-1].parts().length===1&&model.parts().length===1)
      model.tags.normalFit=alignNormals(reference,current)
    }
    if(id.startsWith('stump-'))model.tags.temper=temperNormals(model.parts()[0],[.57,.29,.19][index])
    if(id.startsWith('windthrow-')&&model.surfaces.bark)model.tags.temper=temperNormals(model.surfaces.bark,.62)
    const stats=doc.add(model)
    doc.place(model.name)
    return {name:model.name,...stats}
  })
  const foot=footprint(id,Float32Array.from(models[0].parts()[0].p))
  let hull=null
  if(id.startsWith('rock-')){
    const master=models[0],probes=master.tags.growth==='eroded jointed rock'?stoneSupport(master.tags.variant):[]
    const positions=models.map(m=>m.parts()[0].p)
    if(probes.length)positions.push(probes)
    hull=supportVertices(positions)
  }
  const twig=branchAsset(id)?twigFoot(models[0].parts().find(p=>p.material==='bark').p):null
  if(twig&&models.length>1)twig.far=twigFoot(models[1].parts().find(p=>p.material==='bark').p)
  registry[id]={ranges,levels,...attrs,...(foot?{foot}:{}),...(hull?{hull}:{}),...(twig?{twig}:{})}
}
async function inventory(dir){
  const list={}
  for(const file of readdirSync(dir).sort().filter(f=>/\.(jpg|png)$/.test(f))){
    const {width,height,channels}=await sharp(join(dir,file)).metadata()
    let bytes=0,bc=0
    for(let w=width,h=height;;w=Math.max(1,w>>1),h=Math.max(1,h>>1)){
      bytes+=w*h*4
      bc+=Math.ceil(w/4)*Math.ceil(h/4)*16
      if(w===1&&h===1)break
    }
    list[file]={width,height,channels,stored:statSync(join(dir,file)).size,rgba8Mips:bytes,bc7Estimate:bc}
  }
  return list
}
export function catalog(out,spec,root,{assetsRoot}={}){
  return compile(out,spec,root,undefined,assetsRoot,inputChecks())
}
async function compile(out,spec,root,worldLayers,assetsRoot,checks){
  const prepared=assembly(spec)
  const {canopy,understory,profile,selected,includes,scope}=prepared
  const layers=worldLayers?Object.fromEntries(Object.entries(worldLayers).filter(([role])=>includes.includes(role))):prepared.layers
  const required=worldLayers
    ?[...new Set([...includes.map(k=>layers[k]?.source??k).filter(s=>typeof s==='string'),...(prepared.sources??[])])]
    :prepared.inputs
  const jobs=requests(prepared,spec.growth)
  const stamps=scope==='family'&&jobs.length===1&&stampKinds.includes(jobs[0].kind)?jobs[0]:null
  const forest=canopy==='fir'
  const sources=checks.sources(required)
  const local={}
  for(const [role,{source}] of Object.entries(layers)){
    if(typeof source==='string')assert(sources[source].file===source+'.png'&&sources[source].shape?.[2]===3,'Expected an opaque material source for '+source)
    else local[role]=localLayer(root,source)
  }
  const files=fingerprint(catalogFiles(jobs.map(q=>q.kind)),checks.digest)
  const registered=jobs.filter(q=>Object.hasOwn(SPECIES,q.kind))
  if(registered.length)files['thrum-assets.mjs']=checks.digest(join(tools,'thrum-assets.mjs'))
  const input={scope,canopy,understory,profile,selected,sources,layers,files,node:process.version,sharp:sharp.versions.sharp,vips:sharp.versions.vips}
  if(registered.length)input.registrations=Object.fromEntries(registered.map(({kind})=>[kind,speciesRegistration(kind)]))
  const modules=jobs.map(q=>SPECIES[q.kind]?.gameModule).filter(Boolean)
  if(modules.length)input.modules=modules
  const key='kit-'+stamp(input),dir=join(out,key)
  const cache={hit:true,built:[],reused:[]}
  const report=await publish(dir,async dir=>{
    cache.hit=false
    const stock=stamps&&!Object.keys(layers).length?await cachedStamps(stamps,assetsRoot):null
    if(stock)cache.stamps=[stamps.kind]
    const doc=new Document({processPart:p=>{
      if(p.layout)return p
      const part=finish(basis(p))
      return stamps?roundDirections(part):part
    }}),registry={},seams={},masks=[]
    const add=(...args)=>register(doc,registry,...args)
    const world=scope==='world'
    const linked=world?await combine({requests:jobs,dir,doc,registry,seams,load:async request=>{
      const product=await compile(out,familySpec(request),root,layers,assetsRoot,checks)
      if(product.cache.stamps)(cache.stamps??=[]).push(...product.cache.stamps)
      cache[product.cache.hit?'reused':'built'].push(request.kind)
      return product
    }}):null
    let mineralSource,gneiss
    for(const id of Object.keys(tileSizes)){
      if(!includes.includes(id)||seams[id]||(world&&id==='riverstone'))continue
      if(stock?.maps[id]){
        await writeTile(dir,id,stock.maps[id])
        seams[id]=stock.tiles[id]
      }else if(id==='riverstone'){
        if(stock)continue
        // A bake input only. Shipping the raw tile would waste three maps.
        await material(dir,id,tileSizes[id],source=>{mineralSource=source},layers[id],local[id])
      }else if(groundRoles.includes(id)){
        const layer=layers[id]??{source:id}
        const identity=typeof layer.source==='string'?sources[layer.source].sha256:layer.source
        const {report,key}=await publishLayer(out,id,layer,identity,local[id],dir)
        seams[id]={...report,key}
        if(id==='gneiss'&&!world&&!stock&&understory.rock?.some(i=>i<6))
          await material(dir,id,tileSizes[id],source=>{gneiss=source},layers[id],local[id])
      }else seams[id]=await material(dir,id,tileSizes[id])
    }
    if(!world){
      const forms=[],standins=[]
      const frames=forest?await conifers(dir):null,images=new Map()
      if(forest)await loadMasks(dir,[[{material:'fir'}]],images)
      for(const i of selected){
        const g=forest?growFir(profile,i):null
        forms.push([0,1,2].map(level=>forest?treeMesh(g,level,frames):parasol(profile,i,level)))
        if(g?.shoots.length){
          pruneCrown(g,frames,forms.at(-1),images)
          fitCrown(g,frames,forms.at(-1),images)
        }
        standins.push(g?.broken?treeMesh(g,3,frames):null)
      }
      if(!forest&&forms.length)await weave(dir,forms)
      const masksFor=forms.flatMap(([high],i)=>standins[i]?[]:[high])
      const distant=masksFor.length?await vista(dir,masksFor,1024):[]
      for(const [slot,models] of forms.entries()){
        const i=selected[slot]
        const form=profile.forms[i],young=form.height<7
        add(canopy+'-'+i,[...models,standins[slot]??distant.shift()],forest?(young?[6,15,34,132]:[11,29,60,650]):
          (young?[10,24,52,170]:[14,36,82,650]),{canopy:true,...form})
      }
      const need=id=>Object.hasOwn(understory,id)
      const blade=need('salal')?await broadleaf(dir,'salal'):null
      if(stock?.maps.alluvium)await writeStoneMaps(dir,stock.maps.alluvium)
      const minerals=need('rock')&&!stock?await stoneAtlas(dir,understory.rock,mineralSource,gneiss):null
      if(understory.litter?.some(id=>id===0||id===5))await coneTile(dir)
      const shed=need('tuft')||need('litter')||need('salal')?await vergeAtlas(dir,understory.litter?.includes(2)):null
      let sword
      const makers={sorrel,windthrow,fern:(v,l)=>v>=2?shield(v,l,sword):fern(v,l),tuft,flower,salal:(id,lod)=>salal(id,lod,blade),litter:(v,l)=>v===2?fallenSalal(shed,l):v<9?litter(v,l):fallenMaple(v,l),rock:minerals?.make,glass,column}
      const thresholds={...stampRanges,sorrel:[2.15,5.4,11.3],fern:[4.8,12,27],tuft:[3.8,9,29],salal:[2.26,7.36,17,39],flower:[1.95,5.1,14.4],
        litter:[3.8,9.5],glass:[3.8,9,27],column:[13,36,103]}
      if(need('fern')){
        await swordAtlas(dir)
        if(includes.includes('swordpair'))sword=await swordPigment(dir)
      }
      if(!need('maple')&&understory.litter?.some(v=>v>=9))await mapleAtlas(dir)
      if(need('sorrel'))await sorrelMap(dir)
      if(need('flower')){
        const study=await flowerMap(dir)
        makers.flower=(id,lod)=>flower(id,lod,study)
      }
      if(need('stump')){
        await stumpMaps(dir)
        const meshes=await windbreak()
        const choice=await distantStump(dir,meshes)
        add('stump-0',meshes,[9,21,44],{choice})
      }
      const pnwKinds=Object.keys(understory).filter(k=>Object.hasOwn(SPECIES,k))
      const prebuilt=new Map()
      const missingPnw=[]
      for(const k of pnwKinds){
        const hit=loadPrebuiltSpecies(k,understory[k],dir,{assetsRoot,buffersOnly:true,checks})
        if(hit)prebuilt.set(k,hit)
        else missingPnw.push(k)
      }
      const tracedForms=new Map()
      if(missingPnw.length){
        const atlases=[...new Set(missingPnw.flatMap(k=>SPECIES[k].atlas))]
        await compilePnwAtlases(dir,atlases)
        // A shared image may arrive from a cached and a procedural family
        // in the same kit. Their encoded bytes must agree, not just pixels.
        for(const key of atlases){
          const group=ATLAS_GROUPS[key]
          if(!group.source&&group.file.endsWith('.png'))await optimizeLosslessPng(join(dir,group.file))
        }
        let traceBlades=null
        for(const k of missingPnw){
          const sp=SPECIES[k]
          const primary=ATLAS_GROUPS[sp.atlas?.[0]]
          if(!primary||(!primary.traceGrid&&sp.compound!=='trifoliate'))continue
          const grid=primary.traceGrid??2
          const cacheKey=`${primary.file}:${grid}`
          if(!tracedForms.has(cacheKey)){
            traceBlades??=(await import('./blade-fit.mjs')).traceBlades
            tracedForms.set(cacheKey,await traceBlades(join(dir,primary.file),grid))
          }
        }
      }
      const creases=new Map()
      for(const [kind,ids] of Object.entries(understory)){
        if(kind==='stump')continue
        if(stock){
          appendStamps(doc,registry,stock,kind,ids)
          continue
        }
        if(Object.hasOwn(SPECIES,kind)){
          const sp=SPECIES[kind]
          const hit=prebuilt.get(kind)
          const primary=ATLAS_GROUPS[sp.atlas?.[0]]
          const cacheKey=primary&&(primary.traceGrid||sp.compound==='trifoliate')?`${primary.file}:${primary.traceGrid??2}`:null
          const env=tracedForms.get(cacheKey)??null
          for(const id of ids){
            const models=hit?hit.byVariant.get(id):growLevels(kind,id,env)
            const form=sp.forms[id]
            const attrs=sp.layer==='tree'?{radius:form.radius??sp.stemRadius,reach:form.reach??sp.crownRadius,species:kind}:
              {species:kind,archetype:sp.archetype}
            add(`${kind}-${id}`,models,sp.ranges,attrs)
          }
          continue
        }
        if(kind==='tuft'&&ids.some(id=>id>=3)){
          const profiles=await bladeAtlas(dir)
          const newer=ids.filter(id=>id>=3)
          const mats=newer.map(id=>[sward(id,0,profiles),sward(id,1,profiles)])
          const far=await vista(dir,mats.map(a=>a[0]),512,'sward',2)
          for(const [i,pair] of mats.entries())add('tuft-'+newer[i],[...pair,far[i]],[3,6].includes(newer[i])?[2.48,5.63,16]:[3.43,7.44,22])
          for(const id of ids.filter(id=>id<3))add('tuft-'+id,[0,1,2].map(n=>tuft(id,n)),thresholds.tuft)
          continue
        }
        if(kind==='maple'){
          const groups=await mapleStand(dir,ids)
          for(const [i,levels] of groups.entries())add('maple-'+ids[i],levels,[4.3,10.5,23,117],{radius:.142})
          continue
        }
        if(kind==='willow'){
          const groups=await willowStand(dir,ids)
          for(const [i,levels] of groups.entries())add('willow-'+ids[i],levels,[3.55,9.75,22,93])
          continue
        }
        const make=makers[kind],ranges=thresholds[kind]
        assert(make,'Unknown family '+kind)
        if(kind==='salal'){
          await caneMap(dir)
          const groups=ids.map(id=>ranges.map((_,level)=>make(id,level)))
          await settle(dir,groups,kind)
          await loadMasks(dir,[[{material:kind},{material:'verge'}]],images)
          for(const [i,models] of groups.entries()){
            fitSprigs(models,images)
            add('salal-'+ids[i],models,ranges)
          }
          continue
        }
        for(const id of ids){
          const name=kind+'-'+id
          const fixed=kind==='windthrow'&&boles[id].washed
          const models=fixed?washedTiers(id,join(inputs,name+'-union.json')):ranges.map((_,level)=>make(id,level))
          if(kind==='litter'&&(id===2||id>=9)){
            const material=id===2?'verge':'maple'
            await loadMasks(dir,[[{material}]],images)
            fitFallen(models,material,images.get(material),creases)
          }
          if(kind==='flower'||kind==='sorrel'){
            // Keep the terminal reach. Only split the last interval when
            // this particular plant keeps its outline around the switch.
            const policy={heightPx:24,minMean:.722,minView:.644,minArea:.79,maxArea:1.19,minSaving:.16}
            const start=kind==='flower'?8.55:7.45
            const source=models.at(-1),options=kind==='sorrel'?sorrelTrials(source):[]
            const {trial,choice}=await chooseTier(dir,source,make(id,models.length),options,policy,start,images)
            const bands=choice.chosen?[...ranges.slice(0,-1),start,ranges.at(-1)]:ranges
            add(name,choice.chosen?[...models,trial]:models,bands,{choice})
          }else add(name,models,ranges,kind==='windthrow'?{bole:boles[id]}:{})
        }
      }
    }
    for(const name of readdirSync(dir).sort().filter(f=>f.endsWith('.cutout.png'))){
      masks.push(linked?.masks.get(name)??await maskMips(dir,name))
    }
    if(scope==='family')doc.g.scenes=doc.g.nodes.map((node,i)=>({name:node.name,nodes:[i]}))
    doc.write(dir,'library')
    const verification=await inspect(join(dir,'library.gltf'))
    const textures=await inventory(dir)
    const production=await inspectProduction({key,dir,registry},textures,linked?.evidence)
    save(join(dir,'inputs.json'),input)
    save(join(dir,'registry.json'),registry)
    save(join(dir,'maps.json'),{seams,masks,textures})
    return {key,...(linked?{components:linked.components}:{}),prototypes:Object.keys(registry).length,meshes:doc.g.meshes.length,
      bytes:doc.size,production,verification,basis:checkBasis(),fallbacks:doc.tangentFallbacks,files:hashes(dir)}
  })
  if(cache.hit&&report.components)cache.reused=Object.keys(report.components)
  return {key,dir,profile,cache,registry:json(join(dir,'registry.json')),report}
}
