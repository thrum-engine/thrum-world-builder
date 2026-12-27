// The receiving game owns its native consumer and output. Give Cargo the
// engine workspace's lock and patches without editing that workspace.
import {join,resolve,basename,dirname} from 'node:path'
import {spawnSync,execFileSync} from 'node:child_process'
import {mkdirSync,writeFileSync,mkdtempSync,readdirSync,readFileSync,copyFileSync,existsSync} from 'node:fs'
import assert from 'node:assert/strict'
import {nativeBudget,nativeCopyLimit,nativeProfile} from './native-budget.mjs'
import {projection} from './exhibit.mjs'
import {scatterLayer} from './bank-grain.mjs'
import {pebbleChart} from './clast.mjs'
import {makeScatter} from './scatter.mjs'
import {visibleFlow} from './current.mjs'
import {trek} from './ramble.mjs'
import {checkArrivals} from './visit.mjs'
import {reachMap} from './reach.mjs'
import {interests,reviewThrum} from './views.mjs'
import {shores} from './scenic.mjs'
import {prepareCrowns} from './impostor.mjs'
import {shooting,lightSetting,deviceSettings} from './thrum-scene.mjs'
import {detailAreas,webDetail,cutaway} from './browser-detail.mjs'
import {sheltered} from './horizon.mjs'
import {renderFilm} from './thrum-film.mjs'
import {retainWalk,checkWalk} from './film-control.mjs'
import {timed,footprint} from './native.mjs'
import {retainedScene} from './lens.mjs'
import {tools,json,save,fileHash,verify} from './files.mjs'
import {voids} from './pixels.mjs'
import {cargoPatches,programTarget,keepProgram} from './thrum-cargo.mjs'

const modes=['physics','reach','stills','film','measure','pace','play','window']
const text=f=>readFileSync(f,'utf8')
function status(dir,args){
  const r=spawnSync('git',['-C',dir,...args],{encoding:'utf8'})
  return r.status===0?r.stdout.trim():null
}
export function compile(base,settings,flags,web=false){
  const src=join(tools,'thrum-game')
  const sources=Object.fromEntries(readdirSync(src).sort().filter(f=>/\.(rs|wgsl|in)$/.test(f)&&!['host.rs','sites.rs'].includes(f)&&(web?!['main.rs','measure.rs','window.rs'].includes(f):!['browser.rs','Web.in'].includes(f))).map(f=>[f,fileHash(join(src,f))]))
  const checkout=process.env.THRUM_ROOT
  assert(checkout,'Set THRUM_ROOT to the checked-out Thrum engine')
  const path=resolve(checkout)
  assert(existsSync(join(path,'crates/thrum-app/Cargo.toml')),'Expected a Thrum workspace')
  const lock=join(path,'Cargo.lock')
  const revision=status(path,['rev-parse','HEAD'])
  if(settings.revision)assert.equal(revision,settings.revision,'Use the engine revision chosen by the game')
  let manifest=text(join(src,'Cargo.in')).replaceAll('@THRUM@',()=>JSON.stringify(path).slice(1,-1))
  manifest+='\n'+cargoPatches(path)
  if(web){
    // On engines with a separate scene-page feature, that module also
    // implements InlineWorld for SkyGame's StillWorld. The WebShell needs
    // that implementation even when Grove supplies the HTML and controls.
    const app=text(join(path,'crates/thrum-app/Cargo.toml'))
    const page=/^scene-page\s*=/m.test(app)?', features = ["scene-page"]':''
    manifest=manifest.replace(', features = ["pinned-metal"]',page)
      .replace('"wgsl", "metal"', '"wgsl", "webgpu"')+'\n'+text(join(src,'Web.in'))
  }
  const foliage=join(path,'crates/thrum-asset-gpu/src/foliage.rs')
  const tierCounters=existsSync(foliage)&&text(foliage).includes('pub transition_overlap: u64')
  const version={...(web?{web:true}:{}),sources,diagnostics:!!flags.diagnose,tierCounters,engineLock:fileHash(lock)}
  const program=programTarget(manifest,{...version,revision},web)
  manifest=program.manifest
  const dir=join(base,web?'browser':'native','consumer',program.key)
  const target=resolve(process.env.GROVE_CARGO_TARGET||join(base,'native','cargo'))
  mkdirSync(join(dir,'src'),{recursive:true})
  const cargo=join(dir,'Cargo.toml')
  if(!existsSync(cargo)||text(cargo)!==manifest)writeFileSync(cargo,manifest)
  for(const [name,sha] of Object.entries(sources)){
    if(name.endsWith('.in'))continue
    const to=join(dir,'src',name)
    if(!existsSync(to)||fileHash(to)!==sha){
      copyFileSync(join(src,name),to)
      assert.equal(fileHash(to),sha,'Consumer source changed during compilation '+name)
    }
  }
  if(!existsSync(join(dir,'Cargo.lock')))copyFileSync(lock,join(dir,'Cargo.lock'))
  // A package-manager rustc can shadow rustup and lack the wasm32 target.
  // Prefer an explicitly selected toolchain, then the local WebAssembly kit.
  const env={...process.env}
  if(web&&!env.RUSTC&&!env.CARGO){
    const find=name=>spawnSync('rustup',['which',name],{encoding:'utf8'}).stdout?.trim()
    const rust=find('rustc'),cargo=find('cargo')
    if(rust&&cargo&&existsSync(join(dirname(rust),'../lib/rustlib/wasm32-unknown-unknown/lib'))){
      env.RUSTC=rust;env.CARGO=cargo
    }
  }
  const cmd=env.CARGO||'cargo'
  const args=['build','--manifest-path',cargo,'--target-dir',target,'-j',web?'2':'4','--release','--offline']
  if(web)args.push('--lib','--target','wasm32-unknown-unknown')
  if(flags.diagnose)args.push('--features','diagnostics')
  if(tierCounters)args.push('--features','tier-counters')
  const result=spawnSync(cmd,args,{env,encoding:'utf8',maxBuffer:12<<20})
  writeFileSync(join(dir,'build.log'),(result.stdout||'')+(result.stderr||''))
  if(result.error)throw result.error
  if(result.status!==0)throw Error('Thrum build failed. Check the engine checkout and Cargo cache. '+join(dir,'build.log')+'\n'+result.stderr.slice(-800))
  const release=join(target,web?'wasm32-unknown-unknown':'','release')
  const {bin,binary}=keepProgram(dir,join(release,program.file))
  const edited=status(path,['status','--porcelain','--untracked-files=no','--','crates','vendor','Cargo.toml','Cargo.lock'])
  const info={...version,revision,modified:edited==null?null:!!edited,lock:fileHash(join(dir,'Cargo.lock')),
    compiler:execFileSync(env.RUSTC||'rustc',['-V'],{encoding:'utf8'}).trim(),binary}
  save(join(dir,'compiled.json'),info)
  return {bin,info,dir}
}
export function delivered(base,id){
  const parent=join(base,'thrum'),data=json(join(parent,id+'.json'))
  const name=basename(data.dir)
  assert.match(name,new RegExp('^'+id+'-[0-9a-f]{20}$'))
  data.dir=join(parent,name)
  const descriptor=json(join(base,'products',id+'.json'))
  assert.deepEqual(descriptor,data.descriptor,'Deliver the latest game build')
  return data
}
export function metalCapture(settings,temporal,world,walk=false){
  const percent=settings.metal?.percent??100
  assert([50,67,75,85,100].includes(percent),'Use a supported Metal render scale (50, 67, 75, 85 or 100)')
  assert(percent===100||temporal==='taau','Reduced Metal render scale needs temporal reconstruction (taau)')
  return {world,percent,walk}
}
// Revisit a retained scene with a different camera. Avoid rebuilding the
// game or quietly substituting today's asset library for the old delivery.
export function revisit(base,id,capture,views,flags={},film=false){
  assert(film||views,'To revisit a saved run, supply --views FILE')
  assert(!flags.light&&!flags.settings&&!flags['still-air']&&!flags['no-flow-bands'],'A retained shot preserves lighting, quality, wind and river')
  const receipt=json(join(capture,'receipt.json'))
  assert(!receipt.package&&receipt.engine==='Thrum','Use a retained native Thrum recording')
  const {scene:args,build,exhibit:dir,folder}=retainedScene(base,capture,receipt,id)
  assert(!args.review?.cutaway&&!args.review?.hold&&!args.review?.detailProbe,'Select a complete scene for the reference')
  assert(/^site-[a-f0-9]{20}$/.test(build.site))
  const exhibit=json(join(dir,'projection.json'))
  const store=join(dir,exhibit.publication.final?'final-store':'store')
  const head=execFileSync(resolve(process.env.THRUM_COOK),['read-publication',store],{encoding:'utf8'}).trim().split(/\s+/)[1]
  assert.equal(head,receipt.store,'Retained store changed')
  for(const [file,hash] of Object.entries(exhibit.receipts))assert.equal(fileHash(join(dir,file)),hash)
  const detail=receipt.detail?{summary:receipt.detail,bytes:readFileSync(join(folder,'plants.bin'))}:null
  if(film)retainWalk(args,receipt,flags)
  else reviewThrum(args,resolve(views),id,false,detail?.bytes)
  if(args.review.cutaway){
    assert(detail,'Missing foliage data for an isolated review')
    cutaway(args,detail)
    args.localBank=true
    delete args.scatter
  }
  if(!film&&args.sunScreen?.spared){
    const {bounds:[l,t,r,b],high,overhead}=args.sunScreen
    assert(args.shots.every(({eye:[x,y,z]})=>x>=l&&x<=r&&z>=t&&z<=b&&y<=high+overhead),
      'Camera leaves the retained sun-shadow envelope')
  }
  let cover
  if(args.scatter){
    const version=receipt.scatter?.version
    assert(/^[a-f0-9]{20}$/.test(version))
    const root=join(base,'scatter',version)
    const product=verify(root)
    assert.equal(product.version,version)
    assert.deepEqual(product.layer.pages,args.scatter.pages)
    // Older captures have the layout in the renderer binary. A revisit
    // uses this consumer and marks the binary change in review.reference.
    args.scatter.chart??=pebbleChart()
    cover={root,product}
  }
  const compiler=compile(base,{},flags)
  args.review.reference={manifest:receipt.manifest,consumer:receipt.consumer.binary,revision:receipt.consumer.revision,
    sameBinary:receipt.consumer.binary===compiler.info.binary}
  const scene=json(join(base,'products',build.site,'scene.json'))
  const profile=nativeProfile(scene.game.delivery.devices,receipt.budget?.device)
  return {settings:{},delivery:{descriptor:build},exhibit,dir,store,detail,args,cover,compiler,profile}
}
export async function nativeScene(root,id,base,mode,flags={}){
  assert(mode==='mount'||modes.includes(mode),'Choose '+modes.join(', '))
  assert(process.env.THRUM_COOK,'Set THRUM_COOK to the engine cooker')
  if(flags.against){
    assert(mode==='stills'||mode==='film','Use native stills or film to revisit a saved run')
    return revisit(base,id,resolve(flags.against),flags.views,flags,mode==='film')
  }
  const products=join(base,'products')
  const delivery=delivered(base,id)
  const file=flags.settings?resolve(flags.settings):join(root,'world',id+'.thrum.json')
  const settings=lightSetting(flags.settings||existsSync(file)?json(file):{},flags.light)
  const compiler=mode==='mount'?null:compile(base,settings,flags)
  const scene=json(join(products,delivery.descriptor.site,'scene.json'))
  const exhibit=await projection(products,delivery,join(base,'exhibit'),settings.projection)
  const dir=exhibit.dir
  const store=join(dir,exhibit.publication.final?'final-store':'store')
  const domain=json(join(dir,'walk.json')).bounds
  const landmarks=settings.opening?.shore?shores(products,id,domain):[]
  const opts=deviceSettings(settings,'metal')
  const args=shooting(json(join(dir,'probe.json')),scene,mode,opts,flags,landmarks)
  let detail
  if(!['physics','reach'].includes(mode)){
    detail=webDetail(args.draws,readFileSync(join(dir,'plants.bin')),settings.metal?.detail,
      detailAreas(join(products,delivery.descriptor.kit),settings.metal?.detail),settings.metal?.exitPixels)
    args.draws=detail.draws
    args.localBank=detail.summary.variant!=='full'
    prepareCrowns(args)
  }
  // A receiving game controls its own view and render scale.
  if(mode==='physics'){
    if(flags.map)assert(settings.visit,'Use --map with settings that include visit stops')
    args.capture={world:id,walk:!!flags.walk,...(flags.map?{map:true}:{})}
  }
  if(!['mount','physics','reach'].includes(mode))args.capture=metalCapture(settings,args.temporal,id,flags.walk)
  if(flags.views){
    assert(mode==='stills','Use --views for native stills')
    reviewThrum(args,resolve(flags.views),id,false,detail?.bytes)
    if(args.review.cutaway){
      cutaway(args,detail)
      args.localBank=true
    }
  }
  // A mounted game can move the sun. A static occlusion proof would go stale.
  if(mode!=='mount')sheltered(args,dir,settings.metal?.shelteredSun??settings.shelteredSun)
  if(settings.visit&&!['mount','stills','play','reach'].includes(mode)){
    const {points,metres,gap,checkpoints}=trek(products,id,domain,args.shots[0],settings.visit)
    args.route=points
    args.looks=interests(settings.looks,metres)
    args.survey={metres,gap,landmarks:settings.visit,checkpoints}
  }
  const cover=detail&&!args.review?.cutaway&&await makeScatter(dir,base,settings.projection?.scatter,scene.world.seed)
  const profile=nativeProfile(scene.game.delivery.devices,settings.projection?.device)
  if(detail)args.copyLimit=nativeCopyLimit(profile,cover)
  if(cover){
    args.scatter=await scatterLayer(cover,scene,settings.projection.scatter)
    assert(exhibit.stats.scatter.version===cover.product.version,'Mismatch between ground and detail')
  }
  return {settings,delivery,exhibit,dir,store,detail,args,cover,compiler,profile}
}
export async function thrumRun(root,id,base,mode,flags={}){
  assert(modes.includes(mode),'Choose '+modes.join(', '))
  const {settings,delivery,exhibit,dir,store,detail,args,cover,compiler,profile}=await nativeScene(root,id,base,mode,flags)
  const {bin,info}=compiler
  const scene=mode==='film'||mode==='reach'?json(join(base,'products',delivery.descriptor.site,'scene.json')):null
  const folder=join(base,'native',basename(dir))
  mkdirSync(folder,{recursive:true})
  const out=mkdtempSync(join(folder,mode+'-'))
  const manifest=join(out,'scene.json')
  save(manifest,args)
  const bank=join(args.localBank?out:dir,'plants.bin')
  if(args.localBank)writeFileSync(bank,detail.bytes)
  const logFile=join(out,'run.log')
  const env={...process.env,THRUM_ASSET_STORE:store,GROVE_SCENE_DATA:dir}
  if(cover)env.GROVE_SCATTER=cover.root
  if(flags['no-timing'])env.GROVE_NO_TIMING='1'
  if(mode==='window'){
    assert(process.platform==='darwin','The bounded window study needs macOS')
    const n=flags.benchmark??300
    assert(Number.isSafeInteger(n)&&n>=48&&n<=6000,'Use 48–6000 presented frames')
    Object.assign(env,{THRUM_BACKGROUND:'1',THRUM_FRAMES:String(n),THRUM_REPORT:'0',THRUM_WINDOW_REPORT:join(out,'display.jsonl')})
    delete env.GROVE_PICTURES
    delete env.GROVE_TIMESTAMPS
    if(flags.record)env.GROVE_PICTURES='1'
    if(flags.diagnose&&!flags['no-timing'])env.GROVE_TIMESTAMPS='1'
  }
  const request=[manifest,out,mode]
  let [cmd,argv]=flags['no-timing']&&['physics','reach'].includes(mode)?[bin,request]:timed(bin,request)
  // Keep the build, preparation and video encoder outside the lease. Timing
  // stays inside so /usr/bin/time reports the game, not the Python host.
  if(mode==='window'){
    const wrapper=resolve(env.THRUM_ROOT,'scripts/background_launch.py')
    assert(existsSync(wrapper),'Use a Thrum checkout with background display support')
    const limit=Math.min(1800,90+Math.ceil(+env.THRUM_FRAMES*(flags.record?.55:.35)))
    argv=[wrapper,'--limit',String(limit),'--record',join(out,'display.json'),'--',cmd,...argv]
    cmd=env.PYTHON||'python3'
  }
  const result=spawnSync(cmd,argv,{env,encoding:'utf8',timeout:mode==='play'?0:3600000,maxBuffer:16000000})
  const log=(result.stdout||'')+'\n'+(result.stderr||'')
  writeFileSync(logFile,log)
  if(result.error)throw result.error
  if(mode==='window'&&result.status===75)throw Error('Thrum shared display deferred this run. Keep using offscreen studies. '+log.slice(0,1000))
  if(result.status!==0){
    const why=log.split('\n').filter(line=>!line.startsWith('{"area"')&&!line.startsWith('{"drained"')).join('\n')
    throw Error('Thrum failed. Inspect '+logFile+'\n'+why.slice(0,1000))
  }
  const measured=mode==='measure'||mode==='pace'
  const source=mode==='play'?logFile:join(out,['physics','reach','window'].includes(mode)?mode+'.json':measured?'measure.json':'thrum.json')
  const receipt=mode==='play'?{}:json(source)
  const budget=mode==='stills'||mode==='film'?nativeBudget(receipt,exhibit,profile):undefined
  let summary
  if(measured){
    summary=receipt.summary
    assert.equal(summary.frames,args.shots.length)
    assert.equal(receipt.samples.length,summary.frames)
    assert.equal(summary.omissions,0)
    assert(summary.finish.grounded)
  }else if(mode==='window'){
    const {windowStats,windowFilm}=await import('./window.mjs')
    summary=windowStats(receipt,flags.benchmark??300)
    const display=json(join(out,'display.json'))
    assert(display.name==='Thrum Shared Display'&&display.area>0,'Expected a leased run area')
    summary.surface={name:display.name,refresh:display.refresh_timing??'simulated',area:display.area}
    if(flags.record)summary.movie=await windowFilm(out,settings.title??id,receipt)
  }else if(mode==='reach'){
    summary={...receipt,...await reachMap(dir,out,settings.title??scene.name??id)}
  }else if(mode==='film'){
    const film=await renderFilm(out,id,settings.title??scene.name,info.revision,delivery.descriptor)
    assert(film.walkFrames>0&&film.travelM>0,'Missing player movement')
    if(args.water){
      const witness=await visibleFlow(receipt,args.water,readFileSync(join(dir,args.water.file)))
      save(join(out,'flow.json'),witness)
      assert.equal(witness.possibleMisses.length,0,'Review flow.json for views of water with inactive flow')
      assert.equal(film.flowFrames+witness.heldOffscreen.length,film.frames)
      film.heldOffscreen=witness.heldOffscreen.length
    }
    summary={movie:join('video',id+'.mp4'),...film}
    if(flags.against)summary.replay=checkWalk(resolve(flags.against),receipt)
  }else if(mode==='stills'){
    assert.equal(receipt.dropped,0)
    assert.deepEqual(receipt.extent,args.extent,'Submitted resolution changed')
    assert.equal(receipt.shots.length,args.shots.length)
    const images=[]
    for(const shot of receipt.shots){
      const path=join(out,shot.file)
      const measure=await voids(path)
      assert.deepEqual(measure.extent,receipt.extent,'Captured PNG resolution changed')
      images.push({name:shot.name,file:shot.file,hash:fileHash(path),clipped:measure.total,largest:measure.largest[0]??null,
        triangles:shot.draw?.trianglesFoliage,flow:shot.water?.flow})
    }
    summary={images,extent:receipt.extent,requestedPercent:receipt.requestedPercent}
  }else summary=receipt
  if(mode==='physics'&&args.survey?.checkpoints)
    checkArrivals(summary.checkpoints,summary,{planned:args.survey.checkpoints})
  if(mode==='physics'&&flags.map){
    const {mapVisit,thrumFloor}=await import('./visit-map.mjs')
    summary={...summary,...await mapVisit(out,receipt,thrumFloor(dir),{
      title:settings.title??id,engine:'Thrum',walk:flags.walk})}
  }
  const meta={mode,engine:'Thrum',budget,formation:args.review?.cutaway?undefined:exhibit.stats.formation,scatter:exhibit.stats.scatter,detail:detail?.summary,plantBank:detail?fileHash(bank):undefined,consumer:info,projection:basename(dir),delivery:delivery.descriptor,
    reference:args.review?.reference,store:exhibit.publication.head,cooker:exhibit.publication.cooker,final:exhibit.publication.final,
    manifest:fileHash(manifest),hash:fileHash(source),...footprint(result.stderr),summary}
  save(join(out,'receipt.json'),meta)
  save(join(folder,mode+'.json'),{directory:basename(out)})
  return {id,out,mode,cached:exhibit.cached,budget,reference:meta.reference,engineRevision:info.revision,...footprint(result.stderr),summary}
}
