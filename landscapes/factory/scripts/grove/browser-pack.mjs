// An independent game can use Thrum's web host today. Admission here is
// for a fixed study, with a single active publication. A live replacement
// must budget the two generations together (see appearance-audit.mjs).
import {join,resolve,basename,dirname,sep} from 'node:path'
import {isSnippet} from './browser-server.mjs'
import {homedir} from 'node:os'
import {spawnSync} from 'node:child_process'
import {readFileSync,writeFileSync,copyFileSync,mkdirSync,readdirSync,existsSync,constants} from 'node:fs'
import assert from 'node:assert/strict'
import {requireValue} from './problems.mjs'
import sharp from 'sharp'
import {compile,delivered} from './thrum-run.mjs'
import {projection} from './exhibit.mjs'
import {shores} from './scenic.mjs'
import {trek} from './ramble.mjs'
import {interests,reviewThrum} from './views.mjs'
import {shooting,lightSetting,deviceSettings} from './thrum-scene.mjs'
import {sheltered} from './horizon.mjs'
import {reduce} from './surface-audit.mjs'
import {coverTextureBytes,scatterLayer} from './bank-grain.mjs'
import {makeScatter} from './scatter.mjs'
import {prepareCrowns} from './impostor.mjs'
import {detailAreas,webDetail,cutaway,browserScale,browserBudget} from './browser-detail.mjs'
import {webFit,boundProducts,equalWeights,textureUse} from './browser-fit.mjs'
import {cook,storeReport} from './thrum.mjs'
import {tools,publish,json,save,stamp,fileHash} from './files.mjs'
const MiB=1<<20
const hashes=(dir,names)=>Object.fromEntries(names.map(name=>[name,fileHash(join(dir,name))]))
export async function portableSet(base,exhibit,device,selected,quality=false,coverBytes=0){
  const limit=device.textureMiB*MiB-coverBytes,source=join(exhibit.dir,'source')
  const textures=[],meshes=[]
  const recipe=join(exhibit.dir,'probe.json')
  const scene=selected??prepareCrowns(json(recipe))
  const uses=Array.isArray(scene)?scene:[...scene.draws,...scene.impostors??[]]
  const files=boundProducts(readdirSync(source).sort(),uses)
  for(const name of files){
    if(name.endsWith('.glb'))meshes.push(name)
    else {
      assert(/\.(png|jpg)$/.test(name),'Unexpected source '+name)
      const {width,height}=await sharp(join(source,name)).metadata()
      textures.push({name,width,height})
    }
  }
  // Budget against the actual 4-byte fallback chain, including tiny mips.
  // Leave one allocation quantum per image for device-side alignment.
  const plan=webFit(textures,limit,quality)
  const final=exhibit.publication.final
  const key=stamp([exhibit.publication.head,files,plan,final,sharp.versions,exhibit.publication.cooker,
    ...['browser-fit','surface-audit','mips'].map(k=>fileHash(join(tools,k+'.mjs')))])
  const dir=join(base,'browser','portable',key),folder=final?'final-store':'store'
  const result=await publish(dir,async dest=>{
    const out=join(dest,'source')
    mkdirSync(out)
    for(const name of meshes)copyFileSync(join(source,name),join(out,name),constants.COPYFILE_FICLONE)
    const levels={}
    for(const {name} of textures){
      const step=plan.levels[name]??plan.levels.ground
      assert(Number.isInteger(step)&&step>=0)
      const id=step?name.replace(/\.jpg$/,'.png'):name
      const between=plan.between[name]
      const proof=await reduce(join(source,name),join(out,id),step,between)
      let verified
      if(step&&name.endsWith('-breeze.linear.png')){
        const raw=file=>sharp(file).ensureAlpha().raw().toBuffer({resolveWithObject:true})
        verified=equalWeights(await raw(join(source,name)),await raw(join(out,id)),step)
      }
      levels[name]={step,between,id,proof,verified}
    }
    const textureCount=textures.length,meshCount=meshes.length
    const receipt=cook({dir:dest,expected:3*textureCount+meshCount,textureCount,meshCount},
      resolve(process.env.THRUM_COOK),final,base)
    assert.equal(receipt.profiles.RGBA8.payload,plan.total)
    save(join(dest,'sizing.json'),{textures,levels,plan,provenance:exhibit.publication.head})
    return {key,head:receipt.head,bytes:plan.total,fullBytes:plan.first,limit,images:textureCount,meshCount,
      files:hashes(dest,['sizing.json',folder+'/HEAD',final?'final-publication.json':'publication.json'])}
  })
  const store=join(dir,folder),profiles=storeReport(store)
  assert.equal(profiles.RGBA8.payload,result.bytes)
  const usage={RGBA8:textureUse(uses,textures,plan),ASTC4x4:textureUse(uses,textures,null,'ASTC4x4'),
    BC7:textureUse(uses,textures,null,'BC7')}
  assert.equal(usage.RGBA8.material+usage.RGBA8.crown+usage.RGBA8.motion,result.bytes)
  return {store,key,head:result.head,payload:result.bytes,full:result.fullBytes,usage}
}

function bindgen(){
  const local=join(homedir(),'.cargo','bin',process.platform==='win32'?'wasm-bindgen.exe':'wasm-bindgen')
  return process.env.WASM_BINDGEN||(existsSync(local)?local:'wasm-bindgen')
}
async function runtime(base,settings,flags){
  const {bin,info}=compile(base,settings,flags,true)
  const tool=bindgen()
  const run=args=>{
    const p=spawnSync(tool,args,{encoding:'utf8',env:{...process.env,RAYON_NUM_THREADS:'2'}})
    if(p.error)throw p.error
    assert.equal(p.status,0,'Use the same wasm-bindgen version as the engine. '+p.stderr.slice(-675))
    return p.stdout.trim()
  }
  const version=run(['--version']),key=stamp([info.binary,version,'inline-modules'])
  const dir=join(base,'browser','runtime',key)
  const report=await publish(dir,async path=>{
    run(['--target','web','--no-typescript','--out-name','valley','--out-dir',path,bin])
    const snippets=readdirSync(path,{recursive:true}).map(k=>k.split(sep).join('/')).filter(isSnippet).sort()
    return {version,key,files:hashes(path,['valley.js','valley_bg.wasm',...snippets])}
  })
  return {dir,info,version:report.version,files:report.files}
}

export async function packageBrowser(root,id,base,mode,flags){
  const file=flags.settings?resolve(flags.settings):join(root,'world',id+'.thrum.json')
  const settings=lightSetting(flags.settings||existsSync(file)?json(file):{},flags.light)
  const products=join(base,'products'),delivery=delivered(base,id)
  const scene=json(join(products,delivery.descriptor.site,'scene.json'))
  const device=browserBudget(scene.game.delivery.devices.chrome,settings.browser)
  const exhibit=await projection(products,delivery,join(base,'exhibit'),{...settings.projection,device:'chrome'})
  const store=join(exhibit.dir,exhibit.publication.final?'final-store':'store')
  const channel=join(exhibit.dir,'water.bin')
  const domain=json(join(exhibit.dir,'walk.json')).bounds
  const landmarks=settings.opening?.shore?shores(products,id,domain):[]
  const web=settings.browser??{}
  const opts=deviceSettings(settings,'browser')
  const data=shooting(json(join(exhibit.dir,'probe.json')),scene,'stills',opts,flags,landmarks)
  if(settings.visit){
    const {points,metres,gap,checkpoints}=trek(products,id,domain,data.shots[0],settings.visit)
    data.route=points;data.looks=interests(settings.looks,metres)
    data.survey={metres,gap,checkpoints}
  }
  const rt=await runtime(base,settings,flags)
  const detail=webDetail(data.draws,readFileSync(join(exhibit.dir,'plants.bin')),settings.browser?.detail,
    detailAreas(join(products,delivery.descriptor.kit),settings.browser?.detail),settings.browser?.exitPixels)
  data.draws=detail.draws
  // Resolve bank offsets and common detail thresholds after thinning.
  prepareCrowns(data)
  if(flags.views){
    assert(mode==='inspect','Use --views with browser inspect')
    reviewThrum(data,resolve(flags.views),id,true,detail.bytes)
  }
  sheltered(data,exhibit.dir,web.shelteredSun??settings.shelteredSun)
  const cover=!data.review?.cutaway&&await makeScatter(exhibit.dir,base,settings.projection?.scatter,scene.world.seed)
  if(cover){
    data.scatter=await scatterLayer(cover,scene,settings.projection.scatter)
    assert(exhibit.stats.scatter.version===cover.product.version,'Mismatch between ground and detail')
  }
  const coverBytes=coverTextureBytes(data.scatter)
  const fallback=await portableSet(base,exhibit,device,data,settings.browser?.detail==='quality',coverBytes)
  if(data.review?.cutaway)cutaway(data,detail)
  const {percent,adaptive}=browserScale(web,flags.views)
  const config={world:id,area:delivery.descriptor.area,adaptive,title:settings.title??id,percent,detail:detail.summary,usage:fallback.usage,textureLimit:device.textureMiB*MiB,meshLimit:device.meshMiB*MiB,
    upload:device.uploadMiBPerFrame*MiB,portable:!settings.browser?.preferCompressed||!!flags.fallback,
    payload:{BC7:exhibit.publication.profiles.BC7.payload,ASTC4x4:exhibit.publication.profiles.ASTC4x4.payload,RGBA8:fallback.payload}}
  const required=Math.max(...Object.values(config.payload))+coverBytes
  requireValue(required<=config.textureLimit,'WebGPU texture payload exceeds the device budget','BUDGET_TEXTURE',
    'browser/textureMiB',required,config.textureLimit,'Reduce map sizes or the resident ground detail.',{unit:'bytes'})
  for(const key of ['upload','textureLimit','meshLimit'])assert(Number.isSafeInteger(config[key])&&config[key]>0&&config[key]<2**32)
  if(cover){
    // Reserve room for the instance transfers even on the first frame.
    const reserve=257*1024
    requireValue(config.upload>reserve,'Ground detail needs room within the per-frame upload budget',
      'BUDGET_UPLOAD','browser/uploadMiBPerFrame',reserve,config.upload,'Reduce or disable ground detail on this device.',{unit:'bytes'})
    config.scatter={version:cover.product.version,bytes:cover.product.bytes,pages:data.scatter.pages.length,rows:cover.product.total,reserve}
  }
  const packageId=stamp([basename(exhibit.dir),fallback.key,config,rt.info,rt.files,data,
    ...['browser-client','browser-world','browser-server','browser-pack','browser-detail'].map(k=>fileHash(join(tools,k+'.mjs')))])
  const dir=join(base,'browser','packages',id+'-'+packageId)
  const client=join(tools,'browser-client.mjs')
  const report=await publish(dir,async path=>{
    writeFileSync(join(path,'plants.bin'),detail.bytes)
    save(join(path,'settings.json'),config);save(join(path,'scene.json'),data)
    copyFileSync(client,join(path,'client.js'))
    copyFileSync(join(tools,'browser-world.mjs'),join(path,'world.js'))
    for(const name of Object.keys(rt.files)){
      assert(['valley.js','valley_bg.wasm'].includes(name)||isSnippet(name),'Unexpected WebAssembly module')
      mkdirSync(dirname(join(path,name)),{recursive:true})
      copyFileSync(join(rt.dir,name),join(path,name))
    }
    return {id,packageId,webAssembly:rt.info,bindgen:rt.version,config,formation:data.review?.cutaway?undefined:exhibit.stats.formation,exhibit:basename(exhibit.dir),
      head:exhibit.publication.head,portableHead:fallback.head,portableKey:fallback.key,unscaled:fallback.full,
      files:hashes(path,['plants.bin','scene.json','settings.json','client.js','world.js',...Object.keys(rt.files)])}
  })
  return {dir,report,store,cover,fallback:fallback.store,source:exhibit.dir,channel:existsSync(channel)}
}
