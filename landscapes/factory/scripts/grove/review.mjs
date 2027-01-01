// A review is evidence to inspect. Successful capture never approves an asset.
import {createRequire} from 'node:module'
import {join,resolve,basename} from 'node:path'
import {fileURLToPath} from 'node:url'
import {once} from 'node:events'
import {mkdirSync,writeFileSync,readFileSync,existsSync} from 'node:fs'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {serve} from './serve.mjs'
import {save,json,fileHash,repo,tools,stamp} from './files.mjs'
import {read,library} from './read.mjs'
import {inspect,catalog} from './catalog.mjs'
import {gameSpecimens} from './family.mjs'

const require=createRequire(import.meta.url)
const surround=[['front',18,7],['right',108,4],['rear',198,16],['left',288,3],['above',39,78],['below',218,-69]]
const safe=s=>{assert(/^[a-zA-Z0-9][a-zA-Z0-9_-]*$/.test(s),'Invalid shot name '+s);return s}
function defaults({center:[x,y,z],span,size:[w,h,d]}){
  const axis=[w,h,d].indexOf(span)
  return ['base','middle','tip'].map((name,i)=>{
    const point=[x,y,z]
    point[axis]+=span*(i-1)*.33
    return {name:'section-'+name,point,width:span*.49,yaw:axis===2?98:12+i*59,pitch:axis===1?-13:55}
  })
}
async function sheet(dir,shots,cells,tile,filename){
  const margin=14,label=33,bg='#192327',elements=[]
  const W=(tile+margin)*cells+margin,H=Math.ceil(shots.length/cells)*(tile+label+margin)+margin
  for(const [index,s] of shots.entries()){
    const left=margin+(index%cells)*(tile+margin),top=margin+Math.floor(index/cells)*(tile+label+margin)
    const input=await sharp(join(dir,s.file)).resize(tile,tile).png().toBuffer()
    elements.push({input,top,left})
    const caption=s.name.replaceAll('-',' ')+'     /     '+s.width.toFixed(2)+' m'
    const svg='<svg width="'+tile+'" height="'+label+'"><text x="0" y="21" font-family="Helvetica, sans-serif" font-size="14" fill="#bbcccc">'+caption+'</text></svg>'
    elements.push({input:Buffer.from(svg),top:top+tile,left})
  }
  await sharp({create:{width:W,height:H,channels:3,background:bg}}).composite(elements)
    .jpeg({quality:95,chromaSubsampling:'4:4:4'}).toFile(join(dir,filename))
}
function overlap(first,mask){
  let a=0,b=0,common=0
  for(let i=0;i<first.length;i++){
    a+=first[i];b+=mask[i];common+=Math.min(first[i],mask[i])
  }
  return {relativeArea:+(b/a).toFixed(4),iou:+(common/(a+b-common)).toFixed(4)}
}
// For obstructed joints, sweep a small geodesic set above and below the
// target. Prefer the least-visible required part, and keep the original
// requested camera and all measured scores for audit and exact replay.
async function sight(page,camera){
  if(!camera.requires?.length||!camera.search)return camera
  const trials=await page.evaluate(c=>{
    function test(eye){
      const {focus}=window.stage.snap({...c,eye,probeOnly:true})
      const fraction=Math.min(...c.requires.map(n=>focus[n]||0))
      return {eye,focus,fraction}
    }
    const rows=[test(c.eye)]
    for(let i=0;i<22;i++){
      const v=(i+.5)/11-1,r=Math.sqrt(1-v*v),a=i*2.399963,span=c.width*(.84+.51*(i%2))
      const q=[Math.cos(a)*r,v,Math.sin(a)*r]
      rows.push(test(c.point.map((x,j)=>x+q[j]*span)))
    }
    return rows
  },camera)
  const best=trials.reduce((a,b)=>a.fraction>=b.fraction?a:b)
  return {...camera,eye:best.eye,search:false,trials}
}
async function capture(page,dir,request){
  const camera=await sight(page,request)
  const {image,triangles,focus}=await page.evaluate(opts=>window.stage.snap(opts),camera)
  const file=safe(camera.name)+'.png'
  const bytes=Buffer.from(image,'base64')
  const mask=await sharp(bytes).extractChannel(3).raw().toBuffer()
  const coverage=mask.reduce((n,v)=>n+v,0)/(mask.length*255)
  assert(coverage>0,'Missed asset in '+file)
  const png=await sharp(bytes).flatten({background:'#455055'}).png().toBuffer()
  writeFileSync(join(dir,file),png)
  const hidden=(camera.requires||[]).filter(n=>!(focus?.[n]>(camera.minFraction??.01)))
  if(hidden.length)console.warn('Reframe',camera.name,hidden,focus)
  return {entry:{...camera,file,focus,hidden,coverage:+coverage.toFixed(5),triangles,sha256:fileHash(join(dir,file))},mask}
}
async function inStudio(products,size,run){
  const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright')
  const server=serve(products,0)
  await once(server,'listening')
  let browser
  const issues=[]
  try{
    browser=await chromium.launch({channel:process.env.GROVE_BROWSER||'chrome',headless:true,args:['--enable-gpu']})
    const page=await browser.newPage({viewport:{width:size,height:size},deviceScaleFactor:1})
    page.on('pageerror',e=>issues.push(e.message))
    page.on('console',m=>{if(m.type()==='error')issues.push(m.text())})
    const origin='http://127.0.0.1:'+server.address().port
    const routes=new Map()
    const html='<link rel="icon" href="data:,"><script type="importmap">{"imports":{"three":"/three.js"}}</script>'
    await page.route('**/*',route=>{
      const u=new URL(route.request().url())
      if(u.origin!==origin)return route.abort()
      if(u.pathname==='/review')return route.fulfill({contentType:'text/html',body:html})
      if(routes.has(u.pathname))return route.fulfill({path:routes.get(u.pathname),contentType:'model/gltf-binary'})
      return route.continue()
    })
    await page.goto(origin+'/review')
    await page.evaluate(async size=>{window.stage=(await import('/studio.js')).studio(size)},size)
    const load=async file=>{
      const url='/asset-'+routes.size+'.glb'
      routes.set(url,file)
      return page.evaluate(url=>window.stage.load(url),url)
    }
    await run({page,load,browser:browser.version()})
    assert.deepEqual(issues,[])
  }finally{if(browser)await browser.close();server.close()}
}

async function record(session,lib,id,base,{glb,sections,size=864,tile=396,levels=true}){
  const sub=lib?.registry[id]
  if(!glb)assert(sub,'No prototype '+id)
  const folder=join(base,safe(id))
  mkdirSync(folder,{recursive:true})
  const {page,load,browser}=session
  const renders=[],manifest={id,renderer:'Three.js studio / WebGL2',browser,size,source:lib?.descriptor,
    stage:fileHash(join(repo,'factory/viewers/grove/studio.js')),script:fileHash(join(tools,'review.mjs')),
    models:[],renders}
  const views=surround.map(([name,yaw,pitch])=>({name,yaw,pitch}))
  const shots=[],detail=[],distance=[],masks=[]
  let framing
  const names=glb?[null]:sub.levels.map(l=>l.name).slice(0,levels?undefined:1)
  const write=glb?null:gameSpecimens(lib)
  for(const [i,name] of names.entries()){
    const file=glb||join(folder,'level-'+i+'.glb')
    const check=glb?{}:await write(name,file)
    const verification=await inspect(file)
    const frame=await load(file)
    const level={name:name||basename(file),sha256:fileHash(file),verification,...frame,...check}
    manifest.models.push(level)
    if(i===0)framing={point:frame.center,width:frame.span*1.35}
    const make=async opts=>{
      assert(!renders.some(s=>s.name===opts.name),'Duplicate shot '+opts.name)
      assert(opts.point?.length===3&&opts.point.every(Number.isFinite)&&opts.width>0,'Invalid section '+opts.name)
      const row=await capture(page,folder,{level:i,...opts})
      renders.push(row.entry)
      return row
    }
    if(i===0){
      const features=sections??lib?.models[name]?.tags?.inspect??defaults(frame)
      assert(features.length,'Empty detail review')
      // A mathematically valid mapping can still stretch one texel across
      // an exposed face. Show the largest suspect patch in this model.
      const all=[...views.map(v=>({...framing,...v})),...features]
      const risk=check.stretch?.filter(s=>s.peak>8&&s.fractionAbove8>.001).sort((a,b)=>b.peak-a.peak)[0]
      if(risk){
        const {point,normal,width}=risk.worst
        // Fit the risky patch even on a twig near a tall crown. A view
        // sized to the whole specimen can miss a centimetre-wide stem.
        const span=Math.max(frame.span*.00125,Math.min(frame.span*.32,width*1.65))
        const eye=point.map((v,k)=>v+normal[k]*span)
        all.push({name:'texture-stretch',point,eye,width:span,requires:[risk.material],tolerance:span*.395,search:true})
      }
      for(const [index,shot] of all.entries()){
        const {entry,mask}=await make(shot)
        if(index<views.length){shots.push(entry);masks.push(mask)}
        else detail.push(entry)
      }
      await sheet(folder,shots,3,tile,'turn.jpg')
      await sheet(folder,detail,Math.min(detail.length,3),tile,'sections.jpg')
    }
    if(names.length>1){
      // Elevation can reveal a split trunk or a crown seen edge-on.
      // Compare in one world-space frame. Area alone can hide a hole.
      for(const j of [0,1,4,5]){
        if(!i){distance.push(shots[j]);continue}
        const {entry,mask}=await make({...framing,...views[j],name:'level-'+i+'-'+views[j].name})
        entry.silhouette=overlap(masks[j],mask)
        distance.push(entry)
      }
    }
  }
  if(distance.length)await sheet(folder,distance,4,tile,'distance.jpg')
  manifest.obscured=renders.filter(s=>s.hidden.length).map(s=>s.name)
  manifest.capture=stamp(manifest)
  save(join(folder,'capture.json'),manifest)
  console.log(id,manifest.renderer,manifest.capture,renders.length,'views',folder)
  return manifest
}
export async function review(products,site,ids,output,options={}){
  let lib=null
  if(options.built){
    const {descriptor,dir,registry}=options.built
    lib={descriptor,kit:dir,registry,models:library(dir,'library')}
  }else if(options.recipe){
    const kit=await catalog(products,json(resolve(options.recipe)))
    lib={descriptor:{kit:kit.key},kit:kit.dir,registry:kit.registry,models:library(kit.dir,'library')}
  }else if(!options.glb)lib=read(products,site)
  const reports=[]
  await inStudio(products,options.size||864,async session=>{
    for(const id of ids)reports.push(await record(session,lib,id,output,options))
  })
  const blocked=reports.flatMap(r=>r.obscured.map(shot=>r.id+'/'+shot))
  assert(!blocked.length,'Unreviewed views, inspect and reframe '+blocked.join(', '))
  return reports
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [products,site,assets,dest,opts]=process.argv.slice(2)
  if(products==='--glb'){
    const id=basename(site,'.glb').replace(/[^a-zA-Z0-9_-]/g,'-')
    await review(resolve(assets),null,[id],resolve(assets),{glb:resolve(site),sections:dest?json(dest):undefined})
  }else{
    if(!dest)throw Error('Usage: review.mjs <products> <site> <prototype,...> <out> [options-json] or --glb <file.glb> <out> [sections.json]')
    await review(resolve(products),site,assets.split(','),resolve(dest),JSON.parse(opts||'{}'))
  }
}
