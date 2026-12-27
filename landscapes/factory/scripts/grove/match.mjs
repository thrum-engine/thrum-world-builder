// A 1280 × 720 capture may have been reconstructed from a much smaller
// frame. Read the game's actual view and quality record for each picture.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {readdirSync} from 'node:fs'
import {isDeepStrictEqual as same} from 'node:util'
import sharp from 'sharp'
import {fileHash,json,save,stamp,verify,publish,tools} from './files.mjs'

const read=(dir,name)=>json(join(dir,name+'.json'))
const lens=q=>[...q.eye,...q.at,q.fov]
const near=(a,b)=>a.length===7&&b.length===7&&a.every((v,i)=>Number.isFinite(v)&&Math.abs(v-b[i])<.0001)
const digits=/^\d{5}\.png$/

async function records(dir){
  const r=read(dir,'receipt'),browser=r.renderer==='Thrum / Chrome WebGPU'
  let setup,shots,world,revision,renderer,domain,formation
  if(browser){
    assert.equal(r.mode,'inspect')
    assert(!r.diagnostic&&!r.standalone,'Use local game captures with their original packages')
    assert.equal(r.issues.length,0,'Resolve browser capture issues before comparison')
    // Resolve from each session. The two builds can be in separate games.
    const folder=resolve(dir,'../../..','packages')
    assert(/^[a-f0-9]{20}$/.test(r.package))
    const found=readdirSync(folder).filter(n=>n.endsWith('-'+r.package))
    assert.equal(found.length,1,'Retain the original WebGPU package beside the sessions')
    const pkg=join(folder,found[0]),product=verify(pkg)
    setup=read(pkg,'scene')
    formation=product.formation
    assert.equal(product.packageId,r.package)
    assert.equal(product.webAssembly.revision,r.engine)
    world=product.id;renderer=r.renderer;revision=r.engine
    domain={version:r.version,adapter:r.adapter,profile:r.budget.profile}
    const {adaptive,percent}=product.config
    assert(typeof adaptive==='boolean'&&Number.isFinite(percent))
    shots=r.images.filter(im=>/^review-/.test(im.name)).map(im=>{
      const s=im.status,q=s.quality
      assert.equal(im.name,setup.shots[im.values[0]].name)
      assert(s.ready&&!s.refused&&!s.unavailable&&!s.draw?.failed)
      if(adaptive)assert(q&&q.scale&&Number.isInteger(q.tier),'Missing adaptive quality')
      const scale=adaptive?q.scale:percent+'%'
      return {file:im.file,hash:im.sha256,name:im.name,pose:lens(s),time:s.elapsed,submission:s.draw.submitted,
        extent:s.extent,scale,adaptive,tier:q?.tier??null,ready:s.cover}
    })
  }else{
    assert(r.mode==='stills'&&r.engine==='Thrum','Supply Thrum stills or WebGPU inspect sessions with --views')
    assert.equal(r.manifest,fileHash(join(dir,'scene.json')),'Changed native request')
    assert.equal(r.hash,fileHash(join(dir,'thrum.json')),'Changed native recording')
    setup=read(dir,'scene')
    formation=r.formation
    const s=read(dir,'thrum')
    assert(Number.isFinite(s.requestedPercent)&&s.requestedPercent===setup.capture.percent)
    renderer='Thrum / Metal offscreen';revision=r.consumer.revision;world=r.delivery.id
    domain={recipe:s.recipe,temporal:s.temporal}
    shots=s.shots.map((q,i)=>{
      const image=r.summary.images[i]
      assert(q.file===image.file&&q.name===image.name&&q.name===setup.shots[i].name)
      assert(!q.draw?.failed&&q.draw?.textureProfile)
      return {file:q.file,hash:image.hash,name:q.name,pose:lens(q),time:q.simulationUs/1e6,
        extent:s.extent,scale:s.requestedPercent+'%',adaptive:false,tier:null,profile:q.draw.textureProfile,ready:q.cover}
    })
  }
  assert(shots.length&&world&&revision&&setup.review?.world===world&&setup.review.frames.length===shots.length,'Capture both runs using --views')
  for(const s of shots){
    const path=join(dir,s.file)
    assert(digits.test(s.file)&&fileHash(path)===s.hash,'Changed view capture')
    assert(near(s.pose,s.pose)&&Number.isFinite(s.time),'Missing camera or time')
    if(s.ready)assert(s.ready.ready&&!s.ready.missing,'Wait for visible ground pages before capture')
    const {width,height}=await sharp(path).metadata()
    assert.deepEqual(s.extent,[width,height],'Capture dimensions changed')
    delete s.ready
  }
  const {sun,exposure,lightSetting,weather,look,temporal,grove}=setup
  const atmosphere={sun,exposure,lightSetting,weather,look,temporal}
  const wind={breeze:grove?.breeze,gust:grove?.gust}
  return {renderer,world,dir,revision,domain,atmosphere,wind,shots,formation}
}

// Keep the engine revision visible. Comparing a renderer change is a
// legitimate use of these pairs, just as comparing two game builds is.
export function pairViews(left,right){
  assert(left.shots.length>0&&right.shots.length===left.shots.length,'Use the same number of shots')
  assert.equal(left.world,right.world,'Use the same world')
  assert.equal(left.renderer,right.renderer,'Compare the same render path')
  const rows=left.shots.map((a,i)=>{
    const b=right.shots[i],reasons=[]
    if(a.name!==b.name||!near(a.pose,b.pose))reasons.push('camera')
    if(!(Math.abs(a.time-b.time)<.00001))reasons.push('clock')
    if(a.submission!==b.submission)reasons.push('sample')
    if(!same(left.atmosphere,right.atmosphere))reasons.push('lighting')
    if(!same(left.wind,right.wind))reasons.push('wind')
    if(!same(left.domain,right.domain)||a.profile!==b.profile)reasons.push('device')
    if(!same(a.extent,b.extent))reasons.push('canvas')
    if(!a.scale||!b.scale||a.scale!==b.scale)reasons.push('scale')
    if(a.tier!==b.tier)reasons.push('tier')
    // Equal quality on the last frame says nothing about the previous
    // frames in the temporal resolve. Use fixed resolution for signoff.
    if(a.adaptive||b.adaptive)reasons.push('adaptive')
    const view=q=>({file:q.file,hash:q.hash,scale:q.scale,tier:q.tier,submission:q.submission,time:q.time,pose:q.pose})
    return {i,name:a.name,extent:a.extent,left:view(a),right:view(b),reasons}
  })
  const matched=rows.filter(q=>!q.reasons.length).length,counts={}
  for(const q of rows)for(const reason of q.reasons)counts[reason]=(counts[reason]??0)+1
  const summary=run=>({dir:run.dir,revision:run.revision,device:run.domain,formation:run.formation})
  return {world:left.world,renderer:left.renderer,left:summary(left),right:summary(right),
    sameFormation:left.formation&&right.formation?same(left.formation,right.formation):undefined,
    sameEngine:left.revision===right.revision,total:rows.length,matched,rejected:rows.length-matched,counts,rows}
}

async function panels(report,out){
  const files={},w=704,h=396,gap=8,top=37,label=32
  const keep=report.rows.filter(q=>!q.reasons.length)
  const clean=x=>String(x).replace(/[^a-zA-Z0-9 %.,_()–/-]/g,'')
  const heading=(x,y,text,colour='#e9e9eb')=>'<text x="'+x+'" y="'+y+'" font-size="16" fill="'+colour+'">'+clean(text)+'</text>'
  for(let start=0;start<keep.length;start+=4){
    const group=keep.slice(start,start+4)
    const width=2*w+gap,height=top+(h+label)*group.length
    const layers=[]
    let text=heading(10,25,report.world+'  /  '+report.renderer,'#bdd6d3')
    for(const [side,key] of ['left','right'].entries()){
      const x=(w+gap)*side,source=report[key]
      text+=heading(x+w-195,25,(side?'B':'A')+'   Thrum '+source.revision.slice(0,10),'#aab6bd')
      for(const [i,row] of group.entries()){
        const y=top+(label+h)*i,view=row[key]
        text+=heading(x+10,y+22,row.name+'   /   '+view.scale+'   /   '+view.time.toFixed(3)+' s')
        const input=await sharp(join(source.dir,view.file)).resize(w,h,{fit:'contain',background:'#11181d'}).png().toBuffer()
        layers.push({input,top:y+label,left:x})
      }
    }
    const svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+width+'" height="'+height+'" font-family="Helvetica, sans-serif">'+text+'</svg>'
    const file='views-'+(1+start/4)+'.jpg'
    await sharp({create:{width,height,channels:3,background:'#11181d'}}).composite([{input:Buffer.from(svg)},...layers]).jpeg({quality:94,chromaSubsampling:'4:4:4'}).toFile(join(out,file))
    files[file]=fileHash(join(out,file))
  }
  save(join(out,'views.json'),report)
  files['views.json']=fileHash(join(out,'views.json'))
  return {files}
}
export async function match(a,b,base){
  const report=pairViews(await records(resolve(a)),await records(resolve(b)))
  if(!base)return report
  const dir=resolve(base,'view-match-'+stamp([report,fileHash(join(tools,'match.mjs'))]))
  const {files}=await publish(dir,out=>panels(report,out))
  const {rows,...brief}=report
  return {...brief,dir,files:Object.keys(files)}
}
