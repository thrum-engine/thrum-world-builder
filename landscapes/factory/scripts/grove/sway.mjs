// Locked-camera controls. Match engine, assets, placement, light, lens,
// render scale and clock. Subtract the time-varying image in still air
// before looking for displacement. This catches changes in shadows too.
import assert from 'node:assert/strict'
import {join,basename} from 'node:path'
import {readdirSync} from 'node:fs'
import sharp from 'sharp'
import {fileHash,json,publish,stamp,tools,verify} from './files.mjs'
const round=x=>Math.round(x*1e4)/1e4
const digits=/^\d{5}\.png$/
const lens=({eye,at,fov})=>({eye,at,fov})

export function sequence(base,dir,effect){
  const r=json(join(dir,'receipt.json'))
  const web=r.renderer==='Thrum / Chrome WebGPU'
  let settings,frames,identity
  if(web){
    const folder=join(base,'browser','packages')
    assert(/^[a-f0-9]{20}$/.test(r.package))
    const names=readdirSync(folder).filter(n=>n.endsWith('-'+r.package))
    assert.equal(names.length,1,'Retain the original browser package under --out')
    const pkg=join(folder,names[0]),product=verify(pkg)
    settings=json(join(pkg,'scene.json'))
    assert(!product.config.adaptive,'Use a fixed browser scale')
    identity={renderer:r.renderer,world:product.id,head:product.head,portable:product.portableHead,
      profile:r.budget.profile,revision:r.engine,config:product.config,
      binary:product.files['valley_bg.wasm'],plants:product.files['plants.bin']}
    frames=r.images.filter(im=>/^review-/.test(im.name)).map(im=>{
      const shot=settings.shots[im.values[0]]
      assert.equal(im.name,shot.name)
      return {...lens(shot),file:im.file,hash:im.sha256,time:im.status.elapsed,submission:im.status.draw.submitted,cover:im.status.cover}
    })
  }else{
    assert.equal(r.mode,'stills','Use native stills or browser inspect with --views')
    settings=json(join(dir,'scene.json'))
    const s=json(join(dir,'thrum.json'))
    identity={renderer:'Thrum / Metal offscreen',world:r.delivery.id,head:r.store,
      revision:r.consumer.revision,binary:r.consumer.binary,plants:r.plantBank,recipe:s.recipe}
    frames=s.shots.map((q,i)=>({...lens(q),file:q.file,hash:r.summary.images[i].hash,
      time:q.simulationUs/1e6,cover:q.cover}))
  }
  assert(settings.review?.world===identity.world&&settings.review.frames.length===frames.length,
    'Select repeated viewpoints with --views')
  assert(/^[a-z][a-z0-9-]*$/.test(identity.world))
  const {breeze,gust,...grove}=settings.grove
  const bands=settings.water?.bands
  const probe=settings.review.detailProbe
  if(effect==='detail'){
    assert(probe&&Array.isArray(probe.families)&&Number.isFinite(probe.ratio)&&probe.ratio>0,'Choose matching detailProbe views')
    // Round off only arithmetic noise from undoing the diagnostic scale.
    for(const d of settings.draws)if(d.bank&&d.band&&probe.families.includes(d.mesh.split('-')[1])){
      const [h,p,a,b]=d.band
      d.band=[h,p,+((a/probe.ratio).toFixed(9)),+((b/probe.ratio).toFixed(9))]
    }
    settings.review.detailProbe={families:probe.families}
  }else if(effect==='ripples'){
    assert(Array.isArray(bands)&&bands.length===2&&bands.every(v=>Number.isFinite(v)&&v>=0&&v<=2),'Expected two river gains')
    delete settings.water.bands
  }else settings.grove=grove
  for(const [i,q] of frames.entries()){
    assert(digits.test(q.file)&&fileHash(join(dir,q.file))===q.hash,'Missing or changed capture')
    if(q.cover?.ready){
      assert(!q.cover.missing,'Wait for visible ground pages before capture')
      if(q.cover.eye)assert(q.cover.eye.every((x,j)=>Math.abs(x-q.eye[j])<.001),'Rendered a different station')
    }
    assert(Number.isFinite(q.time)&&(!i||q.time>frames[i-1].time))
  }
  return {dir,frames,breeze,gust,bands,identity,probe,settings:stamp([settings])}
}
export function groups(run,quiet,effect='sway'){
  assert(effect==='sway'||effect==='ripples','Choose sway or ripples')
  assert.deepEqual(run.identity,quiet.identity,'Match engine, build and display options')
  assert.equal(run.settings,quiet.settings,'Keep all other scene and camera settings identical')
  if(effect==='ripples'){
    assert(run.bands?.some(v=>v>0)&&quiet.bands?.length===2&&quiet.bands.every(v=>v===0),
      'Give the normal river first and the --no-flow-bands control second')
    assert.deepEqual(run.breeze,quiet.breeze)
    assert.equal(run.gust,quiet.gust)
  }else assert(Math.hypot(...run.breeze)>0&&Math.hypot(...quiet.breeze)===0&&!(quiet.gust??0),
    'Give the breezy run first and the --still-air control second')
  assert.equal(run.frames.length,quiet.frames.length)
  const out=[]
  for(const [i,q] of run.frames.entries()){
    const b=quiet.frames[i]
    assert(Math.abs(q.time-b.time)<1e-5,'Keep simulation times fixed')
    const cam=lens(q)
    assert.deepEqual(cam,lens(b),'Camera mismatch')
    if(!i||JSON.stringify(cam)!==JSON.stringify(out.at(-1).camera))out.push({camera:cam,indices:[]})
    out.at(-1).indices.push(i)
  }
  assert(out.length&&out.every(g=>g.indices.length>=3),'Hold each lens for at least three frames')
  return out
}

export function evidence(pairs,threshold=12){
  const count=pairs[0][0].length
  assert(pairs.every(([a,b])=>a.length===count&&b.length===count))
  const pixels=Buffer.alloc(count)
  let changed=0,background=0,matched=0,power=0
  for(let i=0;i<count;i++){
    let lo=256,hi=-256,mn=256,mx=-1,gn=256,gx=-1
    for(const [a,b] of pairs){
      const v=a[i]-b[i]
      lo=Math.min(lo,v);hi=Math.max(hi,v)
      mn=Math.min(mn,b[i]);mx=Math.max(mx,b[i])
      gn=Math.min(gn,a[i]);gx=Math.max(gx,a[i])
    }
    const signal=hi-lo
    changed+=Number(gx-gn>=threshold)
    background+=Number(mx-mn>=threshold)
    matched+=Number(signal>=threshold)
    power+=signal*signal
    pixels[i]=Math.round(255*Math.sqrt(Math.min(1,Math.max(0,signal-4)/76)))
  }
  return {pixels,stats:{total:count,threshold,breeze:changed,still:background,response:matched,
    percent:round(100*matched/count),rms:round(Math.sqrt(power/count))}}
}
async function inspect(group,run,quiet){
  const paths=group.indices.map(i=>[run,quiet].map(s=>join(s.dir,s.frames[i].file)))
  const {width,height}=await sharp(paths[0][0]).metadata()
  const pairs=[]
  for(const row of paths){
    const pair=[]
    for(const file of row){
      const {data,info}=await sharp(file).greyscale().raw().toBuffer({resolveWithObject:true})
      assert(info.width===width&&info.height===height&&info.channels===1,'Inconsistent image size')
      pair.push(data)
    }
    pairs.push(pair)
  }
  const {pixels,stats}=evidence(pairs)
  return {stats,first:paths[0][0],image:sharp(pixels,{raw:{width,height,channels:1}})}
}

async function panel(out,run,quiet,stations,effect){
  const water=effect==='ripples',file=effect+'.png'
  const {world,renderer}=run.identity
  const w=540,h=304,dy=h+40
  const width=1140,height=130+dy*stations.length
  const title=world==='river-bend'?'River Bend':world==='cinder'?'Cinder Reach':world
  const text=(x,y,n,s,fill='#dceae8',weight=400)=>'<text x="'+x+'" y="'+y+'" font-size="'+n+'" fill="'+fill+'" font-weight="'+weight+'">'+s+'</text>'
  const labels=[text(24,36,22,title+'    /    '+renderer,'#9bdfcb',600),
    text(24,75,25,'Locked camera',undefined,600),text(576,75,25,water?'Response to river flow bands':'Response to foliage wind',undefined,600),
    text(24,height-20,16,water?'Right    Changes over time after removing the zero-gain control. Water level, currents and wind remain the same.':'Right    Changes over time after subtracting the still-air control. Includes moving shadows. Bright areas show a stronger response.','#aec2c5')]
  const items=[],results=[]
  for(const [i,g] of stations.entries()){
    const {stats,first,image}=await inspect(g,run,quiet)
    const {camera,indices}=g
    const frames=indices.map(k=>[run.frames[k].time,run.frames[k].hash,quiet.frames[k].hash])
    if(water){
      stats.normal=stats.breeze;stats.zeroGain=stats.still
      delete stats.breeze;delete stats.still
    }
    results.push({camera,frames,stats})
    const t=frames.at(-1)[0]-frames[0][0],top=94+i*dy
    const note='View '+(i+1)+'     '+indices.length+' frames    /    '+t.toFixed(2)+' s    /    '+camera.fov.toFixed(1)+'°'
    labels.push(text(24,top+h+22,16,note),text(576,top+h+22,16,stats.percent.toFixed(2)+'% of pixels with a range of at least '+stats.threshold+' grey levels','#9bdfcb'))
    for(const [k,plane] of [sharp(first),image].entries()){
      items.push({input:await plane.resize(w,h,{fit:'contain',background:'#0f171d'}).png().toBuffer(),top,left:k?576:24})
    }
  }
  const svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+width+'" height="'+height+'"><rect width="100%" height="100%" fill="#101b22"/><g font-family="Helvetica,DejaVu Sans,sans-serif">'+labels.join('')+'</g></svg>'
  await sharp(Buffer.from(svg)).composite(items).png().toFile(join(out,file))
  return results
}
export async function auditMotion(base,air,still,effect='sway'){
  const run=sequence(base,air,effect),quiet=sequence(base,still,effect)
  const stations=groups(run,quiet,effect),file=effect+'.png'
  const id=stamp([fileHash(join(tools,'sway.mjs')),effect,run.identity,run.settings,run.breeze,run.gust,run.bands,
    ...[run,quiet].map(s=>s.frames.map(({time,hash})=>[time,hash]))])
  const path=join(base,'checks',run.identity.world,effect+'-'+id)
  const product=await publish(path,async out=>{
    const results=await panel(out,run,quiet,stations,effect)
    const source=effect==='sway'?{air:basename(air)}:{river:basename(air),bands:run.bands}
    return {...run.identity,effect,...source,control:basename(still),breeze:run.breeze,gust:run.gust,
      method:effect==='ripples'?'Range of (8-bit greyscale image minus simultaneous zero flow-band gains). Can include reflection or secondary lighting changes.':
        'Range of (8-bit greyscale image minus simultaneous still air) at each pixel. This can include shadows and secondary lighting.',
      results,files:{[file]:fileHash(join(out,file))}}
  })
  return {path,renderer:product.renderer,percent:product.results.map(r=>r.stats.percent)}
}
// Retain the library entry point for callers comparing foliage.
export const auditWind=(base,air,still)=>auditMotion(base,air,still,'sway')

