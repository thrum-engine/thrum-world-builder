// Compare the renderer's *live* device-page list on every submitted frame
// against the game-owned page index. Ground detail only. No inference about
// the residency of Thrum's independent terrain, geometry or texture caches.
import {join,basename} from 'node:path'
import {existsSync} from 'node:fs'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {fileHash,json,publish,stamp,tools,verify} from './files.mjs'
import {distribution} from './browser-timing.mjs'
import {movingWindow} from './window.mjs'

const key=p=>p.i+','+p.j
const round=n=>+n.toFixed(3)
const safe=t=>String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const peak=(arr,fn)=>arr.reduce((v,p)=>Math.max(v,fn(p)??0),0)
const inc=(m,k)=>m.set(k,1+(m.get(k)??0))

// Window observations live on the event loop, with rendering on a
// separate worker. Reject a gap or mixed observation even when that
// happens to name the same resident pages as its predecessor.
export function windowSamples(data){
  const rows=movingWindow(data)
  const seen=new Set(data.samples.filter(q=>q.presented).map(q=>q.submission))
  return rows.map((row,i)=>{
    const prior=rows[i-1]
    assert(seen.has(row.submission),'Unmatched surface submission')
    assert(!prior||prior.submission+1===row.submission,'Skipped surface submission')
    assert(row.cover?.eye?.length===3&&row.eye.every((n,j)=>Math.abs(n-row.cover.eye[j])<.0001),
      'Cover and rendered view differ')
    if(row.cover.sequence!=null)assert.equal(row.cover.sequence,row.submission+1,'Stale or future page list')
    return {frame:row.submission,cover:row.cover,metres:row.move.travelM,grounded:row.move.grounded,
      ms:prior?(row.presentUs-prior.presentUs)/1000:null}
  })
}
export function readRecording(dir){
  const receipt=json(join(dir,'receipt.json'))
  const surface=receipt.mode==='window'
  const name=surface?'window.json':existsSync(join(dir,'measure.json'))?'measure.json':'thrum.json'
  const path=join(dir,name)
  const data=json(path)
  const web=!!data.rows,film=!!data.shots
  const samples=[]
  if(surface){
    samples.push(...windowSamples(data))
  }else if(web){
    let prior
    for(const row of data.rows){
      if(prior&&prior.presented===row.presented)continue
      if(prior)assert(row.presented===prior.presented+1,'Skipped recording data')
      samples.push({frame:row.presented,eye:row.eye,cover:row.cover,metres:row.metres,grounded:row.grounded,
        ms:prior?row.clock-prior.clock:null,upload:row.upload})
      prior=row
    }
  }else if(film){
    for(const row of data.shots)if(row.player)
      samples.push({frame:row.frame,eye:row.eye,cover:row.cover,metres:row.player.travelM,grounded:row.player.grounded})
  }else{
    for(const row of data.samples)samples.push({frame:row.order,eye:row.eye,cover:row.cover,metres:row.move.travelM,
      grounded:row.move.grounded,ms:row.elapsedUs/1000,upload:row.draw.lastCopy+(row.cover?.current??0)+48})
  }
  const renderer=surface?'Thrum · Metal window'+(data.record?' · recording':''):web?'Thrum · Chrome WebGPU':film?'Thrum · Metal fixed capture':'Thrum · Metal offscreen'
  const world=data.world??receipt.delivery?.id
  const timing=surface?'Virtual display present callback':web?'Browser submission interval':film?null:'Offscreen completion interval'
  const feedback=surface?data.frames.at(-1).move:web?data.final.player:film?data.shots.at(-1).player:data.summary.finish
  const memory=web?{wasmCapacity:receipt.timing.peakWasmCapacity}:
    {peakProcessFootprint:receipt.peakMemoryFootprintBytes,
      ...(!film&&!surface?{maxDeviceReading:peak(data.samples,r=>r.residentDeviceBytes)}:{})}
  return {renderer,timing,world,web,samples,feedback,memory,layer:receipt.scatter,
    digest:fileHash(path),revision:web?receipt.engine:receipt.consumer.revision}
}

export function inspectSamples(samples,layer){
  assert(samples.length>1&&samples.every(r=>r.cover?.ready&&r.cover.cells),'Record a walk with scatter enabled')
  const {side,pages}=layer
  const entries=new Map(pages.map(p=>[key(p),p]))
  assert.equal(entries.size,pages.length)
  const admissions=new Map(),removals=new Map(),revisited=new Set()
  const arrivals=[],gaps=[],longFrames=[]
  const all=[],warm=[]
  let before=null,prev,measured=0
  for(const sample of samples){
    const {cover:c,frame,metres,ms}=sample
    const [x,,z]=c.eye
    const active=new Set(c.cells.map(pair=>pair.join(',')))
    assert.equal(c.error,null)
    assert.equal(c.active,active.size)
    assert.equal(c.loaded-c.evicted,c.active,'Unbalanced device page lifetime')
    assert(c.current<=262144,'Per-frame instance limit')
    assert(sample.grounded,'Loss of support in movement trace')
    let bytes=0,uploaded=0,arrived=0,departed=0
    for(const k of active){
      const p=entries.get(k)
      assert(p,'Unrecognised device page '+k)
      const n=p.counts.reduce((sum,v)=>sum+v,0)*28
      bytes+=n
      if(!before||!before.has(k)){
        if(admissions.has(k))revisited.add(k)
        inc(admissions,k)
        uploaded+=n;arrived++
      }
    }
    assert.equal(bytes,c.bytes,'Resident byte count disagrees with active set')
    if(before){
      for(const k of before)if(!active.has(k)){inc(removals,k);departed++}
      assert.equal(uploaded,c.current,'Unexpected per-frame upload')
      assert.equal(c.loaded-prev.loaded,arrived)
      assert.equal(c.evicted-prev.evicted,departed)
      if(arrived||departed)arrivals.push({frame,metres:round(metres),arrived,departed,uploaded})
      if(Number.isFinite(ms)){
        assert(ms>=0)
        all.push(ms)
        if(arrived)warm.push(ms)
        if(ms>50.2)longFrames.push({frame,ms:round(ms),metres:round(metres),arrived})
      }
    }
    // A conservative guard, also sensitive to fully off-camera cells.
    // Play can turn in place without waiting for another file.
    for(const p of pages){
      const dx=Math.max(0,Math.abs((p.i+.5)*side-x)-side*.5)
      const dz=Math.max(0,Math.abs((p.j+.5)*side-z)-side*.5)
      if(dx*dx+dz*dz>11.45**2)continue
      measured++
      if(!active.has(key(p)))gaps.push({frame,metres:round(metres),cell:key(p)})
    }
    before=active;prev=c
  }
  // Native receipts use zero-based floor(n*p), including the first
  // completed frame. Browser receipts use the intervals between callbacks.
  if(Number.isFinite(samples[0].ms))all.unshift(samples[0].ms)
  const intervals=distribution(all)
  if(Number.isFinite(samples[0].ms)){
    const a=all.slice().sort((x,y)=>x-y)
    for(const n of [50,95,99])intervals['p'+n]=a[Math.floor(n*a.length/100)]
  }
  const report={frames:samples.length,requiredChecks:measured,missing:gaps.length,guardFrames:samples.filter(s=>s.cover.missing>0).length,
    totalPages:entries.size,uniquePages:admissions.size,repeatPages:revisited.size,
    admissions:prev.loaded,evictions:prev.evicted,returnLoads:prev.returns,peakActive:prev.peak,
    peakBytes:prev.peakBytes,peakUpload:prev.maxUpload,decodedBytes:prev.receivedBytes,
    boundTextures:prev.extraTextures,fixedBuffers:prev.fixedBuffers,
    maxDraws:peak(samples,s=>s.cover.draws),maxTriangles:peak(samples,s=>s.cover.triangles),
    travelM:round(samples.at(-1).metres),
    intervals,arrivalIntervals:distribution(warm),over50ms:longFrames.length,
    slowest:longFrames.sort((a,b)=>b.ms-a.ms).slice(0,8),gaps:gaps.slice(0,10),arrivals}
  return {report,admissions,removals}
}

async function drawChart(output,run,{report:s,admissions},layer){
  const {world,renderer,samples,timing}=run
  const {side,pages}=layer
  const base='#101d22',dim='#adc1c4',ink='#f1f5ea',accent='#86dcc2',gold='#ffd080'
  const out=[]
  const rect=(x,y,w,h,fill)=>out.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+fill+'"/>')
  const label=(x,y,size,content,fill=ink,weight=400,align='start')=>out.push('<text x="'+x+'" y="'+y+
    '" font-size="'+size+'" fill="'+fill+'" font-weight="'+weight+'" text-anchor="'+align+'">'+safe(content)+'</text>')
  const line=(points,stroke,width=2)=>out.push('<polyline points="'+points.map(row=>row.map(round).join(',')).join(' ')+
    '" fill="none" stroke="'+stroke+'" stroke-linecap="round" stroke-linejoin="round" stroke-width="'+width+'"/>')
  rect(0,0,1200,708,base)
  label(43,48,18,renderer,accent,600)
  const title=world==='river-bend'?'River Bend':world==='cinder'?'Cinder Reach':world
  label(43,97,35,title+'   /   Ground detail',ink,700)
  label(1156,49,17,s.frames.toLocaleString('en-US')+' recorded positions',dim,400,'end')
  label(1156,92,27,s.travelM.toFixed(1)+' m travelled',ink,600,'end')
  rect(42,120,1116,1,'#365057')
  const eyes=samples.map(p=>[p.cover.eye[0],p.cover.eye[2]])
  const axis=j=>{
    const coords=pages.map(p=>(j?p.j:p.i)*side),track=eyes.map(v=>v[j])
    const min=Math.min(...track,...coords),max=Math.max(...track,...coords.map(t=>t+side))
    return {min,max,span:max-min}
  }
  const x=axis(0),z=axis(1),factor=372/Math.max(x.span,z.span,1)
  const map=(a,b)=>[234+factor*(a-(x.min+x.max)/2),360+factor*(b-(z.min+z.max)/2)]
  label(44,158,17,'Section visits',dim,600)
  for(const p of pages){
    const n=admissions.get(key(p))??0
    const [u,v]=map(p.i*side,p.j*side)
    const w=side*factor
    rect(u+1,v+1,Math.max(1,w-2),Math.max(1,w-2),n>1?'#459f90':n?'#31575d':'#1c323b')
  }
  line(eyes.map(([x,z])=>map(x,z)),gold,2.7)
  const [u,v]=map(...eyes[0])
  out.push('<circle cx="'+u+'" cy="'+v+'" r="5" fill="#ffffff" stroke="'+base+'" stroke-width="2"/>')
  for(const [a,t,c] of [[43,'Loaded','#31575d'],[156,'Reloaded','#459f90'],[295,'Player',gold]]){
    rect(a,575,12,12,c);label(a+19,587,16,t,dim)
  }
  const l=480,width=675
  const xAt=i=>l+width*i/(samples.length-1)
  const end=samples.length-1
  const peak=Math.max(1,s.peakBytes)
  label(l,158,18,'Active placement buffers',dim,600)
  label(1155,158,18,Math.ceil(peak/1024)+' KiB peak',accent,600,'end')
  for(const y of [187,245,303])rect(l,y,width,1,'#2c444d')
  for(let i=1;i<=end;i++){
    const c=samples[i].cover
    if(c.current>0)rect(xAt(i)-.6,303-116*c.current/peak,1.5,116*c.current/peak,gold)
  }
  line(samples.map((q,i)=>[xAt(i),303-116*q.cover.bytes/peak]),accent,2.2)
  label(l,330,16,'Start',dim)
  label(l+width*.5,330,16,'Yellow marks new uploads',gold,400,'middle')
  label(1156,330,16,'End',dim,400,'end')
  if(timing){
    label(l,376,18,timing,dim,600)
    label(1155,376,17,'p50 '+s.intervals.p50.toFixed(1)+' ms    p95 '+s.intervals.p95.toFixed(1)+' ms',ink,600,'end')
    const top=Math.max(60,s.intervals.p99*1.35)
    const y=n=>498-101*Math.min(1,n/top)
    for(const n of [0,top*.5,top])rect(l,y(n),width,1,'#2c444d')
    for(let i=1;i<=end;i++){
      const n=samples[i].ms,c=samples[i].cover
      rect(xAt(i),y(n),Math.max(1,width/end),Math.max(1,498-y(n)),c.current>0?gold:n>top?'#f68f79':'#60a99f')
    }
    label(l,524,15,'Showing up to '+Math.ceil(top)+' ms. Peak '+s.intervals.max.toFixed(1)+' ms.',dim)
  }else label(l,408,19,'Fixed-timestep playback. Frame timings excluded.',dim)
  label(l,577,23,s.admissions+' loads   ·   '+s.evictions+' evictions   ·   '+s.returnLoads+' reloads',ink,600)
  rect(42,615,1116,1,'#365057')
  label(42,652,21,s.missing+' missing sections in '+s.requiredChecks.toLocaleString('en-US')+' checks',s.missing?'#f68f79':accent,700)
  label(42,682,16,'All directions within 11.45 m. The larger terrain and cooked forest remain resident.',dim)
  label(1156,652,18,'Thrum '+String(run.revision).slice(0,9),dim,400,'end')
  const svg='<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="708" font-family="Helvetica,Arial,sans-serif">'+out.join('')+'</svg>'
  await sharp(Buffer.from(svg)).png().toFile(join(output,'stream.png'))
}

export async function auditStreaming(dir,base){
  const run=readRecording(dir)
  const {samples,layer:meta,...facts}=run
  assert(/^[a-f0-9]{20}$/.test(meta?.version),'Use a recorded run and its scatter index')
  const product=verify(join(base,'scatter',meta.version))
  const {layer}=product
  for(const p of layer.pages)assert.equal(product.files[p.hash+'.bin'],p.hash,'Bad page binding')
  const result=inspectSamples(samples,layer)
  const id=stamp([fileHash(join(tools,'stream-audit.mjs')),meta,run.digest,run.revision])
  assert(/^[a-z][a-z0-9-]*$/.test(run.world))
  const path=join(base,'checks',run.world,'stream-'+id)
  const data=await publish(path,async out=>{
    await drawChart(out,run,result,layer)
    return {...facts,...result.report,source:basename(dir),catalogue:meta.version,bytes:product.bytes,
      files:{'stream.png':fileHash(join(out,'stream.png'))}}
  })
  return {path,renderer:data.renderer,checked:data.requiredChecks,missing:data.missing,peakBytes:data.peakBytes,
    arrivals:data.admissions,reloads:data.returnLoads,p95:data.intervals.p95}
}
