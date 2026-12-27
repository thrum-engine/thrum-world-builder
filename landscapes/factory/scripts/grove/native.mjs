// Godot delivery harness. Rendering proof runs without fixed FPS or movie
// output. The replay uses deterministic stepping for a separate visual trace.
import {join,resolve} from 'node:path'
import {spawnSync} from 'node:child_process'
import {mkdirSync,writeFileSync,mkdtempSync,existsSync,statfsSync,readFileSync,unlinkSync} from 'node:fs'
import assert from 'node:assert/strict'
import {encode} from './film.mjs'
import {json,save,verify,fileHash} from './files.mjs'
import {doctor} from './project.mjs'
import {checkArrivals} from './visit.mjs'

const modes=['physics','stills','film','measure','play','revisit','race','drive','lap']
export function timed(cmd,args){
  if(process.platform==='darwin')return ['/usr/bin/time',['-l',cmd,...args]]
  if(process.platform==='linux'&&existsSync('/usr/bin/time'))return ['/usr/bin/time',['-v',cmd,...args]]
  return [cmd,args]
}
export function parseRSS(stderr){
  const mac=stderr.match(/(\d+)\s+maximum resident set size/)
  if(mac)return Number(mac[1])
  const linux=stderr.match(/Maximum resident set size \(kbytes\):\s+(\d+)/)
  return linux?Number(linux[1])*1024:null
}
export function footprint(stderr){
  const mac=stderr.match(/(\d+)\s+peak memory footprint/)
  return {maxResidentSetBytes:parseRSS(stderr),peakMemoryFootprintBytes:mac?Number(mac[1]):null}
}
export function resident(root,id,base){
  const delivered=join(base,'godot')
  const receipt=json(join(delivered,id+'.json'))
  assert.match(receipt.directory,new RegExp('^'+id+'-[0-9a-f]{20}$'))
  const dir=join(delivered,receipt.directory),report=verify(dir)
  assert.deepEqual(json(join(base,'products',id+'.json')),report.descriptor,'World has changed, deliver the latest build')
  assert.equal(report.entry,receipt.entry)
  return {dir,report}
}
// Save first, compress after the game releases its GPU memory. Preserve
// a raw frame on failure. Only fresh files in this unique run can be removed.
export async function developFrames(out,frames,width=1280,height=720){
  const sharp=(await import('sharp')).default
  for(let i=0;i<frames;i++){
    const path=join(out,String(i).padStart(5,'0')),file=path+'.pixels'
    const bytes=readFileSync(file),channels=bytes.length/(width*height)
    assert(channels===3||channels===4,'Incomplete image readback at '+i)
    const result=await sharp(bytes,{raw:{width,height,channels}})
      .png({compressionLevel:1}).toFile(path+'.png')
    assert(result.width===width&&result.height===height)
    unlinkSync(file)
  }
}
export async function native(root,id,base,mode,extra={}){
  assert(modes.includes(mode),'Choose '+modes.join(', '))
  const {dir,report}=resident(root,id,base)
  const editor=doctor(root).tools.godot
  assert(editor,'Set GODOT_BIN to a Godot 4 executable')
  let course
  if(['drive','race','lap'].includes(mode)){
    const file=join(dir,'grove',id,'course.grove')
    assert(existsSync(file),'Choose a delivered world with a course')
    course=json(file)
    if(mode==='lap')assert(course.seconds>=4.5&&course.seconds<=120,'Record a lap between 4.5 and 120 s')
  }
  if(mode==='play'||mode==='race'){
    const proc=spawnSync(editor,['--path',dir,...(mode==='race'?['--','--race']:[])],{stdio:'inherit'})
    if(proc.error)throw proc.error
    assert.equal(proc.status,0)
    return {dir}
  }
  const folder=join(base,'native',id+'-'+report.key)
  mkdirSync(folder,{recursive:true})
  const out=mkdtempSync(join(folder,mode+'-'))
  const headless=mode==='physics'||mode==='drive'
  const directed=mode==='physics'&&extra.settings!=null
  if(directed)assert(!extra.roam,'Use a settings file for a directed walk or omit it to test the default roam')
  const seconds=mode==='film'?(extra.duration??24):mode==='lap'?Math.max(8,Math.ceil(course.seconds)+2):0
  if(mode==='film')assert(seconds>=8&&seconds<=120,'Film a visit of 8 to 120 seconds')
  const flags=({drive:'--drive',lap:'--lap',revisit:'--revisit',physics:'--test',film:'--movie',stills:'--capture',measure:'--measure'})[mode]
  const args=['--path',dir,'--audio-driver','Dummy','--quit-after',mode==='measure'?'17000':mode==='drive'?String(Math.ceil(1500+course.seconds*75)):seconds?String(1800+seconds*60):directed?'8400':'2200']
  if(headless)args.push('--headless')
  else args.push('--rendering-method','forward_plus','--disable-vsync','--resolution','1280x720')
  if(mode!=='measure')args.push('--fixed-fps','60')
  if(process.platform==='darwin'&&!headless)args.push('--rendering-driver','metal')
  let tour
  if(mode==='film'||mode==='measure'||directed){
    const settings=extra.settings?resolve(extra.settings):join(root,'world',id+'.godot.json')
    const {planVisit}=await import('./views.mjs')
    tour=!extra.roam&&(extra.settings||existsSync(settings))?await planVisit(base,id,settings,{physics:directed}):{}
    save(join(out,'visit.json'),{...tour,seconds,...(directed?{walk:!!extra.walk,...(extra.map?{map:true}:{})}:{})})
  }
  if(mode==='revisit'){
    assert(extra.settings,'Specify --settings FILE with a relative motion path and frames to revisit')
    const {reviewViews}=await import('./views.mjs')
    save(join(out,'views.json'),reviewViews(resolve(extra.settings),id))
  }
  args.push('--',flags,out)
  if(mode==='film'||mode==='lap'){
    const {bavail,bsize}=statfsSync(out)
    // Keep a minimum 2 GiB free even during a long lossless take.
    if(bavail*bsize>seconds*30*1280*720*4.2+2**31)args.splice(args.length-1,0,'--raw-frames')
  }
  const [cmd,argv]=mode==='measure'?timed(editor,args):[editor,args]
  const result=spawnSync(cmd,argv,{encoding:'utf8',timeout:seconds?Math.max(600000,seconds*24000):600000,maxBuffer:16000000})
  const log=(result.stdout||'')+'\n'+(result.stderr||'')
  writeFileSync(join(out,'run.log'),log)
  if(result.error)throw result.error
  if(result.status!==0||/(^|\n)\s*(SCRIPT ERROR|ERROR|SHADER ERROR):/.test(log))throw Error('Godot failed. Inspect '+join(out,'run.log')+'\n'+log.slice(0,800))
  const file=join(out,mode==='revisit'?'revisit.json':mode==='drive'?'drive.json':seconds?'motion.json':id+(mode==='measure'?'-measure.json':'-test.json'))
  const receipt=json(file)
  assert.equal(receipt.world,id)
  if(receipt.descriptor)assert.deepEqual(receipt.descriptor,report.descriptor)
  assert(!receipt.failures?.length,'See failures in '+file)
  if(tour?.checkpoints){
    const end=directed?receipt:mode==='measure'?{knots:receipt.routePoints,leg:receipt.finalLeg,ticks:receipt.ticks}:
      {knots:receipt.pathSamples,leg:receipt.destinationIndex,ticks:receipt.frames*2}
    checkArrivals(receipt.checkpoints,end,{planned:tour.checkpoints,partial:mode==='film'&&receipt.arrivalTick<0})
  }
  let summary
  if(mode==='measure'){
    const {rows,columns,...counters}=receipt
    assert(rows.length===receipt.frames&&receipt.viewport[0]===1280&&receipt.viewport[1]===720)
    const frames=rows.map(r=>r[columns.indexOf('frameUs')]).sort((a,b)=>a-b)
    const timing={p99:frames[Math.floor(.99*frames.length)],above16ms67:frames.filter(t=>t>1e6/60).length,above33ms33:frames.filter(t=>t>1e6/30).length}
    summary={...counters,frameUs:timing,...footprint(result.stderr)}
  }else if(directed&&extra.map){
    const {mapVisit,godotFloor}=await import('./visit-map.mjs')
    const ground=await godotFloor(join(base,'products'),id)
    summary={...receipt,...await mapVisit(out,receipt,ground,{title:ground.title,engine:'Godot',walk:extra.walk})}
  }else if(course){
    assert(receipt.visits>0&&receipt.contacts===0&&receipt.flights.length===course.drops.length)
    assert(receipt.travelM>=course.length&&Math.abs(receipt.clockSeconds-course.seconds)<Math.max(.5,.034*course.seconds))
    if(mode==='lap'){
      if(receipt.imageStorage==='raw')await developFrames(out,receipt.frames)
      const result=await encode(out,join(out,'video'),extra.title)
      summary={movie:join('video',id+'.mp4'),...result}
    }else summary=receipt
  }else if(mode==='revisit'){
    const request=json(join(out,'views.json'))
    assert.equal(receipt.captures.length,request.views.length)
    summary=receipt.captures.map(v=>({...v,sha256:fileHash(join(out,v.file))}))
  }else if(mode==='film'){
    assert(receipt.continuous&&receipt.walkTicks>0&&receipt.floorTicks>.94*receipt.walkTicks,'Review ground contact in this take')
    assert(receipt.travelM>Math.min(18,Math.max(1,(seconds-5)*receipt.speed*.65)),'Recording stalled')
    assert(receipt.maxStalledTicks<45,'Actor stalled before the destination')
    assert.equal(receipt.frames,seconds*30)
    if(receipt.imageStorage==='raw')await developFrames(out,receipt.frames)
    const result=await encode(out,join(out,'video'),extra.title)
    summary={movie:join('video',id+'.mp4'),...result}
  }else summary=receipt
  save(join(out,'receipt.json'),{mode,delivery:report.key,hash:fileHash(file),summary})
  save(join(folder,mode+'.json'),{directory:out.split(/[\\/]/).at(-1)})
  return {id,out,mode,summary}
}
