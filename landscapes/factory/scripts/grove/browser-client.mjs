// Runtime driver for the Thrum browser game. No editor or UI is required.
// A playtest drives the same frame and input paths with an explicit clock.
import {connect} from './world.js'
const canvas=document.querySelector('canvas'),params=new URL(location.href).searchParams
const testing=params.get('capture')
const now=()=>performance.now()
const sampled=draw=>draw.drawResidency?.textures==null?null:draw.drawResidency.textures+(draw.impostorBytes??0)
const raf=()=>new Promise(resolve=>requestAnimationFrame(resolve))
async function boot(){
  const {page,advance,status,startup,shots,config}=await connect(canvas,{
    tour:testing==='measure'||testing==='film',log:(...args)=>console.info(...args)
  })
  document.title=config.title+' · Thrum WebGPU'
  if(!testing){
    page.start(false)
    const held=new Set()
    const keyboard=e=>{
      if(page.key(e.code,e.type==='keydown')){
        e.preventDefault()
        if(e.type==='keydown')held.add(e.code);else held.delete(e.code)
      }
    }
    addEventListener('keydown',keyboard);addEventListener('keyup',keyboard)
    addEventListener('blur',()=>{for(const key of held)page.key(key,false);held.clear()})
    canvas.addEventListener('click',()=>canvas.requestPointerLock()?.catch(console.warn))
    addEventListener('mousemove',e=>{if(document.pointerLockElement===canvas)page.look(e.movementX,e.movementY)})
    let previous=await raf(),clock=0
    while(true){
      const time=await raf()
      if(document.hidden){previous=time;continue}
      const elapsed=Math.min(250,time-previous)
      previous=time
      clock+=elapsed
      if(page.drain())page.frame(clock)
    }
  }
  // Geometry changes can take a different number of uploads. Equal scene
  // times alone then compare different temporal samples. Align reviews
  // before their first tick. Neither play nor timing runs pay this cost.
  if(testing==='inspect'&&shots.some(s=>s.name.startsWith('review-'))){
    const first=status().draw.submitted
    const to=64*Math.max(1,Math.ceil(first/64))
    let i=first,attempts=0
    while(i<to){
      if(++attempts>256)throw Error('Could not synchronise the browser review')
      await advance(0)
      i=status().draw.submitted
    }
    const s=status()
    if(i!==to||s.elapsed!==0)throw Error('Review advanced the game clock')
    startup.alignment={first,to,attempts}
  }
  let clock=0,captureId=0
  async function step(){
    clock+=1000/30
    await advance(clock)
  }
  async function capture(){
    const id=++captureId
    page.begin_capture(id)
    try{
      await step()
      const start=now()
      for(;;){
        const pixels=page.read_pixels()
        if(pixels){
          if(pixels.length!==canvas.width*canvas.height*4)throw Error('Unexpected image extent')
          const blob=await new Promise((ok,fail)=>{
            const target=new OffscreenCanvas(canvas.width,canvas.height)
            target.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(pixels.buffer,pixels.byteOffset,pixels.byteLength),canvas.width,canvas.height),0,0)
            target.convertToBlob({type:'image/png'}).then(ok,fail)
          })
          const image=await new Promise((ok,fail)=>{
            const f=new FileReader()
            f.onload=()=>ok(f.result.split(',')[1]);f.onerror=fail;f.readAsDataURL(blob)
          })
          return {image,status:status(),clock}
        }
        if(now()-start>60000)throw Error('Submitted pixels missing '+page.status())
        await raf()
      }
    }finally{page.end_capture()}
  }
  const travel=async (count,fast=true)=>{
    page.start(fast)
    page.begin_trace()
    const rows=[]
    let last=await raf()
    const epoch=last-clock
    for(let i=0;i<count;i++){
      const t=await raf()
      const before=now(),ready=page.drain()
      clock=t-epoch
      if(ready)page.frame(clock)
      const elapsed=now()-before
      const s=status()
      rows.push({delta:t-last,cpuMs:elapsed,ready,clock,foot:s.player.foot,cover:s.cover,metres:s.player.travelM,
        quality:s.quality,eye:s.eye,at:s.at,fov:s.fov,grounded:s.player.grounded,blocked:s.player.blocked,
        ticks:s.player.ticks,presented:s.presented,details:s.draw.detailBytes,draws:s.draw.drawsFoliage,
        capacity:s.wasmCapacity,attempts:s.callbacks,geometry:s.draw.geometryBytes,triangles:s.draw.trianglesFoliage,
        textures:sampled(s.draw),upload:s.draw.lastCopy+(s.cover?s.cover.current+48:0),flow:s.water?.flow})
      last=t
    }
    const final=status()
    const physics=JSON.parse(page.end_trace())
    const checkpoints=JSON.parse(page.arrivals())
    return {rows,final,physics,checkpoints,pace:fast?'sprint':'walk'}
  }
  return {startup,record:async (begin=false)=>{
    if(begin)page.start(false)
    return capture()
  },fov:shots[0].fov,shots:shots.map(s=>s.name),status,travel,capture,async view(index,n){
      page.set_view(index)
      for(let j=0;j<n;j++)await step()
      return capture()
    },async manual(keys,n){
      page.start(false)
      for(const key of keys)if(!page.key(key,true))throw Error(key)
      for(let j=0;j<n;j++)await step()
      for(const key of keys)page.key(key,false)
      return capture()
    }}
}
globalThis.valley=boot().catch(error=>{
  console.error(error?.stack||String(error))
  if(!testing)document.body.textContent=String(error)
  throw error
})

