// Public entry for games using Thrum WebGPU. Resolves every resource
// relative to this module, including the content store and streamed ground.
// No document selectors, host listeners, global clock or UI.
import init,{open_valley} from './valley.js'
const base=new URL('.',import.meta.url)
const now=()=>performance.now()
const sampled=draw=>draw.drawResidency?.textures==null?null:draw.drawResidency.textures+(draw.impostorBytes??0)
const raf=()=>new Promise(resolve=>requestAnimationFrame(resolve))
async function get(path,codec='arrayBuffer'){
  const r=await fetch(new URL(path,import.meta.url))
  if(!r.ok)throw Error(path+' returned '+r.status)
  return codec==='arrayBuffer'?new Uint8Array(await r.arrayBuffer()):r[codec]()
}
export async function connect(canvas,{tour=false,log=()=>{}}={}){
  const began=now()
  if(!navigator.gpu)throw Error('WebGPU unavailable in this browser')
  const adapter=await navigator.gpu.requestAdapter()
  if(!adapter||adapter.info?.isFallbackAdapter)throw Error('A hardware WebGPU adapter is required')
  const [config,scene,wasm]=await Promise.all([get('settings.json','json'),get('scene.json','json'),init()])
  const features=Array.from(adapter.features).sort()
  // The current Thrum canvas host uses its portable device recipe. An
  // adapter can offer formats the device never enables.
  const profile=config.portable?'RGBA8':features.includes('texture-compression-astc')?'ASTC4x4':
    features.includes('texture-compression-bc')?'BC7':'RGBA8'
  const {vendor,architecture,description}=adapter.info
  const environment={vendor,architecture,description,profile,features}
  log('Thrum browser',JSON.stringify(environment))
  ;[canvas.width,canvas.height]=scene.extent
  const [plants,water,walk,floor]=await Promise.all([
    get('plants.bin'),scene.water?get('water.bin'):new Uint8Array(0),get('walk.json'),get('floor.f32')
  ])
  const loading=now()
  const page=await open_valley(canvas,base.origin,base.href.slice(0,-1),JSON.stringify(scene),profile,config.upload-(config.scatter?.reserve??0),
    plants,water,walk,floor,tour)
  try{
  if(config.percent!==100)page.quality(config.percent)
  const prepared=now()
  const status=()=>({...JSON.parse(page.status()),wasmCapacity:wasm.memory.buffer.byteLength})
  const uploads=[]
  const advance=async (t=0)=>{
    const start=now()
    let progress=start
    while(!page.drain()){
      if(now()-progress>5000){progress=now();log('Waiting for slot '+page.status())}
      if(now()-start>120000)throw Error('No free WebGPU frame slot '+page.status())
      await raf()
    }
    const ready=page.frame(t)
    return ready
  }
  for(let i=0;;i++){
    if(i>1800||now()-prepared>210000)throw Error('Loading timed out '+page.status())
    const ready=await advance(0)
    const s=status()
    if(i===0||!(i%16)||ready)log('Upload '+JSON.stringify([i,s.presented,s.draw.lastCopy,s.draw.currentStageBytes,s.ready,s.draw.staged,s.draw.errors,s.draw.submitted]))
    if(i===72&&!uploads.some(p=>p.bytes>0)&&!ready)throw Error('No uploads after 72 callbacks. '+page.status())
    if(s.draw.errors.length)throw Error(s.draw.errors.at(-1))
    uploads.push({time:now()-prepared,frame:i,bytes:s.draw.lastCopy+(s.cover?s.cover.current+48:0),staging:s.draw.currentStageBytes,
      geometry:s.draw.geometryBytes,resident:sampled(s.draw),ready})
    if(ready)break
    await raf()
  }
  if(config.adaptive&&!page.adaptive())throw Error('This Thrum device did not admit adaptive quality')
  const startup={total:now()-began,init:loading-began,assets:prepared-loading,firstDraw:now()-prepared,
    first:status(),uploads,environment}
  return {page,advance,status,startup,shots:scene.shots,config}
  }catch(error){page.free();throw error}
}

// Your game owns the canvas, controller and animation loop. The clock
// starts at zero when the level is ready. Skipping a busy frame is normal.
export async function openWorld(canvas){
  const {page,status,startup,shots,config}=await connect(canvas)
  const ground=JSON.parse(page.ground())
  const {eye,at,fov}=shots[0]
  let disposed=false,previous=0
  const alive=()=>{if(disposed)throw Error('World already closed')}
  return {
    id:config.world,area:config.area,opening:{eye,at,fov},startup,
    ground:{
      ...ground,
      height(x,z){alive();return page.height(x,z)},
      waterDepth(x,z){alive();return page.water_depth(x,z)},
      support(x,z){alive();return page.support(x,z)},
      advance(foot,dx,dz){alive();return page.advance(foot[0],foot[1],foot[2],dx,dz)}
    },
    // The camera is independent of the ground, so a game can fly or swim.
    camera(eye,at,degrees=fov){
      alive()
      page.camera(eye[0],eye[1],eye[2],at[0],at[1],at[2],degrees)
    },
    frame(ms){
      alive()
      if(!Number.isFinite(ms)||ms<previous)throw Error('Use increasing elapsed milliseconds')
      previous=ms
      return page.drain()&&page.frame(ms)
    },
    status(){alive();return status()},
    close(){if(!disposed){disposed=true;page.free()}}
  }
}

