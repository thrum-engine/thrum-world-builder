// The camera observes a finished build. No shot, input replay or lighting
// choice feeds back into the world's terrain, ecology or asset selection.
import assert from 'node:assert/strict'
import {clamp} from './math.mjs'
import {bedding,chartBeds} from './fracture.mjs'
import {daylight} from './daylight.mjs'
import {referenceFor} from './foliage-detail.mjs'
const rad=Math.PI/180
function opening(shot,i,n,returnToStart){
  const [x,y,z]=shot.eye,[a,b,c]=shot.at
  const u=n>1?i/(n-1):.5
  const scan=returnToStart?-(Math.sin(u*Math.PI)**2):Math.sin((u-.5)*Math.PI)
  const yaw=Math.atan2(a-x,z-c)+rad*scan*6.4
  const pitch=Math.atan2(b-y,Math.hypot(a-x,c-z))-rad*1.65*(returnToStart?-scan:1-scan)
  const at=[x+Math.sin(yaw)*Math.cos(pitch),y+Math.sin(pitch),z-Math.cos(yaw)*Math.cos(pitch)]
  return {...shot,at}
}
export function shooting(probe,scene,mode,options={},flags={},landmarks=[]){
  const {world}=scene
  const a=structuredClone(probe)
  const replay=referenceFor(process.env.THRUM_ROOT)
  if(replay)a.foliageReplay=replay
  if(a.crowns){
    const blend=options.crownBlend??(replay ? .15:0)
    assert(!blend||replay,'Crown blending requires a Thrum checkout with radial foliage')
    a.crowns.blend=blend
  }
  if(options.lightSetting)a.lightSetting=options.lightSetting
  if(options.opening){
    const {shore,yaw,pitch,fov}=options.opening
    const base=shore?landmarks.find(v=>v.name===shore):a.shots.find(v=>v.name===options.opening.name)
    assert(base,'No safe opening at '+(shore??options.opening.name)+'. Inspect the current game landmarks.')
    const {eye:[x,y,z]}=base
    const view=structuredClone(base)
    if(yaw!=null||pitch!=null){
      assert(Number.isFinite(yaw)&&Number.isFinite(pitch)&&Math.abs(pitch)<89)
      const u=rad*yaw,v=rad*pitch
      view.at=[x+Math.sin(u)*Math.cos(v),y+Math.sin(v),z-Math.cos(u)*Math.cos(v)]
    }
    if(fov!=null){assert(fov>12&&fov<130);view.fov=fov}
    a.shots=[view,...a.shots.filter(v=>v.name!==view.name)]
  }
  const [wx,wz]=world.grid.origin
  const [x,,z]=a.shots[0].eye
  const weather={coverage:.67,kind:.2,haze:11700,amount:.58,mist:.74,seed:1741,
    centre:[clamp(x-55,wx,wx+world.grid.width),clamp(z-84,wz,wz+world.grid.length)],
    radius:[109,82],density:.000102,drift:[1.03,.44],lean:true,half_res:true,
    economy:false,pitch:5270,base:890,depth_scale:.59}
  const ground=a.weatherGround
  delete a.weatherGround
  // Economy is a device override. Its presence alone must not opt old
  // dry scenes into a new atmospheric pass.
  const dry=!a.water&&ground&&Object.keys(options.weather??{}).some(k=>k!=='economy')
  a.weather=(a.water||dry)&&options.weather!==false?{...weather,...options.weather}:null
  if(a.weather){
    if(dry)a.weather.ground=ground
    else delete a.weather.ground
  }
  a.exposure=options.exposure??-.15
  a.sun=options.sun??a.sun
  if(a.water)Object.assign(a.water,{wind:1.04,fetch:58,mirror:.16,reach:192,bands:[.084,.163],lean:true,scene_mirror:false},options.river)
  if(flags['no-flow-bands']){
    assert(a.water,'A flow-band control needs a river')
    a.water.bands=[0,0]
  }
  if(a.water){
    assert(a.water.mirror>=.001&&a.water.mirror<=.2,'Thrum mirror limit must be in [0.001, 0.2]')
    assert(a.water.reach>=1&&a.water.reach<=256,'Thrum reflection reach must be in [1, 256] metres')
  }
  a.grove={construction:!!a.construction,snowline:scene.hinterland?.snowline,packed:!!a.fineSoil,indexed:true,detail:true,stage:a.water?[world.river.datum??0,world.river.fall]:null,breeze:[1.24,.49],gust:.28,...options.vegetation}
  const frame=bedding(scene.strata)
  if(a.uplands){
    // The survey chart and the upright grain must agree on the exact
    // bedding plane. If no chart beds exist use the geology of the scene.
    const {strike=18,dip=19,spacing=8.4,fracture=0}=scene.strata??{}
    const beds=world.transects?.beds||a.uplands.bands?chartBeds(world):{strike,dip,interval:spacing,above:0}
    const angle=beds.strike*rad
    a.grove.uplands={frame:[Math.cos(angle),Math.sin(angle),Math.tan(beds.dip*rad),beds.interval],
      above:beds.above,bands:a.uplands.bands,fracture}
    delete a.grove.bedding
    delete a.uplands
  }else if(frame)a.grove.bedding=frame
  if(flags['still-air'])Object.assign(a.grove,{breeze:[0,0],gust:0})
  assert(Array.isArray(a.grove.breeze)&&a.grove.breeze.length===2&&a.grove.breeze.every(Number.isFinite)&&
    Number.isFinite(a.grove.gust)&&a.grove.gust>=0&&a.grove.gust<=.9,'Specify horizontal wind in m/s and gust from 0 to 0.9')
  if(options.look){
    const {contrast=1,saturation=1,roll=0,shadow=[1,1,1],mid=[1,1,1],sunlit=[1,1,1]}=options.look
    const inRange=(x,a,b)=>Number.isFinite(x)&&x>=a&&x<=b
    const tint=v=>Array.isArray(v)&&v.length===3&&v.every(x=>inRange(x,.25,2))
    assert(typeof options.look==='object'&&!Array.isArray(options.look)&&
      inRange(contrast,.6,1.5)&&inRange(saturation,0,2)&&inRange(roll,0,1)&&tint(shadow)&&tint(mid)&&tint(sunlit),
      'Invalid photographic look')
    const neutral=contrast===1&&saturation===1&&roll===0&&[...shadow,...mid,...sunlit].every(v=>v===1)
    if(!neutral)a.look={contrast,saturation,roll,shadow,mid,sunlit}
  }
  daylight(a,options.daylight)
  // The game can isolate the light cast by fitted sources without
  // changing their glow, the camera, or any of the explicit world lights.
  if(options.propLights!==undefined){
    assert(typeof options.propLights==='boolean','propLights must be true or false')
    if(!options.propLights)delete a.lights
  }
  if(options.lights){
    const vector=v=>Array.isArray(v)&&v.length===3&&v.every(Number.isFinite)
    assert(Array.isArray(options.lights)&&options.lights.every(({position,radius,candela})=>
      vector(position)&&vector(candela)&&candela.every(c=>c>=0&&c<=10000)&&Number.isFinite(radius)&&radius>0&&radius<=128),
    'Local lights use world position in metres, radius (0,128] m and RGB candela [0,10000]')
    a.lights=[...a.lights??[],...options.lights]
  }
  a.temporal=options.temporal??'taau'
  if(flags.extent)assert(mode==='stills','Choose a still to override the capture extent')
  a.extent=flags.extent??options.extent??a.extent
  assert(a.extent.length===2&&a.extent.every(n=>Number.isInteger(n)&&n>=240&&n<=4096),'Invalid native extent')
  assert(a.sun.length===2&&a.sun.every(Number.isFinite)&&Number.isFinite(a.exposure))
  a.settle=15
  a.interval=7
  if(mode==='film'){
    const frames=(flags.duration??20)*30
    assert(frames>=120&&frames<=3600,'Capture 4–120 seconds')
    const hold=Math.min(120,Math.floor(frames*.25)),start=a.shots[0]
    a.interval=1
    a.shots=Array.from({length:frames},(_,i)=>i<hold?opening(start,i,hold,!!options.visit):{...start,follow:true})
  }else if(mode==='measure'||mode==='pace'){
    const count=flags.benchmark??480
    assert(Number.isInteger(count)&&count>=1&&count<=6000)
    a.shots=Array.from({length:count},()=>a.shots[0])
  }
  return a
}

// Apply a game-owned change in lighting without modifying content, camera,
// input or the device budget. Re-evaluate the solar horizon on every setup.
export function lightSetting(settings,key){
  if(key==null)return settings
  const options=settings.lighting??{}
  assert(typeof key==='string'&&Object.hasOwn(options,key),'Unknown lighting. Available: '+Object.keys(options).join(', '))
  const out={...settings,lightSetting:key}
  const choice=options[key]
  assert(choice&&typeof choice==='object'&&!Array.isArray(choice),'Expected a lighting object')
  for(const [k,v] of Object.entries(choice)){
    assert(['sun','exposure','weather','look','lights','propLights','daylight'].includes(k),'Lighting cannot change '+k)
    out[k]=['weather','look'].includes(k)&&v&&typeof v==='object'&&!Array.isArray(v)
      ?{...settings[k],...v}:v
  }
  assert(Array.isArray(out.sun)&&out.sun.length===2&&out.sun.every(Number.isFinite)&&Math.abs(out.sun[1])<=90,
    'Use a sun bearing and elevation in degrees')
  return out
}

// The art direction and the play area are shared. Detail, scaling and
// rendering cost are an explicit policy of the target device.
export function deviceSettings(settings,device){
  assert(['browser','metal'].includes(device))
  const profile=settings[device]??{}
  if(profile.crownBlend!==undefined)settings={...settings,crownBlend:profile.crownBlend}
  // Quality favours a clean water contact. Keep authored river choices
  // and explicit low-cost profiles in control on either device.
  if(profile.detail==='quality'&&!profile.economy&&settings.river?.lean==null)
    settings={...settings,river:{...settings.river,lean:false}}
  if(profile.economy==null)return settings
  assert(typeof profile.economy==='boolean','Choose true or false for device economy')
  const economy=profile.economy
  const out={...settings,river:{...settings.river,economy}}
  if(settings.weather!==false)out.weather={...settings.weather,economy}
  return out
}
