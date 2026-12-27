import test from 'node:test'
import assert from 'node:assert/strict'
import {deviceSettings,lightSetting,shooting} from './thrum-scene.mjs'
import {daylight} from './daylight.mjs'
import {weatherGround} from './exhibit.mjs'

const world={river:{fall:.02},grid:{origin:[-43,-256],width:113,length:398}}
const shot={eye:[7,3,8],at:[0,1.3,-1],name:'Main'}
const probe={water:{},shots:[shot],extent:[1280,720],sun:[241,24]}
test('switching off the light cast by props leaves manual world lights and camera untouched',()=>{
  const lamp={position:[0,1,2],candela:[60,30,7],radius:7}
  const glow={position:[0,2,0],candela:[1,3,6],radius:3}
  const initial={...probe,lights:[lamp]}
  const options={sun:probe.sun,lights:[glow],lighting:{control:{propLights:false}}}
  for(const device of ['browser','metal']){
    const render=key=>shooting(initial,{world},'stills',deviceSettings(lightSetting(options,key),device))
    const on=render(),off=render('control')
    assert.deepEqual(on.lights,[lamp,glow])
    assert.deepEqual(off.lights,[glow])
    assert.deepEqual(on.shots,off.shots)
    assert.deepEqual(initial.lights,[lamp])
  }
  assert.throws(()=>shooting(initial,{world},'stills',{propLights:'off'}),/propLights/)
})
test('a device can turn off crown blending without changing the common projection',()=>{
  const preset={crownBlend:.18,metal:{crownBlend:0},browser:{economy:true}}
  const recipe={...probe,crowns:{tables:{}}}
  const native=shooting(recipe,{world},'stills',deviceSettings(preset,'metal'))
  assert.equal(native.crowns.blend,0)
  assert.equal(deviceSettings(preset,'browser').crownBlend,.18)
  assert.equal(preset.crownBlend,.18)
  assert.deepEqual(recipe.crowns,{tables:{}})
})
test('a dry atmosphere follows the terrain at both targets without any water source',()=>{
  const grid={origin:[-7,2],width:9,length:13}
  const ground=weatherGround(grid,(x,z)=>3*x+z*.5)
  const initial={...probe,water:null,weatherGround:ground}
  const dry={world:{grid,river:{enabled:false}}}
  assert.deepEqual(ground.size,[6,8])
  assert.equal(ground.step,2)
  assert.deepEqual(ground.heights.slice(0,7),[-20,-14,-8,-2,4,7,-19])
  assert.equal(ground.heights.at(-1),13.5)
  const climate={weather:{coverage:.71,seed:7430},browser:{economy:true},metal:{economy:false}}
  for(const device of ['metal','browser']){
    const render=options=>shooting(initial,dry,'stills',deviceSettings(options,device))
    const a=render(climate)
    assert.deepEqual(a.weather.ground,ground)
    assert.equal(a.weather.economy,device==='browser')
    assert.equal(a.weather.seed,7430)
    assert.equal(a.water,null)
    assert.equal(a.grove.stage,null)
    assert(!Object.hasOwn(a,'weatherGround'))
    assert.equal(render({...climate,weather:false}).weather,null)
    assert.equal(render({...climate,weather:undefined}).weather,null)
  }
  assert.equal(initial.weatherGround,ground)
  const wet=shooting({...probe,weatherGround:ground},{world},'stills',{weather:{...climate.weather,ground}})
  assert(!Object.hasOwn(wet.weather,'ground'))
  assert(!Object.hasOwn(wet,'weatherGround'))
  assert(wet.water)
})
test('a dry weather grid covers the outer edges of large worlds within a bounded field',()=>{
  for(const [width,length] of [[2048,2048],[512,133],[23,294]]){
    const q=weatherGround({origin:[0,0],width,length},(x,z)=>x+z*.125)
    assert(q.size.every(n=>n<=129))
    assert.equal(q.size[0]*q.size[1],q.heights.length)
    assert(Math.abs(q.heights.at(-1)-(width+length*.125))<.00501)
  }
  assert.throws(()=>weatherGround(world.grid,()=>NaN),/finite terrain sample/)
})
const banks=[
  {affinity:'land',amount:.87,depth:12,softness:1.75,granularity:3,erosion:.72,centre:[3,-14]},
  {affinity:'water',amount:.76,depth:3,softness:1,granularity:4.7,erosion:.95},
  {amount:.66,depth:50,softness:22,granularity:28}
]
const settings={
  sun:[179,20],weather:{coverage:.71,depth_scale:.34,kind:.19,banks},
  river:{foam:1.5,bands:[.11,.22]},metal:{detail:'quality'},browser:{detail:'quality',economy:true},
  lighting:{grove:{daylight:{softMist:1,brokenSky:1,coolShade:.92}}},
}
test('a woodland light works with the active banks and a named grade, preserving game data and point of view',()=>{
  const original=structuredClone(settings)
  const setup=key=>shooting(probe,{world},'stills',deviceSettings(lightSetting(settings,key),'metal'))
  const a=setup(),b=setup('grove')
  assert.deepEqual(setup('grove'),b)
  assert.deepEqual(settings,original)
  for(const key of ['water','shots','sun','extent','grove','temporal'])assert.deepEqual(a[key],b[key])
  assert.equal(a.weather.depth_scale,.34)
  assert(b.weather.depth_scale>a.weather.depth_scale&&b.weather.coverage>a.weather.coverage)
  assert.deepEqual(b.weather.banks.map(b=>b.amount),banks.map(b=>b.amount))
  assert.deepEqual(b.weather.banks[0].centre,banks[0].centre)
  assert(b.weather.banks[0].softness>banks[0].softness)
  assert(b.weather.banks[0].erosion<b.weather.banks[1].erosion)
  assert.equal(b.weather.banks[1].softness,banks[1].softness)
  assert.deepEqual(b.weather.banks[2],banks[2])
  assert(!a.look&&b.look.shadow[2]>b.look.shadow[0])
  assert.deepEqual(b.look.sunlit,[1,1,1])
})
test('sky, shade and mist can be evaluated independently without replacing a storm, clear sky or disabled weather',()=>{
  for(const shape of [{depth_scale:.42,coverage:0},{depth_scale:.38,coverage:1},{depth_scale:1.8,coverage:.68}]){
    const original={weather:{...shape,kind:.16,banks}}
    const test=structuredClone(original)
    daylight(test,{brokenSky:1})
    assert.deepEqual(test,original)
    daylight(test,{coolShade:.5})
    assert.deepEqual(test.weather,original.weather)
  }
  for(const weather of [false,null,undefined]){
    const s={weather}
    daylight(s,{softMist:1,brokenSky:.78})
    assert.deepEqual(s,{weather})
  }
  for(const control of [{coolShade:2},{softMist:'1'},{brokenSky:-.1},{light:.5},false,[]])
    assert.throws(()=>daylight({},control))
})
test('High water is a default only on quality devices and still respects cost and explicit choices',()=>{
  const preset=(options,device)=>shooting(probe,{world},'stills',deviceSettings(options,device)).water
  const metal=preset(settings,'metal'),web=preset(settings,'browser')
  assert.equal(metal.lean,false)
  assert.equal(web.lean,true)
  assert.equal(preset({...settings,metal:{}},'metal').lean,true)
  assert.equal(preset({...settings,river:{...settings.river,lean:true}},'metal').lean,true)
  assert.equal(preset({...settings,river:{...settings.river,lean:false}},'browser').lean,false)
  assert.equal(settings.river.lean,undefined)
  assert.deepEqual(metal.bands,web.bands)
})

test('distant and walkable materials follow the terrain beds regardless of lens, exposure or backend',()=>{
  const strata={strike:90,dip:-45,spacing:9,fracture:1.2}
  const look=(device,profile)=>shooting(probe,{world,strata:profile},'stills',deviceSettings(settings,device)).grove.bedding
  const p=look('metal',strata)
  assert.deepEqual(p,look('browser',strata))
  assert(Math.abs(p[0])<1e-8&&p[1]===1&&Math.abs(p[2]+1)<1e-8&&p[3]===3.6)
  assert.equal(look('metal',undefined),undefined)
  assert.equal(look('browser',{...strata,fracture:0}),undefined)
  assert.throws(()=>look('browser',{...strata,dip:90}),/bedding/)
})

test('charted slopes inherit the actual survey beds and never double up the near joint shader',()=>{
  const strata={strike:56,dip:31,spacing:9.6,fracture:.86}
  const initial={...probe,uplands:{bands:.78}}
  const render=(device,beds)=>{
    const terrain={...world,transects:{beds}}
    return shooting(initial,{world:terrain,strata},'stills',deviceSettings(settings,device))
  }
  const beds={strike:90,dip:-45,above:3,interval:5.8}
  const shot=render('metal',beds),map=shot.grove.uplands
  assert.deepEqual(map,render('browser',beds).grove.uplands)
  assert.equal(shot.grove.bedding,undefined)
  assert.equal(shot.uplands,undefined)
  assert.deepEqual(initial.uplands,{bands:.78})
  const [c,s,d,m]=map.frame
  assert(Math.abs(c)<1e-8&&s===1&&Math.abs(d+1)<1e-8&&m===5.8)
  assert.deepEqual([map.bands,map.fracture,map.above],[.78,.86,3])
  assert.deepEqual(render('metal',{interval:7}).grove.uplands.frame,[1,0,0,7])
  assert.deepEqual(render('metal').grove.uplands.frame,[1,0,0,4.2])
  const rock=shooting({...probe,uplands:{bands:0}},{world,strata},'stills').grove.uplands
  assert.equal(rock.frame[3],9.6)
  assert(Math.abs(rock.frame[2]-Math.tan(31*Math.PI/180))<1e-7)
})
