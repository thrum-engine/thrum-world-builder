import test from 'node:test'
import assert from 'node:assert/strict'
import {ridgeScreen,surveyScreen} from './horizon.mjs'

const bank=(min,max,height=12,dist=100)=>{
  const p=[],t=[]
  for(const z of [-dist,-dist-10])for(const x of [min,max])p.push(x,height,z)
  t.push(0,1,2,2,1,3)
  return {p,t}
}
const bounds=[-2,-1,2,1]
test('coverage needs the whole upper limb above the corner furthest from a ridge',()=>{
  const slab=bank(-18,18)
  const screen=ridgeScreen(slab,bounds,[0,3])
  assert(screen.ceiling>4&&screen.ceiling<6)
  assert(screen.distance>100&&screen.distance<111)
  assert(screen.span[0]<-2.5&&screen.span[1]>2.5)
  assert.equal(ridgeScreen(bank(-2.01,2.01),bounds,[0,3]),null)
  assert(ridgeScreen(slab,bounds,[0,14]).ceiling<0)
  assert.equal(ridgeScreen(slab,bounds,[180,3]),null)
  assert.equal(ridgeScreen(slab,bounds,[0,-3]),null)
  assert.equal(ridgeScreen(slab,bounds,[0,69]),null)
})
test('a narrow notch, wrong sun direction or low intervening rock cannot hide the entire valley',()=>{
  const left=bank(-15,.413),right=bank(.42,15)
  const broken={p:[...left.p,...right.p],t:[...left.t,...right.t.map(i=>i+4)]}
  assert.equal(ridgeScreen(broken,bounds,[0,0]),null)
  const joined=bank(.413,15,2)
  assert(ridgeScreen({...broken,p:[...left.p,...joined.p]},bounds,[0,0]).ceiling<2)
  const xwall=bank(-8,8,19)
  for(let i=0;i<xwall.p.length;i+=3){
    const x=xwall.p[i]
    xwall.p[i]=-xwall.p[i+2]
    xwall.p[i+2]=x
  }
  assert(ridgeScreen(xwall,bounds,[90,3]).ceiling>10)
})

test('lighting selections only touch the atmosphere and lighting, leaving the world and trajectory alone',async()=>{
  const {lightSetting}=await import('./thrum-scene.mjs')
  const config={sun:[1,3],browser:{adaptive:true},visit:[[12,16]],weather:{seed:731,coverage:.59},lighting:{
    golden:{sun:[352,21],weather:{coverage:.42}},disabled:{weather:false},bad:{browser:{percent:42}},
    broken:{sun:[1,105]}
  }}
  assert.deepEqual(lightSetting(config),config)
  const day=lightSetting(config,'golden')
  assert.deepEqual(day.weather,{seed:731,coverage:.42})
  assert.deepEqual(day.visit,config.visit)
  assert.equal(config.weather.coverage,.59)
  assert.equal(lightSetting(config,'disabled').weather,false)
  for(const key of ['gone','bad','broken','toString'])assert.throws(()=>lightSetting(config,key))
})


test('split survey sectors combine across a shared edge, preserve gaps and account for height error',()=>{
  const left=bank(-18,.45),right=bank(.45,18),sun=[0,3]
  const a=surveyScreen([left,right],bounds,sun)
  const b=surveyScreen([right,left],bounds,sun,.18)
  assert.deepEqual(a,ridgeScreen(bank(-18,18),bounds,sun))
  assert.equal(a.extra,1)
  assert(Math.abs(a.ceiling-b.ceiling-.18)<1e-6)
  assert.equal(surveyScreen([left,bank(.451,18)],bounds,sun),null)
  assert.equal(surveyScreen([right],bounds,sun),null)
  assert.equal(surveyScreen([],bounds,sun),null)
})
