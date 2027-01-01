import test from 'node:test'
import assert from 'node:assert/strict'
import {cameraLead,fitsPlant,leafFringe,meshBands,plantReach,previewLevel,previewPlant,previewShadow,projectedDistance,settlePlant,usefulMesh,withCrown} from './plant-lod.mjs'

const shape=triangles=>({bounds:[[-.6,-.1,-.4],[.6,1.5,.4]],triangles})
const bush={species:'shrub',levels:[shape(8500),shape(3600),shape(1000)],ranges:[3,10,42]}
const at=(s,x=0)=>({x,z:0,scale:[s,s,s],range:Math.sqrt(s)})
const zoom=360/Math.tan(25*Math.PI/180)

test('only sustained approaches bring detail in early and a wide lens protects the edges',()=>{
  const state={},back={8:0,9:0,10:1}
  const approach=(z,steps=4)=>cameraLead(state,{x:0,y:2,z},back,steps)
  assert.equal(approach(44),0)
  assert.equal(approach(42),0)
  assert.equal(approach(40),8)
  assert.equal(projectedDistance(40,40,8),32)
  assert.equal(projectedDistance(40,32),32)
  assert.equal(projectedDistance(40,4,50),16)
  assert.equal(projectedDistance(0,0),.1)
  assert.equal(approach(40),0)
  assert.equal(approach(42),0)
  assert.equal(approach(20,0),0)
  assert.equal(approach(19),0)
  assert.equal(approach(17),4)
  const p=previewPlant(bush,at(1))
  assert.equal(previewLevel(p,10,projectedDistance(10,10),zoom),2)
  assert.equal(previewLevel(p,10,projectedDistance(10,10,4),zoom),1)
  assert.equal(previewLevel(p,50,projectedDistance(50,40,60),zoom),3)
})

test('only useful reductions get a band and there is room between the bands',()=>{
  assert.equal(plantReach([{attributes:{POSITION:[1,6,0]}},{attributes:{POSITION:[3,2,-4]}}]),5)
  assert(!usefulMesh(1000,995))
  assert(!usefulMesh(1000,0))
  assert(usefulMesh(1000,750))
  assert.deepEqual(meshBands(2000,[1000]),[[156,195]])
  assert.deepEqual(meshBands(3600,[1000]),[[.8*156,156]])
  assert.equal(withCrown(2000,400,800,200),1000)
  assert.equal(withCrown(2000,400,500,200),undefined)
  assert.equal(withCrown(2000,400,1000,200),undefined)
  assert.equal(withCrown(2000,600,800,500),undefined)
  assert.equal(withCrown(2000,400,800,0),undefined)
  const [first,second]=meshBands(14000,[3800,1100],1.2)
  assert(first[0]>second[1]&&second[0]>Math.sqrt(14000*.9))
  assert.equal(previewPlant({...bush,species:undefined},at(1)),undefined)
  assert.equal(previewPlant({...bush,levels:[shape(900),shape(500)]},at(1)),undefined)
})

test('a zoom blends in both directions, settles while stopped and ignores a small bob',()=>{
  const plant={}
  assert.equal(settlePlant(plant,1,0),1)
  for(let i=1;i<=5;i++)assert.equal(settlePlant(plant,2,4),1+i/5)
  for(let i=0;i<60;i++)assert.equal(settlePlant(plant,i%2?1.36:1.55,2),2)
  assert.equal(settlePlant(plant,.1,2),1.9)
  for(let i=0;i<20;i++)settlePlant(plant,.1,2)
  assert.equal(plant.shown,0)
  assert.equal(settlePlant(plant,2,0),2)
})

test('a shifted foot or mismatched crown keeps the middle mesh until the cell fades',()=>{
  const tree={height:3.9,low:-.1,crown:2}
  assert(fitsPlant(tree,{...tree,low:-.12,crown:2.1}))
  assert(!fitsPlant(tree,{...tree,low:.85}))
  assert(!fitsPlant(tree,{...tree,height:2.5}))
  assert(!fitsPlant(tree,{...tree,crown:1.1}))
  const far=shape(170)
  far.bounds[0][1]=.28
  const p=previewPlant({...bush,levels:[shape(4000),shape(800),far]},at(1))
  assert.equal(p.last,1)
  assert.equal(previewLevel(p,30,30,zoom),1)
  assert.equal(previewShadow(30,true,1,1,p.last),1)
  const exit=previewLevel(p,p.limit,p.limit,zoom)
  assert(exit>1&&exit<2)
  assert.equal(previewLevel(p,p.limit*1.07,p.limit*1.07,zoom),2)
})

test('the same masked crown can keep a little fringe when branches are removed',()=>{
  const part=(name,height=1)=>({name,geometry:{index:{count:3,array:[0,1,2]},
    attributes:{_wind:{},position:{getX:i=>i===1?1:0,getY:i=>i===2?height:0,getZ:()=>0}}}})
  const stem=part('wood'),leaf=part('leaf'),thin=part('leaf',.8)
  const leafMap={mask:true,sides:true,map:'spray'}
  const maps={wood:{mask:false},leaf:leafMap,other:{...leafMap,map:'flowers'}}
  assert.deepEqual(leafFringe([stem,leaf],[stem,thin],maps),{name:'leaf',cutoff:.38})
  assert.equal(leafFringe([stem,thin],[stem,leaf],maps),undefined)
  assert.equal(leafFringe([leaf],[thin],maps),undefined)
  assert.equal(leafFringe([stem,leaf],[stem,part('other',.8)],maps),undefined)
  assert.equal(leafFringe([stem,leaf],[stem,thin],{...maps,leaf:{...leafMap,cutoff:.6}}),undefined)
  const repeat=(part,n)=>({...part,geometry:{...part.geometry,index:{count:3*n,array:Array(n).fill([0,1,2]).flat()}}})
  const full=[repeat(stem,16),repeat(leaf,4)],far=[repeat(stem,6),repeat(thin,2)]
  const levels=[shape(90),shape(20),shape(8)]
  assert.equal(leafFringe(full,far,maps,levels).original,full[1])
  levels[2].bounds[1][1]+=.15
  assert.equal(leafFringe(full,far,maps,levels).cutoff,.38)
})

test('scaled neighbours and the same plant under a longer lens get different details',()=>{
  const little=previewPlant(bush,at(.7)),large=previewPlant(bush,at(1.7))
  assert.equal(previewLevel(little,10,10,zoom),2)
  assert.equal(previewLevel(large,10,10,zoom),1)
  assert.equal(previewLevel(little,10,10,zoom*2.5),1)
  assert.equal(previewLevel(large,10,20,zoom),2)
  assert.equal(previewLevel(large,2,2,zoom),0)
  assert.deepEqual(large,previewPlant(bush,at(1.7)))
  assert.notEqual(large.height,previewPlant(bush,at(1.7,1)).height)
})

test('a retreat crosses every level continuously and clears before the cell unloads',()=>{
  for(const s of [.35,1,3])for(const lens of [.45,1,3]){
    const p=previewPlant(bush,at(s,9))
    let before=0,shadow=0
    const visited=new Set()
    for(let i=0;i<12000;i++){
      const d=p.limit*i/10000
      const next=previewLevel(p,d,Math.hypot(d,p.centre),zoom*lens)
      const cast=previewShadow(d,false,.5,next)
      assert(next>=before&&next-before<.03&&cast>=shadow&&cast-shadow<.04)
      if(Number.isInteger(next))visited.add(next)
      before=next
      shadow=cast
    }
    assert.deepEqual([...visited],[0,1,2,3])
  }
})
