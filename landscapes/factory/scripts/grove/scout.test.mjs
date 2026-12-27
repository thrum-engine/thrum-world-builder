import test from 'node:test'
import assert from 'node:assert/strict'
import {scout} from './scout.mjs'

const road={id:'road',points:[[-36,-9],[-6,-9],[2,-3],[38,-3]]}
const north={id:'north',points:[[-34,10],[35,10]]}
function route({solids=[],hidden,height=()=>1,paths=[north,road],water=false}={}){
  const grid={origin:[-48,-32],width:96,length:64}
  const world={grid,paths,river:{enabled:water,datum:0,fall:0},trail:{side:1}}
  const layout={origin:grid.origin,size:96,columns:1,rows:1,index:{'0-0':{x:-48,z:-32,w:96,h:64}}}
  const page=()=>({meta:{solids}})
  return scout(world,layout,{height,page},17,undefined,hidden).traverse(68)
}

test('replay prefers a long authored path even across a short survey and keeps its exact bends',()=>{
  const walk=route({height:(...args)=>{assert.equal(args.length,2);return 1}})
  assert.equal(walk.path,'road')
  assert.deepEqual(walk,route({paths:[road,north]}))
  assert(walk.points.some(q=>q[0]===-6&&q[1]===-9&&q[2]===30))
  assert(walk.points.some(q=>q[0]===2&&q[1]===-3&&q[2]===40))
  assert.deepEqual(walk.points.at(-1),[30,-3,68])
  assert(walk.checkedCanopy)
  for(let i=1;i<walk.points.length;i++){
    const [x,z,s]=walk.points[i],[a,b,r]=walk.points[i-1]
    assert(Math.abs(Math.hypot(x-a,z-b)-(s-r))<.0002)
    assert(s>r&&s-r<=.5)
  }
})

test('equal routes use the id as a tie breaker and skip a blocked beginning',()=>{
  const south={...north,id:'east',points:[[-34,-10],[35,-10]]}
  assert.equal(route({paths:[north,south]}).path,'east')
  assert.equal(route({paths:[south,north]}).path,'east')
  assert.equal(route({paths:[north,south],solids:[{x:-34,z:-10,radius:.1}]}).path,'north')
})

test('a tree, wet ford, too high step or hidden camera selects the next clear path',()=>{
  assert.equal(route({solids:[{x:5.25,z:-3,radius:.1}]}).path,'north')
  assert.equal(route({hidden:(x,y,z)=>x===-36&&z===-9}).path,'north')
  assert.equal(route({hidden:(x,y,z)=>x>5.2&&x<5.4&&z===-3}).path,'north')
  assert.equal(route({water:true,height:(x,z)=>z<0?-.3:1}).path,'north')
  assert.equal(route({height:(x,z)=>x>6&&z<0?2:1}).path,'north')
})
