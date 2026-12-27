import test from 'node:test'
import assert from 'node:assert/strict'
import {components,fieldGrid,scanSites,stations} from './field.mjs'
import {encode} from './stream.mjs'
import {studyShots} from './views.mjs'

const grid={origin:[-10,-9],width:20,length:18,step:1}
test('world measurements use half-open ownership and metre units across a crop',()=>{
  const g=fieldGrid(grid,[-9,-9,4,8])
  assert.equal(g.index(-9,-9),0)
  assert.equal(g.index(4,8),-1)
  assert.equal(g.index(-9,8),-1)
  for(let i=0;i<g.n;i++)assert.equal(g.index(...g.coords(i)),i)
  assert.throws(()=>fieldGrid(grid,[-9,-9,14,8]),/bounds/)
  assert.throws(()=>fieldGrid(grid,[-9,-9,4,5,0]),/bounds/)
})
test('plant pressure integrates to one per stem and includes neighbours beyond the crop',()=>{
  const g=fieldGrid(grid,[-5,-6,5,6])
  const names=['fir-0','tuft-3','rock-1','column-2','litter-0']
  const q=scanSites(g,names)
  const site=(asset,x=0)=>({asset,x,y:0,z:0,scale:[1,1,1],tilt:[0,0],tone:1,range:1,yaw:0})
  q.scan(encode(names.map(s=>site(s)),names,names.map((_,i)=>i)))
  assert.equal(q.hits(),1)
  assert.equal(q.counts.column,1)
  assert.equal(q.sites[g.index(0,0)],5)
  const n=q.quantity.reduce((a,b)=>a+b)*g.dx*g.dz
  assert(Math.abs(n-1)<.01)
  q.scan(encode([site('tuft-3',-5.03)],names,[7]))
  assert(q.quantity[g.index(-4.99,0)]>0)
  assert.equal(q.hits(),1)
  assert.throws(()=>q.scan(Buffer.alloc(2)),/Short/)
})
test('a trunk across the full crop separates two regions, an open end joins them',()=>{
  const g=fieldGrid(grid)
  const split=endX=>{
    const scan=scanSites(g,[])
    const log={id:'fall',x:-10,z:0,endX,endZ:0,radius:.3}
    scan.block([log,log],.24)
    return components(g,scan.solids.map(v=>1-v))
  }
  assert.equal(split(10).parts.length,2)
  assert.equal(split(7).parts.length,1)
})
test('suggested camera stations are separated, point into the world and replay as ordinary views',()=>{
  const g=fieldGrid(grid),n=g.n
  const one=new Float32Array(n).fill(1),zero=new Float32Array(n)
  const open=new Uint8Array(n).fill(1)
  const survey={g,eyeHeight:1.65,elevation:one,grade:zero,quantity:zero,sun:one,decay:zero,
    trail:one.map(()=>10),water:one.map(()=>-1),open,...components(g,open)}
  const spots=stations(survey)
  assert.equal(spots.length,6)
  assert.deepEqual(spots,stations(survey))
  const take={fps:1,pose:spots.map(v=>v.pose)}
  const shots=studyShots(take,spots.map((_,i)=>i),57)
  for(const [i,s] of shots.entries()){
    assert.equal(s.eye[1],2.65)
    const [x,,z]=s.eye
    for(const t of shots.slice(i+1))assert(Math.hypot(x-t.eye[0],z-t.eye[2])>=3.59)
    assert(Math.abs(x)<9.2&&Math.abs(z)<8.24)
  }
  assert.deepEqual(stations({...survey,open:new Uint8Array(n)}),[])
})

