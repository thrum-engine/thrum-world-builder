import test from 'node:test'
import assert from 'node:assert/strict'
import {contactSamples} from './bedrock.mjs'
import {point} from './math.mjs'
import {outcrops} from './escarpment.mjs'
import {auditor} from './integration/root-clearance.mjs'
import {refined} from '../../viewers/grove/relief.js'

function example(){
  const step=.125,nx=129,origin=[-8,-8]
  const height=(x,z)=>1.29*x+.4*Math.sin(2.6*x+z*.8)+.035*Math.cos(z*5.7)
  const floor=Float32Array.from({length:nx*nx},(_,n)=>height(-8+n%nx*step,-8+Math.floor(n/nx)*step))
  const ground=refined(height,{step,nx,nz:nx,origin},floor)
  const solids=[],instances=[]
  for(let j=0;j<4;j++){
    const id='column/0/'+j,x=.18,z=-3.48+2.32*j,s=.62+j*.17
    solids.push({id,x,z,radius:s*.89})
    instances.push({id,key:101+j,x,z,y:ground(x,z)-.19,asset:'column-'+j,scale:[s,s,s],yaw:.26})
  }
  const patch=[-8,-8,8,8],player={radius:.24,stepHeight:.23}
  const source={instances,scene:{solids,patch,game:{player},ground:{step}}}
  const nav={player,step,size:[nx,nx],origin,bounds:patch,solids:solids.map(p=>[p.x,p.z,p.x,p.z,p.radius])}
  return {source,ground,floor,nav}
}
test('fitted outcrops obey the actual terrain triangles and keep loose spalls step-safe',()=>{
  const {source,ground,floor,nav}=example()
  const a=outcrops(source,ground),{scan,tally}=auditor(nav,floor)
  assert.equal(a.stats.anchors,4)
  assert.equal(a.stats.columns,28)
  assert(a.stats.fragments>=8)
  for(const tile of a.tiles.values()){
    const {positions:p,indices:i,uv}=tile
    assert.equal(p.length/3,uv.length/2)
    assert(uv.every(v=>Number.isFinite(v)&&v>=0&&v<=1))
    assert(i.every(n=>n*3<p.length))
    assert(p.every(Number.isFinite))
    scan(p,i,tile.name)
  }
  assert.equal(a.stats.triangles,tally.triangles)
  assert(tally.tested>0&&tally.maxM>0)
  assert.equal(tally.exceeded,0)
  assert.equal(a.field(.18,-3.48,.5),1)
  assert.equal(a.field(7,7,.5),0)
})
test('rock generation is repeatable and leaves authored and missing-collider instances alone',()=>{
  const {source,ground}=example()
  const {instances}=source
  instances.push({...instances[0],id:'held-by-game'},{...instances[3],id:'column/1/5'})
  const saved=structuredClone(source)
  const a=outcrops(source,ground),b=outcrops(source,ground)
  assert.deepEqual(a.tiles,b.tiles)
  assert.deepEqual(saved,source)
  assert.equal(a.ids.size,4)
  assert.equal(outcrops(source,ground,{talus:0}).stats.fragments,0)
  assert.throws(()=>outcrops(source,ground,{talus:NaN}),/Talus/)
})
test('fitted ledges break the exposed face without spending the game’s step twice',()=>{
  const {source,ground,floor,nav}=example()
  const saved=structuredClone(source)
  for(const [pitch,strike] of [[.63,-141],[.81,11],[1.56,82]]){
    const settings={bed:{pitch,strike},talus:1}
    const a=outcrops(source,ground,settings),b=outcrops(source,ground,settings)
    assert.deepEqual(a.tiles,b.tiles)
    assert(a.stats.plates>0&&a.stats.blocks>=a.stats.shelves&&a.stats.shelves>0)
    assert.equal(a.stats.columns+7*a.stats.shelves,7*a.stats.anchors)
    const {scan,tally}=auditor(nav,floor)
    for(const tile of a.tiles.values()){
      const {positions:p,indices:i,uv}=tile
      assert.equal(p.length/3,uv.length/2)
      assert(uv.every(v=>Number.isFinite(v)&&v>=0&&v<=1))
      assert(p.every(Number.isFinite))
      assert(i.every(n=>n*3<p.length))
      scan(new Float32Array(p),i,tile.name)
    }
    assert.equal(a.stats.triangles,tally.triangles)
    assert(tally.tested>100&&tally.maxM>0)
    assert.equal(tally.exceeded,0)
  }
  assert.deepEqual(source,saved)
  for(const bed of [true,{strike:Infinity},{pitch:0},{pitch:-.2},{pitch:3}]){
    assert.throws(()=>outcrops(source,ground,{bed}),/pitch/)
  }
})
test('rock fit includes interior grid nodes, grid-edge crossings and the floor diagonal',()=>{
  const p=(a,b)=>point(a,0,b)
  const rim=[p(-.34,.1),p(.61,.1),p(.61,1.42),p(-.34,1.42)]
  const sites=contactSamples(rim,{step:1,origin:[-1,-1]},(x,z)=>x+z)
  for(const [x,z] of [[0,1],[0,.1],[.1,.1],[.61,.61],[-.34,.66],[.42,1.42],[-.34,1]]){
    assert(sites.some(a=>Math.abs(a.x-x)<1e-8&&Math.abs(a.z-z)<1e-8))
  }
  assert(sites.every(({x,y,z})=>Math.abs(y-x-z)<1e-8))
})

import {scarpTier,stripBound} from './scarp-tier.mjs'
import {random} from './math.mjs'
test('the vertical bound covers crossing diagonals even if both removed vertices are on their chords',()=>{
  const left=[point(0,0,0),point(0,.5,0),point(0,1,0)]
  const right=[point(1,0,0),point(1,.5,.5),point(1,1,1)]
  // At the middle of the new diagonal the original height was .5 * .5.
  assert.equal(stripBound(left,right,[0,.5,1]),.25)
})
test('the bound encloses the whole side, including intersections of two different diagonals',()=>{
  const rand=random('overlay')
  for(let n=0;n<28;n++){
    const L=[],R=[],steps=[0,.26,.61,.822,1]
    for(const v of steps){
      L.push(point(rand(-.3,.3),v,rand(-.3,.3)))
      R.push(point(1+rand(-.3,.3),v,rand(-.3,.3)))
    }
    function side(a,b,k,t,x){
      if(x+t<=1)return a[k].clone().multiplyScalar(1-x-t).addScaledVector(a[k+1],t).addScaledVector(b[k],x)
      return b[k+1].clone().multiplyScalar(x+t-1).addScaledVector(a[k+1],1-x).addScaledVector(b[k],1-t)
    }
    const error=stripBound(L,R,steps)
    let max=0
    for(let i=0;i<=60;i++)for(let j=0;j<=60;j++){
      const t=i/60,x=j/60
      const k=steps.findIndex((v,i)=>i>0&&v>=t)-1
      const a=side(L,R,k,(t-steps[k])/(steps[k+1]-steps[k]),x)
      const b=side([L[0],L.at(-1)],[R[0],R.at(-1)],0,t,x)
      max=Math.max(max,a.distanceTo(b))
    }
    assert(max<=error+1e-8&&error-max<.047)
  }
})
test('distant stone retains the actual chips, floor vertices, upper ridge, and continuous courses',()=>{
  const {source,ground}=example()
  const a=outcrops(source,ground,{bed:{pitch:.74}})
  let saved=0
  for(const tile of a.tiles.values()){
    const p=new Float32Array(tile.positions),i=new Uint32Array(tile.indices)
    const result=scarpTier(p,i,tile.cuts,.083)
    assert(result.error<=.083)
    saved+=i.length-result.indices.length
    const used=new Set(result.indices)
    for(const [start,edges,height] of tile.cuts){
      for(let u=0;u<edges;u++){
        const side=start+u*2*height
        assert(used.has(side)&&used.has(side+2*height-1))
        assert(used.has(start+2*edges*height+u))
        for(let v=0;v<height;v++)for(let q=0;q<2;q++)
          assert.equal(used.has(side+2*v+q),used.has(start+2*v))
      }
    }
    const fine=scarpTier(p,i,tile.cuts,.011)
    assert(fine.indices.length>=result.indices.length)
  }
  assert(saved>0)
})

