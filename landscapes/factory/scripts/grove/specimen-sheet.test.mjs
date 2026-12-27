import test from 'node:test'
import assert from 'node:assert/strict'
import {specimens,paint} from './specimen-sheet.mjs'
import {point,walkPath} from './math.mjs'
import {flower,flowerMap,flowerStem} from './flowers.mjs'
import {bearing} from './production.mjs'
import {topology} from './topology.mjs'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'

function sheet(){
  const width=72,height=42,data=Buffer.alloc(width*height*4)
  const put=(x,y,rgb)=>data.set([...rgb,255],4*(x+y*width))
  for(let y=4;y<32;y++){
    const r=2+Math.floor(y/5)
    for(let x=14-r;x<=14+r;x++)if(x!==14||y>6)put(x,y,[0,80,2*y])
    for(let x=42;x<=56;x++)put(x,y,[128,0,2*y])
  }
  put(1,1,[255,255,255])
  return {data,info:{width,height,channels:4}}
}
test('trace real components from the base up and exclude transparent tip RGB and dust',()=>{
  const [a,b]=specimens(sheet(),2)
  assert.deepEqual(a.box,[6,4,22,31])
  assert.deepEqual(b.box,[42,4,56,31])
  assert(a.profile(.05).width>a.profile(.94).width)
  assert.deepEqual(a.colour(.5,1),[0,80,8])
  assert.deepEqual(a.colour(.5,0),[0,80,62])
  const pixels=Buffer.alloc(64*64*3)
  paint(pixels,64,1,1,a,2)
  assert.deepEqual([...pixels.subarray(-3)],[0,160,124])
  assert.deepEqual([...pixels.subarray(0,3)],[0,0,0])
  assert.throws(()=>specimens(sheet(),3),/detached/)
  const broken=sheet()
  for(let x=0;x<17;x++)broken.data.set([0,0,0,255],4*(x+72*9))
  assert.throws(()=>specimens(broken,2),/edge/)
})

test('the exported wildflowers hold together at every distance',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-specimen-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const study=await flowerMap(dir)
  for(const id of [0,1]){
    let count=Infinity
    for(const level of [0,1,2,3]){
      const model=flower(id,level,study)
      const parts=model.parts().map(p=>p.buffers())
      const g=topology({parts})
      assert.equal(parts.length,1)
      assert.equal(g.degenerate+g.inconsistentWind+g.uvZero+g.shading.inverted,0)
      assert(g.triangles<count)
      count=g.triangles
      assert.equal(bearing(model.name,parts).mode,'rooted')
    }
  }
})


test('sparse stems keep every growth station on the rendered axis with continuous sway',()=>{
  const rail=Array.from({length:6},(_,k)=>point(.064*Math.sin(k*.31),k*.092-.018,0))
  const {path,sway,keys}=flowerStem(rail,.372,3)
  assert(keys.length<rail.length)
  assert.deepEqual(path[0],rail[0])
  assert.deepEqual(path.at(-1),rail.at(-1))
  assert.deepEqual(sway(0),[0,0,0,.372])
  for(let j=1;j<keys.length;j++)for(let i=0;i<75;i++){
    const a=keys[j-1],b=keys[j],f=i/75
    const t=(a+(b-a)*f)/5
    const axis=walkPath(path,t)
    assert(axis.distanceTo(path[a].clone().lerp(path[b],f))<1e-10)
    assert(axis.distanceTo(walkPath(rail,t))<.0046)
    const w=sway(t),l=sway(a/5),r=sway(b/5)
    for(let k=0;k<4;k++)assert(Math.abs(w[k]-l[k]-(r[k]-l[k])*f)<1e-10)
  }
})

test('the last distant bloom keeps one material and shares the petiole junction',()=>{
  for(const [id,maxTriangles,maxVertices] of [[0,285,630],[1,246,375]]){
    const m=flower(id,3)
    const parts=m.parts().map(p=>p.buffers())
    assert.equal(parts.length,1)
    assert(parts[0].indices.length<=3*maxTriangles)
    assert(parts[0].attributes.POSITION.length<=3*maxVertices)
    assert.equal(topology({parts}).shading.opposing,0)
    assert.equal(bearing(m.name,parts).mode,'rooted')
  }
})
