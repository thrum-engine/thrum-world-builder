import test from 'node:test'
import assert from 'node:assert/strict'
import {point} from './math.mjs'
import {Surface} from './mesh.mjs'
import {transferBlades} from './blade-transfer.mjs'
import {topology} from './topology.mjs'

const width=96,height=128
const data=Buffer.alloc(width*height)
for(let j=16;j<112;j++){
  const radius=4+Math.round(20*Math.sin(Math.PI*(j-16)/96))
  data.fill(255,j*width+48-radius,j*width+48+radius)
}
const mask={data,info:{width,height}}
function leaf(cols,rows,y=0){
  const m=new Surface('willow')
  for(let i=0;i<rows;i++)for(let j=0;j<cols;j++){
    const a=j/(cols-1),t=i/(rows-1)
    const b=m.vertex(point(a-.5,y+t,cols===3?.094*t*t:0),point(0,-.188*t,1).normalize(),
      .1+.8*a,.875-.75*t,[t,.36,.175],[t,t*t,t,.4])
    if(i&&j)m.quad(b-cols-1,b-cols,b,b-1)
  }
  return m
}
test('fitted leaves keep the reduced joint, original motion and valid faces in a tighter mask',()=>{
  const high=leaf(3,7),charts=new Map()
  for(const rows of [2,3]){
    const target=leaf(2,rows,.04),wind=[...target.wind],faces=[...target.i]
    assert.deepEqual(transferBlades(high,target,mask,charts),{leaves:1,unchanged:0})
    assert(target.uv[0]>.1&&target.uv[2]<.9)
    const u=(.5-target.uv[0])/(target.uv[2]-target.uv[0])
    const pivot=point().fromArray(target.p).lerp(point().fromArray(target.p,3),u)
    assert(pivot.distanceTo(point(0,.04,0))<1e-8)
    assert(target.p.at(-1)>.055)
    assert.deepEqual(target.wind,wind)
    assert.deepEqual(target.i,faces)
    const t=topology({parts:[target.buffers()]})
    assert(!t.degenerate&&!t.shading.opposing&&!t.uvZero)
    const same=leaf(2,rows,.04)
    transferBlades(high,same,mask,charts)
    assert.deepEqual(same,target)
  }
  assert.equal(charts.size,2)
})

test('an inverted approximation falls back and an empty mask cannot produce a chart',()=>{
  const high=leaf(3,7),target=leaf(2,3),before=leaf(2,3)
  high.n=high.n.map(v=>-v)
  assert.deepEqual(transferBlades(high,target,mask),{leaves:1,unchanged:1})
  assert.deepEqual(target,before)
  assert.throws(()=>transferBlades(high,target,{...mask,data:Buffer.alloc(data.length)}),/Empty leaf/)
  assert.deepEqual(target,before)
})
