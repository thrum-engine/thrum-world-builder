import test from 'node:test'
import assert from 'node:assert/strict'
import {BoxGeometry} from 'three'
import {sawn} from './props/timber-grain.mjs'
import {topology} from './topology.mjs'
import {compareProps} from './prop-coverage.mjs'

function cut(axis,lod){
  const parts=[],baseColorFactor=[1,1,1,1],pbrMetallicRoughness={baseColorFactor}
  const doc={g:{materials:[{pbrMetallicRoughness}]},materials:new Map([['wood',0]]),texture:()=>({index:0})}
  const shop={doc,r:()=>.37,paint:()=>({}),add:(material,g)=>{
    const {position,normal,uv}=g.attributes
    parts.push({material,indices:Uint32Array.from({length:position.count},(_,i)=>i),
      attributes:{POSITION:position.array,NORMAL:normal.array,TEXCOORD_0:uv.array}})
  }}
  const dim=[.124,.082,.32]
  dim[axis]=axis===0?2:axis===1?3.2:1.76
  sawn(shop,'wood',dim,[0,0,0],.007,lod)
  return parts
}

test('sawn timber wraps grain across all long bevels and cuts both ends from the same section',()=>{
  for(const axis of [0,1,2])for(const detail of [2,1,0]){
    const parts=cut(axis,detail)
    const shape=topology({name:'beam',tags:{closed:true},parts})
    assert.equal(shape.components,1)
    assert.equal(shape.shading.opposing,0)
    assert.equal(shape.triangles,[28,108,300][detail])
    const [side,end]=parts
    function check(part,ends){
      const {POSITION:p,TEXCOORD_0:uv}=part.attributes
      const samples=new Map()
      for(const i of part.indices){
        const position=[...p.subarray(i*3,i*3+3)]
        const face=Math.sign(position[axis])
        if(ends)position[axis]=Math.abs(position[axis])
        const key=position.join('/'),u=uv[2*i],v=uv[2*i+1]
        if(ends)assert(u>0&&u<1&&v>0&&v<1)
        if(samples.has(key)){
          const {a,b,sides}=samples.get(key)
          const delta=u-a
          assert(Math.abs(delta-(ends?0:Math.round(delta)))<1e-5,'split grain on axis '+axis)
          assert(Math.abs(v-b)<1e-5)
          sides.add(face)
        }else samples.set(key,{a:u,b:v,sides:new Set([face])})
      }
      if(ends)for(const {sides} of samples.values())assert.equal(sides.size,2)
    }
    check(side,false)
    check(end,true)
  }
})

test('the far rail keeps the diagonal silhouette and a measurable reduction',()=>{
  const near=cut(0,1),far=cut(0,0)
  const {summary,views}=compareProps(near,far,27)
  assert.equal(views.length,11)
  assert.equal(summary.scored,11)
  assert(summary.minimum>.95)
})

test('a level comparison shares framing and reports empty samples and oversized objects',()=>{
  const mesh=offset=>{
    const g=new BoxGeometry(1,1,1).translate(offset,0,0)
    return [{attributes:{POSITION:g.attributes.position.array},indices:g.index.array}]
  }
  const left=mesh(0),right=mesh(.25)
  const matched=compareProps(left,left,10)
  assert.equal(matched.summary.minimum,1)
  assert.equal(matched.views[0].pixels,0)
  const moved=compareProps(left,right,10)
  assert(Math.abs(moved.views[0].iou-.6)<.01)
  assert(moved.views[0].added>900&&moved.views[0].lost>900)
  assert.equal(moved.views[1].iou,1)
  const small=compareProps(left,right,1e6)
  assert.equal(small.summary.scored,0)
  assert.equal(small.summary.minimum,null)
  const large=compareProps(left,left,1)
  assert(large.summary.capped)
  assert.equal(large.summary.minimum,1)
})
