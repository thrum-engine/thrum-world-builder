import test from 'node:test'
import assert from 'node:assert/strict'
import {applyLipShape} from '../web/lab/mouth/lip-shape.js'

const move=Buffer.alloc(12)
;[12,-8,3,7,-4,2].forEach((v,i)=>move.writeInt16LE(v,2*i))
function data(ids,legacy=false){
  const shape={unit:.25,count:2,move:move.toString('base64')}
  if(!legacy)Object.assign(shape,{vertex:[2,6],body:8,character:'actor'})
  return {about:{character:'actor',vertices:8},vertex:new Uint32Array(ids),portrait:{shape}}
}
test('measurements follow body numbers even after reordering or resizing the contact patch',()=>{
  for(const ids of [[6,2],[6,1,2,7],[6]]){
    const shift=new Float32Array(32).fill(1)
    assert.equal(applyLipShape(data(ids),shift),ids.length===1?1:2)
    assert.deepEqual([...shift.slice(24,28)],[2.75,0,1.5,1])
    assert.deepEqual([...shift.slice(8,12)],ids.length===1?[1,1,1,1]:[4,-1,1.75,1])
    assert.deepEqual([...shift.slice(4,8)],[1,1,1,1])
  }
})
test('unkeyed captures remain compatible with their original patch',()=>{
  const move=new Float32Array(32)
  assert.equal(applyLipShape(data([2,6],true),move),2)
  assert.equal(move[8],3)
  assert.equal(applyLipShape(data([2,6,7],true),move,()=>{}),0)
  assert.equal(move[8],3)
})
test('an incorrect character, size or truncated measurement cannot make a partial deformation',()=>{
  for(const patch of [{vertex:[6,6]},{body:9},{character:'other'},{vertex:[2,10]},{unit:NaN},{move:'AA'},{move:'@@'}]){
    const a=data([2,6]),move=new Float32Array(32),warnings=[]
    Object.assign(a.portrait.shape,patch)
    assert.equal(applyLipShape(a,move,m=>warnings.push(m)),0)
    assert.equal(warnings.length,1)
    assert.ok(move.every(x=>x===0))
  }
})
