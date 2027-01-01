import test from 'node:test'
import assert from 'node:assert/strict'
import {contactField,reachSurface} from '../web/lab/mouth/pressure.js'

const slot=new Float32Array([0,2,1,0])
const rows=new Float32Array(2*4)
const bound=()=>({
  lip_anchor:new Uint32Array([1,0,2,2,2,1,3,3,1]),
  lip_field:new Float32Array([2,.75,3,-.25,1,.25,0,.1])
})

test('the first sample can be a fixed neighbour and the vertex ids are not slots',()=>{
  const data=bound(),{patch,links}=contactField(data,rows,slot)
  assert.deepEqual([...patch],[2,1,0,2])
  assert.equal(links,data.lip_field)
})

test('an earlier cast without a field uses the original poses',()=>{
  const {patch,links}=contactField({},rows,slot)
  assert.equal(links.length,0)
  assert.ok(patch.every(x=>x===0))
})

test('an inconsistent cast fails before texture indexing',()=>{
  for(const edit of [
    d=>{delete d.lip_field},
    d=>{delete d.lip_anchor},
    d=>{d.lip_anchor[4]=1},
    d=>{d.lip_anchor[0]=4},
    d=>{d.lip_anchor[8]=0},
    d=>{d.lip_field[0]=.8},
    d=>{d.lip_field[0]=4},
    d=>{d.lip_field[1]=NaN},
  ]){
    const data=bound()
    edit(data)
    assert.throws(()=>contactField(data,rows,slot),/lip motion/i)
  }
})

test('both contact passes sample the dimensions stored in each cast',()=>{
  const s=reachSurface({stepY:.0005,heights:100,span:89})
  assert.match(s,/0\.050000/)
  assert.match(s,/0\.005000/)
  assert.match(s,/0\.995000/)
  assert.match(s,/\(a\+89\.0\)\/178\.0/)
})
