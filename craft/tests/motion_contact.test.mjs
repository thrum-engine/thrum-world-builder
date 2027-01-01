import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {contactProbe} from '../web/lab/motion/tools/contact.mjs'

test('sample the actual moving skin, with independent floor and prop contacts per hand',()=>{
  const vertices=[[0,.10,.9],[0,-.002,1],[.032,.10,.0],[0,.04,.05]]
  const names=['Head','LeftHandPinky3','RightHand','RightHandThumb1']
  const s={
    skeleton:{bones:names.map(name=>({name}))},
    surface:{position:new Float32Array(12),skinIndex:[1,0,0,0,0,1,0,0,3,2,0,0,3,0,0,0],
             skinWeight:[0,1,0,0,.2,.8,0,0,.1,.9,0,0,1,0,0,0]},
    posed(i,p){return p.fromArray(vertices[i])}
  }
  const clip={row:{fps:60,ball:{radius:.035,grip:[[0,0],[0,1]]}},action:{time:1/120}}
  const sample=contactProbe(s,T)
  const at=new T.Vector3(0,.1,0)
  const r=sample(51,clip,at)
  assert.equal(r[0],51)
  assert.equal(r[1],0)
  assert.equal(r[3],-2)
  assert.deepEqual(r.slice(4),[.5,-3,40])
  vertices[2][0]=.039
  assert.equal(sample(52,clip,at)[5],4)
  assert.throws(()=>sample(53,clip,null))
  clip.row.ball.grip[0][1]=NaN
  assert.throws(()=>sample(54,clip,at))
})
