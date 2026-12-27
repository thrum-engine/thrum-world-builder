import {test} from 'node:test'
import assert from 'node:assert/strict'
import {BoxGeometry,Matrix4} from 'three'
import {contactRim,rimShade} from './contact-rim.mjs'
import {localContact} from './occlusion.mjs'
const shape=new BoxGeometry(.8,1,.4)
const block={attributes:{POSITION:shape.attributes.position.array},indices:shape.index.array}
const spin=new Matrix4().makeRotationY(Math.PI/2).setPosition(.5,.2,0)
const flat=()=>0
const rim=contactRim(block,spin,flat)
const shade=(r,x,z,width=1)=>rimShade([r],[x-width,z-width,x+width,z+width],127)[63*127+63]

test('a rotated solid shelters the actual seam, including a changed ground grade',()=>{
  assert.equal(rim.lines.length,32)
  assert(Math.abs(rim.l-.3)+Math.abs(rim.b-.4)<.00001)
  assert(shade(rim,.5,-.4)>.8)
  assert(shade(rim,.31,0)>.7)
  assert(shade(rim,.1,0)<.01)
  assert(shade(rim,.77,0)<.31)
  const grade=contactRim(block,spin,x=>(x-.5)*3)
  assert(grade.l>.39&&grade.r>.69)
  assert(shade(grade,.3,0)<.3)
  assert(shade(grade,.4,.4)>.72)
  assert(!contactRim(block,spin,()=>-1))
  assert(!contactRim(block,spin,()=>2))
})

test('cross-page footprints agree in the gutter, coincident seams count once and tiny contacts fade',()=>{
  const north=rimShade([rim,rim],[0,-1,1,0],72,4),south=rimShade([rim],[0,0,1,1],72,4)
  assert.deepEqual(north.slice(72*64),south.slice(0,72*8))
  assert(shade(rim,.5,.4,20)<shade(rim,.5,.4,1)*.52)
  const p={asset:'rock-1',x:.5,z:0,key:17,scale:[.4,.4,.4]}
  const input={scene:{patch:[0,-.5,1,.5]},registry:{'rock-1':{}},instances:[p]}
  const a=localContact(input,201),b=localContact({...input,rims:new Map([[17,rim]])},201)
  assert(b[20*201+100]<a[20*201+100]*.39)
  assert(b[100*201+100]>a[100*201+100])
})

