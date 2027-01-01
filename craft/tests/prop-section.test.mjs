import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import { PropPreview } from '../web/lab/prop-preview.js'

// No window is needed to check the section geometry. The workshop exercises
// the actual WebGL path with both animated and manually posed assemblies.
function preview() {
  const view=Object.create(PropPreview.prototype)
  const shared=new T.MeshStandardMaterial()
  const pane=new T.MeshStandardMaterial({transparent:true,opacity:.285,side:T.DoubleSide})
  view.current=new T.Group()
  view.surfaces=[new T.Mesh(undefined,shared),new T.Mesh(undefined,shared),new T.Mesh(undefined,pane)]
  view.renderer={localClippingEnabled:false}
  view.sectionBox=new T.Box3(new T.Vector3(-3,-2,-1),new T.Vector3(5,2,2))
  view.floor=new T.Mesh()
  return {view,shared,pane}
}

test('a moving section follows the measured bounds and leaves the room intact',()=>{
  const {view,shared,pane}=preview()
  view.section('x',.25)
  const plane=shared.clippingPlanes[0]
  assert.equal(plane.distanceToPoint(new T.Vector3(-1,0,9)),0)
  assert.ok(plane.distanceToPoint(new T.Vector3(-2,0,0))<0)
  assert.equal(pane.clippingPlanes[0],plane)
  assert.equal(view.floor.material.clippingPlanes,null)
  assert.equal(shared.clipShadows,true)
  const version=shared.version
  view.section('x',.75)
  assert.equal(shared.clippingPlanes[0],plane)
  assert.equal(plane.distanceToPoint(new T.Vector3(3,0,0)),0)
  assert.equal(shared.version,version)
  view.section('-z',.25)
  assert.equal(plane.distanceToPoint(new T.Vector3(0,0,1.25)),0)
  assert.ok(plane.distanceToPoint(new T.Vector3(0,0,2))<0)
  view.section()
  assert.equal(shared.side,T.FrontSide)
  assert.equal(pane.side,T.DoubleSide)
  assert.equal(pane.opacity,.285)
  assert.equal(shared.clippingPlanes,null)
  assert.equal(shared.clipShadows,false)
  assert.equal(view.renderer.localClippingEnabled,false)
})

test('bad section inputs leave the last valid view alone',()=>{
  const {view,shared}=preview()
  view.section('y',.5)
  const plane=shared.clippingPlanes[0]
  for(const args of [['q',.2],['',.4],['x',1.1],['x',NaN],['z',-.1],['-y',Infinity]]) {
    assert.throws(()=>view.section(...args),RangeError)
  }
  assert.equal(plane.distanceToPoint(new T.Vector3(40,0,40)),0)
  assert.equal(plane.normal.y,1)
  view.section(null)
  view.section(null)
  assert.equal(shared.clippingPlanes,null)
})
