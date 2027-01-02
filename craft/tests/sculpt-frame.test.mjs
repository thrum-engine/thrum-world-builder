import test from 'node:test'
import assert from 'node:assert/strict'
import {Vector3,PerspectiveCamera,OrthographicCamera} from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {frameSculpt,bodyView} from '../web/studio/sculpt-frame.js'

const near=(x,y)=>assert.ok(Math.abs(x-y)<1e-8,`${x} differs from ${y}`)

function check(controls,dist,height,aspect,azimuth){
  const cam=controls.object, width=height*aspect, centre=new Vector3(.02,.85,-.03)
  const back=new Vector3(Math.sin(azimuth),0,Math.cos(azimuth))
  const right=new Vector3().crossVectors(cam.up,back)
  frameSculpt(controls,centre,back,dist,width,height)
  controls.update()
  cam.updateMatrixWorld()
  near(cam.position.distanceTo(centre),dist)
  for(const sign of [-1,1]){
    const corner=centre.clone().addScaledVector(right,sign*width/2).addScaledVector(cam.up,sign*height/2)
    const p=corner.project(cam)
    near(p.x,sign)
    near(p.y,sign)
    assert.ok(p.z>-1&&p.z<1)
  }
}

test('the orbit preserves the solved rectangle for distant body views and narrow detail crops',()=>{
  const controls=new OrbitControls(new PerspectiveCamera(26,1,.04,60))
  controls.maxDistance=12
  for(const angle of [0,Math.PI/2]){
    check(controls,25,1.9,.8,angle)
    check(controls,25,.32,.8,angle)
    check(controls,1.4,.31,1,angle)
    check(controls,80,2,1.2,angle)
  }
})

test('switching projection on one inspector keeps the reference rectangle centred',()=>{
  const controls=new OrbitControls(new OrthographicCamera(-1,1,1,-1,.01,60))
  check(controls,3.8,1.9,1,0)
  controls.object=new PerspectiveCamera(26,1,.04,60)
  check(controls,25,.34,.78,-Math.PI/2)
  controls.object=new OrthographicCamera(-1,1,1,-1,.01,60)
  check(controls,4,.34,.74,0)
})

test('full body focus leaves a portrait for the closest installed body direction',()=>{
  const pose=(azimuth_deg,photo)=>({camera:{azimuth_deg},channels:{photo}})
  const views=[pose(2,'face.jpg'),pose(272,'profile.jpg'),pose(0),pose(-90),pose(90)]
  const actor={actor:'test',views}
  assert.equal(bodyView(actor,0),2)
  assert.equal(bodyView(actor,1),3)
  assert.equal(bodyView(actor,4),4)
  assert.equal(bodyView({views},1),1)
  assert.equal(bodyView({...actor,views:views.slice(0,2)},0),0)
  assert.equal(bodyView(null,0),0)
})
