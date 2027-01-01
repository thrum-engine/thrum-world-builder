import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {Cave} from '../web/lab/mouth/cave.js'

test('each draw uses its own eye and the finished head pose',()=>{
  const uniforms={
    mouthWorld:{value:new T.Matrix4()},mouthLamp:{value:0},mouthOut:{value:new T.Vector3()},
    mouthEye:{value:new T.Vector3()},mouthSide:{value:new T.Matrix3()}
  }
  const weights={uniforms},stage={camera:new T.PerspectiveCamera()},head=new T.Bone()
  const inverse=new T.Matrix4().makeTranslation(0,-1.6,0)
  for(const [x,z,turn] of [[0,2,.1],[2,0,-.3],[-.4,1.3,.25]]){
    stage.camera.position.set(x,1.4,z)
    stage.camera.lookAt(0,1.5,0)
    stage.camera.updateMatrixWorld()
    head.rotation.set(.02,turn,.04)
    head.position.set(.03,1.6+.1*turn,.06)
    head.updateMatrixWorld()
    Cave.prototype.place.call(weights,stage,head,inverse)
    const real=head.matrixWorld.clone().multiply(inverse)
    assert.ok(real.equals(uniforms.mouthWorld.value))
    const eye=uniforms.mouthEye.value.clone().applyMatrix4(real)
    assert.ok(eye.distanceTo(stage.camera.position)<1e-10)
    const ray=new T.Vector3(0,0,-1)
    const measured=ray.clone().applyMatrix3(uniforms.mouthSide.value).transformDirection(real)
    assert.ok(measured.distanceTo(ray.transformDirection(stage.camera.matrixWorld))<1e-10)
  }
})
