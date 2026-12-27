import test from 'node:test'
import assert from 'node:assert/strict'
import {lifecycle} from './delivery.mjs'
import {pack,unpack} from './pages.mjs'
import {instanceKey} from './probe.mjs'
import {encode} from './stream.mjs'

const names=['leaf-0']
function tile(ids,keys=ids.map(id=>instanceKey(id))){
  const p={asset:names[0],x:20,z:0,y:0,yaw:0,scale:[1,1,1],tilt:[0,0],tone:1,range:1}
  const points=encode(ids.map(()=>p),names,keys)
  return unpack(pack({ids,nx:1,nz:1},points,new Float32Array(1),new Uint8Array(4)).buffer)
}
function source(keep,tiles){
  const scene={protected:keep,layout:{index:tiles},stream:{names}}
  const opened=[]
  return {scene,instances:[{id:'sample'}],opened,detail:{page:key=>{opened.push(key);return tiles[key]}}}
}

test('protection covers distant pages without moving a plant into the preview sample',()=>{
  const game=source(['sample','bloom','pollen'],{left:tile([]),middle:tile(['other','pollen','bloom']),right:tile([])})
  const result=lifecycle(game)
  assert.deepEqual(result.protected,game.scene.protected.map(id=>({id,u64:instanceKey(id)})))
  assert.deepEqual(game.instances,[{id:'sample'}])
  assert.deepEqual(game.opened,['left','middle'])
  const local=source(['sample'],{left:tile(['other'])})
  lifecycle(local)
  assert.deepEqual(local.opened,[])
})

test('a missing or misidentified protected placement still prevents export',()=>{
  assert.throws(()=>lifecycle(source(['leaf'],{a:tile(['leaflet'])})),/Missing protected object leaf/)
  assert.throws(()=>lifecycle(source(['leaf'],{a:tile(['leaf'],[instanceKey('other')])})),/identity changed leaf/)
})
