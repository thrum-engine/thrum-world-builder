import test from 'node:test'
import assert from 'node:assert/strict'
import { BufferAttribute, Mesh, Group, MeshStandardMaterial, PointLight } from 'three'
import { lightTracks } from '../web/lab/prop-lights.js'

function example() {
  const scene=new Group(), materials=[new MeshStandardMaterial(), new MeshStandardMaterial()]
  const lamps=[new PointLight(),new PointLight(),new PointLight()]
  const table=new Map()
  for (const m of materials) {
    table.set(m,{materials:3})
    scene.add(new Mesh(undefined,m))
  }
  scene.add(...lamps)
  const arrays=[[[0,1],1],[[0,10],1],[[1,0,0,0,1,1],3]].map(([data,n])=>new BufferAttribute(new Float32Array(data),n))
  function channel(pointer,sampler) {
    return {sampler,target:{path:'pointer',extensions:{KHR_animation_pointer:{pointer}}}}
  }
  const clip = {
    samplers:[{input:0,output:1},{input:0,output:2,interpolation:'STEP'}],
    channels:[
      {target:{path:'translation',node:0}},
      channel('/extensions/KHR_lights_punctual/lights/0/intensity',0),
      channel('/materials/3/emissiveFactor',1),
      channel('/materials/0/opaque',0)
    ]
  }
  const parser={
    json:{animations:[clip],nodes:[0,0,1].map(light=>({extensions:{KHR_lights_punctual:{light}}}))},
    associations:table,
    async getDependency(type,i) { return type==='node'?lamps[i]:arrays[i] }
  }
  return {scene,parser,clip,materials,lamps}
}
test('prop lighting follows linear, step and reverse scrubbing on all instances',async()=>{
  const ex=example(), lights=await lightTracks(ex)
  assert.equal(lights.count,2)
  for(const time of [0.25,1.5,0.75,-1]) {
    lights.at(time)
    const value=Math.max(0,Math.min(time,1))*10
    assert.deepEqual(ex.lamps.map(l=>l.intensity),[value,value,1])
    for(const m of ex.materials) assert.deepEqual(m.emissive.toArray(),time>=1?[0,1,1]:[1,0,0])
  }
})
test('unlit props remain valid and malformed supported tracks fail visibly',async()=>{
  let ex=example()
  const empty=await lightTracks(ex,1)
  empty.at(0)
  assert.equal(empty.count,0)
  ex.clip.samplers[1].interpolation='CUBICSPLINE'
  await assert.rejects(lightTracks(ex),/interpolation/)
  ex=example()
  ex.clip.samplers[1].output=1
  await assert.rejects(lightTracks(ex),/contiguous/)
  ex=example()
  ex.parser.associations.clear()
  await assert.rejects(lightTracks(ex),/visible target/)
})
