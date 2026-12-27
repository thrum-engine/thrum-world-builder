import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {family,json} from './files.mjs'
import {shellContacts} from './crossings.mjs'
import {parasol} from './cinder.mjs'
import {topology} from './topology.mjs'

test('a single sealed collector with continuous forks clears its own stem and mantles',()=>{
  const profile=json(join(family,'recipes/parasol.json'))
  let forks=0
  for(const [variant,{rings}] of profile.forms.entries())for(let level=0;level<3;level++){
    const m=parasol(profile,variant,level)
    const parts=m.parts().map(p=>p.buffers())
    const t=topology({parts,tags:m.tags,name:m.name})
    assert.equal(t.shading.inverted+t.shading.opposing,0,m.name)
    const {bodies,joins}=shellContacts(parts)
    assert.equal(bodies,1)
    assert.equal(joins.length,0,m.name)
    assert.equal(t.points*2,t.triangles+4,'Closed genus-zero collector')
    assert.deepEqual(m.tags.forks.map(q=>q.index),Array.from({length:rings-1},(_,i)=>i+1))
    for(const {index,host,shoot} of m.tags.forks){
      assert(host>=6&&shoot>=5)
      const shot=key=>m.tags.inspect.find(q=>q.name===key+'-'+index)
      const f=shot('fork')
      assert.deepEqual(f.point,shot('heel').point)
      assert(shot('heel').eye[1]<f.point[1]-m.tags.radius)
      assert(shot('saddle').eye[1]>f.point[1]+m.tags.radius)
      forks++
    }
  }
  assert(forks>0)
})

test('crossing closed bodies are still independent shells and report the material and position of overlap',()=>{
  const body=(material,offset)=>({
    material,attributes:{POSITION:Float32Array.from([offset,0,0, offset+1,0,0, offset,1,0, offset,0,1])},
    indices:[0,1,2,0,3,1,1,3,2,0,2,3]
  })
  const contact=shellContacts([body('stipe',0),body('pileus',.5),body('other',2)])
  assert.equal(contact.bodies,3)
  assert.equal(contact.joins.length,1)
  assert.deepEqual(contact.joins[0].materials,['stipe','pileus'])
  assert(contact.joins[0].pairs>=2)
  assert.deepEqual(contact.joins[0].bounds[0],[.5,0,0])
})
