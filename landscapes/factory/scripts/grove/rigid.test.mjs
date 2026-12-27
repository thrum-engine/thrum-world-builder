import test from 'node:test'
import assert from 'node:assert/strict'
import {Box3,Matrix4,Vector3} from 'three'
import {boulders,reductions,rigidShape} from './rigid.mjs'
import {boundProducts} from './browser-fit.mjs'

test('solid levels measure both directions and the transformed box encloses every tier',()=>{
  const slab=(offset,reach=1)=>({material:'riverstone',
    attributes:{POSITION:new Float32Array([0,offset,0,reach,offset,0,0,offset,1])},
    indices:[0,1,2]})
  const all=[slab(0),slab(.0625),slab(0,1.25)]
  const info=reductions(all)
  assert.deepEqual(info.errors.map(v=>v.metres),[0,.0625,.25])
  const placed={x:148.1,y:7.33,z:-92.45,yaw:-2.3,scale:1.75}
  const keys=['large','medium','small']
  const q=rigidShape(info,keys,placed,3.8)
  const bounds=new Box3(...q.alternatives.bounds.map(c=>new Vector3(...c)))
  const matrix=new Matrix4().fromArray(q.matrix.flat())
  for(const p of all)for(let i=0;i<9;i+=3){
    const value=new Vector3().fromArray(p.attributes.POSITION,i).applyMatrix4(matrix)
    assert(bounds.containsPoint(value))
  }
  assert.deepEqual(q.alternatives.levels,[['medium',.0625*1.75],['small',.25*1.75]])
  const names=keys.map(n=>n+'.glb')
  const draws=[{mesh:keys[0],...q}]
  assert.deepEqual(boundProducts([...names,'unused.glb'],draws),names)
  assert.throws(()=>boundProducts(names.slice(0,2),draws),/small/)
  assert.throws(()=>reductions([slab(0),{...slab(0),material:'leaf'}]))
  assert.throws(()=>reductions([slab(0),slab(0,0)]))
})

test('rigid draw allowance is stable under reordering, independent of the trail or camera',()=>{
  const items=[[.36,0],[.7,1],[1.3,6],[1.2,0],[.7,0]].map(([scale,distance],i)=>({scale,distance,p:{key:String(i)}}))
  const groups=new Map([['rock-4',items.slice(0,2)],['rock-6',items.slice(2)],['fir-0',[{p:{key:'other'},scale:12,distance:0}]]])
  const recipe={minScale:.5,max:2}
  assert.deepEqual([...boulders(groups,recipe)],['3','1'])
  assert.deepEqual([...boulders(new Map([['rock-0',items.reverse()]]),recipe)],['3','1'])
  assert.equal(boulders(groups,null).size,0)
  assert.throws(()=>boulders(groups,{max:12.5}))
})

