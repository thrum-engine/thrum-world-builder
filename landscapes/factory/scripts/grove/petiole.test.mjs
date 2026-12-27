import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,rmSync} from 'node:fs'
import {mapleAtlas,fallenMaple} from './maple.mjs'
import {vergeAtlas} from './leaves.mjs'
import {fallenSalal} from './broadleaf.mjs'
import {fitFallen} from './petiole.mjs'
import {project,compare,masks,reviewAngles} from './outline.mjs'
import {topology} from './topology.mjs'
import {point} from './math.mjs'

test('the lighter drape keeps the curl, joins a bent stalk and stays readable from steep and low angles',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-shed-'))
  t.after(()=>rmSync(dir,{recursive:true}))
  const images=new Map(),charts=new Map()
  const shape=await vergeAtlas(dir,true)
  await mapleAtlas(dir)
  await masks(dir,[[{material:'maple'},{material:'verge'}]],images)
  for(const id of [2,9,10,11]){
    const salal=id===2,key=salal?'verge':'maple'
    const models=[0,1].map(l=>salal?fallenSalal(shape,l):fallenMaple(id,l))
    const [high,low]=models,first=high.parts().map(q=>q.buffers())
    const root=point(...low.tags.joints[0])
    fitFallen(models,key,images.get(key),charts)
    assert.equal(low.tags.transfer.unchanged,0)
    assert.deepEqual(high.parts().map(q=>q.buffers()),first)
    const b=low.surfaces.blade
    const base=point().fromArray(b.p,12).lerp(point().fromArray(b.p,15),.5)
    assert(base.distanceTo(root)<1e-10)
    const a=low.surfaces[key]
    assert.equal(a.count,salal?12:9)
    assert(point().fromArray(a.p,salal?3:12).distanceTo(root)<1e-10)
    const next=low.parts().map(q=>q.buffers())
    const stats=topology({name:low.name,parts:next})
    assert.equal(stats.triangles,salal?16:12)
    assert(!stats.degenerate&&!stats.uvZero&&!stats.shading.opposing&&!stats.shading.inverted)
    const frame={center:[0,.017,0],span:salal?.204:.442}
    const scores=reviewAngles.map(view=>compare(...[first,next].map(parts=>project(parts,images,frame,view,128,4))))
    assert(scores.every(s=>s.iou>(salal?.88:.67)),JSON.stringify({id,scores}))
    assert(scores.reduce((s,j)=>s+j.iou,0)/scores.length>(salal?.965:.88))
  }
  assert.equal(charts.size,3)
})
