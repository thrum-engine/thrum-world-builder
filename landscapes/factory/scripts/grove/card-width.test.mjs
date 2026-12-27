import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,rmSync} from 'node:fs'
import {widthField,fitCrown,sprigField} from './card-width.mjs'
import {pruneCrown} from './crown-prune.mjs'
import {growFir,treeMesh} from './fir.mjs'
import {masks} from './outline.mjs'
import {conifers} from './materials.mjs'
import {family,json} from './files.mjs'
import {catalogFiles} from './components.mjs'

test('the whole branch axis stays fixed even for an asymmetric trimmed chart',()=>{
  const f=[0,0,1,1,.41]
  f.quad=[[.3,0],[.04,.94],[.78,1],[.89,.12]]
  const base=[.7,1.4,-5.7],tip=[-2.1,3.8,1.4],width=[-1.6,.27,.12]
  const p=[0,3,1,2].flatMap(k=>base.map((v,j)=>v+tip[j]*f.quad[k][1]+width[j]*(f.quad[k][0]-f[4])))
  const d=widthField(p,[f])
  for(const [j,k] of [0,3,1,2].entries())for(let i=0;i<3;i++){
    const q=3*j+i
    assert(Math.abs(d[q]-width[i]*(f.quad[k][0]-f[4]))<1e-10)
    assert(Math.abs(p[q]-d[q]-base[i]-f.quad[k][1]*tip[i])<1e-10)
  }
  assert.throws(()=>widthField(p,[]))
})

test('fit each reduced fir to its neighbour with the same wind, UVs, apex, and geometry budget',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-card-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const frames=await conifers(dir),graph=growFir(json(join(family,'recipes/fir.json')),5)
  const models=[0,1,2].map(i=>treeMesh(graph,i,frames)),images=new Map()
  await masks(dir,[[{material:'fir'}]],images)
  pruneCrown(graph,frames,models,images)
  const before=structuredClone(models.map(m=>m.surfaces))
  fitCrown(graph,frames,models,images)
  assert.deepEqual(structuredClone(models[0].surfaces),before[0])
  for(const level of [1,2]){
    const {tags:{widthFit:q,pruning},surfaces}=models[level]
    assert(q.wider&&q.narrower&&q.after<q.before)
    assert(q.wider+q.narrower<=pruning.retained)
    assert.notDeepEqual(surfaces.fir.p,before[level].fir.p)
    const result=structuredClone(surfaces)
    result.fir.p=before[level].fir.p
    assert.deepEqual(result,before[level])
  }
  assert(catalogFiles(['fir']).includes('card-width.mjs'))
})

test('changing the width of a folded spray fixes the stem, curl and tip across both levels',()=>{
  for(const n of [2,3]){
    const p=Array.from({length:6*n},(_,k)=>Math.sin(k*1.73))
    const offset=sprigField(p,n)
    for(const i of [0,3*n])for(let k=0;k<3;k++){
      const left=i+k,right=i+3*(n-1)+k
      assert.equal(offset[left],-offset[right])
      assert.equal(offset[right],.5*(p[right]-p[left]))
      if(n===3)assert.equal(offset[left+3],0)
    }
  }
  assert.throws(()=>sprigField([0,1,2],2))
  assert(catalogFiles(['salal']).includes('card-width.mjs'))
})
