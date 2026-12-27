import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {point} from './math.mjs'
import {planeFit,representative,patches} from './shoot-fit.mjs'
import {growFir,treeMesh} from './fir.mjs'
import {silhouette} from './shoot.mjs'
import {family,json} from './files.mjs'
import {conifers} from './materials.mjs'
import {topology} from './topology.mjs'

test('fitting a flat spray preserves the stem and scale for either handedness through an asymmetric mask',()=>{
  const size=63,data=Buffer.alloc(4*size*size)
  for(let y=3;y<size;y++)for(let x=3;x<size/2+13*Math.cos(y*.14);x++)data[4*(y*size+x)+3]=255
  const chart=[0,0,.5,1,.4,.975]
  const rows=[[0,.1,.76],[.38,.05,.97],[1,.09,.63]]
  const fit=planeFit(rows,chart,data,size,0)
  const base=point(3,5,7)
  const along=point(.01,.87,-.33),across=point(.64,0,0)
  for(const flip of [1,-1]){
    const result=representative(fit,{base,along,across,normal:point(0,0,1),flip,tip:0,roll:0},base,0,0)
    assert(along.distanceTo(result.axis)<1.e-10)
    assert(across.distanceTo(result.across)<1.e-10)
  }
  assert(patches(chart,data,size,0).every(p=>p.x<.34))
  assert.throws(()=>planeFit(rows,chart,data.fill(0),size,0),/opaque/)
})

test('all fir ages keep terminal sprays and both tiers stay nested, inexpensive and correctly oriented',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-crowns-'))
  t.after(()=>rmSync(dir,{recursive:true}))
  const atlas=await conifers(dir),profile=json(join(family,'recipes/fir.json'))
  for(let i=0;i<profile.forms.length;i++){
    const graph=growFir(profile,i)
    const {medium,far}=silhouette(graph,atlas)
    for(const sh of graph.shoots){
      if(sh.rank===0)assert(far.has(sh))
      if(far.has(sh))assert(medium.has(sh))
    }
    for(const [tier,keep] of [[1,medium],[2,far]]){
      const tree=treeMesh(graph,tier,atlas)
      assert.equal(tree.surfaces.fir.count,keep.size*4)
      assert.equal(tree.surfaces.fir.i.length,keep.size*6)
      const report=topology({name:tree.name,parts:tree.parts().map(p=>p.buffers())})
      assert.equal(report.uvZero+report.shading.opposing+report.degenerate+report.inconsistentWind,0,tree.name)
    }
  }
})

