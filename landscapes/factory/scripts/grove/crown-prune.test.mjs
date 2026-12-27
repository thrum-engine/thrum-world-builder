import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,readFileSync,rmSync} from 'node:fs'
import {thinPanels,pruneCrown} from './crown-prune.mjs'
import {masks} from './outline.mjs'
import {growFir,treeMesh} from './fir.mjs'
import {conifers} from './materials.mjs'
import {maskMips} from './atlas.mjs'
import {silhouette} from './shoot.mjs'
import {quadArea} from './mask-quad.mjs'
import {family,json} from './files.mjs'
import {catalogFiles} from './components.mjs'

test('removing a panel makes its remaining neighbour indispensable',()=>{
  const depth=Uint32Array.from([2,1,1]),coverage=new Uint32Array(18)
  coverage[0]=3
  const panels=[[0],[0],[],[1],[2],[],[],[],[],[],[],[],[],[],[],[]]
  const pinned=new Set(panels.slice(2).map((_,i)=>i+2))
  const {removed,total}=thinPanels({depth,coverage,panels},pinned)
  assert.deepEqual([...removed],[0])
  assert.equal(total,0)
  assert.equal(depth[0],1)
})

test('interior thinning keeps terminals and the distant shoots, without moving the survivors',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-crown-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const frames=await conifers(dir),graph=growFir(json(join(family,'recipes/fir.json')),0)
  const models=[0,1,2].map(i=>treeMesh(graph,i,frames))
  const images=new Map(),sets=silhouette(graph,frames)
  const before=models.map(m=>structuredClone({...m.surfaces.fir}))
  await masks(dir,[[{material:'fir'}]],images)
  pruneCrown(graph,frames,models,images)
  assert.deepEqual({...models[0].surfaces.fir},before[0])
  let parent
  for(const [level,selection] of [[1,sets.medium],[2,sets.far]]){
    const surf=models[level].surfaces.fir,q=models[level].tags.pruning
    assert(q.worst<=.007&&q.removed>0&&q.lost<=.003*q.samples)
    const {i,...rest}=surf
    assert.deepEqual({...rest,i:before[level].i},before[level])
    const ids=new Set(i.map(x=>x>>2))
    const all=graph.shoots.filter(sh=>selection.has(sh))
    const kept=new Set(all.filter((s,k)=>ids.has(k)))
    assert.equal(kept.size,q.retained)
    for(const s of graph.shoots)if(!s.rank)assert(kept.has(s))
    if(parent)for(const s of kept)assert(parent.has(s))
    parent=kept
  }
  assert(catalogFiles(['fir']).includes('crown-prune.mjs'))
  // Check visible texel centres using the actual coverage-adjusted mips.
  // Very small levels can no longer resolve two separate needle clusters.
  const source='fir.cutout.png'
  await maskMips(dir,source)
  const packet=readFileSync(join(dir,source+'.mips'))
  for(const [f,key] of ['bough','fan'].entries()){
    const frame=frames[key]
    assert(quadArea(frame.quad)<(f?.61:.74))
    for(let w=512,b=0;w>=8;b+=8*w*w,w>>=1){
      for(let y=0;y<w;y++)for(let x=0;x<w;x++){
        if(packet[b+4*(y*w*2+f*w+x)+3]<128)continue
        const u=(x+.5)/w,v=1-(y+.5)/w/frame[5]
        for(let i=0;i<4;i++){
          const [a,c]=frame.quad[i],[r,s]=frame.quad[(i+1)%4]
          assert((r-a)*(v-c)-(s-c)*(u-a)<=1e-8,key+' mip '+w+' at '+x+','+y)
        }
      }
    }
  }
})
