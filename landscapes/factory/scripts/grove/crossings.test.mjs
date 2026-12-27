import test from 'node:test'
import assert from 'node:assert/strict'
import {Vector3} from 'three'
import {pierce} from './crossings.mjs'

const p=(x,y,z=0)=>new Vector3(x,y,z)
const leaf=[p(0,0),p(1,0),p(0,1)],uv=[0,0,1,0,0,1]
const rod=[p(0,.2,-1),p(.2,.2,1),p(1.2,.2,1)]
const alpha={data:new Uint8Array(100).fill(255,41,43),info:{width:100,height:1}}
test('a fine vein in a cutout is tested between the two intersection endpoints',()=>{
  const hit=pierce(leaf,uv,rod,alpha,p(0,0),.125)
  assert(hit&&hit.x>=.41&&hit.x<.43&&Math.abs(hit.y-.2)<1e-10)
  const hole={...alpha,data:new Uint8Array(100).fill(255,62)}
  assert.equal(pierce(leaf,uv,rod,hole,p(0,0),0),null)
  assert.equal(pierce(leaf,uv,rod,alpha,p(.4,.2),.04),null)
})
test('overhanging and enclosed stem triangles are both considered, on either face',()=>{
  const long=[p(-1,.2,-1),p(-1,.2,1),p(4,.2,1)]
  assert(pierce(leaf,uv,long,alpha,p(0,0),.1))
  assert(pierce(leaf,uv,[...long].reverse(),alpha,p(0,0),.1))
  assert.equal(pierce(leaf,uv,long.map(v=>v.clone().add(p(0,0,1.1))),alpha,p(0,0),0),null)
})

test('unused margins shrink across every tier without shifting the texels a leaf samples',async()=>{
  const {trimWidth}=await import('./posture.mjs')
  const s={uv:[.15,.31,.32,.82,.22,.52,.68,.46,.86,.27,.69,.38],i:[0,1,2,3,4,5]}
  const t={uv:[.096,.31,.35,.82,.33,.52],i:[0,1,2]}
  const before=structuredClone([s,t])
  const {span,trim}=trimWidth([s,t],768,2)
  assert.equal(trim,48)
  assert.equal(span,288)
  for(const [j,{uv}] of [s,t].entries())for(let i=0;i<uv.length;i+=2){
    assert.equal(before[j].uv[i+1],uv[i+1])
    const column=Math.floor(uv[i]*2)
    assert.equal(Math.floor(before[j].uv[i]*2),column)
    assert(Math.abs(uv[i]*span*2-(before[j].uv[i]*768-(2*column+1)*trim))<1e-8)
  }
  assert.throws(()=>trimWidth([{...before[0],i:[0,2,5]}],768,2),/atlas column/)
})
test('all four leaf tiles and the narrow willow mask pin the stem but let the tip move',async()=>{
  const {field}=await import('./wind.mjs')
  for(const name of ['salal','willow']){
    const tiles=name==='salal'?[[.25,.408,.022],[.25,.933,.535],[.743,.39,.066],[.752,.903,.539]]:[[.5,.802,.043]]
    const a={TEXCOORD_0:new Float32Array(tiles.flatMap(([u,hi,lo])=>[u,hi,u,lo])),_WIND:new Uint8Array(8*tiles.length)}
    const {report,bytes}=field([{name,type:name,a}])
    assert.equal(report.anchors,tiles.length)
    assert.equal(report.moving,tiles.length)
    for(const [u,hi,lo] of tiles)for(const d of [-.00064,0,.00064]){
      const at=v=>3*(Math.floor((u+d)*256)+Math.floor((v+d)*256)*256)
      assert.equal(bytes[at(hi)]+bytes[at(hi)+1],0)
      assert(bytes[at(lo)+1]>32)
    }
  }
})

