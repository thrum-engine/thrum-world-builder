import test from 'node:test'
import assert from 'node:assert/strict'
import {coverTextureBytes,gradeGrain,plannedCoverBytes,scatterLayer} from './bank-grain.mjs'
import {allocation} from './plates.mjs'
import {mkdtempSync,rmdirSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'

test('projections reserve both mip chains and the white fallback even when the field is empty',()=>{
  assert.equal(coverTextureBytes(),0)
  assert.equal(plannedCoverBytes(),0)
  for(const [side,total] of [[64,43692],[128,174764],[256,699052]]){
    assert.equal(coverTextureBytes({grain:Buffer.alloc(side*side)}),total)
    assert.equal(plannedCoverBytes({product:{layer:{pages:[{counts:[1]}]}}},{grainSize:side}),total)
  }
  assert.throws(()=>coverTextureBytes({grain:[]}),/Unsupported/)
})

test('only admitted stone pages reserve the large chart before allocating ground mips',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'ground-'))
  t.after(()=>rmdirSync(dir))
  const layer={pages:[{counts:[0,80]}]}
  const cover=()=>plannedCoverBytes({product:{layer}})
  assert.equal(cover(),43692)
  const empty=await allocation(dir,{textureMiB:1})
  layer.pages.push({counts:[1,0]})
  const withStones=await allocation(dir,{textureMiB:1,cover:cover()})
  assert.equal(withStones.cover,699052)
  assert.equal(withStones.reserved-empty.reserved,withStones.cover)
  assert.equal(empty.pixels-withStones.pixels,withStones.cover*.75)
  await assert.rejects(allocation(dir,{textureMiB:.7,cover:cover()}),e=>
    e.diagnostic.code==='BUDGET_TEXTURE'&&e.diagnostic.actual===withStones.reserved+65536)
})

test('shingle follows its parent mineral and spends memory only on admitted stones',async()=>{
  const chip=async (mineral,grainSize,n=1)=>scatterLayer({product:{layer:{pages:[{counts:[n,1]}]}}},{},{mineral,grainSize})
  const water=await chip('riverstone')
  assert.deepEqual(water,await chip('riverstone',256))
  assert.equal(water.grain.length,65536)
  const patches=Array.from({length:4},()=>[])
  water.grain.forEach((v,i)=>patches[(i>>15)*2+((i>>7)&1)].push(v))
  assert.equal(new Set(patches.map(p=>p.join(','))).size,4)
  for(const p of patches){
    assert(p.every(v=>Number.isInteger(v)&&v>=83&&v<=253))
    const mean=p.reduce((a,b)=>a+b)/p.length
    assert(Math.abs(mean-168)<9)
  }
  assert.notDeepEqual(water.mineral.pixels,(await chip('basalt',256)).mineral.pixels)
  assert.equal((await chip('basalt',128)).grain.length,128**2)
  assert.equal((await chip('gneiss',256,0)).grain.length,64**2)
  await assert.rejects(chip('riverstone',1024),/grain sheet/)
  const flat=Buffer.alloc(64,123)
  assert(gradeGrain(flat,8).every(v=>v===168))
  flat[7]=255
  assert(gradeGrain(flat,8)[7]>240)
})
