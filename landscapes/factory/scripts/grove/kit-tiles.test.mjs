import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import test from 'node:test'
import {crownTile} from './impostor.mjs'
import {kitTiles,kitSHA256} from './kit-tiles.mjs'
import {defaultAssetsRoot} from './thrum-assets.mjs'

test('a single crown keeps its proportions, pivot, and transparent edges',async()=>{
  const geometry={parts:[{material:'blade',indices:[0,1,2],attributes:{
    POSITION:[-1,0,0,1,0,0,0,5,0],NORMAL:[0,0,1,0,0,1,0,0,1]}}]}
  const {pigment,shape,pivot,descriptor}=await crownTile(geometry,'',{side:128})
  assert.deepEqual(pivot,[0,2.5,0])
  assert.equal(pigment.length,4*128**2)
  assert.equal(shape.length,pigment.length)
  assert(Math.abs(descriptor.extent_m[0]/descriptor.extent_m[1]-.4)<1e-6)
  assert.equal(pigment[3],0)
  assert.equal(pigment[4*(128*64+64)+3],255)
  assert(descriptor.area>7000&&descriptor.area<8300)
  await assert.rejects(crownTile(geometry,'',{view:8}),/view/)
  await assert.rejects(crownTile(geometry,'',{superSample:32}),/samples/)
})
test('tile jobs have bounded allocations and require supported kit references',async()=>{
  const valid={id:'hemlock',variant:0}
  for(const spec of [{side:0},{side:255},{side:512,tiles:Array(33).fill(valid)},{tiles:[]},
    {tiles:[{...valid,variant:-1}]},{tiles:[{...valid,view:10}]},
    {tiles:[{...valid,kitSHA256:'unknown'}]},{tiles:[{id:'../hemlock'}]}]){
    await assert.rejects(kitTiles({tiles:[valid],...spec},null),/Invalid|up to/)
  }
  await assert.rejects(kitTiles({tiles:[valid]},null),/Missing/)
})
test('a mounted cedar is reproducible and pinned by the verified manifest',async t=>{
  const root=defaultAssetsRoot()
  if(!root)return t.skip('No local catalogue mounted')
  const kit=JSON.parse(readFileSync(join(root,'index.json'))).assets.find(row=>row.id==='cedar')
  if(!kit)return t.skip('Catalogue has no cedar')
  const tile={id:kit.id,variant:kit.variants[0],view:1,kitSHA256:kitSHA256(JSON.parse(readFileSync(join(root,kit.path,'manifest.json'))))}
  const job={side:64,tiles:[tile]}
  const first=await kitTiles(job,root)
  const again=await kitTiles(job,root)
  assert.deepEqual(first,again)
  assert.equal(first.rgba.length,64*64*4)
  assert.equal(first.receipt.tiles[0].license,'MIT')
  assert(first.rgba.some((x,i)=>i%4===3&&x>128))
  assert(first.rgba.some((x,i)=>i%4===3&&x===0))
  await assert.rejects(kitTiles({...job,tiles:[{...tile,kitSHA256:'0'.repeat(64)}]},root),/revision changed/)
})
