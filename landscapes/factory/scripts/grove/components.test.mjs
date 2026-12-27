import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {catalog} from './catalog.mjs'
import {catalogFiles} from './components.mjs'
import {families} from './recipe.mjs'
import {makeFamily} from './family.mjs'
import {stamp,verify} from './files.mjs'
import {geography} from './build.mjs'

test('a tree, two ground plants, a replacement family and a standalone export share products',async t=>{
  const out=mkdtempSync(join(tmpdir(),'kit-parts-'))
  t.after(()=>rmSync(out,{recursive:true}))
  const request={canopy:'fir',variants:[4],understory:{sorrel:[2],flower:[1]}}
  const a=await catalog(out,request)
  assert.deepEqual(a.cache,{hit:false,built:['fir','sorrel','flower'],reused:[]})
  const b=await catalog(out,{...request,understory:{sorrel:[2],flower:[0,1]}})
  assert.deepEqual(b.cache,{hit:false,built:['flower'],reused:['fir','sorrel']})
  for(const name of ['fir','sorrel'])assert.equal(a.report.components[name],b.report.components[name])
  assert.notEqual(a.report.components.flower,b.report.components.flower)
  assert.deepEqual(Object.keys(b.registry),['fir-4','sorrel-2','flower-0','flower-1'])
  assert.deepEqual(b.registry['fir-4'],a.registry['fir-4'])
  assert.deepEqual(b.registry['sorrel-2'],a.registry['sorrel-2'])
  const {kit}=await makeFamily(out,{kind:'flower',variants:[0,1]})
  assert.equal(kit.key,b.report.components.flower)
  assert(kit.cache.hit)
  const repeat=await catalog(out,request)
  assert.deepEqual(repeat.cache,{hit:true,built:[],reused:['fir','sorrel','flower']})
  assert.deepEqual(repeat.report,verify(a.dir))
})
test('source changes to one recipe need not evict other families',()=>{
  const keys=Object.keys(families)
  for(const kind of keys)assert(catalogFiles([kind]).includes('production.mjs'))
  assert(!catalogFiles(['fir','tuft','rock']).includes('flowers.mjs'))
  assert(!catalogFiles(['flower']).includes('fir.mjs'))
  assert(!catalogFiles(['rock']).includes('shoot.mjs'))
  assert(catalogFiles(['fir']).includes('shoot.mjs'))
  assert(catalogFiles(['tuft']).includes('mask-quad.mjs'))
  assert(catalogFiles(keys).includes('stone-tier.mjs'))
})
test('placement identity ignores intermediate bands unless route clearance changes',()=>{
  const tier={bounds:[[0,0,0],[1,1,1]]}
  const fingerprint=(ranges,foot,route)=>stamp(geography({corridor:route},{},{logs:[]},
    {registry:{'flower-0':{ranges,levels:ranges.map(()=>tier),foot}}}))
  assert.equal(fingerprint([5,12]),fingerprint([5,8,12]))
  assert.notEqual(fingerprint([5,12]),fingerprint([5,13]))
  assert.notEqual(fingerprint([5,12]),fingerprint([5,12],{radius:1}))
  assert.notEqual(fingerprint([5,12],null,{}),fingerprint([5,8,12],null,{}))
})

