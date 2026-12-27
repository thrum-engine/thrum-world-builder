import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdirSync,mkdtempSync,rmSync,readdirSync,writeFileSync} from 'node:fs'
import {fileHash,save,json} from './files.mjs'
import {inputs,rules,checked,products} from './reuse.mjs'

function trial(t){
  const base=mkdtempSync(join(tmpdir(),'grove receipt '))
  t.after(()=>rmSync(base,{recursive:true,force:true}))
  const descriptor={id:'marsh'}
  for(const kind of ['kit','area','site']){
    const key=kind+'-'+'e'.repeat(20)
    const dir=join(base,key)
    mkdirSync(dir)
    descriptor[kind]=key
    writeFileSync(join(dir,'part.bin'),kind)
    save(join(dir,'product.json'),{key,files:{'part.bin':fileHash(join(dir,'part.bin'))}})
  }
  save(join(base,'marsh.json'),descriptor)
  return {base,descriptor}
}
test('reuse is limited to complete, intact checks of exactly the same world and target',t=>{
  const {base,descriptor}=trial(t)
  const source={...inputs(base,'marsh'),tools:rules()}
  let runs=0
  const verify=()=>({ok:true,verifiedAllKeys:true,descriptor,serial:++runs})
  const check=(s=source,fmt='blocks',force=false)=>checked(base,s,fmt,force,verify)
  assert(!check().reused)
  assert(check().reused)
  assert.equal(runs,1)
  assert(!check(source,'rgba8').reused)
  assert(!check({...source,tools:'new'}).reused)
  assert(!check(source,'blocks',true).reused)
  const receipt=join(base,descriptor.area,'product.json')
  save(receipt,{...json(receipt),review:2})
  assert(!check({...inputs(base,'marsh'),tools:source.tools}).reused)
  writeFileSync(join(base,descriptor.area,'part.bin'),'changed')
  assert.throws(()=>inputs(base,'marsh'),/Changed product/)
})
test('failed or partial checks are never reused and a manual report edit cannot approve an unchecked map',t=>{
  const {base,descriptor}=trial(t)
  const check=(ok,verifiedAllKeys)=>checked(base,{descriptor},'blocks',false,()=>({ok,descriptor,verifiedAllKeys}))
  assert(!check(false,true).reused)
  assert(!check(true,false).reused)
  assert(!check(true,true).reused)
  const dir=join(base,'checks/cache')
  const file=join(dir,readdirSync(dir)[0])
  const data=json(file)
  data.value.approved=true
  save(file,data)
  assert.throws(()=>check(true,true),/receipt changed/)
})
test('delivery signatures cover world, meshes, wind variants and placements',t=>{
  const {base}=trial(t)
  for(const name of ['source','world','v07'])mkdirSync(join(base,name))
  for(const name of ['bindings','placements','publication'])save(join(base,name+'.json'),{})
  const key=products(base)
  for(const name of ['source','world','v07']){
    const file=join(base,name,'a.bin')
    writeFileSync(file,'')
    assert.notEqual(products(base),key)
    rmSync(file)
    assert.equal(products(base),key)
  }
  save(join(base,'placements.json'),[1])
  assert.notEqual(products(base),key)
})

