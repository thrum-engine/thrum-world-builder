import test from 'node:test'
import assert from 'node:assert/strict'
import {nativeBudget,nativeCopyLimit,nativeProfile} from './native-budget.mjs'

const mac={textureMiB:64,meshMiB:96,uploadMiBPerFrame:8}
const devices={portable:{...mac,textureMiB:112},mac}
const profile=nativeProfile(devices)
const cover={peakBytes:1114960,fixedBuffers:13284,extraTextures:699052,maxUpload:236964}
const projection=(payload=66000000)=>({textures:{cover:cover.extraTextures},publication:{profiles:{
  ASTC4x4:{payload},BC7:{payload},RGBA8:{payload:90000000}}}})
function take(textureProfile='AppleAstc'){
  const frame=(geometryBytes,maxCopy)=>({draw:{textureProfile,geometryBytes,maxCopy}})
  return {shots:[frame(30161664,8123540),frame(30000000,0)],cover}
}

test('native budget uses the selected format, peak mesh and both live cover allocations',()=>{
  assert.equal(profile.device,'mac')
  assert.equal(nativeCopyLimit(profile,true),8*1024**2-257*1024)
  assert.equal(nativeCopyLimit(profile,false),8*1024**2)
  assert.deepEqual(nativeBudget(take(),projection(),profile),{
    device:'mac',format:'ASTC4x4',cooker:66000000,coverTextures:699052,texturePayloadWithCover:66699052,
    mesh:30161664,coverBuffers:1128244,geometryWithCover:31289908,copyUpperBound:8360552,
    limit:67108864,meshLimit:100663296,uploadLimit:8388608})
  const review=take('DesktopBc')
  delete review.cover
  assert.equal(nativeBudget(review,projection(),profile).geometryWithCover,30161664)
  const other=nativeProfile(devices,'portable')
  assert.equal(nativeBudget(take('Portable'),projection(),other).texturePayloadWithCover,90699052)
  assert.equal(nativeProfile({desktop:mac}).device,'desktop')
})

test('a single byte over the game limit fails with a device and byte count',()=>{
  const over=(key,code,value)=>error=>{
    assert.equal(error.diagnostic.code,code)
    assert.equal(error.diagnostic.path,'grove.json#/delivery/devices/mac/'+key)
    assert.equal(error.diagnostic.unit,'bytes')
    assert.equal(error.diagnostic.actual,value)
    return true
  }
  assert.throws(()=>nativeBudget(take(),projection(67041984),profile),over('textureMiB','BUDGET_TEXTURE',67741036))
  assert.throws(()=>nativeBudget(take(),projection(),{...profile,meshLimit:31289907}),over('meshMiB','BUDGET_MESH',31289908))
  assert.throws(()=>nativeBudget(take(),projection(),{...profile,uploadLimit:8360551}),over('uploadMiBPerFrame','BUDGET_UPLOAD',8360552))
  assert.throws(()=>nativeCopyLimit({...profile,uploadLimit:257*1024},true),over('uploadMiBPerFrame','BUDGET_UPLOAD',257*1024+1))
  assert.equal(nativeBudget(take(),projection(profile.limit-cover.extraTextures),profile).texturePayloadWithCover,profile.limit)
})

test('reject an unaccounted chart or a changed format instead of quoting the wrong costs',()=>{
  const capture=take()
  assert.throws(()=>nativeBudget({...capture,cover:{...cover,extraTextures:43692}},projection(),profile),/projection reserve/)
  capture.shots[1].draw.textureProfile='Portable'
  assert.throws(()=>nativeBudget(capture,projection(),profile),/profile changed/)
  assert.throws(()=>nativeBudget(take('unknown'),projection(),profile),/Missing native/)
})
