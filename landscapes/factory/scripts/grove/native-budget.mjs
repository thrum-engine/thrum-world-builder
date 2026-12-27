// The cooked manifest covers the complete material, crown and motion
// inventory. The renderer creates additional textures and geometry for
// streamed cover. Count each allocation only once, even across a long take.
import assert from 'node:assert/strict'
import {requireValue} from './problems.mjs'

const MiB=1024**2
const formats={AppleAstc:'ASTC4x4',DesktopBc:'BC7',Portable:'RGBA8'}

export function nativeProfile(devices,device=Object.hasOwn(devices,'mac')?'mac':Object.keys(devices)[0]){
  assert(Object.hasOwn(devices,device),'Choose a device in the game budget')
  const profile=devices[device]
  return {device,limit:Math.floor(profile.textureMiB*MiB),meshLimit:Math.floor(profile.meshMiB*MiB),
    uploadLimit:Math.floor(profile.uploadMiBPerFrame*MiB)}
}

function check(profile,key,kind,actual,limit,suggestion){
  requireValue(actual<=limit,'Native '+kind+' exceeded the receiving game budget','BUDGET_'+kind.toUpperCase(),
    'grove.json#/delivery/devices/'+profile.device+'/'+key,actual,limit,suggestion,{unit:'bytes'})
}

export function nativeCopyLimit(profile,cover){
  // The cover pass has its own queue. Leave space for a 256 KiB page
  // transfer and the per-frame uniform, rounded to the next KiB.
  const reserve=cover?257*1024:0
  check(profile,'uploadMiBPerFrame','upload',reserve+1,profile.uploadLimit,
    'Leave room for the scene upload or disable ground detail on this device.')
  return profile.uploadLimit-reserve
}

export function nativeBudget({shots,cover},exhibit,profile){
  const format=formats[shots[0].draw?.textureProfile]
  assert(format&&exhibit.publication.profiles[format],'Missing native texture profile')
  const cooker=exhibit.publication.profiles[format].payload
  let mesh=0,maxCopy=0
  for(const {draw} of shots){
    assert.equal(formats[draw.textureProfile],format,'Texture profile changed during capture')
    assert(Number.isSafeInteger(draw.geometryBytes)&&Number.isSafeInteger(draw.maxCopy),'Missing native buffer counters')
    mesh=Math.max(mesh,draw.geometryBytes)
    maxCopy=Math.max(maxCopy,draw.maxCopy)
  }
  const coverTextures=cover?.extraTextures??0
  const coverBuffers=cover?cover.peakBytes+cover.fixedBuffers:0
  if(cover&&exhibit.textures.cover!=null)
    assert.equal(coverTextures,exhibit.textures.cover,'The live cover textures differ from their projection reserve')
  const texturePayloadWithCover=cooker+coverTextures
  const geometryWithCover=mesh+coverBuffers
  // The two high-water marks need not be simultaneous.
  const copyUpperBound=maxCopy+(cover?cover.maxUpload+48:0)
  check(profile,'textureMiB','texture',texturePayloadWithCover,profile.limit,'Reduce texture sizes or narrow the projected area.')
  check(profile,'meshMiB','mesh',geometryWithCover,profile.meshLimit,'Reduce mesh detail, variant count or game prop cost.')
  check(profile,'uploadMiBPerFrame','upload',copyUpperBound,profile.uploadLimit,'Reduce the largest page or disable ground detail on this device.')
  return {...profile,format,cooker,coverTextures,texturePayloadWithCover,mesh,coverBuffers,geometryWithCover,copyUpperBound}
}
