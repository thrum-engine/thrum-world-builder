import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,rmSync} from 'node:fs'
import sharp from 'sharp'
import {save} from './files.mjs'
import {plantStamp,plantContacts} from './plant-contact.mjs'
import {localContact} from './occlusion.mjs'

const asset='garden-leaf-2',name=asset+'-0'
const registry={[asset]:{species:'garden-leaf',archetype:'rosette',levels:[{name}]}}
const placement={asset,x:.02,z:.04,scale:[1,1,1],yaw:0}
function leaf(y=.035){
  return {material:'leaf',attributes:{
    POSITION:Float32Array.of(.025,y,-.088, .255,y,-.088, .255,y,.088, .025,y,.088),
    TEXCOORD_0:Float32Array.of(0,0,1,0,1,1,0,1)
  },indices:Uint16Array.of(0,1,2,2,3,0)}
}
const stamp=(...parts)=>plantStamp({parts})
const shade=(q,patch=[-.5,-.5,.5,.5],p=placement,size=128,gutter=0)=>
  localContact({scene:{patch},registry,instances:[p]},size,gutter,new Map([[asset,q]]))
const peak=q=>Math.max(...q.levels[0])

test('low leaf shape blocks nearby sky once per direction and clears when raised or buried',()=>{
  const a=stamp(leaf()),b=stamp(leaf(),leaf())
  assert.deepEqual(a,b)
  assert(peak(a)>.58)
  assert(peak(stamp(leaf(.21)))<.2)
  assert.equal(peak(stamp(leaf(.4))),0)
  assert.equal(peak(stamp(leaf(-.02))),0)
  for(const level of a.levels)assert(level.every(n=>n>=0&&n<=1))
  assert(Math.min(...shade(a,[-6,-6,6,6],placement,16))>.83)
})

test('placement yaw and unequal scales move the shade, including into a neighbouring tile and gutter',()=>{
  const q=stamp(leaf())
  const p={...placement,x:-.09,scale:[1.2,1,.6]}
  const all=shade(q,[-1,-1,1,1],p,256)
  const east=shade(q,[0,-.5,1,.5],p,144,8)
  const west=shade(q,[-1,-.5,0,.5],p,144,8)
  assert(all[138+133*256]<.56)
  assert(all[95+133*256]>.99)
  let count=0
  for(let j=0;j<144;j++)for(let i=0;i<16;i++){
    const expected=all[120+i+(56+j)*256]
    if(expected<.8)count++
    assert.equal(west[128+i+j*144],expected)
    assert.equal(east[i+j*144],expected)
  }
  assert(count>50)
  const turned=shade(q,[-1,-1,1,1],{...p,yaw:Math.PI*.5},256)
  assert(turned[116+111*256]<.56)
  assert(turned[138+133*256]>.99)
})

test('delivered alpha masks keep holes open and multiple plates share the same plant stamps',async t=>{
  const kit=mkdtempSync(join(tmpdir(),'grove shade '))
  t.after(()=>rmSync(kit,{recursive:true,force:true}))
  save(join(kit,'library.gltf'),{materials:[{name:'leaf',alphaMode:'MASK',alphaCutoff:.5,
    pbrMetallicRoughness:{baseColorTexture:{index:0}}}],textures:[{source:0}],images:[{uri:'study.cutout.png'}]})
  await sharp(Buffer.from([12,99,66,100,12,99,66,255]),{raw:{width:2,height:1,channels:4}})
    .png().toFile(join(kit,'study.cutout.png'))
  const source={kit,registry,models:{[name]:{parts:[leaf(.01)]}}}
  const cache=new Map()
  const a=await plantContacts(source,cache)
  assert.equal(a,await plantContacts(source,cache))
  assert.equal(a.size,1)
  const grid=shade(a.get(asset))
  assert(grid[77+69*128]>.95)
  assert(grid[93+69*128]<.45)
  const without=await plantContacts({...source,registry:{[asset]:{canopy:true}}},new Map())
  assert.equal(without.size,0)
})
