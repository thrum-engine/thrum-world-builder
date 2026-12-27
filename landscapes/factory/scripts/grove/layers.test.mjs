import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {mkdirSync,writeFileSync,mkdtempSync,rmSync,symlinkSync,cpSync} from 'node:fs'
import {tmpdir} from 'node:os'
import sharp from 'sharp'
import {catalog} from './catalog.mjs'
import {json,fileHash} from './files.mjs'
import {gameTiles,material} from './materials.mjs'
import {assembly} from './recipe.mjs'
import {pinLayer,localLayer,validateLayer,publishLayer} from './layers.mjs'

const project=t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove own art '))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const root=join(dir,'Game')
  mkdirSync(root)
  return {dir,root}
}
const set=(target,color,size=128,channels=3)=>sharp({create:{width:size,height:size,channels,background:color}}).png().toFile(target)

test('a surface recipe can travel with the game and still detect replaced art on a warm kit',async t=>{
  const {root,dir}=project(t)
  const out=join(dir,'products'),local='Grain 2.png'
  await set(join(root,local),'#a05630')
  const layer=pinLayer(root,'gravel',[local],{tileable:true})
  const spec={canopy:'fir',variants:[0],materials:{layers:{gravel:layer}}}
  const a=assembly(spec)
  assert(!a.inputs.includes('gravel')&&a.includes.includes('gravel'))
  const first=await catalog(out,spec,root),to=join(dir,'relocated')
  cpSync(root,to,{recursive:true})
  assert.equal((await catalog(out,spec,to)).key,first.key)
  const record=kit=>json(join(kit.dir,'maps.json')).seams
  const p=await publishLayer(out,'gravel',layer,layer.source,localLayer(to,layer.source))
  assert.equal(p.key,record(first).gravel.key)
  assert.equal(p.report.period.source.shift,null)
  assert.equal(p.report.period.tile.shift,null)
  assert(!JSON.stringify(p.report).includes(dir))
  assert.equal(p.files['gravel.jpg'],fileHash(join(first.dir,'gravel.jpg')))
  await set(join(to,local),'#af6514')
  await assert.rejects(()=>catalog(out,spec,to),/Material changed/)
  spec.materials.layers.gravel=pinLayer(to,'gravel',[local])
  const second=await catalog(out,spec,to)
  assert.notEqual(first.key,second.key)
  assert.notEqual(p.key,record(second).gravel.key)
  assert.equal(record(first).moss.key,record(second).moss.key)
  assert.equal(fileHash(join(first.dir,'library.bin')),fileHash(join(second.dir,'library.bin')))
})

test('normal and ORM maps use the colour seam. Normal direction, format and opacity stay explicit',async t=>{
  const {root}=project(t)
  const w=104,src=Buffer.from(Array.from({length:3*w*w},(_,i)=>(i*31+i*i)%251))
  const image=await sharp(src,{raw:{width:w,height:w,channels:3}}).png().toBuffer()
  const grid=await gameTiles({base:image,normal:image,orm:image},{},64)
  assert.deepEqual(grid.base,grid.normal)
  assert.deepEqual(grid.base,grid.orm)
  const base='stone.png',normal='direction.png',orm='packed.png'
  writeFileSync(join(root,base),image)
  await set(join(root,normal),'#80ddee',w)
  await set(join(root,orm),'#ffd400',w)
  const layer=pinLayer(root,'gravel',[base,normal,orm],{flipY:true})
  const capture=[]
  const {source}=layer
  const info=await material(root,'gravel',64,v=>capture.push(v),layer,localLayer(root,source))
  assert.equal(info.normal,'authored')
  assert.equal(info.orm,'authored')
  assert.equal(info.estimatedRoughness,null)
  assert.deepEqual([...capture[0].orm.slice(0,3)],[255,212,0])
  assert(capture[0].normal[1]<65&&capture[0].normal[2]>204)
  assert.deepEqual(capture[0].rgb,grid.base)
  assert.throws(()=>validateLayer('gravel',{source,roughness:.5}),/ORM/)
  const read=()=>localLayer(root,pinLayer(root,'gravel',[base,normal]).source)
  await set(join(root,normal),'#80ddee',46)
  await assert.rejects(()=>gameTiles(read(),source,64),/Register/)
  await set(join(root,normal),'#80ddee77',w,4)
  await assert.rejects(()=>gameTiles(read(),source,64),/opaque/)
  await set(join(root,normal),'#ff0011',w)
  await assert.rejects(()=>material(root,'gravel',64,null,layer,read()),/positive Z/)
})

test('refuse unpinned and non-local material maps',async t=>{
  const {root,dir}=project(t)
  await set(join(dir,'upper.png'),'#ff0000')
  symlinkSync(join(dir,'upper.png'),join(root,'link.png'))
  assert.throws(()=>pinLayer(root,'moss',['link.png']),/outside/)
  assert.throws(()=>pinLayer(root,'moss',['../upper.png']),/inside/)
  for(const file of ['path.png','../outside.png','/tmp/file.png','..\\file.png','https://example.com/a.png']){
    assert.throws(()=>validateLayer('moss',{source:{file}}))
    if(file!=='path.png')assert.throws(()=>validateLayer('moss',{source:{file,sha256:'2'.repeat(64)}}))
  }
})

test('retain one region in the albedo, slope and occlusion maps even when there is a cut',async t=>{
  const {root}=project(t)
  const data=Buffer.alloc(64*48*3)
  for(let i=0;i<64*48;i++){
    const keep=(i%64>=16&&i%64<48&&i>=64*8&&i<64*40)
    data[i*3]=keep?107+(i%17):0
    data[i*3+1]=keep?139+(i%11):0
    data[i*3+2]=keep?237:0
  }
  const image=await sharp(data,{raw:{width:64,height:48,channels:3}}).png().toBuffer()
  writeFileSync(join(root,'repeat.png'),image)
  const role='basalt',crop=[16,8,32]
  const layer=pinLayer(root,role,['repeat.png','repeat.png','repeat.png'],{crop})
  const channels=localLayer(root,layer.source)
  const a=await gameTiles(channels,layer.source,32,crop)
  assert.deepEqual(a.normal,a.orm)
  assert.deepEqual(a.normal,a.base)
  assert.equal(Math.max(...a.normal),237)
  assert(Math.min(...a.normal)>100)
  const b=await material(root,role,32,v=>assert(v.orm.equals(a.orm)),layer,channels)
  assert.deepEqual(b.crop,crop)
  for(const bad of [[0,0,13],[32,0,-1],[0.2,0,32],[0,0,32,1],{}])assert.throws(()=>validateLayer(role,{...layer,crop:bad}),/pixels/)
  await assert.rejects(()=>gameTiles(channels,layer.source,32,[33,8,32]))
})
test('retained stone crop has less repeated internal detail than the full source',async t=>{
  const {dir}=project(t)
  const role='basalt',source='cleft',crop=[416,340,1440]
  const layer={source,crop}
  const a=await publishLayer(dir,role,layer,source)
  assert.deepEqual(a.report.crop,crop)
  assert(a.report.period.source.peak>.8)
  assert(a.report.period.tile.peak<.4)
  assert(Math.max(...a.report.seamToInterior)<1.36)
})

