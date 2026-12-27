import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdirSync,mkdtempSync,readdirSync,readFileSync,rmSync,writeFileSync} from 'node:fs'
import sharp from 'sharp'
import {BoxGeometry} from 'three'
import {Document} from './gltf.mjs'
import {asModel} from './read.mjs'
import {inspect} from './catalog.mjs'
import {decodeProp} from './prop.mjs'
import {punctual,attachPoints} from './prop-light.mjs'
import {studioPart} from './prop-studio.mjs'
import {inspectProp} from './prop-review.mjs'
import {embedTile} from './portable.mjs'
import {releaseProp} from './release-prop.mjs'
import {godotEmbeds} from './godot-props.mjs'
import {publishEmbeds} from './thrum-props.mjs'
import {keyOf} from './thrum.mjs'
import {boundProducts,textureUse,identify} from './browser-fit.mjs'
import {includePropMeshes,reduce} from './surface-audit.mjs'
import {json,save,sha} from './files.mjs'
import {basis} from './basis.mjs'

const glow='KHR_materials_emissive_strength'
const png=(background,width=8,height=8)=>sharp({create:{width,height,channels:3,background}}).png().toBuffer()
async function model({ao=true,mr=true,packed=false,strength=.5,modify,soup=false,arrange,segments=1}={}){
  const doc=new Document({wind:false,processPart:basis})
  doc.g.extensionsRequired=[glow]
  doc.g.extensionsUsed=[glow]
  const entries={
    base:await png('#9f6b3f'),grain:await png('#8080ff'),orm:await png('#0769e0',8,4),
    shadow:await png('#406040',4,8),light:await png('#d26025')}
  const pbr={baseColorTexture:doc.texture('base.png'),roughnessFactor:.66,metallicFactor:.72}
  if(mr)pbr.metallicRoughnessTexture=doc.texture('orm.png')
  const material={name:'case',doubleSided:true,pbrMetallicRoughness:pbr,
    normalTexture:{...doc.texture('grain.png'),scale:.41},emissiveFactor:[.8,.33,.13],
    emissiveTexture:doc.texture('light.png'),extensions:{[glow]:{emissiveStrength:3}}}
  if(ao)material.occlusionTexture={...doc.texture(packed?'orm.png':'shadow.png'),strength}
  if(modify)doc.g.extensionsUsed.push('KHR_texture_transform')
  modify?.(material)
  doc.materials.set('case',doc.g.materials.push(material)-1)
  const box=new BoxGeometry(1,1,1,segments,segments,segments)
  const {attributes:{position,normal,uv},index}=soup?box.toNonIndexed():box
  const part={material:'case',indices:index?.array??Uint16Array.from({length:position.count},(_,i)=>i),attributes:{
    POSITION:position.array,NORMAL:normal.array,TEXCOORD_0:uv.array,TANGENT:new Float32Array(position.count*4)}}
  doc.add(asModel({name:'fixture',parts:[part]}))
  doc.place('fixture')
  arrange?.(doc)
  return doc.binary(key=>entries[key.slice(0,-4)])
}

const decoded=data=>sharp(data).removeAlpha().raw().toBuffer()
async function finish(options,expected,size){
  const prop=await decodeProp(await model(options))
  const paint=prop.paints.get(0)
  assert.equal(paint.metal,.72)
  assert.equal(paint.rough,.66)
  assert.deepEqual(paint.relief,[1,.41])
  assert.deepEqual(paint.emission,[.8,.33,.13])
  assert.equal(paint.energy,3)
  assert.deepEqual([...prop.maps.values()].map(m=>m.linear).sort(),[false,false,true,true])
  const surface=prop.maps.get(paint.orm)
  assert.deepEqual([surface.width,surface.height],size)
  assert(surface.linear&&surface.file.endsWith('-orm.linear.png'))
  const a=await decoded(surface.data)
  assert.equal(a.length,3*size[0]*size[1])
  assert(a.every((v,i)=>v===expected[i%3]))
}
test('surface channels stay linear and independently retain the missing map defaults',async()=>{
  await finish({},[160,105,224],[8,8])
  await finish({ao:false},[255,105,224],[8,4])
  await finish({mr:false},[160,255,255],[4,8])
  await finish({packed:true,strength:1},[7,105,224],[8,4])
  await finish({strength:0},[255,105,224],[8,8])
})
test('unbaked transforms on secondary maps are rejected even when the image was already read',async()=>{
  for(const key of ['occlusionTexture','emissiveTexture']){
    const bytes=await model({modify:m=>{
      const index=m.pbrMetallicRoughness.baseColorTexture.index
      m[key]={index,extensions:{KHR_texture_transform:{offset:[.1,.2]}}}
    }})
    await assert.rejects(decodeProp(bytes),/Bake texture transforms/)
  }
})

test('zero strength skips dead device maps and HDR emission fits the host',async()=>{
  for(const off of [m=>{delete m.emissiveFactor},m=>{m.extensions[glow].emissiveStrength=0}]){
    const bytes=await model({modify:m=>{off(m);m.normalTexture.scale=0}})
    const p=await decodeProp(bytes)
    assert.equal(p.maps.size,2)
    assert.equal(p.paints.get(0).normal,undefined)
    assert.equal(p.paints.get(0).emissive,undefined)
  }
  const tooBright=await model({modify:m=>{m.extensions[glow].emissiveStrength=65505}})
  await assert.rejects(decodeProp(tooBright),/65504/)
})

function setup(t,bytes){
  const root=mkdtempSync(join(tmpdir(),'glb finish '))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const hash=sha(bytes),key='prop-'+hash.slice(0,20),file=key+'.glb'
  for(const sub of ['source','world/props','pack/textures','audit'])mkdirSync(join(root,sub),{recursive:true})
  writeFileSync(join(root,file),bytes)
  writeFileSync(join(root,'world/props/beacon.glb'),bytes)
  const placements=[0,1].map(x=>({asset:key,id:'beacon-'+x,at:[x,0,0],scale:1,yaw:0,
    cooked:[[1,0,0,0],[0,1,0,0],[0,0,1,0],[x,0,0,1]]}))
  save(join(root,'embeds.json'),{assets:{[key]:{file,sha256:hash}},placements})
  const scene={patch:[-5,-5,5,5],embeds:'site'}
  return {root,key,hash,source:{site:root,scene,siteReport:{files:{[file]:hash}}}}
}

const bulb={color:[1,.5,.125],intensity:62,range:7.5,position:[.125,.25,-.25]}
test('point sources follow the bearing pivot and a fitted span without a change in range or candela',async t=>{
  const bytes=await model({arrange:doc=>{
    doc.g.extensionsRequired.push(punctual)
    doc.g.nodes[0].translation=[8,-1,2]
    attachPoints(doc,[bulb])
    // The local light belongs to a scaled socket on the mesh.
    doc.g.nodes[0].children=[2]
    doc.g.nodes.push({translation:[0,.25,.25],scale:[2,1,1],children:[1]})
  }})
  const prop=await decodeProp(bytes)
  assert.deepEqual(prop.pivot,[8,-1.5,2])
  const first={...bulb,position:[.25,1,0]},second={...bulb,position:[3,4,-.5]}
  assert.deepEqual(prop.lights,[first])
  const {root,source,hash}=setup(t,bytes)
  const info=json(join(root,'embeds.json'))
  Object.assign(info.placements[1],{kind:'rail',at:[3,2,1],
    cooked:[[0,0,-6,0],[0,2,0,0],[2,0,0,0],[3,2,1,1]]})
  save(join(root,'embeds.json'),info)
  const {lights,meshCount}=await publishEmbeds(source,root,keyOf,{})
  assert.equal(meshCount,2)
  assert.deepEqual(lights,[first,second].map(({position})=>({position,radius:7.5,candela:[62,31,7.75]})))
  const host=await godotEmbeds(source,root)
  assert.deepEqual(host.instances.flatMap(p=>p.lights),[first,second])
  const doc=new Document(),report={nodes:0,triangles:0}
  await embedTile(source,doc,root,report)
  assert.equal(report.lights,2)
  assert.equal(doc.g.extensions[punctual].lights.length,1)
  const tile=join(root,'lit.glb')
  doc.glb(tile,root)
  const back=await decodeProp(readFileSync(tile))
  assert.equal(back.lights.length,2)
  for(const [i,p] of [first,second].entries()){
    const actual=back.lights[i]
    assert.deepEqual({...actual,position:p.position},p)
    assert(p.position.every((x,j)=>Math.abs(x-actual.position[j])<1e-6))
  }
  const pack=join(root,'pack')
  await releaseProp(root,pack,{id:'beacon',levels:[{id:'beacon',distance:0,sha256:hash,triangles:12}]})
  const release=json(join(pack,'beacon.gltf'))
  assert.equal(release.scenes.length,1)
  assert.deepEqual(release.scenes[0].nodes,[0])
  assert.deepEqual(release.nodes[0].children,[1])
  assert.deepEqual(release.nodes[1].translation,first.position)
  assert.equal((await inspect(join(pack,'beacon.gltf'))).errors,0)
  info.placements[0].lights=[second]
  save(join(root,'embeds.json'),info)
  await assert.rejects(godotEmbeds(source,root),/Mismatched light positions/)
})

test('a point source needs finite reach and host-safe intensity, and other kinds never become points',async()=>{
  for(const [change,why] of [[{range:undefined},/finite range/],[{range:129},/finite range/],
    [{intensity:10001},/candela/],[{type:'directional',range:undefined},/Use point lights/]]){
    const bytes=await model({arrange:doc=>{
      attachPoints(doc,[bulb])
      Object.assign(doc.g.extensions[punctual].lights[0],change)
    }})
    await assert.rejects(decodeProp(bytes),why)
  }
})

test('switching a prop level preserves the fittings, range and energy',async t=>{
  const lamp=(segments,source)=>model({segments,arrange:doc=>attachPoints(doc,source?[source]:[])})
  const near=await lamp(2,bulb)
  const {root}=setup(t,near)
  const review=async source=>{
    const far=await lamp(1,source)
    return inspectProp('beacon',{closed:true,lods:[{id:'far',distance:18}]},
      path=>path.endsWith('far.glb')?far:near,root,128)
  }
  const product=await review(bulb)
  assert.equal(product.sheets.length,2)
  assert.deepEqual(product.levels[0].lights,product.levels[1].lights)
  writeFileSync(join(root,'world/props/far.glb'),await lamp(1,bulb))
  const pack=join(root,'pack')
  const {lods}=await releaseProp(root,pack,{...product,id:'beacon'})
  const gltf=join(pack,'beacon.gltf'),doc=json(gltf)
  assert.equal((await inspect(gltf)).errors,0)
  assert.deepEqual(doc.scenes.map(s=>s.nodes),[[0],[2]])
  assert.equal(doc.extensions[punctual].lights.length,1)
  for(const [i,lod] of lods.entries()){
    const root=doc.nodes[doc.scenes[lod.scene].nodes[0]]
    const source=doc.nodes[root.children[0]]
    assert.deepEqual(lod.lights,product.levels[i].lights)
    assert.deepEqual(source.translation,lod.lights[0].position)
    assert.equal(source.extensions[punctual].light,0)
  }
  for(const delta of [null,{range:7},{color:[1,1,1]},{intensity:64},{position:[.125,.252,-.25]}])
    await assert.rejects(review(delta&&{...bulb,...delta}),/changes the prop lighting/)
})

// Inspect the same surface sample independently of the sheet background,
// typography or raster coverage. The light mask straddles a texel boundary.
function swatch(paint,textures={},mirror=false){
  const part={slot:0,indices:new Uint16Array([0,1,2]),attributes:{
    POSITION:new Float32Array([0,0,0,1,0,0,0,1,0]),
    NORMAL:new Float32Array([0,0,1,0,0,1,0,0,1]),
    TEXCOORD_0:new Float32Array([0,0,1,0,0,mirror?-1:1])}}
  const material={color:'white',tint:[1,1,1,1],rough:1,metal:0,...paint}
  const model={paints:new Map([[0,material]]),sided:new Set()}
  const image=rgb=>({w:rgb.length/3,h:1,data:Buffer.from(rgb.flatMap((v,i)=>i%3===2?[v,255]:[v]))})
  const inputs=Object.entries({white:[255,255,255],...textures})
  const face=studioPart(part,model,Object.fromEntries(inputs.map(([k,a])=>[k,image(a)])))
  assert(face.frontOnly)
  const rgb=Buffer.alloc(3)
  face.shade(rgb,0,{x:.5,y:.25,z:2},...face.i,.25,.5,.25,false)
  return [...rgb]
}

test('studio filters emission in linear light and leaves it independent of occlusion',()=>{
  const finish={emissive:'lens',emission:[1,.5,.25],energy:2,orm:'shadow'}
  const black={shadow:[0,255,255]}
  const half=swatch(finish,{...black,lens:[0,0,0,255,255,255]})
  const same=swatch({...finish,energy:1},{...black,lens:[255,255,255]})
  const grey=swatch(finish,{...black,lens:[128,128,128]})
  assert.deepEqual(half,same)
  assert(half[0]>half[1]&&half[1]>half[2]&&half[2]>0)
  assert(half.every((v,i)=>v>grey[i]))
  assert.deepEqual(swatch({...finish,energy:0},{...black,lens:[255,255,255]}),[0,0,0])
})

test('studio follows mirrored tangent frames and both channels of a metal roughness map',()=>{
  const paint={normal:'grain',relief:[1,1]}
  const up=swatch(paint,{grain:[127,220,220]})
  const down=swatch(paint,{grain:[127,35,220]})
  assert.deepEqual(swatch(paint,{grain:[127,220,220]},true),down)
  assert(up[1]>down[1])
  const finish=orm=>swatch({orm:'finish',metal:1},{finish:orm})
  assert.notDeepEqual(finish([255,255,255]),finish([255,255,0]))
  assert.notDeepEqual(finish([255,255,255]),finish([255,0,255]))
})

function materialProof(doc){
  assert(doc.extensionsUsed.includes(glow))
  const [m]=doc.materials
  assert(m.doubleSided)
  assert.equal(m.emissiveTexture.texCoord??0,0)
  assert.equal(m.extensions[glow].emissiveStrength,3)
  assert.deepEqual(m.emissiveFactor,[.8,.33,.13])
  assert.equal(m.occlusionTexture.index,m.pbrMetallicRoughness.metallicRoughnessTexture.index)
  assert.equal(m.normalTexture.scale,.41)
  assert.equal(m.pbrMetallicRoughness.metallicFactor,.72)
  assert.equal(m.pbrMetallicRoughness.roughnessFactor,.66)
  const [shape]=doc.meshes[0].primitives
  assert(shape.attributes.TANGENT!==undefined)
}

test('library, tile and Godot keep one surface map and the authored lamp emission',async t=>{
  const {root,hash,source}=setup(t,await model())
  const pack=join(root,'pack'),name='beacon'
  const output=await releaseProp(root,pack,{id:name,levels:[{id:name,distance:0,sha256:hash,triangles:12}]})
  assert.equal(output.materials,1)
  assert.equal(readdirSync(join(pack,'textures')).length,4)
  materialProof(json(join(pack,name+'.gltf')))
  assert.equal((await inspect(join(pack,name+'.gltf'))).errors,0)
  const doc=new Document(),report={nodes:0,triangles:0}
  await embedTile(source,doc,root,report)
  materialProof(doc.g)
  assert.equal(doc.g.nodes.length,2)
  const tile=join(root,'tile.glb')
  doc.glb(tile,root)
  const back=await decodeProp(readFileSync(tile))
  const reference=await decodeProp(readFileSync(join(root,'world/props/beacon.glb')))
  assert.deepEqual(back.paints,reference.paints)
  const host=await godotEmbeds(source,root),[p]=Object.values(host.materials)
  assert.equal(host.instances.length,2)
  assert.equal(host.maps.length,4)
  assert(p.orm.endsWith('.orm.png')&&p.normal.endsWith('.normal.png'))
  assert(host.maps.includes(p.emissive))
  assert.deepEqual(p.emission,[.8,.33,.13].map(x=>x*3))
  assert.equal(host.rgba8,4*(8*8+4*4+2*2+1)*4)
})

test('Thrum draws load their own model materials and a browser reduction keeps the URI and channel roles',async t=>{
  const {root,source}=setup(t,await model({soup:true}))
  const textures={}
  const {draws,meshCount}=await publishEmbeds(source,root,keyOf,textures)
  assert.equal(meshCount,1)
  assert.equal(draws.length,2)
  assert(draws.every(d=>d.ownMaterial&&d.emissive&&d.normal&&d.orm))
  const directory=join(root,'source'),out=join(root,'audit')
  const files=readdirSync(directory).sort()
  assert.equal(files.length,5)
  assert.deepEqual(boundProducts([...files,'unused.png'],draws),files)
  const images=Object.entries(textures).map(([name,v])=>({name,...v}))
  assert.equal(images.length,4)
  const table=textureUse(draws,images,null)
  assert.deepEqual(table,{crown:0,motion:0,material:4*(64+16+4+1)*4})
  for(const {name,key} of images){
    assert.equal(identify(name),key)
    assert(name.endsWith('.map.png'))
    await reduce(join(directory,name),join(out,name),1)
  }
  assert.equal(includePropMeshes(directory,out),1)
  const file=join(out,draws[0].mesh+'.glb'),bytes=readFileSync(file)
  const doc=JSON.parse(bytes.toString('utf8',20,20+bytes.readUInt32LE(12)))
  materialProof(doc)
  // Keep the 24 hard-edge corners with their tangent frames. Neither
  // the 36 independent vertices nor a smooth 8-vertex cube is correct.
  const [shape]=doc.meshes[0].primitives
  assert.equal(doc.accessors[shape.indices].count,36)
  for(const index of Object.values(shape.attributes))assert.equal(doc.accessors[index].count,24)
  assert.equal((await inspect(file)).errors,0)
  const packed=await decoded(join(out,images.find(i=>i.key===draws[0].orm).name))
  assert(packed.every((v,i)=>v===[160,105,224][i%3]))
})
