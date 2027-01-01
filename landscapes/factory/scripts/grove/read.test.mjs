import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdirSync,mkdtempSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {gzipSync} from 'node:zlib'
import {save,sha} from './files.mjs'
import {pack} from './pages.mjs'
import {read} from './read.mjs'

// A rectangular valley can put the origin in the middle of a page.
// A census reads coarse placements first, detailed pages separately.
test('an empty census patch never counts the central page twice',t=>{
  const root=mkdtempSync(join(tmpdir(),'grove-census-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const put=(name,data)=>save(join(root,name),data)
  const write=(name,bytes)=>writeFileSync(join(root,name),bytes)
  for(const name of ['kit','site','area'])mkdirSync(join(root,name))
  put('valley.json',{site:'site',kit:'kit',area:'area'})
  put('kit/product.json',{key:'kit',files:{}})
  put('site/product.json',{key:'site',kit:'kit',region:'area',files:{}})
  for(const name of ['kit/maps.json','kit/registry.json','site/registry.json'])put(name,{})
  put('kit/library.gltf',{meshes:[]})
  write('kit/library.bin','')
  put('area/placement-ids.json',[])
  write('area/placements.bin','')
  write('area/heights.f32',new Float32Array(9))
  const grid={origin:[-1,-1],step:1,width:2,length:2}
  const tile={...grid,nx:3,nz:3,ids:[],solids:[{id:'willow',radius:.1}]}
  const page=pack(tile,new Uint8Array(),new Float32Array(9),new Uint8Array(36))
  write('area/tile.gz',gzipSync(page))
  const entry={x:-1,z:-1,w:2,h:2,file:'tile.gz',sha256:sha(page),raw:page.length}
  put('site/scene.json',{world:{grid},stream:{names:[]},layout:{index:{central:entry}}})
  for(const patch of [[0,0,0,0],[0,-1,0,1],[-1,0,1,0]]){
    const census=read(root,'valley',patch)
    assert.deepEqual(census.detail.pages,[])
    assert.deepEqual(census.scene.solids,[])
  }
  const exportPatch=read(root,'valley',[0,0,1,1])
  assert.deepEqual(exportPatch.detail.pages,['central'])
  assert.deepEqual(exportPatch.scene.solids,tile.solids)
})
