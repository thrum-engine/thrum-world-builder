// Exercise the installed CLI, including an unpublished species, two real
// named layers and the game's own structures before trying either adapter.
import assert from 'node:assert/strict'
import {copyFileSync} from 'node:fs'
import {join} from 'node:path'
import {composePhotographicLeafSheet} from '../organ-mesh.mjs'
import {json,save,sources,fileHash} from '../files.mjs'

export async function studio({game,cli,inventory,proof,retain}){
  await composePhotographicLeafSheet(join(game,'studio.png'))
  copyFileSync(join(sources,'bark.png'),join(game,'trunk.png'))
  const rows=[]
  function review(kind,id,...args){
    const [result]=cli('craft',kind,id,...args,'--size',id==='shelter'?'448':'224')
    const data=json(result.report)
    assert(!JSON.stringify(data).includes(game))
    assert.deepEqual(result.misses,[])
    assert.equal(result.license,kind==='family'?'MIT':null)
    for(const [name,hash] of Object.entries(data.files))assert.equal(fileHash(join(result.directory,name)),hash)
    for(const sheet of data.sheets)assert.equal(sheet.views.length,6)
    const files=result.sheets.map((file,i)=>retain(file,kind+'-'+id+'-'+i+'.png'))
    rows.push({kind,id,files,report:retain(result.report,kind+'-'+id+'.json')})
    return data
  }
  for(const entry of inventory.extensions)if(entry.kind==='prop'){
    const {levels}=review('prop',entry.id)
    const [{mesh,bearing}]=levels
    assert.equal(mesh.boundary+mesh.nonManifold+mesh.uvZero,0,entry.id)
    assert.equal(bearing.assemblies,1,entry.id)
  }
  for(const id of ['river-bend','cinder']){
    const [role]=Object.keys(json(join(game,'world/biomes',id+'.json')).layers)
    review('material',id,role)
  }
  assert.equal(review('species','ashmat').sheets.length,2)
  review('bark','ridge','trunk.png')
  review('leaves','summer','studio.png')
  review('family','rock')
  save(join(proof,'craft.json'),rows)
}
