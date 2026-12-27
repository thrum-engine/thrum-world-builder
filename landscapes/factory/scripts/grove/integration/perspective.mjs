import assert from 'node:assert/strict'
import {cpSync,existsSync} from 'node:fs'
import {dirname,join} from 'node:path'
import {fileHash,json,verify} from '../files.mjs'

// Keep the full receipt so another tool can locate each view by its
// relative path. The default map remains a separate timed operation.
export function perspectiveStudy(game,proof,preview,run){
  const {id}=preview
  const start=performance.now(),take=run()
  const elapsedMs=Math.round(performance.now()-start)
  assert.equal(fileHash(preview.map),fileHash(take.map))
  const {perspective:p,...chart}=json(take.summary)
  assert.deepEqual(chart,json(preview.summary))
  const setup=join(game,'world',id+'.thrum.json')
  const selected=existsSync(setup)&&json(setup).projection?.views
  if(selected)assert.deepEqual(p.images.map(v=>v.name),selected.map(v=>v.name))
  assert(p.images.length>0&&p.images.some(v=>v.counts.ground))
  const seen=new Set()
  for(const [i,v] of p.images.entries()){
    assert.equal(take.perspective.images[i].file,join(dirname(take.summary),v.file))
    assert.equal(Object.values(v.counts).reduce((a,b)=>a+b),p.width*p.height)
    if(!chart.water.enabled)assert.equal(v.counts.water,0)
    assert.equal(v.visible.reduce((a,b)=>a+b.pixels,0),v.counts.structures)
    for(const obj of v.visible)seen.add(obj.id)
  }
  if(selected)for(const walkway of chart.walkways??[])assert(seen.has(walkway.id))
  const folder=id+'-survey'
  cpSync(dirname(take.summary),join(proof,folder),{recursive:true})
  const {key}=verify(join(proof,folder))
  return {folder,key,elapsedMs,images:p.images.length,placements:p.placements,visible:seen.size}
}
