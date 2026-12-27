import {join} from 'node:path'
import {fileURLToPath} from 'node:url'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {json,fileHash,save} from './files.mjs'
import {encode} from './film.mjs'

export async function renderFilm(out,world='river-bend',name='River Bend',engineRevision=null,descriptor=null){
  const receipt=join(out,'thrum.json'),scene=json(receipt)
  assert.equal(scene.renderer,'Thrum offscreen')
  assert.equal(scene.dropped,0)
  const {shots}=scene
  const pose=shots.map(({at,eye,simulationUs,submission,player},i)=>{
    if(i>0){
      assert.equal(submission,shots[i-1].submission+1)
      assert(Math.abs((simulationUs-shots[i-1].simulationUs)-1e6/30)<2)
    }
    if(player)assert(player.grounded)
    return {eye,at,simulationUs,submission,...(player?{travelM:player.travelM}:{} )}
  })
  const walk=shots.filter(s=>s.player)
  const motion={world,fov:json(join(out,'scene.json')).shots[0].fov,renderer:scene.renderer,mode:'Metal offscreen',frames:shots.length,
    fps:30,fpsSimulation:60,engineRevision,descriptor,walkFrames:walk.length,travelM:walk.at(-1)?.player.travelM??0,
    flowFrames:shots.filter(s=>s.water?.flow).length,source:fileHash(receipt),pose}
  save(join(out,'motion.json'),motion)
  return encode(out,join(out,'video'),name)
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  console.log((await renderFilm(...process.argv.slice(2))).video)
}
