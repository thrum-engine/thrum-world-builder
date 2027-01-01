// Bake verified botanical kits directly to a linear RGBA8 array for a procedural game.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'
import {crownTile} from './impostor.mjs'
import {defaultAssetsRoot,loadPrebuiltSpecies} from './thrum-assets.mjs'
import {sha} from './files.mjs'

// The files and licence identify a kit even when the catalogue adds new metadata.
export function kitSHA256({id,license,files}){
  return sha(JSON.stringify([id,license,Object.keys(files).sort().map(key=>[key,files[key]])]))
}

export async function kitTiles({side=256,tiles},assetsRoot=defaultAssetsRoot()){
  assert(Number.isInteger(side)&&side>=32&&side<=512&&(side&(side-1))===0,'Invalid side')
  assert(Array.isArray(tiles)&&tiles.length&&tiles.length<=64&&side*side*tiles.length*4<=32*1024*1024,
    'Expected 1–64 tiles up to 32 MiB')
  const layers=[],data=[]
  for(const {id,variant=0,view=0,kitSHA256:pin} of tiles){
    assert(typeof id==='string'&&/^[a-z][a-z0-9-]*$/.test(id)&&Number.isSafeInteger(variant)&&variant>=0,'Invalid species or variant')
    assert(Number.isInteger(view)&&view>=0&&view<8,'Invalid horizontal view')
    assert(pin===undefined||typeof pin==='string'&&/^[0-9a-f]{64}$/.test(pin),'Invalid kit digest')
    // A project may deliberately pin a verified kit when its authoring tools change.
    const kit=loadPrebuiltSpecies(id,[variant],null,{assetsRoot,allowStale:!!pin,buffersOnly:true})
    assert(kit,'Missing or stale botanical kit '+id+' variant '+variant)
    const digest=kitSHA256(kit.manifest)
    if(pin)assert.equal(digest,pin,'Kit revision changed for '+id)
    const model={parts:kit.byVariant.get(variant)[0].parts().map(part=>part.buffers())}
    const {pigment,shape,descriptor,pivot}=await crownTile(model,join(kit.assetDir,'textures'),{side,view})
    // Sun from upper left, with enough diffuse fill for the shaded side.
    for(let i=0;i<pigment.length;i+=4){
      const light=.84+.68*Math.max(0,((shape[i+1]-127.5)*.8-(shape[i]-127.5)*.6)/127.5)
      for(let j=0;j<3;j++)pigment[i+j]=Math.min(255,Math.round((pigment[i+j]/255)**2.2*light*255))
    }
    data.push(pigment)
    layers.push({id,variant,view,kitSHA256:digest,license:kit.manifest.license,
      extent_m:descriptor.extent_m,pivot_m:pivot})
  }
  const rgba=Buffer.concat(data)
  return {rgba,receipt:{side,tiles:layers,format:'linear-rgba8',bytes:rgba.length,sha256:sha(rgba)}}
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  try{
    const [input,output]=process.argv.slice(2)
    assert(input&&output,'Usage: node kit-tiles.mjs recipe.json output.rgba')
    const {rgba,receipt}=await kitTiles(JSON.parse(readFileSync(input,'utf8')))
    writeFileSync(output,rgba)
    console.log(JSON.stringify(receipt))
  }catch(error){console.error(JSON.stringify({error:error.message}));process.exitCode=1}
}
