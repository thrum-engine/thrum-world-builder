#!/usr/bin/env node
// The original list of stock species remains valid. For game assets use
// the same arguments as craft plus --game and an explicit destination.
// Usage:
//   node factory/scripts/grove/publish-asset.mjs salmonberry [--out DIR]
// Without --out it publishes to the assets checkout the other tools read.
import {parseArgs} from 'node:util'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {publishAsset} from './release-asset.mjs'
import {defaultAssetsRoot} from './thrum-assets.mjs'

const {values,positionals}=parseArgs({
  allowPositionals:true,
  options:{
    out:{type:'string'},
    game:{type:'string'},
    size:{type:'string'}
  }
})
if(!positionals.length){
  console.error('Usage: publish-asset.mjs <species ids...> or <kind> <id> [image or role] --game DIR --out DIR')
  process.exit(2)
}
const [kind,id,source]=positionals
const single=['species','family','prop','leaves','bark','material'].includes(kind)
assert(!single||positionals.length<=3,'Supply one typed asset at a time')
assert(!values.game||values.out,'Choose an explicit --out library for game assets')
assert(!['leaves','bark','material'].includes(kind)||values.game,'Supply --game and --out for game assets')
assert(kind!=='prop'||values.out,'Choose an explicit --out library for props')
const library=values.out??defaultAssetsRoot()
assert(library,'No assets checkout found. Set THRUM_ASSETS to one or pass --out DIR')
const outRoot=resolve(library)
const results=[]
for(const name of single?[id]:positionals){
  const {assetDir,manifest}=await publishAsset(single?kind:'species',name,outRoot,{
    game:values.game,source:single?source:undefined,panelSize:values.size?Number(values.size):512
  })
  results.push({id:name,kind:manifest.kind,assetDir,fingerprint:manifest.fingerprint,
    files:Object.keys(manifest.files).length,continuity:manifest.continuity})
}
console.log(JSON.stringify(results,null,2))
