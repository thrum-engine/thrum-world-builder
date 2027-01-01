// Additional authored paths, strokes and held instances belong to the game.
// Bring them into the preview as inputs only. They are never generator outputs.
import {existsSync,readdirSync,readFileSync,mkdirSync,writeFileSync} from 'node:fs'
import {dirname,join,relative} from 'node:path'
import {local} from '../project.mjs'
import {json,sha} from '../files.mjs'

export function carryLayers(root,stage,game){
  const prefix=relative(stage,dirname(game.file)),name=join(prefix,game.id)
  const files=[name+'.choices.json',name+'.layout.json']
  const folder=local(root,name+'.zones')
  if(existsSync(folder))for(const base of readdirSync(folder).sort())
    if(base.endsWith('.json'))files.push(join(name+'.zones',base))
  const spec=json(game.file)
  for(const path of [spec.canopyBrief,spec.course,spec.study,spec.surface?.file])if(path)
    files.push(join(prefix,path))
  const result={}
  for(const path of new Set(files)){
    const src=local(root,path),dst=local(stage,path)
    if(!existsSync(src))continue
    const bytes=readFileSync(src)
    mkdirSync(dirname(dst),{recursive:true})
    writeFileSync(dst,bytes,{flag:'wx'})
    result[path]=sha(bytes)
  }
  return result
}
