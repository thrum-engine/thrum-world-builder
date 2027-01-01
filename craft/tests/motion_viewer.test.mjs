import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtemp,writeFile,mkdir,rm} from 'node:fs/promises'
import {join} from 'node:path'
import {inViewer,checkActor} from '../web/lab/motion/tools/viewer.mjs'

test('two active calibration servers serve only their own project and both close',async t=>{
  const roots=await Promise.all([0,1].map(async k=>{
    const folder=await mkdtemp(join(process.cwd(),'.motion-view-'))
    t.after(()=>rm(folder,{recursive:true,force:true}))
    const dir=join(folder,'public','actors','rehearsal')
    await mkdir(dir,{recursive:true})
    await writeFile(join(dir,'actor.json'),JSON.stringify({number:k,wears:k===0?'base':''}))
    return folder
  }))
  const at=[]
  await inViewer(async outer=>inViewer(async inner=>{
    assert.notEqual(inner,outer)
    for(const [i,url] of [outer,inner].entries()){
      at.push(url)
      const r=await fetch(url+'/actors/rehearsal/actor.json')
      assert.equal((await r.json()).number,i)
    }
  },{root:roots[1]}),{root:roots[0]})
  for(const url of at)await assert.rejects(fetch(url+'/actors/rehearsal/actor.json'))
  await assert.rejects(checkActor('rehearsal',roots[1]),/dressed/)
  assert.equal((await checkActor('rehearsal',roots[0])).number,0)
})
