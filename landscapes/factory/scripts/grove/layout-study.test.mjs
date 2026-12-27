import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {tmpdir} from 'node:os'
import {mkdtempSync,rmSync,existsSync} from 'node:fs'
import {join} from 'node:path'
import {tools,json} from './files.mjs'

test('the study composes wall cameras and a gate visit for both starters before building assets',t=>{
  const dir=mkdtempSync(join(tmpdir(),'layout-views-')),study=join(dir,'study')
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  execFileSync(process.execPath,[join(tools,'integration/layout-study.mjs'),study,'--plan','--walls'])
  assert(!existsSync(join(study,'game/build/grove/products')))
  for(const id of ['river-bend','cinder']){
    const chart=json(join(study,'proof',id+'.json'))
    const s=json(join(study,'proof',id+'.thrum.json'))
    assert.deepEqual(chart.conflicts,[])
    const shots=new Map(s.projection.views.map(v=>[v.name,v]))
    assert.equal(shots.size,26)
    assert(Number.isFinite(shots.get('Door').eyeY))
    for(const name of ['Masonry','Coping','Opening','Climb','Entrance'])assert(shots.has(name))
    const [l,z0,r,z1]=s.projection.rect
    for(const {x,z,yaw,pitch,height} of shots.values()){
      assert([x,z,yaw,pitch,height].every(Number.isFinite))
      assert(x>l&&x<r&&z>z0&&z<z1)
    }
    const rail=chart.lines.find(q=>q.id==='river-rail')
    const gap=rail.spans.findIndex(([a],i)=>i!==a)
    const [a,b]=rail.posts.slice(gap,gap+2)
    assert.deepEqual(s.visit[1].slice(0,2),a.center.map((v,i)=>(v+b.center[i])/2))
    assert.deepEqual(s.visit.at(-1).slice(0,2),chart.features.find(f=>f.id==='refuge').center)
  }
})
