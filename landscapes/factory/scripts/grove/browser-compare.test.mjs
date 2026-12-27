import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdirSync,mkdtempSync,rmSync} from 'node:fs'
import {fileHash,save} from './files.mjs'
import {compare} from './compare.mjs'
import {webTiming} from './browser-timing.mjs'

const renderer='Thrum / Chrome WebGPU'
function series(t){
  const base=mkdtempSync(join(tmpdir(),'grove-route-'))
  t.after(()=>rmSync(base,{recursive:true,force:true}))
  return function create(name,content,ms,edit=()=>{}){
    const dir=join(base,name),file=join(dir,'measure.json')
    mkdirSync(dir)
    const rows=Array.from({length:121},(_,i)=>({clock:i*ms,ready:true,ticks:i,metres:i,presented:i+1,
      delta:ms,eye:[0,1,i],at:[0,1,i+1],fov:57,foot:[0,0,i],capacity:16384,blocked:0,grounded:true,
      quality:{scale:'Half',tier:2},cpuMs:5,triangles:30}))
    const final={ready:true,extent:[1280,720],adapter:'GPU',canvas:'RGBA',player:{foot:[0,0,120],knots:10,leg:9,travelM:120,blocked:0,grounded:true}}
    const run={world:'valley',renderer,pace:'walk',rows,final}
    const receipt={mode:'measure',renderer,package:content,version:'i',engine:'kit',budget:{profile:'RGBA8'},adapter:'GPU',issues:[]}
    edit(run,receipt)
    save(file,run)
    save(join(dir,'receipt.json'),{...receipt,timing:webTiming(run),hash:fileHash(file)})
    return dir
  }
}
test('WebGPU pairs compare submitted intervals over the same moving ground',t=>{
  const make=series(t)
  const a=make('a','old',20),b=make('b','new',16),c=make('c','new',15),d=make('d','old',19)
  const v=compare([a,b,c,d])
  assert.equal(v.singleQuality,true)
  assert.equal(v.matches.length,6)
  assert.deepEqual(v.paired.p50Ms.BminusA,[-4,-4])
  assert.equal(v.paired.p95Ms.clearsRepeatVariation,true)
  assert.equal(v.paired.movingHz.clearsRepeatVariation,true)
  assert.equal(v.runs[0].route.gaps.frames,98)
  assert.equal(compare([a,b,d,c]).paired,undefined)
  const z=make('z','old',14)
  assert.equal(compare([a,b,c,z]).paired.movingHz.clearsRepeatVariation,false)
})
test('Changed conditions, physical traces and damaged browser measurements cannot masquerade as repeats',t=>{
  const make=series(t),a=make('a','old',28)
  for(const [name,edit,match] of [
    ['engine',(_,r)=>r.engine='else',/engine/],
    ['recorded',(_,r)=>r.recording={mimeType:'video'},/recording/],
    ['foot',v=>v.rows[12].foot[1]=.004,/foot/],
    ['fov',v=>v.rows[85].fov=56,/fov/],
    ['pace',v=>v.pace='sprint',/pace/],
    ['extent',v=>v.final.extent=[640,360],/extent/],
    ['incomplete',v=>v.final.player.leg--,/Finish/],
    ['missing',v=>v.rows[36].grounded=false,/trace/],
    ['ticks',v=>v.rows.forEach(r=>r.ticks+=180),/shared ticks/],
    ['duplicate',()=>{},/Duplicate/]
  ])assert.throws(()=>compare([a,make(name,'new',name==='duplicate'?28:26,edit)]),match)
  const change=make('half','new',25,v=>v.rows[42].quality.tier=1)
  assert.equal(compare([a,change]).singleQuality,false)
  save(join(change,'measure.json'),{})
  assert.throws(()=>compare([a,change]),/changed/)
})

function sparse(run,phase,proof=true){
  if(proof){
    run.physics=structuredClone(run.rows.map(({ticks,metres,foot,eye,at,fov,blocked,grounded})=>
      ({ticks,metres,foot,eye,at,fov,blocked,grounded})))
    run.final.player.ticks=run.rows.at(-1).ticks
  }
  run.rows=run.rows.filter((_,i)=>!i||i===120||i%3===phase)
    .map((r,i)=>({...r,presented:i+1}))
}
test('disjoint submissions can verify the exact same fixed-step route without counting simulated frames',t=>{
  const make=series(t)
  const a=make('a','old',20,r=>sparse(r,1)),b=make('b','new',16,r=>sparse(r,2))
  const report=compare([a,b])
  assert.deepEqual(report.matches[0].sharedTicksByQuarter,[0,0,0,0])
  assert.deepEqual(report.matches[0].physicsByQuarter,[29,30,30,31])
  assert.equal(report.runs[0].intervals.frames,40)
  assert.equal(report.runs[0].submittedHz,41000/2400)
  const legacy=make('legacy','old',20,r=>sparse(r,1,false))
  assert.throws(()=>compare([legacy,b]),/shared ticks/)
  assert.equal(compare([a,legacy]).matches[0].physicsByQuarter,undefined)
})
test('being on the final leg does not prove a stop was reached or the same arrival was requested',t=>{
  const make=series(t)
  const visit=(phase,tolerance,done=true)=>r=>{
    sparse(r,phase)
    r.checkpoints=[{knot:9,target:[0,120],tolerance,arrival:done?{tick:120,at:[0,120],offset:0}:null}]
  }
  const a=make('a','old',20,visit(1,.5))
  const b=make('b','new',16,visit(2,.5))
  assert.equal(compare([a,b]).matches.length,1)
  assert.throws(()=>compare([a,make('late','new',18,visit(2,.5,false))]),/Finish every visit stop/)
  assert.throws(()=>compare([a,make('wide','new',18,visit(2,1.5))]),/Unmatched visit checkpoints/)
})
test('a contact, camera change or lost step between submissions must fail the pair',t=>{
  const make=series(t)
  const a=make('a','old',20,r=>sparse(r,1))
  for(const [name,edit,match] of [
    ['hidden-camera',r=>r.physics[60].eye[1]+=.005,/fixed step 60/],
    ['start',r=>{r.rows[0].eye[1]=r.physics[0].eye[1]=.9},/starting pose/],
    ['observed',r=>r.physics[59].foot[1]+=.005,/observed tick 59/],
    ['airborne',r=>r.physics[60].grounded=false,/Unsupported fixed-step/],
    ['missing',r=>r.physics.splice(60,1),/Incomplete fixed-step/],
    ['repeated',r=>r.physics[60].ticks=59,/Invalid fixed step/],
    ['truncated',r=>r.rows.pop(),/final observed tick/],
    ['earlier',r=>r.physics[119].metres=r.rows.at(-2).metres=120,/arrival tick/]
  ])assert.throws(()=>compare([a,make(name,'new',16,r=>{sparse(r,2);edit(r)})]),match)
})

test('a change in fixed render percentage or foliage profile remains visible without governor samples',t=>{
  const make=series(t)
  const fixed=(percent,detail='quality')=>r=>{
    for(const row of r.rows)row.quality=null
    r.render={adaptive:false,percent,detail}
  }
  const a=make('a','old',20,fixed(100)),b=make('b','new',16,fixed(75))
  const report=compare([a,b])
  assert.equal(report.singleQuality,false)
  assert.deepEqual(report.runs[0].quality,{'fixed-100':120})
  assert.deepEqual(report.runs[1].route.states,{'fixed-75':99})
  assert.equal(report.runs[1].route.gaps.frames,98)
  assert.equal(report.runs[1].render.detail,'quality')
  assert.equal(compare([a,make('c','new',14,fixed(100,'balanced'))]).singleQuality,false)
  assert.equal(compare([a,make('d','new',14,fixed(100))]).singleQuality,true)
  assert.throws(()=>make('bad','wrong',16,fixed(40)),/render percentage/)
})

