import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync,mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join,resolve} from 'node:path'
import {repo,sha} from './files.mjs'
import {publishGame,previous} from './sdk/managed.mjs'
import {validateProduction} from './sdk/validate.mjs'
import {acousticPlan,soundscape} from './sdk/soundscape.mjs'

const settings=soundscape=>({schema:1,worlds:{room:{soundscape}}})
function layout(){
  const anchors=new Map([['start',{at:[41,1,60]}],['dock',{at:[38,1,52]}]])
  const ground=(x,z)=>(x-40)*.1
  const grid={bounds:[30,50,54,74],x:42,z:62}
  const stage={anchors,locate({at,lift=0}){
    const p=Array.isArray(at)?at:anchors.get(at.anchor)?.at
    assert(p,'Missing anchor')
    return {at:[p[0],p[1]+lift,p[2]]}
  }}
  return {source:{ground},grid,stage,local:([x,y,z])=>[x-42,y,z-62],lines:[],outputs:new Map()}
}

test('a silent scene requires no sound assets, emitters or tools',async()=>{
  const a=layout()
  assert.deepEqual(await soundscape(a),[])
  assert.equal(a.outputs.size,0)
  assert.deepEqual(a.lines,[])
})

test('the starter accepts one-line settings and rejects malformed placements before cooking',()=>{
  for(const preset of ['mangrove','harbour','river','forest'])validateProduction(settings({preset}))
  for(const soundscape of [
    {},{preset:'swampish'},{layers:['../bad']},{layers:[{cue:'wind',gain:2}]},
    {sources:[{cue:'birds',at:[3,4],radius:-1}]},{sources:[{cue:'wind'}]},
    {layers:['new'],cues:{new:{layers:[{voice:'wind',path:'/private'}]}}},
    {layers:['new'],cues:{new:{layers:[{voice:'wind',params:{foliage:1.5}}]}}}
  ])assert.throws(()=>validateProduction(settings(soundscape)),/soundscape/)
  const a=layout()
  assert.throws(()=>acousticPlan(a,{layers:['unregistered']}),/Unknown sound cue/)
  assert.throws(()=>acousticPlan(a,{layers:['wind','wind']}),/Repeated/)
  assert.throws(()=>acousticPlan(a,{sources:[{cue:'rain',at:[1,2,3]}]}),/Rain uses/)
  assert.throws(()=>acousticPlan(a,{sources:[{cue:'frogs',at:{anchor:'missing'}}]}),/Missing anchor/)
})

test('fixed anchors override auto placement and ambience can be replaced without editing the preset',()=>{
  const a=layout(),design={preset:'mangrove',layers:['water'],sources:[{cue:'frogs',at:{anchor:'dock'},gain:.27,lift:.4}]}
  const rows=acousticPlan(a,design)
  assert.deepEqual(rows.map(s=>s.cue),['water','insects','waterbirds','frogs'])
  assert.deepEqual(rows.at(-1).at,[38,1.4,52])
  assert.equal(rows.at(-1).gain,.27)
  for(const row of rows.slice(1)){
    assert(row.at[0]>=30&&row.at[0]<=54&&row.at[2]>=50&&row.at[2]<=74)
    assert(row.radius>0)
  }
  assert.deepEqual(acousticPlan(a,design),rows)
  assert.equal(acousticPlan(a,{preset:'mangrove'}).length,6)
  assert.equal(acousticPlan(a,{preset:'harbour'}).length,5)
  assert(!acousticPlan(a,{preset:'forest'}).some(row=>row.response==='water'))
})

test('a wet survey puts a chorus on the bank and waterbirds over open water',()=>{
  const a=layout(),world={grid:{step:1,origin:[30,50],width:24,length:24}}
  const field=fn=>Float32Array.from({length:625},(_,i)=>fn(i%25+30))
  const h=field(a.source.ground),zero=field(()=>0)
  a.source.physical={world,source:{h,hydrologyReport:{controls:{mean:0,high:.35}},fields:{
    flood_threshold:h,wet_fraction:field(x=>x<37?1:x<42?.58:0),high_water:field(()=>.35),
    surge_water:field(()=>1),drift:zero,accretion:zero,scour:zero
  }}}
  const rows=acousticPlan(a,{preset:'mangrove'})
  const birds=rows.find(r=>r.cue==='waterbirds'),frogs=rows.find(r=>r.cue==='frogs')
  assert.equal(birds.site,'survey')
  assert(birds.at[0]<37&&birds.at[1]>1.8)
  assert(frogs.at[0]>=37&&frogs.at[0]<42)
})

// The portable landscape bundle has no Python dependency. A full studio
// checkout also exercises the real installer and its trusted WAV receipts.
if(existsSync(join(resolve(process.env.THRUM_CRAFT??join(repo,'../craft')),'.venv/bin/python'))){
  test('Craft renders a custom loop once for two locations and an acoustic edit reuses it',async t=>{
    const dir=mkdtempSync(join(tmpdir(),'grove-sound-'))
    t.after(()=>rmSync(dir,{recursive:true,force:true}))
    const a=layout(),design={cues:{draft:{seconds:1.7,layers:[{voice:'wind',params:{foliage:.2}}]}},
      sources:[{cue:'draft',at:{anchor:'dock'},gain:.34},{cue:'draft',at:[48,0,66]}]}
    validateProduction(settings(design))
    const [one,two]=await soundscape(a,design)
    assert.equal(a.outputs.size,1)
    assert.equal(one.asset,two.asset)
    assert.notEqual(one.pitch,two.pitch)
    assert.equal(sha(a.outputs.get(one.asset)),one.sha256)
    assert.equal(a.outputs.get(one.asset).readUInt32LE(24),48000)
    assert.match(a.lines[0],/Transform3d::at\(-4\.0, 1\.0, -10\.0\).*\.volume\(0\.34\).*\.radius\(36\.0\)/)
    publishGame(dir,a.outputs,{})
    const b=layout()
    b.source.audioCache={root:dir,files:previous(dir).files}
    design.sources[0].gain=.53
    const [updated]=await soundscape(b,design)
    assert.equal(updated.sha256,one.sha256)
    assert.equal(updated.gain,.53)
    assert.equal(publishGame(dir,b.outputs,{}).unchanged,1)
    const changed=layout()
    changed.source.audioCache={root:dir,files:{[one.asset]:sha('other audio')}}
    await assert.rejects(soundscape(changed,design),/Changed local sound/)
    assert.equal(changed.outputs.size,0)
    assert.deepEqual(changed.lines,[])
    design.cues.draft.layers[0].voice='unavailable'
    await assert.rejects(soundscape(layout(),design),/Unknown voice/)
  })
}
