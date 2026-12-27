// Bundle inspection cameras directly from the trace selections. A raw
// sample index can refer to a rejected camera, even in the middle of
// the list. Keep the two rolls separate all the way to engine replay.
import {join} from 'node:path'
import {existsSync,mkdirSync} from 'node:fs'
import assert from 'node:assert/strict'
import {json,save,stamp} from './files.mjs'
import {studyShots} from './views.mjs'

const label=['recording','whole','attachment','attachment from above','picked detail','low detail','detail from above','low context']
const look=(file,alt)=>existsSync(file)?json(file):alt
export function inspectionSet(base,dirs){
  assert(dirs.length,'Provide at least one trace directory')
  const review=[],stress=[],sources=[],attention=[]
  let world
  for(const [index,dir] of dirs.entries()){
    const trace=json(join(dir,'trace.json'))
    world??=trace.world
    assert(/^[a-z0-9][a-z0-9-]*$/.test(world)&&world===trace.world,'Use traces from a single world')
    const {projection,selected,recording,frame}=trace
    assert(selected,'Trace has no subject')
    const {mesh,key,record}=selected
    sources.push({projection,recording,frame,mesh,key,record})
    const poses=json(join(dir,'inspection.json'))
    assert(poses.world===world)
    const solid=look(join(dir,'contact.json'))
    // Earlier terrain picks shipped just the poses. Keep the shortage of
    // visibility evidence explicit when mixing them with new surveys.
    const legacy=selected.kind==='surface'&&!solid&&!existsSync(join(dir,'visibility.json'))
    const check=solid?.visibility??(legacy?[]:json(join(dir,'visibility.json')))
    const rejected=new Set(check.map(a=>a.original).filter(i=>i!=null))
    function select(name,otherwise){
      const take=look(join(dir,name+'.json'))
      if(!take){assert(otherwise,'Missing '+name+' view selection');return otherwise}
      assert(take.motion==='inspection.json'&&take.world===world&&!take.cutaway)
      return take.frames
    }
    const ids=poses.samples.map((_,i)=>i)
    const primary=select('primary',(solid||legacy)&&ids.filter(i=>!rejected.has(i)))
    const adverse=select('stress',solid?[...rejected]:[])
    assert(new Set([...primary,...adverse]).size===ids.length&&
      primary.length+adverse.length===ids.length&&ids.every(i=>primary.includes(i)||adverse.includes(i)),
      'Expected a separate review or stress assignment for every camera')
    function add(list,s,origin,i,purpose,flags=[]){
      const {eye,at,fov}=s
      const angle=Math.atan2(eye[1]-at[1],Math.hypot(eye[0]-at[0],eye[2]-at[2]))*180/Math.PI
      const reviewFrame=list.length
      if(flags.length)attention.push({index,role:list===review?'review':'stress',reviewFrame,origin,i,purpose,flags})
      list.push({eye,at,fov,source:index,origin,i,purpose,elevation:+angle.toFixed(2),flags})
    }
    for(const i of primary){
      assert(!rejected.has(i),'Rejected pose in primary roll')
      const s=poses.samples[i],q=check.find(r=>r.view===i)?.after
      const flags=legacy?['unverified surface visibility']:[]
      if(q){
        if(q.floorGap<.003||q.centre==='clipped'||q.interior||q.clipped>=8||q.front<=.05)flags.push('clipping')
        if(q.grassRisk>.47)flags.push('grass near lens')
        if(q.centre==='obscured'||q.visible===0||q.blocked>11)flags.push('obstruction')
        if([5,7].includes(i)&&q.elevation>=0)flags.push('no underside')
        if([3,6].includes(i)&&q.elevation<30)flags.push('shallow overhead')
      }
      add(review,s,'inspection',i,s.purpose??label[i],flags)
    }
    for(const i of adverse){
      const r=check.find(a=>a.original===i)
      add(stress,poses.samples[i],'inspection',i,'original '+(label[r?.view]??'close view'))
    }
    const feature=look(join(dir,'sections.json'))
    if(!feature)continue
    const focus=look(join(dir,'focus-sections.json'),feature)
    const audit=json(join(dir,'sightlines.json'))
    assert(feature.world===world&&focus.world===world&&feature.samples.length===audit.length&&focus.samples.length===audit.length)
    for(const [i,s] of focus.samples.entries()){
      const q=audit[i]
      assert(q.frame===i)
      if(q.alternative||q.unresolved)add(stress,feature.samples[i],'sections',i,s.purpose,q.unresolved?q.issues:[])
      if(!q.unresolved)add(review,s,q.alternative?'focus-sections':'sections',i,s.purpose)
    }
  }
  const out=join(base,'checks',world,'retakes-'+stamp([sources,review,stress,attention]))
  mkdirSync(out,{recursive:true})
  const rolls={}
  for(const [role,samples] of Object.entries({review,stress})){
    const motion=role+'-cameras.json',take={world,fps:30,renderer:'Thrum inspection '+role,sources,samples}
    const files=[]
    for(let i=0;i<samples.length;i+=60){
      const frames=samples.slice(i,i+60).map((_,k)=>k+i)
      studyShots(take,frames,58)
      const name=role+(i?'-'+i:'')+'.json'
      save(join(out,name),{world,motion,frames})
      files.push(name)
    }
    if(files.length)save(join(out,motion),take)
    rolls[role]={count:samples.length,files}
  }
  const report={world,sources,...rolls,attention}
  save(join(out,'retakes.json'),report)
  return {out,world,...rolls,attention:attention.length}
}

