// A prepared edition snapshots the reviewed inputs and game binding.
// Selecting one only switches the game-owned mount. It never rolls the
// editable world, a reference image or the developer's decisions back.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {existsSync,readdirSync} from 'node:fs'
import {fileHash,json,publish,save,stamp,verify} from './files.mjs'
import {local,names} from './project.mjs'
import {attach,mountedGodot} from './attach.mjs'
import {affected,inventory} from './renewal.mjs'

const valid=v=>typeof v==='string'&&/^[0-9a-f]{20}$/.test(v)
function folder(base,id,version){
  assert(names.test(id)&&valid(version),'Use the full edition identifier')
  return local(base,'editions/'+id+'-'+version)
}
function check(plan,r){
  const {id,profile}=plan
  assert(r.schema===1&&r.descriptor.id===id&&r.game===profile.name&&r.engine===profile.engine,'Choose an edition of this game, world and engine')
  for(const name of ['area','kit','site'])
    assert(new RegExp('^'+name+'-[a-f0-9]{20}$').test(r.descriptor[name]))
  assert(r.art.kit===r.descriptor.kit&&valid(r.version))
  if(r.engine==='thrum'){
    assert.deepEqual(r.artifact.binding.descriptor,r.descriptor)
    assert.equal(r.artifact.binding.version,r.version)
  }else assert(r.engine==='godot'&&valid(r.artifact.key)&&r.version===r.artifact.key)
}

export async function keepEdition(base,plan,stats,artifact,art){
  const {id,profile}=plan
  assert(stats.ok&&stats.verifiedAllKeys,'Complete the world checks before staging')
  const {descriptor,heights,count,shared,choices,populations}=stats
  const version=artifact.binding?.version??artifact.key
  const record={schema:1,game:profile.name,engine:profile.engine,descriptor,version,artifact,
    art:art??inventory(join(base,'products',descriptor.kit)),heights,count,shared,choices,populations}
  check(plan,record)
  const edition=stamp(record)
  const dir=folder(base,id,edition)
  await publish(dir,async path=>{
    const f=join(path,'edition.json')
    save(f,record)
    return {edition,files:{'edition.json':fileHash(f)}}
  })
  readEdition(base,plan,edition)
  return edition
}

export function readEdition(base,plan,edition){
  const dir=folder(base,plan.id,edition)
  const r=json(local(dir,'edition.json'))
  assert.equal(stamp(r),edition,'The retained edition has changed')
  check(plan,r)
  return r
}

async function current(root,base,plan){
  if(plan.profile.engine==='godot')return {version:mountedGodot(root,plan.id)}
  assert.equal(plan.profile.engine,'thrum')
  const {mountedThrum}=await import('./thrum-target.mjs')
  const binding=mountedThrum(base,plan.id)
  return {version:binding?.version,binding}
}

export async function editions(root,base,plan){
  const {id,profile}=plan
  assert(names.test(id))
  const {version,binding}=await current(root,base,plan)
  const dir=local(base,'editions'),list=[]
  for(const name of existsSync(dir)?readdirSync(dir).sort():[]){
    if(!name.startsWith(id+'-'))continue
    const edition=name.slice(id.length+1)
    if(!valid(edition))continue
    const r=readEdition(base,plan,edition)
    const active=version===r.version&&(!binding||stamp(binding)===stamp(r.artifact.binding))
    list.push({edition,version:r.version,active,descriptor:r.descriptor,instances:r.count})
  }
  return {id,engine:profile.engine,version,editions:list}
}


export async function activate(root,base,plan,edition,dry=false){
  const record=readEdition(base,plan,edition)
  const {id}=plan,{artifact}=record
  const {version:previous}=await current(root,base,plan)
  let result
  if(record.engine==='godot'){
    const dir=local(base,'godot/'+id+'-'+artifact.key)
    assert.equal(fileHash(local(dir,'product.json')),artifact.digest,'Changed Godot publication')
    const report=verify(dir)
    assert.deepEqual(report.descriptor,record.descriptor)
    assert.equal(report.key,artifact.key)
    result=attach(root,dir,report,dry)
  }else{
    const {activateThrum}=await import('./thrum-target.mjs')
    result=await activateThrum(root,id,base,artifact,dry)
  }
  return {...result,version:record.version,edition,previous,active:dry?previous:record.version}
}

export async function prepare(root,base,plan,flags,stats,godot){
  const dry=!!flags['dry-run']
  let artifact,preview
  if(godot){
    const {dir,report}=godot
    assert.deepEqual(report.descriptor,stats.descriptor)
    preview=attach(root,dir,report,true)
    artifact={key:report.key,digest:fileHash(join(dir,'product.json'))}
  }else{
    const {stageThrum}=await import('./thrum-target.mjs')
    ;({artifact,preview}=await stageThrum(root,plan.id,base,flags))
  }
  if(dry)return preview
  const edition=await keepEdition(base,plan,stats,artifact)
  if(flags.stage){
    const {version,editions:list}=await editions(root,base,plan)
    const activeEdition=list.find(q=>q.active)?.edition
    // When the game has a previous edition, show the full replacement
    // cost and placement comparison without ever changing that binding.
    const review=activeEdition&&activeEdition!==edition?
      await changes(root,base,plan,edition,activeEdition):undefined
    return {...preview,version:artifact.binding?.version??artifact.key,edition,dry:false,staged:true,active:version,activeEdition,review}
  }
  return activate(root,base,plan,edition)
}

// Compare bindings, not the current editable recipe. If the terrain was
// replaced or resized, there may be no meaningful page correspondence.
export async function changes(root,base,plan,edition,from){
  const before=from??(await editions(root,base,plan)).editions.find(q=>q.active)?.edition
  assert(before,'Supply a previous edition or attach a retained build first')
  const a=readEdition(base,plan,before),b=readEdition(base,plan,edition)
  const art=affected(a.art,b.art)
  const versions=[a,b]
  // Count every occurrence in the population, not just what's visible from
  // the current route. Never turn these counts into a frame-time estimate.
  let populations=versions.map(q=>q.populations)
  const [lhs,rhs]=versions.map(q=>q.artifact.binding)
  const binding=lhs?['scene','plants','floor','walk','water','scatter','head'].filter(k=>lhs[k]?.sha256!==rhs[k]?.sha256):undefined
  let placement
  if(a.descriptor.area===b.descriptor.area){
    placement={sameArea:true,count:a.count}
    populations=populations.map(v=>v??populations.find(Boolean))
  }
  else{
    const areas=[a,b].map(q=>local(base,'products/'+q.descriptor.area))
    const layouts=areas.map(dir=>json(local(dir,'manifest.json')).layout)
    const grid=l=>stamp([l.origin,l.size])
    if(grid(layouts[0])===grid(layouts[1])){
      const {compare}=await import('./diff.mjs')
      placement=compare(...areas,{populations:!populations.every(Boolean)})
      if(placement.populations){
        populations=placement.populations
        delete placement.populations
        for(const [i,p] of populations.entries())assert.equal(Object.values(p).reduce((s,n)=>s+n,0),versions[i].count)
      }
      delete placement.before
      delete placement.after
    }else placement={differentGrid:true,before:a.count,after:b.count}
  }
  const affectedInstances=populations.map(p=>p&&art.changed.reduce((n,row)=>n+(p[row.id]??0),0))
  const {inspectPair,productionDelta,saveReview}=await import('./replacement.mjs')
  const quality=productionDelta(art,await inspectPair(base,art),populations)
  const comparison={world:plan.id,before,edition,art,quality,placement,affectedInstances,binding,sameSurvey:a.heights===b.heights,
    choices:[a.choices,b.choices],shared:[a.shared,b.shared]}
  const dir=local(base,'checks/'+plan.id+'/change-'+stamp(comparison))
  await publish(dir,async folder=>saveReview(folder,comparison))
  return {file:join(dir,'changes.json'),review:join(dir,'review.md'),metrics:quality.status,before,edition,sameSurvey:comparison.sameSurvey,
    changed:art.changed.map(v=>v.id),added:art.added,removed:art.removed,unchanged:art.same.length,
    maps:art.maps,placement:placement.totals??placement,affectedInstances,binding}
}

