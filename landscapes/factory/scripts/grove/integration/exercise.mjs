// From a clean directory, use only the shipped installer and the commands
// exposed by an agent's local skills. Every call starts another process.
import {skillLinks} from './skill-links.mjs'
import {spawnSync} from 'node:child_process'
import {join,resolve,dirname,basename,relative} from 'node:path'
import {readFileSync,writeFileSync,mkdirSync,existsSync,cpSync,readdirSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {createHash} from 'node:crypto'
import {performance} from 'node:perf_hooks'
import assert from 'node:assert/strict'
const fixture=dirname(fileURLToPath(import.meta.url))
const [bundle,run,...options]=process.argv.slice(2)
assert(bundle&&run,'node exercise.mjs <extracted release> <new directory> [--thrum] [--offline] [--both] [--cold] [--check-only] [--browser]')
const source=resolve(bundle)
const base=resolve(run),game=join(base,'game'),installer=join(source,'install.mjs')
const thrum=options.includes('--thrum')
const web=options.includes('--browser')
assert(!web||thrum,'Combine --browser with --thrum')
const desktop=process.env.GODOT_BIN
if(!thrum)assert(desktop,'Point GODOT_BIN at the game engine')
assert(!existsSync(base),'Choose a fresh exercise directory')
mkdirSync(base,{recursive:true})
if(thrum)mkdirSync(game)
else cpSync(join(fixture,'host'),game,{recursive:true,force:false})
const bytes=path=>readFileSync(path)
const hash=path=>createHash('sha256').update(bytes(path)).digest('hex')
const read=path=>JSON.parse(bytes(path))
const save=(name,data)=>writeFileSync(join(base,name+'.json'),JSON.stringify(data,null,2)+'\n')
const events=[]
const original=readdirSync(game).sort()
const identity=()=>Object.fromEntries(original.map(k=>[k,hash(join(game,k))]))
const host=identity()
function child(label,exe,args,accept=false){
  const begin=performance.now()
  const env={...process.env}
  for(const key of ['ASSET_LIBRARY','GROVE_LIBRARY','GEMINI_API_KEY','GOOGLE_API_KEY','NODE_PATH','TRIPO_API_KEY'])delete env[key]
  const r=spawnSync(exe,args,{cwd:game,encoding:'utf8',env,maxBuffer:16000000})
  const elapsed=Math.round(performance.now()-begin)
  const log=r.stdout+'\n'+r.stderr
  writeFileSync(join(base,label+'.log'),log)
  const record={label,args:args.map(a=>a.replace(source,'$RELEASE').replace(game,'$GAME').replace(fixture,'$FIXTURE')),ms:elapsed,status:r.status}
  events.push(record)
  console.log(JSON.stringify(record))
  save('steps',events)
  if(accept){assert.notEqual(r.status,0);return log}
  if(r.error)throw r.error
  if(r.status!==0||/(^|\n)\s*(SCRIPT ERROR|ERROR|SHADER ERROR):/.test(log))throw Error(label+'\n'+log.slice(-1400))
  return r.stdout
}
const node=(label,...args)=>child(label,process.execPath,args)
const cli=(label,...args)=>node(label,'tools/grove.mjs',...args).trim().split('\n').filter(Boolean).map(line=>JSON.parse(line))
const engine=label=>child(label,desktop,['--headless','--path',game,'--fixed-fps','60','--audio-driver','Dummy','--quit-after','300','--','--verify-host'])
const physical=label=>{
  const proof=JSON.parse(engine(label).match(/HOST_PROOF (.+)/)[1])
  assert.equal(proof.scene,'FieldStation')
  assert.equal(proof.controller,'Ranger')
  assert.equal(proof.camera,'OwnCamera')
  assert.equal(proof.ticks,120)
  assert.ok(proof.contacts>110&&proof.metres>1.5)
  return proof
}
const install=[installer,game,...(options.includes('--offline')?['--offline']:[])]
if(!thrum)assert.match(engine('before-install'),/EMPTY_SLOT FieldStation/)
node('plan',...install,'--dry-run')
assert.deepEqual(identity(),host)
assert(!existsSync(join(game,'.grove')))
node('install',...install)
assert.deepEqual(JSON.parse(node('reinstall',...install)).files,[])
const revision=read(join(game,'.grove/installed.json')).revision
skillLinks(game,read(join(source,'manifest.json')).game)
for(const name of ['build-game-world','build-asset-family','review-game-asset']){
  const path=join(game,'.agents/skills',name,'SKILL.md')
  const md=readFileSync(path,'utf8')
  assert(md.includes('name: '+name+'\n'))
}
if(thrum){
  const {exerciseSdk}=await import('./sdk-game.mjs')
  exerciseSdk({revision,options,cli,game,fixture,read,hash,save,events})
}else exerciseGodot()

function exerciseGodot(){
  const [observed]=cli('discover','doctor')
  assert.deepEqual(observed.project.engines,['godot'])
  assert(observed.inspect.includes('player_controller.gd'))
  assert(observed.inspect.includes('BRIEF.md'))
  assert.equal(observed.project.hints.entry,'res://outpost.tscn')
  cli('init','init')
  const profile=read(join(game,'grove.json'))
  profile.intent='Keep the survey pin and the original ranger. Explore beyond the trail at sunset.'
  Object.assign(profile.player,{eyeHeight:1.52,radius:.27,walkMps:1.65,sprintMps:4.7})
  profile.delivery.devices.desktop={meshMiB:96,textureMiB:64,uploadMiBPerFrame:8}
  profile.delivery.frameMs=1000/60
  writeFileSync(join(game,'grove.json'),JSON.stringify(profile,null,2)+'\n')
  const [context]=cli('game-context','doctor')
  assert.equal(context.selection.player.eyeHeight,1.52)
  const list=cli('discover-fir','list','fir')
  assert(list.some(p=>p.kind==='fir'))
  const windswept=join(source,'runtime/factory/environments/grove/recipes/windswept.json')
  cli('adopt','adopt',windswept)
  assert(cli('find-local','list','exposed valley').some(p=>p.id==='windswept'))
  const [family]=cli('asset','asset','windswept')
  assert.equal(family.prototypes,3)
  const changed=cli('first','attach','river-bend')
  const [built]=changed
  const first=physical('first-host')
  const target=cli('pick','pick','river-bend','26','16','1')[0][0]
  assert.match(target.asset,/^fir-\d+$/)
  cli('keep','keep','river-bend',target.id)
  cli('glade','zone','river-bend',join(fixture,'glade.json'))
  const second=cli('second','stage','river-bend')
  const priorEdition=changed.at(-1),candidate=second.at(-1)
  assert.match(priorEdition.edition,/^[a-f0-9]{20}$/)
  assert(candidate.staged&&candidate.active===priorEdition.version&&candidate.activeEdition===priorEdition.edition)
  assert.notEqual(priorEdition.edition,candidate.edition)
  const active=(label,edition)=>{
    const [inventory]=cli(label,'editions','river-bend')
    assert.deepEqual(inventory.editions.filter(v=>v.active).map(v=>v.edition),[edition])
    return inventory.version
  }
  assert.equal(active('candidate-staged',priorEdition.edition),priorEdition.version)
  const [incoming]=cli('candidate-changes','changes','river-bend',candidate.edition)
  assert.equal(incoming.before,priorEdition.edition)
  assert(incoming.sameSurvey&&!incoming.added.length&&!incoming.removed.length&&!incoming.changed.length)
  const use=(label,edition,...flags)=>cli(label,'activate','river-bend',edition,...flags).at(-1)
  const planSwitch=use('switch-check',candidate.edition,'--dry-run')
  assert(planSwitch.dry&&planSwitch.active===priorEdition.version)
  assert.equal(active('candidate-preview',priorEdition.edition),priorEdition.version)
  const refreshed=use('switch',candidate.edition)
  assert.equal(refreshed.previous,priorEdition.version)
  assert.equal(refreshed.active,candidate.version)
  assert.equal(active('switched',candidate.edition),candidate.version)
  const [rebuilt]=second
  assert(rebuilt.cache.reusedPages>0&&rebuilt.cache.newPages>0)
  const after=physical('second-host')
  assert.deepEqual(first.marker,after.marker)
  assert.equal(first.descriptor.kit,after.descriptor.kit)
  assert.notEqual(first.descriptor.area,after.descriptor.area)
  // Simulate a bad next edit in the isolated fixture. The retained edition
  // must remain playable without ever trying to compile the broken recipe.
  const worldFile=join(game,profile.worlds['river-bend'])
  const authored=readFileSync(worldFile)
  let restored
  try{
    writeFileSync(worldFile,'{ "unfinished": ')
    const back=use('restore',priorEdition.edition)
    assert.equal(back.active,priorEdition.version)
    assert.equal(active('rollback',priorEdition.edition),priorEdition.version)
    restored=physical('restored-host')
    assert.deepEqual(restored.descriptor,first.descriptor)
    assert.deepEqual(restored.marker,first.marker)
    assert.equal(use('return',candidate.edition).active,candidate.version)
    assert.equal(active('returned',candidate.edition),candidate.version)
    assert.equal(readFileSync(worldFile,'utf8'),'{ "unfinished": ')
  }finally{writeFileSync(worldFile,authored)}
  const switches={original:priorEdition.edition,candidate:candidate.edition,incoming,restored}
  const newPick=cli('repick','pick','river-bend','26','16','1')[0][0]
  assert.deepEqual(newPick,target,'Deliberate edit changed after regrowth')
  const [diff]=cli('change','diff','river-bend',built.area)
  const {history}=diff
  assert.deepEqual(incoming.placement,diff.totals)
  assert(history.terrain&&history.geometry&&history.footprints&&history.soil&&!history.habitat)
  assert(history.before>0&&history.before===history.after&&history.packed.unchanged===history.before,
    'Regrowing a glade changed an older rock')
  const window='--bounds=-40,-40,40,48'
  const [survey]=cli('ground-history','field','river-bend','--history',window)
  const stand=read(survey.history.details)
  const saved=stand.trees.find(p=>p.id===target.id)
  assert(saved?.held&&saved.height>0&&stand.area===rebuilt.area)
  const plan=join(game,'.grove/runtime',revision,'factory/scripts/grove/integration/ranger-camps.json')
  const [why]=cli('inspect-stem','why','river-bend',String(target.x),String(target.z),plan,'rest')
  assert.equal(why.history.surface,why.ground.elevation)
  assert(Math.abs(why.history.surface-why.history.mineral-why.history.vegetationDelta)<.00002)
  assert.equal(why.layers[0].rejected,'occupied')
  assert(why.layers[0].attempts.some(row=>row.blocker===target.id))
  assert(Math.abs(why.growth.limit-saved.limit)<.01)
  const [camp]=cli('host-sites','place','river-bend',plan,window,'--map')
  const layout=read(join(camp.out,'index.json'))
  assert(layout.schema===2&&layout.area===rebuilt.area&&layout.layers.length===2)
  assert(camp.sites>0&&camp.assets['game/timber-marker']&&existsSync(camp.review))
  const sites={sites:camp.sites,forms:camp.assets,blockedBy:target.id,
    map:relative(game,camp.review),history:relative(game,survey.history.image),ground:why.history,saved}
  // The survey is immutable. Removing a tree should also remove its root
  // mound, so the fine heightfield must change locally. Compare every page
  // beyond the clearing's influence separately, including the guard samples.
  assert(diff.matchingSurvey&&diff.matchingHeightPages<diff.pages&&diff.unchangedPages>diff.pages*.90)
  const products=join(game,'build/grove/products')
  const pages=area=>read(join(products,area,'manifest.json')).layout.index
  const oldPages=pages(built.area),newPages=pages(rebuilt.area)
  const zone=read(join(fixture,'glade.json'))
  const changedPages=[]
  for(const [id,p] of Object.entries(oldPages)){
    if(p.sha256===newPages[id].sha256)continue
    changedPages.push(id)
    const [x,z]=zone.center
    const toRect=Math.hypot(Math.max(0,p.x-x,x-p.x-p.w),Math.max(0,p.z-z,z-p.z-p.h))
    assert(toRect<zone.radius+20,'Changed page far from the glade: '+id)
  }
  assert(changedPages.length>0&&changedPages.length<=rebuilt.cache.newPages)
  assert(diff.families.fir.removed>1&&diff.families.fir.added===0)
  assert(diff.families.fern.added>0)
  const [cached]=cli('repeat','build','river-bend')
  assert(cached.cache.wholeArea)
  assert.equal(cached.area,rebuilt.area)
  assert.equal(cached.site,rebuilt.site)
  if(options.includes('--cold')){
    const fresh=join(base,'cold')
    const [independent]=cli('reverse','build','river-bend','--reverse','--out',fresh)
    for(const kind of ['kit','area','site']){
      assert.equal(basename(independent[kind]),basename(rebuilt[kind]))
      const baseline=join(products,basename(rebuilt[kind]))
      const freshDir=join(fresh,'products',basename(independent[kind]))
      for(const name of readdirSync(baseline))assert.equal(hash(join(baseline,name)),hash(join(freshDir,name)),kind+' '+name)
    }
  }
  const repeated=cli('same-publication','attach','river-bend')
  assert.equal(repeated.at(-1).unchanged,true)
  assert.equal(repeated.at(-1).edition,candidate.edition)
  if(options.includes('--both')){
    cli('contrast','attach','cinder')
    const [stone]=cli('older-ledge','why','cinder','22.1593','-17.1364')
    assert(stone.growth.plate&&stone.growth.survival===0&&stone.ground.soilDepth===0)
    const [nearby]=cli('find-sapling','seek','cinder','8.6','13.4','4','parasol-5','1.17')
    assert.equal(nearby.requested.rejected,'stone')
    assert(nearby.choices.length&&nearby.choices.every(p=>p.shift<=4.001&&p.height<=p.limit))
    const alternate=nearby.choices[0]
    const [fit]=cli('candidate-soil','why','cinder',String(alternate.x),String(alternate.z))
    assert(fit.growth.survival>0&&fit.growth.limit>=alternate.height&&!fit.growth.plate)
    sites.cinder={ledge:stone.growth.plate,soil:stone.ground.soilDepth,nearby}
    cli('physics-cinder','native','cinder','physics')
  }
  cli('physics-forest','native','river-bend','physics')
  assert.deepEqual(identity(),host)
  const result={revision,engine:profile.engine,surfaces:{},verified:identity(),context:context.selection,first,after,held:target,unchanged:newPick,
    change:diff,sites,switches,changedPages,coldParity:options.includes('--cold'),firstCache:built.cache,rebuild:rebuilt.cache,repeatCache:cached.cache,family,steps:events,repeat:repeated.at(-1),worlds:options.includes('--both')?['river-bend','cinder']:['river-bend']}
  save('proof',result)
  console.log(JSON.stringify({ok:true,report:join(base,'proof.json'),held:target.id,changes:diff.totals,matchingPages:diff.unchangedPages}))
}
