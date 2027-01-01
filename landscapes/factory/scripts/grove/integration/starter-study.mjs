// Exercise a clean receiving game using the same installed commands a
// developer runs. Keep plans, delivery reports and device evidence together.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {copyFileSync,existsSync,mkdirSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {tools,json,save,fileHash} from '../files.mjs'
import {init,doctor} from '../project.mjs'
import {selectStarters} from '../starters.mjs'
import {perspectiveStudy} from './perspective.mjs'

const [folder,...flags]=process.argv.slice(2)
assert(folder&&flags.every(f=>['--plan','--all','--metal','--browser','--godot','--perspective','--visits'].includes(f)),
  'node integration/starter-study.mjs <new directory> [--all] [--perspective] [--visits] [--plan | --metal --browser | --godot]')
const root=resolve(folder),game=join(root,'game'),base=join(game,'build/grove'),proof=join(root,'proof')
const plan=flags.includes('--plan'),metal=flags.includes('--metal')
const browser=flags.includes('--browser'),godot=flags.includes('--godot')
assert(!plan||!(metal||browser||godot||flags.includes('--visits')),'Omit --plan to test a delivery')
assert(!godot||!(metal||browser),'Use a separate game for Godot')
assert(!existsSync(root),'Choose a fresh game directory')
mkdirSync(game,{recursive:true})
mkdirSync(proof)
init(game,godot?'godot':'thrum','all')
const editor=godot&&doctor(game).tools.godot
assert(!godot||editor,'Set GODOT_BIN to a Godot 4 executable')
const names={canyon:'wash',alpine:'tarn'},report={}
const cli=(...args)=>execFileSync(process.execPath,[join(tools,'cli.mjs'),'--game',game,...args],
  {encoding:'utf8',stdio:['ignore','pipe','inherit'],maxBuffer:16<<20}).trim().split('\n')
  .filter(line=>line.startsWith('{')).map(line=>JSON.parse(line)).at(-1)

function retain(from,name){
  copyFileSync(from,join(proof,name))
  return name
}

function walkTrail(id,layout){
  const {directory}=json(join(base,'godot',id+'.json'))
  const text=execFileSync(editor,['--headless','--path',join(base,'godot',directory),
    '--script',join(tools,'integration/host/trail.gd'),'--fixed-fps','60','--quit-after','15000','--',layout],
    {encoding:'utf8'})
  const prefix='GROVE TRAIL ',line=text.split('\n').find(row=>row.startsWith(prefix))
  assert(line,'Godot did not finish testing '+id)
  const check=JSON.parse(line.slice(prefix.length))
  assert.deepEqual(check.failures,[])
  assert.equal(check.journeys,2)
  assert.equal(check.camp.length,2)
  for(const p of check.camp){
    assert.equal(p.rays,81)
    assert(p.offset<.05&&p.contactError<=.001&&p.rise<=.001,'Inspect the camp in '+id)
  }
  assert(check.grounded>=check.ticks*.99&&check.peakPages<=25&&check.exited>0)
  return check
}

function confirm(s,stops){
  assert(s.grounded&&s.leg===s.knots-1&&s.checkpoints.length===stops.length)
  assert(s.contactTicks>=s.ticks*.99&&s.peakPages<=25)
  for(const [i,[x,z,r=1.5]] of stops.entries()){
    const [u,v]=s.checkpoints[i].arrival.at
    assert(Math.hypot(u-x,v-z)<=r+.0001,'Missed stop '+i)
  }
}

function godotVisit(id){
  const file=join(game,'world',id+'.godot.json')
  const {visit:stops}=json(file)
  const run=(...pace)=>{
    const {out,summary}=cli('native',id,'physics','--settings',file,'--map',...pace)
    confirm(summary,stops)
    const prefix=id+'-'+(pace.length?'walk':'sprint')+'-'
    assert.equal(summary.map,summary.sheets[0].file)
    assert.equal(json(join(out,summary.steps)).length,summary.ticks+1)
    assert.equal(fileHash(join(out,summary.steps)),summary.stepsHash)
    retain(join(out,summary.steps),prefix+summary.steps)
    for(const {file,hash} of summary.sheets){
      assert.equal(fileHash(join(out,file)),hash)
      retain(join(out,file),prefix+file)
    }
    summary.proofPrefix=prefix
    return summary
  }
  return {sprint:run(),walk:run('--walk')}
}

function verifyPad(rows){
  const pad=rows.find(p=>p.id==='camp')
  assert(pad&&pad.samples>30&&pad.areaM2===30&&pad.maxError<=.001)
  return pad
}

for(const id of flags.includes('--all')?selectStarters('all'):Object.keys(names)){
  const start=performance.now(),preview=cli('blueprint',id)
  const study=report[id]={previewMs:Math.round(performance.now()-start),
    map:retain(preview.map,id+'-map.png'),plan:retain(preview.summary,id+'-map.json')}
  if(flags.includes('--perspective'))study.perspective=perspectiveStudy(game,proof,preview,
    ()=>cli('blueprint',id,'--perspective'))
  const layout=join(game,'world/grove',id+'.layout.json')
  if(names[id]){
    assert.deepEqual(preview.conflicts,[])
    assert.equal(preview.paths.length,2)
    assert(preview.paths.every(p=>p.issues.length===0))
    study.survey=verifyPad(preview.pads)
  }
  if(plan)continue
  cli(godot?'deliver':'check',id)
  const file=join(base,'checks',id+'.json'),result=json(file)
  assert(result.ok&&result.budget.ok)
  assert.deepEqual(result.incision,preview.incision,'A channel cut changed after surveying '+id)
  if(result.incision){
    const {peak,depth,changed,removedM3}=result.incision
    assert(peak>0&&peak<=depth&&removedM3>0&&removedM3<=peak*changed)
    study.incision=result.incision
  }
  study.check=retain(file,id+'-check.json')
  const {site}=json(join(base,'products',id+'.json'))
  const scene=json(join(base,'products',site,'scene.json'))
  if(names[id]){
    assert.equal(scene.roam.path,names[id])
    assert.equal(scene.roam.metres,68)
    assert.equal(scene.world.river.enabled!==false,id==='alpine')
    assert(result.paths.every(p=>p.issues.length===0&&p.maxDepth===0))
    study.pad=verifyPad(result.pads)
    assert(Math.abs(study.pad.level-study.survey.level)<=.001)
    study.trail={id:scene.roam.path,metres:scene.roam.metres,clearance:scene.roam.clearance}
  }
  if(godot&&flags.includes('--visits'))study.visits=godotVisit(id)
  if(godot){
    const {summary}=cli('native',id,'physics')
    assert(summary.heightError<=.001&&summary.peakPages<=25&&summary.exited>0)
    assert.deepEqual(summary.failures,[])
    study.godot=summary
    if(names[id]){
      study.walk=walkTrail(id,layout)
      const length=key=>result.paths.find(p=>p.id===key).length
      assert(Math.abs(study.walk.metres-2*(length(names[id])+2*length('camp-spur')))<3)
    }
  }
  save(join(proof,'starters.json'),report)
  console.log(id,study.check,'verified')
}
if(!plan&&!godot){
  const {publishStudy,reviewStudy}=await import('./public-study.mjs')
  const offscreen=metal||flags.includes('--visits')
  const content=await publishStudy(game,{render:offscreen||browser})
  for(const [id,study] of Object.entries(report)){
    const scene=content.report.worlds.find(w=>w.id===id)
    assert(scene,'Missing SDK scene '+id)
    study.sdk={placements:scene.placements,groups:scene.groups.length}
    if(offscreen)study.metal=await reviewStudy(game,content,id,'offscreen',proof)
    if(browser)study.browser=await reviewStudy(game,content,id,'chrome-webgpu',proof)
  }
}
save(join(proof,'starters.json'),report)
console.log(proof)
