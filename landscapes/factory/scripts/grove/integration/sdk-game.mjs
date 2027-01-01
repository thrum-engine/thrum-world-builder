// Exercise the installed entry point only. In particular this fixture
// cannot see an engine checkout, private Cargo manifests or host templates.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {existsSync,readFileSync,writeFileSync} from 'node:fs'

export function exerciseSdk({revision,options,cli,game,fixture,read,hash,save,events}){
  const both=options.includes('--both')
  const worlds=both?['river-bend','cinder']:['river-bend']
  const render=!options.includes('--check-only')
  const browser=options.includes('--browser')
  assert(render||!browser,'Omit --check-only to render in Chrome')
  const run=(label,...args)=>cli(label,...args).at(-1)
  run('init','init','thrum',both?'both':'river-bend')
  const profile=read(join(game,'grove.json'))
  assert.equal(profile.engine,'thrum')
  assert.deepEqual(Object.keys(profile.worlds),worlds)
  const manifest=join(game,'assets/world/.grove.json')
  const recipe=join(game,profile.worlds['river-bend'])
  const authored=['Cargo.toml','src/lib.rs','src/rules.rs','src/screen.rs','world/visits.json']
    .map(name=>join(game,name)).filter(existsSync)
  const signature=()=>authored.map(hash)
  assert(authored.includes(join(game,'src/rules.rs'))&&authored.includes(join(game,'world/visits.json')),
    'Expected the SDK starter host and visit plans')
  const host=signature()
  const dry=run('plan-attach','attach','all','--dry-run')
  assert(dry.dryRun&&!existsSync(manifest))
  const first=run('attach','attach','all')
  assert.equal(first.active,first.edition)
  const original=hash(manifest)
  const [picked]=run('pick','pick','river-bend','26','16','1')
  assert.match(picked.asset,/^fir-\d+$/)
  run('keep','keep','river-bend',picked.id)
  run('glade','zone','river-bend',join(fixture,'glade.json'))
  const next=run('stage','stage','all')
  assert(next.staged&&next.active===first.edition&&next.edition!==first.edition)
  const delta=run('diff','changes','river-bend',next.edition)
  assert.equal(delta.before,first.edition)
  assert(delta.changed.length+delta.added.length+delta.removed.length>0)
  assert.equal(hash(manifest),original)
  const use=(label,edition,...args)=>run(label,'activate',worlds.at(-1),edition,...args)
  assert.equal(use('preview',next.edition,'--dry-run').active,first.edition)
  assert.equal(hash(manifest),original)
  assert.equal(use('activate',next.edition).active,next.edition)
  const current=hash(manifest)
  assert.notEqual(current,original)
  const source=readFileSync(recipe)
  try{
    writeFileSync(recipe,'{')
    assert.equal(use('rollback',first.edition).active,first.edition)
    assert.equal(hash(manifest),original)
    assert.equal(use('restore',next.edition).active,next.edition)
    assert.equal(hash(manifest),current)
    assert.equal(readFileSync(recipe,'utf8'),'{')
  }finally{writeFileSync(recipe,source)}
  const repeated=run('repeat','attach','all')
  assert(repeated.unchanged&&repeated.edition===next.edition)
  if(options.includes('--cold')){
    run('cold','sdk','--force')
    assert.equal(hash(manifest),current)
  }
  const captures=[]
  for(const id of worlds){
    const inventory=run('active-'+id,'editions',id)
    assert.deepEqual(inventory.editions.filter(v=>v.active).map(v=>v.edition),[next.edition])
    if(render)for(const target of browser?['offscreen','chrome-webgpu']:['offscreen']){
      const capture=run(id+'-'+target,'visit',id,'--target',target)
      const receipt=read(join(capture.dir,'report.json'))
      assert.equal(receipt.delivery.adapter,read(manifest).content.files['src/rules/world.rs'])
      assert(receipt.frames.length&&receipt.frames.every(f=>hash(join(capture.dir,f.file))===f.sha256))
      captures.push(capture)
    }
  }
  assert.deepEqual(signature(),host)
  save('proof',{revision,engine:'thrum',worlds,first,next,delta,held:picked,repeat:repeated,captures,steps:events})
  console.log(JSON.stringify({ok:true,worlds,edition:next.edition,held:picked.id,captures:captures.length}))
}
