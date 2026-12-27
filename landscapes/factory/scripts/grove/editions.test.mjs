import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {existsSync,mkdtempSync,mkdirSync,readFileSync,rmSync,writeFileSync} from 'node:fs'
import {fileHash,stamp,save} from './files.mjs'
import {activate,editions,keepEdition,readEdition,changes} from './editions.mjs'
import {mountedGodot} from './attach.mjs'
import {affected} from './renewal.mjs'

const id='valley'
const plan={id,profile:{name:'Example',engine:'godot'}}
const text=p=>readFileSync(p,'utf8')
function setup(t){
  const root=mkdtempSync(join(tmpdir(),'grove switch '))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const base=join(root,'build/grove')
  const host=join(root,'project.godot')
  writeFileSync(host,'game')
  const managed=join(root,'grove',id)
  const stage=async value=>{
    const key=stamp([id,value]),dir=join(base,'godot',id+'-'+key)
    const source=join(dir,'grove',id)
    const files={}
    const descriptor={id,kit:'kit-'+key,site:'site-'+key,area:'area-'+stamp(id)}
    mkdirSync(source,{recursive:true})
    for(const f of ['site.grove','habitat.gd','habitat.tscn']){
      const path=join(source,f)
      writeFileSync(path,f==='site.grove'?value:f)
      files['grove/'+id+'/'+f]=fileHash(path)
    }
    const report={engine:'godot',key,descriptor,entry:'grove/'+id+'/habitat.tscn',files}
    const file=join(dir,'product.json')
    save(file,report)
    const stats={descriptor,heights:stamp(id),ok:true,verifiedAllKeys:true,count:7}
    const art={kit:descriptor.kit,maps:{},variants:{'fir-0':{meshes:[value],surfaces:[1],ranges:[8],layout:'same'}}}
    const version=await keepEdition(base,plan,stats,{key,digest:fileHash(file)},art)
    return {version,key,source,file}
  }
  return {root,base,host,managed,stage}
}
test('stage and compare game revisions, activate and roll back without touching host or UID files',async t=>{
  const {root,base,host,managed,stage}=setup(t)
  const a=await stage('old')
  assert(!existsSync(managed))
  assert((await activate(root,base,plan,a.version,true)).dry)
  assert(!existsSync(managed))
  await activate(root,base,plan,a.version)
  const uid=join(managed,'habitat.gd.uid'),file=join(managed,'site.grove')
  writeFileSync(uid,'uid://abc')
  assert.equal(text(file),'old')
  const b=await stage('new')
  assert.equal(text(file),'old')
  assert.equal(mountedGodot(root,id),a.key)
  assert.equal((await editions(root,base,plan)).editions.find(v=>v.active).edition,a.version)
  const diff=await changes(root,base,plan,b.version)
  assert.deepEqual(diff.changed,['fir-0'])
  assert(diff.sameSurvey&&diff.placement.sameArea)
  assert.equal((await activate(root,base,plan,b.version)).previous,a.key)
  assert.equal(text(file),'new')
  assert((await activate(root,base,plan,b.version)).unchanged)
  assert.equal((await activate(root,base,plan,a.version)).active,a.key)
  assert.equal(text(file),'old')
  assert.equal(text(uid),'uid://abc')
  assert.equal(text(host),'game')
  writeFileSync(file,'edited')
  await assert.rejects(activate(root,base,plan,b.version),/local change/)
  assert.equal(text(file),'edited')
})
test('unverified data, changed bundles and unrelated games cannot replace the mounted world',async t=>{
  const {root,base,managed,stage}=setup(t)
  const a=await stage('old'),b=await stage('new')
  await activate(root,base,plan,a.version)
  const other={...plan,profile:{...plan.profile,name:'Other'}}
  assert.throws(()=>readEdition(base,other,b.version),/this game/)
  assert.throws(()=>readEdition(base,plan,'../invalid'))
  await assert.rejects(keepEdition(base,plan,{ok:true}),/Complete/)
  writeFileSync(join(b.source,'site.grove'),'corrupt')
  await assert.rejects(activate(root,base,plan,b.version),/Changed product/)
  writeFileSync(b.file,'{}')
  await assert.rejects(activate(root,base,plan,b.version),/Changed Godot/)
  const path=join(base,'editions',id+'-'+a.version,'edition.json')
  save(path,{...JSON.parse(text(path)),count:999})
  assert.throws(()=>readEdition(base,plan,a.version),/has changed/)
  assert.equal(text(join(managed,'site.grove')),'old')
})
test('a budgeted surface change is distinguishable from a mesh, support or placement range edit',()=>{
  const base={meshes:['trunk','tip'],surfaces:['atlas','atlas'],layout:'anchor',ranges:[8,80]}
  const a={kit:'one',maps:{a:'x',b:'u'},variants:{one:base,two:base,three:base,four:base}}
  const b={kit:'two',maps:{a:'x',b:'v'},variants:{one:{...base,meshes:['new','tip']},
    two:{...base,surfaces:['atlas','other'],ranges:[9,80]},three:base,five:base}}
  const r=affected(a,b)
  assert.deepEqual([r.added,r.removed,r.same,r.maps],[['five'],['four'],['three'],['b']])
  assert.deepEqual(r.changed.map(v=>[v.meshes,v.surfaces,v.ranges]),[[[0],[],[]],[[],[1],[0]]])
})

