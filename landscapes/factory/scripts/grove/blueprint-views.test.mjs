import test from 'node:test'
import assert from 'node:assert/strict'
import {join,dirname,basename} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,mkdirSync,existsSync,rmSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import Ajv from 'ajv'
import sharp from 'sharp'
import {init} from './project.mjs'
import {gamePlan} from './game.mjs'
import {landscape} from './build.mjs'
import {blueprint,publishBlueprint} from './blueprint.mjs'
import {planViews} from './blueprint-views.mjs'
import {blueprintSchema} from './blueprint-schema.mjs'
import {edit} from './edit.mjs'
import {fileHash,json,save,tools} from './files.mjs'
import {addCrossing} from './integration/crossing.mjs'
import {makeRails,makeWalkwayTimbers} from './integration/refuge.mjs'

const valid=new Ajv({strict:true}).compile(blueprintSchema)
const camera={name:'../by the river',x:0,z:16,yaw:3,pitch:-9,height:1.75}
function setup(t,id){
  const root=mkdtempSync(join(tmpdir(),'grove camera '))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  init(root,'thrum',id)
  const [plan]=gamePlan(root,id)
  const options={root,file:plan.file,profile:plan.profile}
  const out=join(root,'build/grove'),settings=join(root,'review views.json')
  const land=landscape(plan.file,plan)
  const {player}=plan.profile
  return {root,plan,out,settings,land,player,options}
}
const rejected=(code,path)=>error=>{
  assert.equal(error.diagnostic?.code,code,error.stack)
  if(path)assert.equal(error.diagnostic.path,path)
  return true
}
function checked(result){
  const document=json(result.summary),{perspective:p}=document
  assert(valid(document),JSON.stringify(valid.errors))
  assert.deepEqual(json(result.schema),blueprintSchema)
  for(const [index,view] of p.images.entries()){
    const absolute=result.perspective.images[index]
    assert.equal(absolute.file,join(dirname(result.summary),view.file))
    assert.deepEqual({...absolute,file:basename(absolute.file)},view)
    assert.equal(view.file,'view-'+String(index).padStart(3,'0')+'.png')
    assert.equal(Object.values(view.counts).reduce((a,b)=>a+b),p.width*p.height)
    assert.equal(view.visible.reduce((a,b)=>a+b.pixels,0),view.counts.structures)
    assert(existsSync(absolute.file))
  }
  return p
}

test('camera files only select named, finite positions and fail before publication',async t=>{
  const {options,settings,land,player,out}=setup(t,'alpine')
  const chart=blueprint(land,player)
  const preview=()=>planViews(chart,land,{...options,settings})
  for(const value of [[],{projection:{}},{views:[camera]},null]){
    save(settings,value)
    await assert.rejects(preview(),rejected('SURVEY_VIEW','views'))
  }
  for(const invalid of [{name:''},{x:1e6},{fov:0},{fov:180},{pitch:90},{yaw:null},{height:-1},{eyeY:null}]){
    save(settings,[camera,{...camera,...invalid}])
    await assert.rejects(preview(),rejected('SURVEY_VIEW','views/1'))
  }
  assert(!existsSync(join(out,'blueprints')))
  save(settings,[{...camera,eyeY:0,fov:36}])
  const a=await preview()
  save(settings,{projection:{views:[{...camera,eyeY:0,fov:36}]},lighting:'ignored'})
  assert.equal(a.key,(await preview()).key)
  save(settings,{projection:{views:[{...camera,eyeY:0,fov:43}]}})
  assert.notEqual(a.key,(await preview()).key)
})

test('the installed CLI camera contract uses numbered files and immutable view receipts',async t=>{
  const {root,out,settings,land,player,options}=setup(t,'canyon')
  save(settings,[{...camera,eyeY:2.5,fov:67}])
  const cli=(...args)=>JSON.parse(execFileSync(process.execPath,[join(tools,'cli.mjs'),'--game',root,...args]))
  const plain=cli('blueprint','canyon')
  assert(!plain.perspective)
  const run=()=>cli('blueprint','canyon','--perspective','--settings',settings)
  const receipt=run(),p=checked(receipt)
  assert.equal(fileHash(plain.map),fileHash(receipt.map))
  assert.notEqual(plain.summary,receipt.summary)
  assert.equal(p.images.length,1)
  const [v]=p.images
  assert.deepEqual(v.eye,[0,2.5,16])
  assert.equal(v.fov,67)
  assert.equal(v.counts.water,0)
  assert(v.counts.ground>0)
  const file=receipt.perspective.images[0].file
  const {width,height}=await sharp(file).metadata()
  assert.deepEqual([width,height],[1024,576])
  assert.deepEqual(run(),receipt)
  const doc=json(receipt.summary)
  doc.perspective.images[0].file='../escape.png'
  assert(!valid(doc))
  writeFileSync(file,'edited')
  await assert.rejects(publishBlueprint(out,land,player,undefined,{...options,settings}),/Changed product view-000.png/)
  assert(!existsSync(join(out,'products')))
})

test('a dry-run camera sees a proposed clearing but leaves the layout and held sites alone',async t=>{
  const {root,plan,settings,out}=setup(t,'river-bend')
  const layout=join(dirname(plan.file),'river-bend.layout.json')
  const choices=join(dirname(plan.file),'river-bend.choices.json'),before=fileHash(choices)
  save(settings,[{...camera,x:35,z:22,yaw:0,height:7,pitch:-45}])
  const args=['river-bend','carve','camp','35','15','5']
  const result=await edit(root,args,{'dry-run':true,perspective:true,settings})
  assert(!result.saved&&existsSync(result.map))
  assert.equal(result.perspective.images.length,1)
  assert(result.perspective.images[0].counts.opening>10000)
  const thinning=await edit(root,['river-bend','thin','grove','35','15','5','.5'],{'dry-run':true,perspective:true,settings})
  assert(thinning.perspective.images[0].counts.zoneEdge>300)
  assert.notEqual(thinning.summary,result.summary)
  assert.equal(result.survey.placements,0)
  assert(!existsSync(layout))
  assert.equal(fileHash(choices),before)
  assert(!existsSync(join(out,'products')))
  assert(valid(json(result.summary)))
})

test('bridge views seat the assembled game mesh and put the eye on its deck before planting',async t=>{
  const {root,plan,out,player,options,settings}=setup(t,'cinder')
  const terrain=join(dirname(plan.file),'cinder-terrain.json')
  const w=json(terrain)
  w.paths=[]
  w.features=[{kind:'stream',id:'braid',points:[[-2,-34],[-10,-31],[-17,-28],[-20,-21],[-16,-16],[-6,-12]],
    width:4.7,depth:.74,feather:3.5}]
  const {views}=addCrossing(w,true)
  const deck={name:'Deck',height:1.5,x:-20,z:-21.95,yaw:98,pitch:-20}
  save(terrain,w)
  save(settings,[views[1],deck])
  const land=landscape(plan.file,plan)
  const publish=()=>publishBlueprint(out,land,player,null,{...options,settings})
  await assert.rejects(publish(),rejected('MISSING_ASSET'))
  assert(!existsSync(join(out,'blueprints')))
  const props=join(root,'world/props')
  mkdirSync(props,{recursive:true})
  for(const [name,background] of [['drift','#997852'],['drift.normal','#8080ff']])
    await sharp({create:{width:8,height:8,channels:3,background}}).png().toFile(join(props,name+'.png'))
  makeRails(props)
  makeWalkwayTimbers(props)
  const proof=await publish(),p=checked(proof)
  assert.equal(p.placements,1)
  const [a,b]=p.images
  assert.equal(a.visible.length,1)
  assert.equal(a.visible[0].id,'crossing')
  assert(a.counts.structures>10000&&a.counts.water>1000&&b.counts.structures>10000)
  assert(Math.abs(b.eye[1]-2.81)<1e-5)
  assert(!existsSync(join(out,'products')))
})
