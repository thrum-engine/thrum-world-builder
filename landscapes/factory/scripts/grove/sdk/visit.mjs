// Repeat the same controls in the public game. Keep frames, picked identities,
// timing, resource values and recipe provenance together in a fresh directory.
import assert from 'node:assert/strict'
import {existsSync,mkdirSync,mkdtempSync,writeFileSync} from 'node:fs'
import {join,resolve} from 'node:path'
import Ajv from 'ajv'
import sharp from 'sharp'
import {json,save,sha} from '../files.mjs'
import {local} from '../project.mjs'
import {previous} from './managed.mjs'
import {gamePlan} from '../game.mjs'
import {authoring,gameRevision} from './dependencies.mjs'
import {visitsSchema} from './visit-schema.mjs'
import {thrum} from './thrum.mjs'
import {aim,checkMeter,gallery,meter,replies} from './frame-review.mjs'
import {word} from './syntax.mjs'

const valid=new Ajv({strict:true,ownProperties:true,allErrors:true}).compile(visitsSchema)

export function reviewPlan(settings,name) {
  assert(valid(settings),'Invalid visits '+JSON.stringify(valid.errors?.slice(0,5)))
  word(name)
  assert(Object.hasOwn(settings.visits,name),'Unknown visit '+name+' (choose '+Object.keys(settings.visits).join(', ')+')')
  const visit=settings.visits[name]
  const seen=new Set()
  let ticks=0,pictures=0
  for(const frame of visit.frames) {
    word(frame.id)
    checkMeter(frame.meter)
    assert(frame.id!=='sheet','Frame name sheet is reserved for the contact sheet')
    assert(!seen.has(frame.id),'Duplicate review frame '+frame.id)
    seen.add(frame.id)
    for(const action of frame.play??[]) {
      ticks+=action.ticks
      if(action.renderEvery)pictures+=Math.ceil(action.ticks/action.renderEvery)
    }
  }
  assert(ticks<=36000,'Split long reviews into visits of at most 36,000 ticks')
  assert(pictures<=180,'Split continuous review into visits of at most 180 intermediate pictures')
  return {...visit,size:settings.size??[960,540]}
}

function label(title,w,h) {
  const clean=title.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
  return Buffer.from('<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'">'+
    '<text x="12" y="23" font-size="16" font-family="sans-serif" fill="#e7eddf">'+clean+'</text></svg>')
}

export async function sheet(dir,frames) {
  const width=540, height=304,caption=36, gap=6, cols=Math.min(2,frames.length)
  const rows=Math.ceil(frames.length/cols)
  const parts=[]
  for(const [i,frame] of frames.entries()) {
    const left=(i%cols)*(width+gap),top=Math.floor(i/cols)*(height+gap+caption)
    const input=await sharp(join(dir,frame.file)).resize(width,height,{fit:'contain',background:'#0f1716'}).png().toBuffer()
    parts.push({input,top,left},{input:label(frame.title,width,caption),left,top:top+height})
  }
  await sharp({create:{width:cols*(width+gap)-gap,height:rows*(height+gap+caption)-gap,
    channels:3,background:'#13201f'}}).composite(parts).png().toFile(join(dir,'sheet.png'))
}

async function controls(call,actions=[],extra) {
  for(const [index,action] of actions.entries()) {
    const {ticks,renderEvery,...input}=action
    const stride=renderEvery??120
    for(let n=ticks;n>0;n-=stride) {
      const count=Math.min(stride,n)
      if(!Object.keys(input).length)await call('time',{operation:'step',ticks:count})
      else {
        const {data}=await call('screen',{...input,ticks:count})
        assert.equal(data.ticks,count,'The game did not accept the requested input')
      }
      if(renderEvery&&(n>stride||index+1<actions.length))await extra()
    }
  }
}

export async function inspect(call,dir,plan,target) {
  const frames=[]
  const metal=target==='offscreen'
  for(const stop of plan.frames) {
    const {id,title,points=[]}=stop
    await controls(call,stop.play,()=>call('picture',metal?{size:plan.size}:{}))
    const timing=metal&&plan.costs
    const picture=await call('picture',metal?{size:plan.size,...(timing?{costs:true,gpu:true}:{})}:{})
    assert.equal(picture.images.length,1,'Expected a gameplay frame at '+id)
    const [image]=picture.images,file=id+'.png'
    writeFileSync(join(dir,file),image,{flag:'wx'})
    const {data:{extent:[width,height],newer_tick:tick,session,submission}}=picture
    const resources={},picks=[]
    for(const name of plan.resources??[])resources[name]=(await call('resource',{name})).data
    for(const [u,v] of points) {
      const x=Math.round(u*(width-1)),y=Math.round(v*(height-1))
      picks.push((await call('pixel',{x,y})).data)
    }
    const costs=timing?(picture.costs??(await call('frame_costs',{operation:'read',session,submission,all:true})).data):undefined
    const frame={id,title,file,tick,width,height,sha256:sha(image),resources,picks,costs,meter:await meter(image,stop.meter)}
    frames.push(frame)
    save(join(dir,id+'.frame.json'),frame)
  }
  await sheet(dir,frames)
  return frames
}

export async function visit(root,name,{out,target='offscreen',run=thrum,feedback}={}) {
  assert(['offscreen','chrome-webgpu'].includes(target),'Choose offscreen or chrome-webgpu')
  const plan=reviewPlan(json(local(root,'world/visits.json')),name)
  const {report,files}=previous(root)
  assert(report,'Run grove sdk before a visit')
  assert(Object.keys(files).every(name=>existsSync(local(root,name))),'Missing game products. Re-run grove sdk before a visit.')
  const game=gameRevision(root)
  const check=()=>{
    assert.equal(gameRevision(root),game,'The game code changed during review. Recheck the game and retry.')
    if(report.authored)assert.equal(authoring(root,gamePlan(root,'all'),null),report.authored,
      'The game recipe changed since delivery. Run grove sdk, check the game and retry.')
  }
  check()
  const parent=out?resolve(out):local(root,'build/grove/visits')
  mkdirSync(parent,{recursive:true})
  const delivery={key:report.key,game,authored:report.authored??null,adapter:files['src/rules/world.rs'],references:report.references}
  const receipt={schema:1,name,target,plan,delivery}
  const directed=aim(receipt,feedback)
  const dir=mkdtempSync(join(parent,name+'-'+target+'-'))
  try {
    await run(root,target,plan.scene,async call=>{
      receipt.frames=await inspect(call,dir,directed,target)
      if(feedback)receipt.responses=replies(receipt.frames,feedback,report.origins)
      receipt.status=(await call('status')).data
    })
    const after=previous(root)
    assert.equal(after.report?.key,delivery.key,'SDK delivery changed during visit')
    assert.deepEqual(after.files,files,'SDK files changed during visit')
    check()
  } catch(error) {
    save(join(dir,'failed.json'),{...receipt,error:error.message})
    throw new Error('Review stopped at '+dir+' — '+error.message,{cause:error})
  }
  save(join(dir,'report.json'),receipt)
  const frames=receipt.frames.map(({id,tick,meter})=>({id,tick,median:meter.median,issues:meter.issues}))
  return {dir,sheet:join(dir,'sheet.png'),gallery:gallery(dir,receipt),target,scene:plan.scene,
    passed:frames.every(f=>!f.issues.length),frames,responses:receipt.responses}
}
