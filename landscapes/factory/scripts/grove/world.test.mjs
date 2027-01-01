import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync,mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {spawnSync} from 'node:child_process'
import {tools} from './files.mjs'
import {respond} from './world.mjs'
import {execute} from './sdk/operations.mjs'
import {propose,revise} from './sdk/propose.mjs'
import {reviewPlan,inspect} from './sdk/visit.mjs'
import sharp from 'sharp'
import {pack} from './sdk/compile.mjs'
import {locateInPage} from './sdk/inspect.mjs'

const change={id:'crate',op:'add',value:{id:'crate',kit:'cargo',member:'box',at:[3,7]}}
const input={world:'east',group:'props',changes:[change]}
function game(t) {
  const root=mkdtempSync(join(tmpdir(),'grove-proposal-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  return root
}

test('stdio has a finite set of typed tools and isolates each request and error',()=>{
  const send=(id,method,params)=>JSON.stringify({jsonrpc:'2.0',id,method,params})
  const lines=[send(1,'initialize',{protocolVersion:'2025-06-18'}),send(undefined,'notifications/initialized'),
    send(2,'tools/list'),send(3,'tools/call',{name:'asset',arguments:{wrong:1}}),
    send(4,'tools/call',{name:'describe'}),'bad json',send(5,'ping')]
  const child=spawnSync(process.execPath,[join(tools,'world.mjs'),'--stdio'],
    {encoding:'utf8',input:lines.join('\n')+'\n',timeout:30000})
  assert.equal(child.status,0,child.stderr)
  const rows=child.stdout.trim().split('\n').map(s=>JSON.parse(s))
  assert.deepEqual(rows.map(r=>r.id),[1,2,3,4,null,5])
  assert.equal(rows[0].result.protocolVersion,'2025-06-18')
  const names=rows[1].result.tools.map(t=>t.name)
  for(const name of ['asset','terrain','city','lay','populate','check','deliver'])assert(names.includes(name))
  assert(rows[2].result.isError)
  assert.equal(rows[2].result.structuredContent.code,'WORLD_QUERY')
  assert.deepEqual(rows[3].result.structuredContent.operations,names)
  assert.equal(rows[4].error.code,-32700)
})

test('only registered methods and workspace games can be queried',async()=>{
  const answer=await respond({jsonrpc:'2.0',id:3,method:'tools/call',params:{name:'exec'}},()=>assert.fail())
  assert.equal(answer.error.code,-32602)
  await assert.rejects(execute('describe',{game:'../outside'}),/inside/)
  await assert.rejects(execute('visit',{game:'.',name:'sunrise',target:'window'}),/allowed/)
  await assert.rejects(execute('inspect',{game:'.',id:'tide'}),/world/)
})

test('an edit is a dry measured proposal until applied against the same source',async t=>{
  const root=game(t),file=join(root,'world/production.json')
  let elevation=2
  const compile=async(path,{dryRun,preview,observe})=>{
    assert.equal(path,root)
    assert(dryRun)
    assert.equal(preview.production.worlds.east.props[0].id,'crate')
    observe({worlds:[{id:'east',placements:5,staging:{anchors:{crate:{at:[3,elevation,7]}},foundations:[],moorings:[]}}]})
    return {delta:{}}
  }
  const preview=await propose(root,input,compile)
  assert(!existsSync(file))
  const apply={...input,commit:preview.revision}
  elevation=3
  await assert.rejects(propose(root,apply,compile),e=>e.diagnostic?.code==='STALE_PROPOSAL')
  assert(!existsSync(file))
  elevation=2
  assert((await propose(root,apply,compile)).applied)
  assert.equal(JSON.parse(readFileSync(file,'utf8')).worlds.east.props[0].member,'box')
  const next={...input,changes:[{...change,op:'replace'}]}
  const check=await propose(root,next,compile)
  const contents=readFileSync(file,'utf8')+'\n'
  writeFileSync(file,contents)
  await assert.rejects(propose(root,{...next,commit:check.revision},compile),/changed/)
  assert.equal(readFileSync(file,'utf8'),contents)
})

test('edits retain ordered siblings, reject ID collisions, and use the casting contract for actors',()=>{
  const source={schema:1,worlds:{east:{marks:[{id:'pier',at:[1,0]}]}}}
  const {data}=revise(source,'east','props',[change])
  assert.equal(source.worlds.east.props,undefined)
  assert.throws(()=>revise(data,'east','props',[change]),/Already present/)
  assert.throws(()=>revise(source,'east','actors',[change]),/cast.json/)
  const {data:after}=revise(data,'east','props',[{id:'crate',op:'remove'}])
  assert.equal(after.worlds.east.props.length,0)
  assert.deepEqual(after.worlds.east.marks,source.worlds.east.marks)
})

test('a picked ID resolves to the local game and original survey coordinates',()=>{
  const grid={x:150,z:12},pose={x:148,y:.75,z:29,yaw:Math.PI/2,scale:[1,1,1]}
  const bytes=pack([{...pose,id:'a'},{...pose,id:'b/2/1'}],grid)
  assert.deepEqual(locateInPage(bytes,'b/2/1',grid),{id:'b/2/1',index:1,local:[-2,.75,17],at:[148,.75,29],yaw:90,scale:1})
  assert.equal(locateInPage(bytes,'none',grid),null)
  assert.throws(()=>locateInPage(bytes.subarray(0,-1),'b/2/1',grid),/instance ID/)
})

test('visits bound input length and keep names distinct from generated review files',()=>{
  const frame={id:'landing',title:'Approach'}
  const settings={schema:1,visits:{walk:{scene:'East',frames:[frame]}}}
  assert.deepEqual(reviewPlan(settings,'walk').size,[960,540])
  frame.id='sheet'
  assert.throws(()=>reviewPlan(settings,'walk'),/reserved/)
  frame.id='landing'
  settings.visits.walk.frames.push(frame)
  assert.throws(()=>reviewPlan(settings,'walk'),/Duplicate/)
  settings.visits.walk.frames.pop()
  frame.play=Array(11).fill({ticks:3600})
  assert.throws(()=>reviewPlan(settings,'walk'),/36,000/)
  frame.play=[{ticks:181,renderEvery:1}]
  assert.throws(()=>reviewPlan(settings,'walk'),/180 intermediate/)
})

test('intermediate pictures advance history without altering player controls or named frames',async t=>{
  const dir=game(t), trace=[]
  const image=await sharp({create:{width:240,height:240,channels:3,background:'#142c20'}}).png().toBuffer()
  const call=async (tool,args)=>{
    trace.push([tool,args])
    if(tool==='picture') return {data:{extent:args.size,newer_tick:10},images:[image]}
    return {data:{ticks:args.ticks}}
  }
  const plan=reviewPlan({schema:1,size:[240,240],visits:{walk:{scene:'East',frames:[
    {id:'office',title:'At the desk',play:[{key:['W'],ticks:5,renderEvery:3},{ticks:5,renderEvery:3}]}
  ]}}},'walk')
  const rows=await inspect(call,dir,plan,'offscreen')
  assert.deepEqual(rows.map(row=>row.file),['office.png'])
  assert.deepEqual(trace.map(([key,args])=>[key,args.ticks]),[
    ['screen',3],['picture',undefined],['screen',2],['picture',undefined],
    ['time',3],['picture',undefined],['time',2],['picture',undefined]
  ])
  assert.deepEqual(trace[0][1],{key:['W'],ticks:3})
})
