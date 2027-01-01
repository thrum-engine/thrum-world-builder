import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {mkdtempSync,mkdirSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {brief} from './sdk/brief.mjs'
import {concepts} from './sdk/concepts.mjs'
import {propose} from './sdk/propose.mjs'
import {json} from './files.mjs'

const world='east'
function project(t){
  const root=mkdtempSync(join(tmpdir(),'grove-source-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  mkdirSync(join(root,'world/concepts'),{recursive:true})
  const save=(path,d)=>writeFileSync(join(root,path),JSON.stringify(d))
  save('grove.json',{game:'Water',worlds:{east:'world/stand.json'}})
  save('world/stand.json',{hydrology:{high:.8},weatherHistory:{gust:[-2,14]}})
  save('world/production.json',{schema:1,worlds:{east:{}}})
  save('world/concepts/jar.json',{id:'jar',family:'turned'})
  return root
}

test('the inventory closes only an actual match, preserves a human question and queues the gaps',t=>{
  const root=project(t)
  const role=(id,extras={})=>({id,need:'A '+id,find:{id},...extras})
  const request={schema:1,title:'Tidal basin',open:['When was the last storm?'],worlds:{east:{
    experience:'Walk out at ebb.',visits:['ebb'],roles:[
      role('tower'),role('jar',{concept:'jar'}),role('cable',{capture:{
        archetype:'prop',view:'isolated',guide:'One coil on an even backdrop.'}}),role('salvage')
    ]}}}
  const inventory=(_,c)=>c.id==='tower'?{total:1,results:[{id:'tower',kind:'building'}]}:{total:0,results:[]}
  const report=brief(root,{request,inventory})
  assert.equal(report.worlds[0].roles[0].status,'available')
  assert.deepEqual(report.queue.map(q=>q.action),['fit','capture','design','plan visit'])
  assert.deepEqual(report.open,request.open)
  assert.deepEqual(report.worlds[0].exposure.gust,[-2,14])
  assert.equal(report.decision,'draft')
  assert.equal(report.calls,0)
  assert.throws(()=>brief(root,{request:{...request,world:'bad'}}),/Check the brief/)
  assert.throws(()=>brief(root,{request,world:'none'}),/Add none/)
  request.worlds.east.roles.push(role('tower'))
  assert.throws(()=>brief(root,{request,inventory}),/Duplicate/)
})

test('batches cap concurrency and preserve successful receipts through one failure without pinning a partial set',async()=>{
  let busy=0,peak=0
  const build=async(root,{id})=>{
    busy++
    peak=Math.max(peak,busy)
    await new Promise(resolve=>setImmediate(resolve))
    busy--
    if(id==='bad')throw new Error('Try a better crop')
    return {id,sha256:id,mounted:{concepts:{[id]:id}},cache:{fit:{reused:true}}}
  }
  const ids=['a','b','c']
  const result=await concepts('.', {ids,stage:'build'},build)
  assert.deepEqual(Object.keys(result.concepts),ids)
  assert.equal(peak,2)
  const fail=await concepts('.', {ids:['a','bad','c'],stage:'review'},build)
  assert.equal(fail.concepts,undefined)
  assert(!fail.passed)
  assert.deepEqual(fail.studies.map(row=>row.id),['a','bad','c'])
  assert.equal(fail.studies[1].error,'Try a better crop')
  await assert.rejects(concepts('.', {ids:['a','a'],stage:'verify'},build),/distinct/)
})

test('preview and commit a complete private pin set without touching another group',async t=>{
  const root=project(t)
  const before=()=>json(join(root,'world/production.json'))
  const compile=async(root,{preview,observe})=>{
    observe({key:preview.production.concepts,worlds:[{id:world,placements:0,staging:{anchors:{},foundations:[],moorings:[]}}]})
    return {delta:{}}
  }
  const params={world,group:'pins',concepts:{row:'a'.repeat(64),jar:'3'.repeat(64)}}
  const dry=await propose(root,params,compile)
  assert(!before().concepts)
  assert.equal(dry.diff.length,2)
  await propose(root,{...params,commit:dry.revision},compile)
  assert.deepEqual(before().concepts,params.concepts)
  assert.deepEqual(before().worlds.east,{})
  await assert.rejects(propose(root,{...params,commit:dry.revision},compile),/changed/)
})
