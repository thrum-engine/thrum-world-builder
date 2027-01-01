// All Studio traffic is injected. No account or network is consulted.
import test from 'node:test'
import assert from 'node:assert/strict'
import {readFile, writeFile, mkdir, mkdtemp, rm} from 'node:fs/promises'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {build} from '../pipeline/studio_prop.mjs'
import {expandGlb} from '../pipeline/glb_expand.mjs'

const source = 'tripo_multiview_to_model'
const exporter = 'tripo_export_model'
const recover = 'tripo_get_model_task_by_idempotency_key'
const image = Buffer.from('89504e470d0a1a0a','hex')

function emptyModel() {
  const json = Buffer.from('{"asset":{"version":"2.0"}} ')
  const header = Buffer.alloc(20)
  ;[0x46546c67,2,20+json.length,json.length,0x4e4f534a].forEach((v,i)=>header.writeUInt32LE(v,4*i))
  return Buffer.concat([header,json])
}

async function setup(t, direction='export') {
  const folder=await mkdtemp(join(tmpdir(),'studio-prop-'))
  t.after(()=>rm(folder,{recursive:true,force:true}))
  await mkdir(join(folder,'reference'))
  for (const key of ['front','left','back']) {
    await writeFile(join(folder,'reference',key+'.png'),image)
  }
  let grant=0
  const calls=[]
  const receipt=()=>readFile(join(folder,'studio.json'),'utf8')
  const callTool=async(op,body)=>{
    calls.push(op)
    switch(op) {
    case 'tripo_create_image_upload_grant':
      assert.equal(body.content_type,'image/png')
      assert.equal(body.size_bytes,image.length)
      return {upload_grant:{upload_url:'https://test.invalid/upload',object_key:'private-object-'+ ++grant,
        required_headers:{'content-type':body.content_type}}}
    case source:
      assert.deepEqual([body.front,body.left,body.back], [1,2,3].map(i=>'private-object-'+i))
      assert.equal(body.top,undefined)
      assert.ok(body.idempotency_key)
      return {task:{task_id:'m',status:'queued'}}
    case 'tripo_get_model_task':
      assert.equal(body.task_id,'m')
      return {task:{task_id:'m',status:'success',model_ids:['shape']}}
    case 'tripo_get_model_asset':
      return {model:{model_id:'shape',model_url:direction==='direct'?'https://test.invalid/shape.glb?private':'https://test.invalid/view'}}
    case exporter:
      assert.equal(body.source_model_id,'shape')
      assert.equal(body.format,'glb')
      assert.equal(body.texture_size,2048)
      return {task:{task_id:'e',status:'success',export_id:'download'}}
    case 'tripo_get_model_export':
      return {export:{format:'glb',download_url:'https://test.invalid/output.glb?private', source_model_id:'shape'}}
    default: throw Error('Unexpected request '+op)
    }
  }
  const fetcher=async(url,init)=>{
    assert.equal(new URL(url).hostname,'test.invalid')
    assert.equal(init.redirect,'error')
    if(init.method==='PUT')assert.deepEqual(init.body,image)
    return new Response(init.method==='GET'?emptyModel():null)
  }
  return {args:{folder,callTool,fetcher,sleep:async()=>{}},calls,receipt}
}

test('multiview props use one export when needed, and replay offline',async t=>{
  for(const mode of ['export','direct']) {
    const {args,calls,receipt}=await setup(t,mode)
    const result=await build(args)
    assert.equal(result.cached,false)
    assert.equal(calls.filter(n=>n===source).length,1)
    assert.equal(calls.includes(exporter),mode==='export')
    assert.doesNotMatch(await receipt(),/private|invalid|https|grant/)
    assert.equal((await build({folder:args.folder})).cached,true)
    await writeFile(join(args.folder,'source.glb'),'different')
    await assert.rejects(build(args),/differs/)
    await writeFile(join(args.folder,'reference/front.png'),Buffer.concat([image,image]))
    await assert.rejects(build(args),/Changed views/)
    assert.equal(calls.filter(n=>n===source).length,1)
  }
})

test('interrupted props resume their existing task without uploading or submitting twice',async t=>{
  const {args,calls}=await setup(t)
  await assert.rejects(build({...args,limit:0}),/pending/)
  await build(args)
  assert.equal(calls.filter(n=>n===source).length,1)
  assert.equal(calls.filter(n=>n==='tripo_create_image_upload_grant').length,3)
})

test('a missing admission only looks up the original job, while a refusal stays blocked',async t=>{
  for(const action of ['recover_task','stop']) {
    const {args,receipt}=await setup(t)
    let submits=0, lookups=0, identity
    const handle=async(name,body)=>{
      if(name===source){
        submits++
        identity=body.idempotency_key
        throw Object.assign(Error('no admission'),{action})
      }
      if(name===recover){
        lookups++
        assert.equal(body.idempotency_key,identity)
        return {}
      }
      return args.callTool(name,body)
    }
    await assert.rejects(build({...args,callTool:handle}),/admission/)
    await assert.rejects(build({...args,callTool:handle}),/Blocked|Unresolved/)
    assert.equal(submits,1)
    assert.equal(lookups,action==='stop'?0:1)
    assert.doesNotMatch(await receipt(),/private|invalid|https|grant/)
  }
})

test('binary input is checked before expanding, ordinary GLB passes through unchanged',async()=>{
  assert.deepEqual(await expandGlb(emptyModel()),emptyModel())
  await assert.rejects(expandGlb(Buffer.from('not a model')),/binary glTF/)
})
