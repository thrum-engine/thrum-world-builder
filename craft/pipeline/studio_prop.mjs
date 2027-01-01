// A single immutable multiview prop job. The receipt contains no grants or signed URLs.
// A replay can read the original success but must never trigger a new job.
import {readFile,writeFile,rename,access} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import {fileURLToPath} from 'node:url'
import {resolve,join} from 'node:path'
import {setTimeout as delay} from 'node:timers/promises'

const sha=bytes=>createHash('sha256').update(bytes).digest('hex')
const present=async path=>{try{await access(path);return true}catch(e){if(e.code==='ENOENT')return false;throw e}}
const store=async(path,data)=>{await writeFile(path+'.new',data);await rename(path+'.new',path)}
const clean=({task_id,status,model_ids,export_id,admission_unconfirmed})=>({task_id,status,model_ids,export_id,admission_unconfirmed})
const source='tripo_multiview_to_model'
const exporter='tripo_export_model'
const lookup='tripo_get_model_task_by_idempotency_key'
const config={family:'hd',model_version:'v3.5-20261108',texture:true,texture_quality:'standard',delight:true,pbr:true}
const recovered='Studio returned no confirmed admission. Check the original job before proceeding.'
async function transfer(fetcher,url,init){
  if(new URL(url).protocol!=='https:')throw Error('Studio transfer requires HTTPS')
  try{
    const response=await fetcher(url,{...init,redirect:'error',signal:AbortSignal.timeout(240000)})
    if(!response.ok)throw Error()
    return response
  }catch{throw Error('Studio transfer failed. The private URL was omitted.')}
}
export async function build({folder,callTool,fetcher=fetch,sleep=delay,report=()=>{},limit=180}){
  const receipt=join(folder,'studio.json')
  const file=join(folder,'source.glb')
  let record=await present(receipt)?JSON.parse(await readFile(receipt,'utf8')):null
  const views={},hashes={}
  for(const angle of ['front','left','back','right']){
    const name=join(folder,'reference',angle+'.png')
    if(!await present(name))continue
    const body=await readFile(name)
    if(body.subarray(0,8).toString('hex')!=='89504e470d0a1a0a')throw Error('Expected PNG for '+angle)
    views[angle]=body;hashes[angle]=sha(body)
  }
  if(!views.front||Object.keys(views).length<2)throw Error('Provide a front view and a side or back view.')
  const id=sha(JSON.stringify({config,hashes})).slice(0,32)
  if(record&&record.id!==id)throw Error('Changed views or settings. The original task is bound to the original inputs.')
  if(record?.sha256 && await present(file)){
    if(sha(await readFile(file))!==record.sha256)throw Error('Local model differs from saved receipt.')
    return {cached:true,bytes:(await readFile(file)).length}
  }
  if(!callTool)throw Error('No cached prop. Live Studio work requires an explicitly connected adapter.')
  const save=()=>store(receipt,JSON.stringify(record,null,2)+'\n')
  if(!record){
    record={id,hashes,config}
    await writeFile(receipt,JSON.stringify(record,null,2)+'\n',{flag:'wx'})
  }
  async function invoke(op,params){
    const value=await callTool(op,params)
    if(value?.isError||!value)throw Error('Studio did not confirm '+op)
    return value.structuredContent??value
  }
  async function job(slot,op,body){
    const idempotency_key='thrum-prop-'+slot+'-'+id
    const identity={creation_tool:op,idempotency_key}
    let task=record[slot]
    if(!task?.task_id){
      let reply
      if(task?.unresolved)throw Error('Unresolved '+slot+' outcome. Do not start a replacement.')
      if(task?.blocked)throw Error('Blocked '+slot+' step. No resubmission.')
      record[slot]={...identity,unresolved:true};await save()
      try{
        reply=await invoke(op,{...body,idempotency_key})
      }catch(error){
        if(error.action&&error.action!=='recover_task'){
          record[slot]={...identity,blocked:true,action:error.action,code:error.code}
          await save();throw error
        }
        if(!error.action && !/Host failed|timeout|host closed|did not confirm/i.test(error.message))throw error
        reply=await invoke(lookup,identity)
      }
      if(!reply?.task?.task_id)throw Error(recovered)
      task=record[slot]={...identity,...clean(reply.task)}
      await save()
      report(slot,task.status,task.task_id)
    }
    if(task.admission_unconfirmed)throw Error(recovered)
    for(let i=0;i<limit&&task.status!=='success';i++){
      if(!['submit','accept','finalizing','admitting','pending','running','processing','queued'].includes(task.status))throw Error('Studio '+slot+' status '+task.status)
      await sleep(Math.min(16000,6000+i*500))
      let res
      try{res=await invoke('tripo_get_model_task',{task_id:task.task_id})}
      catch(e){if(e.action||i+1>=limit)throw e;continue}
      const updated=res.task
      if(!updated||updated.task_id!==task.task_id)throw Error('Studio returned an unexpected task')
      if(updated.status!==task.status)report(slot,updated.status,task.task_id)
      task=record[slot]={...identity,...clean(updated)};await save()
    }
    if(task.status!=='success')throw Error('Existing task still pending.')
    return task
  }
  const keys={}
  if(!record.model){
    for(const [angle,body] of Object.entries(views)){
      const {upload_grant:g}=await invoke('tripo_create_image_upload_grant',{content_type:'image/png',size_bytes:body.length})
      if(!g?.upload_url||!g.object_key)throw Error('Invalid Studio upload grant')
      const headers=new Headers(g.required_headers)
      if(headers.has('content-type')&&headers.get('content-type')!=='image/png')throw Error('The image grant mismatched the requested PNG type')
      await transfer(fetcher,g.upload_url,{method:'PUT',body,headers})
      keys[angle]=g.object_key
      report('uploaded',angle,body.length)
    }
  }
  const result=await job('model',source,{...config,...keys})
  const model_id=result.model_ids?.[0]
  if(!model_id)throw Error('Model task missing model id')
  const check=await invoke('tripo_get_model_asset',{model_id})
  const asset=check.model??check.model_asset??check.asset??check
  if(asset.model_id!==model_id)throw Error('Unexpected Studio model response ('+Object.keys(check).join(',')+')')
  let url=asset.model_url
  if(!url||!new URL(url).pathname.endsWith('.glb')){
    const x=await job('export',exporter,{source_model_id:model_id,format:'glb',name:'toy-'+id.slice(0,12),texture_size:2048})
    if(!x.export_id)throw Error('Export task missing file')
    const {export:data}=await invoke('tripo_get_model_export',{export_id:x.export_id})
    if(!data?.download_url||data.format!=='glb'||data.source_model_id!==model_id)throw Error('Studio returned unexpected export')
    url=data.download_url
  }
  const response=await transfer(fetcher,url,{method:'GET'})
  const glb=Buffer.from(await response.arrayBuffer())
  if(glb.length<28||glb.subarray(0,4).toString()!=='glTF'||glb.readUInt32LE(4)!==2||glb.readUInt32LE(8)!==glb.length)throw Error('Studio model is not binary glTF')
  record.sha256=sha(glb)
  await store(file,glb);await save()
  return {cached:false,bytes:glb.length}
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [folder,mode]=process.argv.slice(2)
  if(!folder)throw Error('Supply a prop directory with reference PNGs')
  let bridge
  try{
    if(mode==='--live'&&process.env.THRUM_OFFLINE!=='1')bridge=await import('./studio_codex.mjs')
    const answer=await build({folder:resolve(folder),callTool:bridge?.callTool,report:console.log})
    console.log(answer)
  }catch(e){console.error(e.message,e.code??'',e.action??'');process.exitCode=1}
  finally{bridge?.close()}
}
