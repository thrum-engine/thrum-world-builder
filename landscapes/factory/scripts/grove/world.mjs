#!/usr/bin/env node
// One deterministic command surface for shell tools and coding assistants.
// Request isolation matters: ESM caches project code, and older compilers may
// still be resident when a human saves a generator or a studio asset changes.
import {spawn} from 'node:child_process'
import {createInterface} from 'node:readline'
import {once} from 'node:events'
import {resolve,join,delimiter} from 'node:path'
import {fileURLToPath} from 'node:url'
import {verbs} from './sdk/verbs.mjs'
import {diagnostic} from './problems.mjs'

const file=fileURLToPath(import.meta.url)
const write=obj=>process.stdout.write(JSON.stringify(obj)+'\n')

async function invoke(name,args) {
  // Avoid the platform command line length limit on a large population.
  const child=spawn(process.execPath,[file,name,'--json','-'],{stdio:['pipe','pipe','inherit']})
  const done=once(child,'exit')
  child.stdin.end(JSON.stringify(args))
  let text=''
  for await (const chunk of child.stdout.setEncoding('utf8'))text+=chunk
  const [code]=await done
  if(!text.trim())throw new Error('No result from '+name+' (exit '+code+')')
  const result=JSON.parse(text)
  if(code)throw Object.assign(new Error(result.message),{diagnostic:result})
  return result
}

export function problem(error,name,args) {
  const d=diagnostic(error,name)
  return {id:args?.id??args?.world??null,at:args?.at??null,...d}
}

function message(data,isError=false) {
  const full=JSON.stringify(data)
  const text=full.length>6000?JSON.stringify({summary:'Full response in structuredContent',
    fields:Object.keys(data),bytes:Buffer.byteLength(full)}):full
  return {content:[{type:'text',text}],structuredContent:data,isError}
}

export async function respond(request,call=invoke) {
  const {id,method,params}=request??{}
  const fail=(code,message)=>({jsonrpc:'2.0',id:id??null,error:{code,message}})
  if(request?.jsonrpc!=='2.0'||typeof method!=='string')return fail(-32600,'Invalid request')
  if(id===undefined)return
  let result
  switch(method) {
    case 'initialize': {
      const versions=['2025-11-25','2025-06-18','2025-03-26','2024-11-05']
      const protocolVersion=versions.includes(params?.protocolVersion)?params.protocolVersion:versions[0]
      result={protocolVersion,capabilities:{tools:{}},serverInfo:{name:'thrum-world',version:'1.0.0'},
        instructions:'Start with intent and optional art. Use brief to see supply, then design one chosen site or survey an existing game. Inspect proposals before applying them. Game paths are workspace-relative.'}
      break
    }
    case 'ping':result={};break
    case 'tools/list':result={tools:verbs};break
    case 'tools/call': {
      const {name,arguments:args={}}=params??{}
      if(!verbs.some(v=>v.name===name))return fail(-32602,'Unknown world tool')
      try{result=message(await call(name,args))}
      catch(error){result=message(problem(error,name,args),true)}
      break
    }
    default:return fail(-32601,'Method not found')
  }
  return {jsonrpc:'2.0',id,result}
}

async function serve() {
  const lines=createInterface({input:process.stdin,crlfDelay:Infinity})
  for await (const line of lines) {
    let request
    try {request=JSON.parse(line)}
    catch {write({jsonrpc:'2.0',id:null,error:{code:-32700,message:'Parse error'}}); continue}
    const answer=await respond(request)
    if(answer)write(answer)
  }
}

async function main() {
  const [name,flag,source]=process.argv.slice(2)
  if(name==='--stdio')return serve()
  if(!name||name==='--help')return write({usage:'world.mjs VERB --json OBJECT   |   world.mjs --stdio',tools:verbs})
  let args
  try {
    if(flag!=='--json'||!source||process.argv.length!==5)throw new SyntaxError('Use VERB --json OBJECT or VERB --json - with stdin')
    let raw=source
    if(source==='-'){
      raw=''
      for await (const chunk of process.stdin.setEncoding('utf8'))raw+=chunk
    }
    args=JSON.parse(raw)
    process.env.THRUM_OFFLINE='1'
    if(name==='visit'||name==='design') {
      process.env.PATH=join(process.cwd(),'engine/target/debug')+delimiter+process.env.PATH
      process.env.THRUM_HOME??=join(process.cwd(),'build','thrum-world','sdk')
    }
    const {execute}=await import('./sdk/operations.mjs')
    write(await execute(name,args))
  } catch(error) {
    write(problem(error,name,args))
    process.exitCode=1
  }
}

if(process.argv[1]&&resolve(process.argv[1])===file)await main()
