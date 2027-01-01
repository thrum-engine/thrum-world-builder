// The same public tools a coding agent uses. A review starts its own paused
// session and owns its inputs. It never attaches to a person's running game.
import assert from 'node:assert/strict'
import {spawn} from 'node:child_process'
import {createInterface} from 'node:readline'
import {once} from 'node:events'

export async function thrum(root,target,scene,visit) {
  assert(['offscreen','chrome-webgpu'].includes(target),'Choose offscreen or chrome-webgpu')
  const host=spawn('thrum',['mcp'],{
    cwd:root,env:{...process.env,THRUM_OFFLINE:'1'},stdio:['pipe','pipe','inherit']
  })
  const finished=once(host,'exit').catch(error=>[null,error])
  const lines=createInterface({input:host.stdout,crlfDelay:Infinity})[Symbol.asyncIterator]()
  let id=0,started=false
  async function send(method,params,notify=false) {
    const message={jsonrpc:'2.0',method,params}
    if(!notify)message.id=++id
    host.stdin.write(JSON.stringify(message)+'\n')
    if(notify)return
    for (;;) {
      const row=await lines.next()
      if(row.done)throw new Error('Thrum exited during '+method+' '+(await finished).join(' '))
      const response=JSON.parse(row.value)
      if(!('id'in response)) continue
      assert.equal(response.id,id)
      if(response.error) throw new Error(response.error.message)
      return response.result
    }
  }
  async function call(name,args={}) {
    const answer=await send('tools/call',{name,arguments:args})
    const data=answer.structuredContent
    if(answer.isError || data?.error)throw new Error(name+' '+JSON.stringify(data??answer.content[0]?.text).slice(0,2000))
    const images=answer.content.filter(b=>b.type==='image').map(b=>Buffer.from(b.data,'base64'))
    return {data:data?.result??data,images,costs:data?.costs}
  }
  try {
    await send('initialize',{protocolVersion:'2025-11-25',capabilities:{},clientInfo:{name:'grove',version:'1'}})
    await send('notifications/initialized',{},true)
    const start=await call('start',{scene,target,...(target==='offscreen'?{sound:false,auto_reload:false}:{})})
    started=true
    return await visit(call,start.data)
  } finally {
    try {
      if(started)await call('stop')
    } finally {
      host.stdin.end()
      await finished
    }
  }
}
