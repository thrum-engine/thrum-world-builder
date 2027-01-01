import test from 'node:test'
import assert from 'node:assert/strict'
import {configuration,Exposures,exactFrames} from '../web/lab/showcase/exposures.js'

const samples=[0,3,1,2,4,5].map((t,i)=>[t,30+2*i,2,Number(i===0)])
const stream={header:'01640020ffe1001b',bytes:42,samples}
const frame=[1280,736]

test('only an unambiguous bounded sample table enables exact playback',()=>{
  const config=configuration(stream,frame,6)
  assert.equal(config.codec,'avc1.640020')
  assert.deepEqual([...config.description],[1,100,0,32,255,225,0,27])
  for(const other of [{header:'?'},{header:'00000000'},{bytes:41},{samples:samples.slice(0,5)},
      ...[[0,30,2,0],[0,-1,2,1],[1,30,2,1],[0,30,3,1]].map(row=>({samples:[row,...samples.slice(1)]}))]){
    assert.equal(configuration({...stream,...other},frame,6),null)
  }
})

test('replays, delayed frames, an old decoder and frame ownership',t=>{
  const decoders=[],pending=[],closed=[],draws=[]
  class Decoder{
    constructor(options){this.handlers=options;decoders.push(this)}
    configure(){this.state='configured'}
    close(){this.state='closed'}
    get decodeQueueSize(){return pending.length}
    decode(chunk){pending.push(chunk.timestamp)}
    flush(){return Promise.resolve()}
    output(i){this.handlers.output({timestamp:i,close:()=>closed.push(i)})}
  }
  const original=globalThis.VideoDecoder,encoded=globalThis.EncodedVideoChunk
  t.after(()=>{
    if(original)globalThis.VideoDecoder=original
    else delete globalThis.VideoDecoder
    if(encoded)globalThis.EncodedVideoChunk=encoded
    else delete globalThis.EncodedVideoChunk
  })
  globalThis.VideoDecoder=Decoder
  globalThis.EncodedVideoChunk=class{constructor(args){Object.assign(this,args)}}
  const engine=new Exposures({},samples,new ArrayBuffer(42),(f,i)=>draws.push(i),()=>assert.fail('failed to decode'))
  engine.show(2)
  assert.deepEqual(pending.splice(0),[0,3,1,2,4,5])
  for(let i=0;i<6;i++)decoders[0].output(i)
  assert.deepEqual(draws,[2])
  engine.show(3);engine.show(3);engine.show(5)
  assert.deepEqual(draws,[2,3,5])
  engine.show(0)
  assert.equal(decoders[0].state,'closed')
  assert.deepEqual(closed,[0,1,2,3,4,5])
  decoders[0].output(0)
  assert.deepEqual(draws,[2,3,5])
  decoders[1].output(0)
  assert.deepEqual(draws,[2,3,5,0])
  engine.close()
  assert.equal(decoders[1].state,'closed')
  assert.equal(closed.length,8)
  assert.equal(engine.show(0),false)
})

test('cold pause waits for paint, an interrupted seek recovers on the film clock',async t=>{
  const decoders=[],busy=[],video={style:{},paused:true,currentTime:0}
  const canvas={hidden:true,dataset:{},getContext:()=>({drawImage(){}})}
  const row={clock:samples.map((_,i)=>[i*.1,i/24]),size:frame,stream}
  const before=new Map(['VideoDecoder','EncodedVideoChunk','fetch'].map(k=>[k,globalThis[k]]))
  t.after(()=>{for(const [key,value] of before){
    if(value===undefined)delete globalThis[key]
    else globalThis[key]=value
  }})
  globalThis.VideoDecoder=class{
    static async isConfigSupported(){return {supported:true}}
    constructor(options){this.handlers=options;decoders.push(this)}
    configure(){this.state='configured'}
    close(){this.state='closed'}
    get decodeQueueSize(){return 0}
    decode(){}
    flush(){return Promise.resolve()}
    emit(timestamp){
      this.handlers.output({timestamp,displayWidth:frame[0],displayHeight:frame[1],close(){}})
    }
  }
  globalThis.EncodedVideoChunk=class{}
  globalThis.fetch=async()=>({ok:true,arrayBuffer:async()=>new ArrayBuffer(stream.bytes)})
  const controller=exactFrames(row,'local',canvas,video,on=>busy.push(on))
  await new Promise(resolve=>setImmediate(resolve))
  assert.equal(controller.show(3,true),true)
  decoders[0].emit(2)
  assert.equal(canvas.hidden,true)
  assert.deepEqual(busy,[true])
  decoders[0].emit(3)
  assert.equal(canvas.dataset.exposure,'3')
  assert.deepEqual(busy,[true,false])
  controller.show(3,true)
  assert.deepEqual(busy,[true,false])
  controller.show(5,true)
  decoders[0].handlers.error()
  assert.equal(video.currentTime,5/24)
  assert.equal(video.style.visibility,'')
  assert.equal(canvas.hidden,true)
  assert.deepEqual(busy,[true,false,true,false])
  controller.stop()
})

