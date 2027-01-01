// The audio clock picks a pose. Draw that exposure on the same animation
// tick. An independently playing <video> can advance while WebGL is busy.
// Keep a small window of decoder outputs, never a bitmap of the whole clip.
// The ordinary media element remains available on browsers without WebCodecs.

export function configuration(stream,size,length){
  const {samples,header,bytes}=stream
  if(!/^(?:[0-9a-f]{2}){7,}$/.test(header)||!header.startsWith('01')||
     !Array.isArray(samples)||samples.length!==length||!Number.isSafeInteger(bytes))return null
  const seen=new Set()
  let end=0
  for(const sample of samples){
    if(!Array.isArray(sample)||sample.length!==4||!sample.every(Number.isSafeInteger))return null
    const [frame,pos,n,key]=sample
    if(frame<0||frame>=length||seen.has(frame)||pos<end||n<=0||pos+n>bytes||(key!==0&&key!==1))return null
    seen.add(frame)
    end=pos+n
  }
  if(samples[0]?.[0]!==0||!samples[0][3])return null
  return {codec:'avc1.'+header.slice(2,8),codedWidth:size[0],codedHeight:size[1],
    description:Uint8Array.from(header.match(/../g),x=>parseInt(x,16)),optimizeForLatency:true}
}

// Packets can arrive in a different order than their presentation times.
// Their integer timestamps label exposures, independent of the voice clock.
export class Exposures{
  constructor(config,samples,buffer,paint,fail){
    Object.assign(this,{config,samples,buffer,paint,fail})
    this.cache=new Map()
    this.wanted=0
    this.latest=-1
    this.painted=-1
  }
  clear(){
    if(this.decoder?.state==='configured')this.decoder.close()
    this.decoder=null
    for(const frame of this.cache.values())frame.close()
    this.cache.clear()
  }
  close(){
    this.clear()
    this.buffer=null
  }
  error(){
    if(this.buffer){this.close();this.fail()}
  }
  start(){
    this.clear()
    this.latest=-1
    this.painted=-1
    let at=0
    for(let i=0;i<this.samples.length;i++){
      const [index,,,key]=this.samples[i]
      if(key&&index<=this.wanted)at=i
    }
    const decoder=this.decoder=new VideoDecoder({
      error:()=>{if(this.decoder===decoder)this.error()},
      output:frame=>{
        if(this.decoder!==decoder){frame.close();return}
        const i=frame.timestamp
        this.latest=i
        if(i<this.wanted-1){frame.close();return}
        this.cache.set(i,frame)
        if(this.wanted===i)this.present(i)
      }
    })
    this.cursor=at
    this.finished=false
    decoder.configure(this.config)
    decoder.ondequeue=()=>{if(this.decoder===decoder)this.read()}
  }
  read(){
    const decoder=this.decoder
    if(!decoder||this.finished)return
    try{
      // Leave space for B pictures on either side of the current instant.
      const end=Math.min(this.samples.length,this.wanted+12)
      while(this.cursor<end&&decoder.decodeQueueSize<8){
        const [timestamp,pos,bytes,key]=this.samples[this.cursor++]
        decoder.decode(new EncodedVideoChunk({timestamp,type:key?'key':'delta',
          data:new Uint8Array(this.buffer,pos,bytes)}))
      }
      if(this.cursor===this.samples.length){
        this.finished=true
        decoder.flush().catch(()=>{if(this.decoder===decoder)this.error()})
      }
    }catch{this.error()}
  }
  present(i){
    if(this.painted===i)return
    try{
      this.paint(this.cache.get(i),i)
      this.painted=i
    }catch{this.error()}
  }
  show(i){
    if(!this.buffer)return false
    this.wanted=i
    if(!this.decoder||i<=this.latest&&!this.cache.has(i))this.start()
    for(const [index,f] of this.cache){
      if(index<i-1){f.close();this.cache.delete(index)}
    }
    if(this.cache.has(i))this.present(i)
    this.read()
    return !!this.buffer
  }
}

export function exactFrames(row,url,canvas,video,pending=()=>{}){
  if(!row.stream||!row.size||!globalThis.VideoDecoder||!globalThis.EncodedVideoChunk)return
  const config=configuration(row.stream,row.size,row.clock.length)
  if(!config)return
  let engine,desired=0,waiting=false
  const abort=new AbortController()
  function wait(on){
    if(waiting!==on)pending(waiting=on)
  }
  function stop(){
    if(abort.signal.aborted)return
    abort.abort()
    engine?.close()
    engine=null
    canvas.hidden=true
    delete canvas.dataset.exposure
    video.style.visibility=''
    wait(false)
  }
  // Recover a held scrub too. There is no running clock to drive
  // the ordinary movie after a paused decoder fails.
  function failed(){
    if(abort.signal.aborted)return
    const held=waiting
    stop()
    if(held)video.currentTime=row.clock[desired][1]
  }
  function paint(frame,i){
    if(frame.displayWidth!==row.size[0]||frame.displayHeight!==row.size[1])throw Error('Different camera size')
    if(canvas.width!==frame.displayWidth||canvas.height!==frame.displayHeight){
      canvas.width=frame.displayWidth;canvas.height=frame.displayHeight
    }
    canvas.getContext('2d',{alpha:false}).drawImage(frame,0,0)
    canvas.dataset.exposure=String(i)
    canvas.hidden=false
    video.style.visibility='hidden'
    if(!video.paused)video.pause()
    wait(false)
  }
  async function open(){
    if(!(await VideoDecoder.isConfigSupported(config)).supported||abort.signal.aborted)return
    const response=await fetch(url,{signal:abort.signal})
    if(!response.ok)return
    const bytes=await response.arrayBuffer()
    if(bytes.byteLength!==row.stream.bytes||abort.signal.aborted)return
    engine=new Exposures(config,row.stream.samples,bytes,paint,failed)
    engine.show(desired)
  }
  open().catch(failed)
  return {stop,show(i,hold=false){
    desired=i
    // show() queues decoding. A cold seek is not ready until the
    // requested timestamp has actually reached the canvas.
    try{
      if(!engine?.show(i))return false
      wait(hold&&(canvas.hidden||canvas.dataset.exposure!==String(i)))
      return true
    }catch{failed();return false}
  }}
}
