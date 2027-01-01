// Flesh beside the page, so that its solver never holds up the picture.
import {Play} from './play.js'

let play=null,done=0,ms=0,back=null,load=null
const fault=e=>postMessage({kind:'fault',text:e.message??String(e)})
// An answer goes out once no frame is waiting any more. A test that runs the clock by hand sends hundreds at once and needs only the last.
const idle=new MessageChannel()
idle.port1.onmessage=()=>{
  try{
    const t=performance.now(),r=play.tell(back),pass=[r.out.buffer]
    if(load)pass.push(load.buffer)
    postMessage({kind:'frame',...r,load,done,ms:(ms+performance.now()-t)/done},pass)
    done=ms=0;back=load=null
  }catch(e){fault(e)}
}
self.onmessage=async({data:m})=>{
  try{
    if(m.kind==='open'){play=await Play.open(m);postMessage({kind:'open',still:play.still})}
    else if(m.kind==='set')play.set(m)
    else if(m.kind==='frame'){
      const t=performance.now()
      play.frame(m)
      if(m.back)back=m.back
      if(m.load)load=m.load
      ms+=performance.now()-t
      if(!done++)idle.port2.postMessage(0)
    }
  }catch(e){fault(e)}
}
