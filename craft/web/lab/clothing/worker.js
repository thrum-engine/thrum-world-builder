// Clothes beside the page, so that a slow frame here never holds up the picture.
import {Play} from './play.js'

let play=null
const spare=[]
self.onmessage=async({data:m})=>{
  try{
    if(m.kind==='open'){play=await Play.open(m);postMessage({kind:'open'})}
    else if(m.kind==='tell')postMessage({kind:'tell',told:play.tell()})
    else if(m.kind==='frame'){
      if(m.back)spare.push(m.back)
      const out=play.frame(m,spare.pop()),pass=[out.at.buffer,out.face.buffer]
      if(out.load)pass.push(out.load.buffer)
      if(out.crease)pass.push(out.crease.buffer)
      if(out.hems)pass.push(out.hems.buffer)
      if(out.dents)pass.push(out.dents.buffer)
      if(out.veil)pass.push(out.veil.buffer)
      if(m.moved){out.moved=m.moved;pass.push(m.moved.buffer)}
      postMessage({kind:'frame',...out},pass)
    }
  }catch(e){postMessage({kind:'fault',text:e.message??String(e)})}
}
