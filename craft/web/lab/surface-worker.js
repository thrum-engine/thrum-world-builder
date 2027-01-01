// Prepares the search tree and the neighbour tables away from the page's own thread. About a quarter of a second of work.
import {Surface} from './surface.js'

onmessage=({data})=>{
  const s=new Surface(data)
  s.shapes=data.shapes
  const out=s.prepare()
  postMessage(out,Object.values(out).filter(ArrayBuffer.isView).map(a=>a.buffer))
}
