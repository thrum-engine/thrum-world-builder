// Lays the loose hairs away from the page's own thread.
import {work} from './stray_lay.js'

onmessage=({data})=>{
  try{const o=work(data);postMessage(o,[o.keep.buffer,o.book.buffer,o.points.buffer])}catch(e){postMessage({error:String(e?.message??e)})}
}
