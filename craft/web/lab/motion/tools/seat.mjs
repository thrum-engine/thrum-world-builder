// How many millimetres higher somebody who sits has to be held over the board for it to bear what a seat bears. The soft body says it (`sits` in web/lab/softbody/check.mjs):
// it presses her flesh onto the board of these clips and weighs what lies on it. mocap/seat.py asks before a chair's clips are published, and moves the board by the answer.
//   node web/lab/motion/tools/seat.mjs ciara-v8 [folder of the clips] [rows.json]
// prints {"share":…,"sunk":…,"where":…,"higher":…}, or null for a body without soft flesh or without a clip that sits
import {existsSync,readFileSync} from 'node:fs'

const [id,folder,list]=process.argv.slice(2),at=f=>new URL('../../../public/lab/'+f,import.meta.url),home=folder??at(`motion/${id}`).pathname
let said=null
if(existsSync(at(`softbody/${id}/flesh.json`))){
  const [{open,sits},{film}]=await Promise.all([import('../../softbody/check.mjs'),import('../../softbody/film.js')]),b=await open(id)
  const bytes=u=>{const q=readFileSync(u);return q.buffer.slice(q.byteOffset,q.byteOffset+q.length)}
  const rows=JSON.parse(readFileSync(list??`${home}/clips.json`)).filter(r=>r.seat)
  if(rows.length)said=sits(b,rows.map(r=>film(r,bytes(`${home}/${r.file}`),b.head)))
}
console.log(JSON.stringify(said))
