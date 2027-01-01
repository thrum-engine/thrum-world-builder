// Where the page's own code puts a character's face for a list of poses, without a browser. For measuring it against photographs.
//   node web/lab/expressions/poses.mjs <id> <poses.json> <out.bin>
// poses.json: [{moods: {Smile: 1}, set: {BrowDown: .4}, raw: [383 numbers], to: [x, y, z], plain: true}]. raw: Google's own face numbers less those at rest,
// as `film_reader` gives them for a picture of a film. The eyes look at `to`, in the resting body. plain: Google's numbers alone, without what this person's
// pictures add.
// out.bin: for each pose the places of all moving vertices (space.face, in its order), jaw bone included, head bone left out, as float32.

import fs from 'node:fs'
import {bench} from './check.mjs'

const [id,list,out]=process.argv.slice(2),b=await bench(id),poses=JSON.parse(fs.readFileSync(list)),{face}=b,F=face.space.face,all=new Float32Array(3*F.length*poses.length)
const middle=face.eyes.reduce((s,e)=>s.map((v,i)=>v+e.centre[i]/2),[0,0,0])
poses.forEach((q,n)=>{
  const d=(q.to??[middle[0],middle[1],9]).map((v,i)=>v-middle[i]),l=Math.hypot(...d)
  for(const k in b.stage.weights)delete b.stage.weights[k]
  Object.assign(b.stage.weights,q.set)
  face.corrected=!q.plain&&!!face.own.relief
  const film=b.part.raw('film');q.raw?film.set(b.part.pick(q.raw)):film.fill(0)
  b.pose({moods:q.moods??{},p:Math.asin(d[1]/l),y:Math.atan2(d[0],d[2]),shut:q.shut??0})
  const R=face.u.jawTurn.value.elements,m=face.u.jawMove.value
  F.forEach((v,i)=>{
    const [x,y,z]=b.at(v),w=face.rest[4*v+3],o=3*(n*F.length+i)
    all[o]=(1-w)*x+w*(R[0]*x+R[3]*y+R[6]*z+m.x);all[o+1]=(1-w)*y+w*(R[1]*x+R[4]*y+R[7]*z+m.y);all[o+2]=(1-w)*z+w*(R[2]*x+R[5]*y+R[8]*z+m.z)
  })
})
fs.writeFileSync(out,Buffer.from(all.buffer))
