// The softbody study's flesh without a browser, for tests of both together.
import {readFileSync} from 'node:fs'
import {Solver,readBones,unpack} from '../softbody/solver.js'

const at=f=>new URL('../../public/lab/softbody/'+f,import.meta.url),json=f=>JSON.parse(readFileSync(at(f)))
const slice=u=>{const b=readFileSync(u);return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength)}

export async function openFlesh(id){
  const about=json(id+'/flesh.json'),links=unpack(json('body.json'),slice(at('body.bin'))),tables=unpack(about,slice(at(id+'/flesh.bin')))
  tables.parent=Int32Array.from(about.parent)
  if(about.shape_unit)tables.shape_unit=about.shape_unit
  const solver=await Solver.make(slice(new URL('../softbody/flesh.wasm',import.meta.url)),tables,links)
  return {
    solver,point:solver.point,
    // `load`: pascals as a world vector for each of the cloth's skin points, `at`: which body points those are.
    step(joints,dt,load,at){
      if(load)for(let i=0;i<at.length;i++){const k=4*at[i];solver.load[k]=load[4*i];solver.load[k+1]=load[4*i+1];solver.load[k+2]=load[4*i+2]}
      readBones(joints,about,solver)
      solver.pose();solver.live(dt);solver.finish()
      return solver.point
    }
  }
}
