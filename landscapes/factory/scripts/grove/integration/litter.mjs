// Inspect the portable, quantised placement stream across every page of
// the game, including the neighbours under overhanging ends. This is the
// source projection. Use strandline.mjs to check retained Thrum draws.
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {Vector3,Matrix4,Euler} from 'three'
import {json} from '../files.mjs'
import {library,terrainAccess} from '../read.mjs'
import assert from 'node:assert/strict'

export function inspectLitter(products,id,build){
  const doc=build??json(join(products,id+'.json'))
  assert.equal(doc.id,id)
  const {world,layout,stream}=json(join(products,doc.site,'scene.json'))
  const models=library(join(products,doc.kit),'library')
  const {page,height}=terrainAccess(join(products,doc.area),world,layout)
  const pt=new Vector3(),s=new Vector3(),matrix=new Matrix4()
  const summary=[0,1].map(()=>({count:0,vertices:0,worstSink:0,worstLift:0,floating:0,buried:0,overhang:0,hidden:0}))
  const flags=[]
  const ends=new Map()
  for(const name of Object.keys(layout.index)){
    const cell=page(name),{x,z,w,h}=layout.index[name]
    const terrain=(u,v)=>u>=x&&u<=x+w&&v>=z&&v<=z+h?cell.sample(u,v):height(u,v)
    for(const p of cell.records(stream.names)){
      if(!/^litter-[134]$/.test(p.asset))continue
      matrix.makeRotationFromEuler(new Euler(p.tilt[0],p.yaw,p.tilt[1],'ZXY')).scale(s.fromArray(p.scale)).setPosition(p.x,p.y,p.z)
      for(const [tier,sample] of summary.entries()){
        const mesh=p.asset+'-'+tier
        const part=models[mesh].parts.find(p=>p.material==='bark')
        const v=part.attributes.POSITION
        if(!ends.has(mesh)){
          let min=Infinity,max=-Infinity
          for(let i=0;i<v.length;i+=3){min=Math.min(min,v[i]);max=Math.max(max,v[i])}
          ends.set(mesh,(min+max)*.5)
        }
        const mid=ends.get(mesh)
        let a=Infinity,b=Infinity,top=-Infinity
        for(let i=0;i<v.length;i+=3){
          pt.fromArray(v,i).applyMatrix4(matrix)
          const gap=pt.y-terrain(pt.x,pt.z)
          if(v[i]<mid)a=Math.min(a,gap)
          else b=Math.min(b,gap)
          top=Math.max(top,gap)
        }
        const min=Math.min(a,b),high=Math.max(a,b)
        assert(Number.isFinite(top+min+high))
        sample.count++
        sample.vertices+=v.length/3
        sample.worstSink=Math.min(sample.worstSink,min)
        sample.worstLift=Math.max(sample.worstLift,min)
        sample.floating+=Number(min>.003)
        sample.buried+=Number(min<-.025)
        sample.overhang+=Number(high>.02)
        sample.hidden+=Number(top<0)
        if(min>.003||min<-.025||top<0)flags.push({tier,id:p.id,asset:p.asset,min,high,top,x:p.x,z:p.z})
      }
    }
  }
  flags.sort((a,b)=>Math.max(b.min,-b.min-.022)-Math.max(a.min,-a.min-.022))
  return {source:doc,pages:Object.keys(layout.index).length,summary,flags:flags.length,examples:flags.slice(0,12)}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const result=inspectLitter(process.argv[2],process.argv[3])
  console.log(JSON.stringify(result))
  if(result.flags)process.exitCode=1
}

