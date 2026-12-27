// Compare the branches the renderer can actually submit against its floor.
// Decode the matrices and packed instances independently of the placement
// fitter. Exterior surrounds, grass and the water surface are out of scope.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {Matrix4,Vector3 as Point} from 'three'
import {arrays} from './root-clearance.mjs'
import {json,fileHash} from '../files.mjs'
import {retainedScene} from '../lens.mjs'
import {floorAt} from '../reach.mjs'
import {loadPage} from '../read.mjs'

export function audit(dir,products=resolve(dir,'../..','products'),scope='washed',capture){
  assert(['washed','all','cones'].includes(scope))
  const cone=scope==='cones'
  const {source}=json(join(dir,'projection.json'))
  const nav=json(join(dir,'walk.json')),file=join(dir,'floor.f32')
  assert.equal(fileHash(file),nav.sha256)
  const raw=readFileSync(file),grid=new Float32Array(raw.buffer,raw.byteOffset,raw.byteLength/4)
  const [l,t,r,b]=nav.bounds
  const game=capture?retainedScene(resolve(products,'..'),capture,json(join(capture,'receipt.json')),source.id):null
  if(game)assert.equal(resolve(game.exhibit),resolve(dir),'Choose the same projection as the capture')
  const scene=game?.scene??json(join(dir,'probe.json'))
  const plants=readFileSync(join(game?.folder??dir,'plants.bin'))
  const area=join(products,source.area),{layout,stream}=json(join(area,'manifest.json'))
  const ids=new Map(),origins=new Map()
  const key=(asset,x,z)=>[asset,x.toFixed(4),z.toFixed(4)].join('/')
  for(const p of Object.values(layout.index)){
    if(p.x>=r||p.z>=b||p.x+p.w<=l||p.z+p.h<=t)continue
    for(const q of loadPage(area,p).records(stream.names)){
      if(q.x<l||q.z<t||q.x>=r||q.z>=b||scope==='washed'&&!q.id.startsWith('strand/'))continue
      if(cone?q.asset!=='litter-0':!/^litter-[134]$/.test(q.asset))continue
      ids.set(q.key,q.id)
      const location=key(q.asset,q.x,q.z)
      assert(!origins.has(location),'Two deposits share a pivot')
      origins.set(location,q.id)
    }
  }
  const pt=new Point(),loaded=new Map()
  const rows=[0,1].map(()=>({seen:new Set(),rigid:0,vertices:0,buried:0,floating:0,half:0,deepest:0,high:0}))
  const flags=[]
  function check(name,matrix,id,rigid){
    if(!id)return
    const lod=Number(name.split('-')[3]),row=rows[lod]
    assert(!row.seen.has(id))
    row.seen.add(id)
    row.rigid+=Number(rigid)
    if(!loaded.has(name))loaded.set(name,arrays(join(game?.source??join(dir,'source'),name+'.glb'))[0])
    const v=loaded.get(name)
    let low=Infinity,high=-Infinity
    for(let i=0;i<v.length;i+=3){low=Math.min(low,v[i]);high=Math.max(high,v[i])}
    const centre=(low+high)*.5
    let a=Infinity,b=Infinity
    for(let i=0;i<v.length;i+=3){
      pt.fromArray(v,i).applyMatrix4(matrix)
      const gap=pt.y-floorAt(nav,grid,pt.x,pt.z)
      if(v[i]<centre)a=Math.min(a,gap)
      else b=Math.min(b,gap)
      row.vertices++
    }
    const min=Math.min(a,b),max=Math.max(a,b)
    row.deepest=Math.min(min,row.deepest)
    row.high=Math.max(max,row.high)
    row.buried+=Number(min<-.025)
    row.floating+=Number(min>.003)
    row.half+=Number(max>.020)
    if(min<-.025||min>.003||max>.020)flags.push({lod,id,min,max})
  }
  for(const d of scene.draws){
    const type=(cone?/^mesh-(litter-0)-[01]-cone$/:/^mesh-(litter-[134])-[01]-bark$/).exec(d.mesh)
    if(!type)continue
    if(d.matrix){
      const matrix=new Matrix4().fromArray(d.matrix.flat().map(Math.fround))
      pt.setFromMatrixPosition(matrix)
      const id=origins.get(key(type[1],pt.x,pt.z))
      check(d.mesh,matrix,id,true)
      for(const [name] of d.alternatives?.levels??[])check(name,matrix,id,true)
    }else if(d.bank){
      const [start,count]=d.bank
      for(let i=start;i<start+count;i++){
        const a=i*28,id=ids.get(plants.readBigUInt64LE(a).toString())
        if(!id)continue
        const matrix=new Matrix4().makeRotationY(-plants.readFloatLE(a+24)*Math.PI/180)
        matrix.scale(pt.setScalar(plants.readFloatLE(a+20)))
        matrix.setPosition(...[8,12,16].map(k=>plants.readFloatLE(a+k)))
        check(d.mesh,matrix,id,false)
      }
    }
  }
  const levels=rows.map(({seen,...stats})=>({count:seen.size,missing:ids.size-seen.size,...stats}))
  return {scope,profile:game?'retained':'full',expected:ids.size,levels,flags}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const {flags,...stats}=audit(process.argv[2],process.argv[4],process.argv[3],process.argv[5])
  console.log(JSON.stringify({...stats,flags:flags.length,examples:flags.slice(0,8)}))
  if(stats.levels.some(q=>q.missing&&!process.argv[5]||q.floating||q.buried))process.exitCode=1
}

