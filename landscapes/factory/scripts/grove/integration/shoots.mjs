// A shrub can be well planted as a whole with a single cane hanging free.
// Recover each shoot independently from the delivered GLB before checking
// the oriented end rings against the actual triangle floor of this game.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {Matrix4,Vector3 as Point} from 'three'
import {arrays} from './root-clearance.mjs'
import {json,fileHash} from '../files.mjs'
import {retainedScene} from '../lens.mjs'
import {footEdges,rimHeight} from '../grounding.mjs'
import {floorAt} from '../reach.mjs'

// Recover continuous shoots from finished triangle indices. Equal positions
// connect the two sides of a UV seam and the rim of a flat end cap.
export function stems(vertices,indices){
  const n=vertices.length/3,parents=Uint32Array.from({length:n},(_,i)=>i),byPoint=new Map()
  function parent(i){
    while(parents[i]!==i){parents[i]=parents[parents[i]];i=parents[i]}
    return i
  }
  for(const i of indices){
    const key=[vertices[3*i],vertices[3*i+1],vertices[3*i+2]].join('/')
    if(byPoint.has(key))parents[parent(i)]=parent(byPoint.get(key))
    else byPoint.set(key,i)
  }
  for(let i=0;i<indices.length;i+=3){
    const a=parent(indices[i])
    parents[parent(indices[i+1])]=a
    parents[parent(indices[i+2])]=a
  }
  const axes=new Map()
  for(const i of byPoint.values()){
    const k=parent(i)
    if(!axes.has(k))axes.set(k,[])
    axes.get(k).push([vertices[3*i],vertices[3*i+1],vertices[3*i+2]])
  }
  return [...axes.values()]
}

export function shoots(dir,capture,kind='salal'){
  const trunk=kind==='trunks'
  assert(trunk||kind==='salal','Choose trunks or salal')
  const {source}=json(join(dir,'projection.json'))
  const nav=json(join(dir,'walk.json')),file=join(dir,'floor.f32')
  assert.equal(fileHash(file),nav.sha256)
  const raw=readFileSync(file),grid=new Float32Array(raw.buffer,raw.byteOffset,raw.byteLength/4)
  const height=(x,z)=>floorAt(nav,grid,x,z)
  const [l,t,r,b]=nav.bounds
  const game=capture?retainedScene(resolve(dir,'../..'),capture,json(join(capture,'receipt.json')),source.id):null
  if(game)assert.equal(resolve(game.exhibit),resolve(dir),'Choose the same projection as the capture')
  const scene=game?.scene??json(join(dir,'probe.json')),plants=readFileSync(join(game?.folder??dir,'plants.bin'))
  const pt=new Point(),loaded=new Map(),rows=[],flags=[]
  for(const d of scene.draws){
    const type=trunk?/^mesh-(?:fir|parasol)-(\d+)-(\d+)-(?:bark|stipe)$/.exec(d.mesh):
      /^mesh-salal-(\d+)-(\d+)-(?:cane|blade)$/.exec(d.mesh)
    if(!type)continue
    assert(d.bank)
    const lod=Number(type[2])
    if(!loaded.has(d.mesh)){
      const mesh=arrays(join(game?.source??join(dir,'source'),d.mesh+'.glb'))
      const rings=trunk?[footEdges(...mesh)]:stems(...mesh).map(axis=>axis.filter(v=>v[1]<-.025)).filter(a=>a.length)
      if(!trunk)assert(rings.length>1&&rings.every(a=>a.length>=3),'Expected the rooted ends of separate shoots')
      loaded.set(d.mesh,rings)
    }
    const row=rows[lod]??={lod,plants:0,tests:0,floating:0,exposed:0,highest:-Infinity,open:-Infinity}
    const [start,count]=d.bank
    for(let i=start;i<start+count;i++){
      const a=i*28,key=plants.readBigUInt64LE(a).toString()
      const matrix=new Matrix4().makeRotationY(-plants.readFloatLE(a+24)*Math.PI/180)
      matrix.scale(pt.setScalar(plants.readFloatLE(a+20)))
      const pivot=[8,12,16].map(k=>plants.readFloatLE(a+k))
      if(pivot[0]<l||pivot[2]<t||pivot[0]>=r||pivot[2]>=b)continue
      matrix.setPosition(...pivot)
      row.plants++
      for(const ring of loaded.get(d.mesh)){
        let low=Infinity,high=-Infinity,at
        if(trunk){
          const q=rimHeight(ring,matrix,nav,height)
          low=q.low;high=q.high;at=q.at
          row.samples=(row.samples??0)+q.tests
        }else for(const v of ring){
          pt.fromArray(v).applyMatrix4(matrix)
          const gap=pt.y-floorAt(nav,grid,pt.x,pt.z)
          low=Math.min(low,gap);high=Math.max(high,gap)
        }
        row.tests++;row.highest=Math.max(row.highest,low);row.open=Math.max(row.open,high)
        row.floating+=Number(low>.003);row.exposed+=Number(high>.003)
        if(high>.003)flags.push({lod,key,mesh:d.mesh,pivot,low,high,at})
      }
    }
  }
  assert(rows.some(q=>q.tests),'No '+kind+' stems found')
  return {profile:game?'retained':'full',rows,flags:flags.sort((a,b)=>trunk?b.high-a.high:b.low-a.low)}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const {flags,...stats}=shoots(...process.argv.slice(2))
  console.log(JSON.stringify({...stats,flags:flags.length,examples:flags.slice(0,8)}))
  if(flags.length)process.exitCode=1
}

