// Independent of the seating solver. Read the actual projected GLBs,
// rigid transforms and packed placements. Test open edge segments in
// both directions. The card envelope includes its transparent margins.
import {join,resolve,dirname} from 'node:path'
import {fileURLToPath} from 'node:url'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {Box3,Vector3 as V,Matrix4,Ray} from 'three'
import {arrays} from './root-clearance.mjs'
import {pebbleChart,pebble,grainSite} from '../clast.mjs'
import {json,fileHash,sha} from '../files.mjs'
import {placement} from '../solid-view.mjs'
import {instanceKey} from '../probe.mjs'

const length=.24,cell=x=>Math.floor(x/length)
const ray=new Ray(),hit=new V(),offset=new V()
function edges(a,b){
  for(let i=0;i<3;i++){
    const start=a.points[i]
    offset.subVectors(a.points[(i+1)%3],start)
    const span=offset.length()
    if(span<1e-6)continue
    ray.set(start,offset.multiplyScalar(1/span))
    if(!ray.intersectTriangle(...b.points,false,hit))continue
    const distance=hit.distanceTo(start)
    if(distance>1e-6&&distance<span-1e-6)return true
  }
  return false
}
function cuts(a,b){
  if(!a.box.intersectsBox(b.box))return false
  if(a.id===b.id&&a.points.some(q=>b.points.includes(q)))return false
  return edges(a,b)||edges(b,a)
}
function buckets(box,fn){
  for(let x=cell(box.min.x);x<=cell(box.max.x);x++)
    for(let z=cell(box.min.z);z<=cell(box.max.z);z++)fn(x+','+z)
}

export function drapeCheck(dir){
  const report=json(join(dir,'projection.json'))
  for(const name of ['probe.json','plants.bin'])assert.equal(fileHash(join(dir,name)),report.receipts[name])
  const {draws}=json(join(dir,'probe.json')),bank=readFileSync(join(dir,'plants.bin'))
  const tally={blades:0,stems:0,woodDrawInstances:0,candidates:0,bladePairs:0,againstWood:0}
  const meta=report.receipts['drifts.json']
  const paired=new Map()
  let lookup
  if(meta){
    assert.equal(fileHash(join(dir,'drifts.json')),meta)
    lookup=json(join(dir,'drifts.json'))
    tally.stalkPairs=0
    for(const {id,key} of lookup.records)assert.equal(key,instanceKey(id))
  }
  const grid=new Map(),meshes=new Map(),examples=[],byLevel={}
  const get=mesh=>{
    assert(/^[a-z0-9-]+$/.test(mesh))
    if(!meshes.has(mesh)){
      const [v,idx]=arrays(join(dir,'source',mesh+'.glb'))
      const local=new Box3().setFromArray(v)
      meshes.set(mesh,{v,idx,local})
    }
    return meshes.get(mesh)
  }
  function triangles(shape,id,matrix,visit){
    const {v,idx}=shape,points=[]
    for(let i=0;i<v.length;i+=3)points.push(new V().fromArray(v,i).applyMatrix4(matrix))
    for(let i=0;i<idx.length;i+=3){
      const q=[points[idx[i]],points[idx[i+1]],points[idx[i+2]]]
      visit({points:q,id,triangle:i/3,box:new Box3().setFromPoints(q)})
    }
  }
  function note(a,b){
    if(examples.length<5)examples.push({pair:[a.id,b.id],triangle:[a.triangle,b.triangle],at:hit.toArray()})
  }
  for(const d of draws){
    if(!d.mesh.startsWith('drift-'))continue
    const blade=d.mesh.includes('-leaf-')
    const ranges=lookup?.batches[d.mesh]
    let part=0
    if(lookup)assert.equal(ranges.at(-1)[0],get(d.mesh).idx.length/3)
    triangles(get(d.mesh),d.mesh,placement(d),a=>{
      if(ranges){
        while(a.triangle>=ranges[part][0])part++
        const [end,slot]=ranges[part]
        const row=lookup.records[slot]
        assert(row&&end>a.triangle)
        a.key=row.key
        const seen=paired.get(row.key)??0
        paired.set(row.key,seen|(blade?1:2))
      }
      a.blade=blade
      if(blade)tally.blades++
      else tally.stems++
      const seen=new Set()
      buckets(a.box,key=>{
        if(!grid.has(key))grid.set(key,[])
        const list=grid.get(key)
        // The stalk is intentionally joined to its blade. Check
        // neighbouring blades separately, including across batches.
        if(blade||lookup)for(const b of list){
          if(!lookup&&!b.blade||seen.has(b)||a.key&&a.key===b.key)continue
          seen.add(b)
          if(cuts(a,b)){
            if(a.blade&&b.blade)tally.bladePairs++
            else tally.stalkPairs++
            note(a,b)
          }
        }
        list.push(a)
      })
    })
  }
  const mineral={gravel:0,rocks:0,againstGravel:0,againstRocks:0}
  const hitCards=new Set()
  function test(id,pose,shape=get(id),kind='againstWood'){
    if(kind==='againstWood')tally.woodDrawInstances++
    else if(kind==='againstRocks')mineral.rocks++
    const box=shape.local.clone().applyMatrix4(pose),leaves=new Set()
    buckets(box,key=>{
      for(const q of grid.get(key)??[])if(q.box.intersectsBox(box))leaves.add(q)
    })
    if(!leaves.size)return
    tally.candidates++
    triangles(shape,id,pose,b=>{
      for(const a of leaves){
        if(!cuts(a,b))continue
        if(kind==='againstWood')tally.againstWood++
        else mineral[kind]++
        if(a.key)hitCards.add(a.key)
        byLevel[id]=(byLevel[id]??0)+1
        note(a,b)
      }
    })
  }
  for(const d of draws){
    if(!/^mesh-(?:litter-[0134]-|rock-)/.test(d.mesh))continue
    const wood=(id,matrix)=>test(id,matrix,get(id),id.startsWith('mesh-rock-')?'againstRocks':'againstWood')
    if(d.bank){
      const [k,n]=d.bank
      assert(28*(k+n)<=bank.length)
      for(let j=k;j<k+n;j++){
        const f=i=>bank.readFloatLE(j*28+8+4*i)
        const m=new Matrix4().makeRotationY(-f(4)*Math.PI/180)
        wood(d.mesh,m.scale(new V().setScalar(f(3))).setPosition(f(0),f(1),f(2)))
      }
    }else{
      const m=placement(d)
      wood(d.mesh,m)
      for(const [alt] of d.alternatives?.levels??[])wood(alt,m)
    }
  }
  if(report.stats.scatter?.version){
    const folder=join(dirname(dirname(dir)),'scatter',report.stats.scatter.version)
    const {layer}=json(join(folder,'product.json')),chart=pebbleChart()
    const pose=new Matrix4()
    for(const page of layer.pages){
      if(!page.counts[0])continue
      const data=readFileSync(join(folder,page.hash+'.bin'))
      assert.equal(sha(data),page.hash)
      for(let i=0;i<page.counts[0];i++){
        const site=grainSite(data,i)
        mineral.gravel++
        const at=new V(...site.root),zone=new Box3(at,at).clone().expandByScalar(site.radius*4)
        let candidate=false
        buckets(zone,key=>{if(grid.has(key))candidate=true})
        if(!candidate)continue
        const {p:v,faces:idx}=pebble(chart,site)
        const local=new Box3().setFromArray(v)
        test('gravel',pose,{v,idx,local},'againstGravel')
        test('gravel-low',pose,{v,idx:chart.coarse,local},'againstGravel')
      }
    }
  }
  if(lookup){
    tally.leavesAgainstProps=hitCards.size
    assert([...paired.values()].every(s=>s===3),'Missing blade or petiole')
    assert.equal(paired.size,lookup.records.length)
    assert.equal(paired.size,report.stats.leafFall.leaves)
    tally.identified=paired.size
  }
  assert.equal(tally.blades+tally.stems,report.stats.leafFall.triangles)
  return {dir,...tally,...mineral,byLevel,examples}
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  assert(process.argv.length>=3,'Provide one or more Thrum exhibit directories')
  for(const dir of process.argv.slice(2))console.log(JSON.stringify(drapeCheck(dir)))
}
