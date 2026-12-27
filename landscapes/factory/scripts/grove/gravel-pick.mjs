// Follow a recorded sightline back to the exact streamed page and row.
// Use the template included in the recording. Only cells reported
// resident by the host were available to draw in that frame.
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {Vector3,Triangle} from 'three'
import assert from 'node:assert/strict'
import {sha} from './files.mjs'
import {grainSite,pebble} from './clast.mjs'
import {triangles} from './lens.mjs'

const round=x=>+x.toFixed(5)

function* records({folder,layer:{pages},cells}){
  const active=new Set(cells.map(q=>q.join('/')))
  for(const page of pages){
    const {counts,i,j,hash}=page
    if(!counts[0]||!active.has(i+'/'+j))continue
    assert.match(hash,/^[a-f0-9]{64}$/)
    const b=readFileSync(join(folder,hash+'.bin'))
    assert(sha(b)===hash&&b.length===28*counts.reduce((x,y)=>x+y,0),'Corrupt gravel page')
    yield {b,hash,count:counts[0],i,j}
  }
}

// Include the other stones as occluders in close-up reviews. Bound work
// to the actual camera neighbourhood and combine it into one small BVH.
export function nearbyGravel(gravel,box,selected){
  const p=[],indices=[],point=new Vector3()
  for(const {b,hash,count} of records(gravel)){
    for(let row=0;row<count;row++){
      if(hash===selected?.hash&&row===selected.row)continue
      const record=grainSite(b,row)
      if(box.distanceToPoint(point.fromArray(record.root))>record.radius*4)continue
      const chip=pebble(gravel.layer.chart,record)
      const offset=p.length/3
      for(const i of chip.faces)indices.push(offset+i)
      p.push(...chip.p)
    }
  }
  return p.length?triangles(p,indices):null
}

export function gravelHits(gravel,rays,starts,best){
  const {chart,mineral}=gravel.layer
  const site=new Vector3(),point=new Vector3()
  for(const {b,hash,i,j,count} of records(gravel)){
    for(let row=0;row<count;row++){
      const record=grainSite(b,row)
      site.fromArray(record.root)
      const d=site.distanceTo(rays[0].origin)
      const radius=record.radius
      if(d>11.45||!rays.some(r=>r.distanceSqToPoint(site)<16*radius*radius))continue
      const {p,n,t,faces,scale,blend,swatch}=pebble(chart,record,d)
      if(!scale)continue
      const model=triangles(p,faces)
      for(const [k,ray] of rays.entries()){
        const limit=best[k]?.distance??512,face={}
        const distance=model.cast(ray,starts[k],limit,face)
        if(distance>=limit)continue
        ray.at(distance,point)
        const corners=faces.slice(face.index*3,face.index*3+3)
        const weights=Triangle.getBarycoord(point,...corners.map(i=>new Vector3().fromArray(p,i*3)),new Vector3())
        const uv=[0,1].map(a=>round(corners.reduce((s,j,k)=>s+weights.getComponent(k)*t[j*2+a],0)))
        const key='gravel-'+sha(Buffer.from(b.subarray(row*28,row*28+12))).slice(0,20)
        const raw=[p,faces,n]
        best[k]={key,mesh:'streamed-gravel',kind:'gravel',location:point.toArray().map(round),
          root:record.root,distance,scale,blend,swatch,uv,
          record:{page:[i,j],hash,row,mineral,site:record},
          probe:[face.index,point.toArray(),ray.direction.toArray()],raw}
      }
    }
  }
}
