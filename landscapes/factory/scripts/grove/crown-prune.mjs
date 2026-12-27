// A second pass on already simplified crowns. Test the actual needle mask
// with all the neighbouring sprays in place. Keep every terminal shoot and
// every shoot still needed in a farther tier. No game camera is involved.
import assert from 'node:assert/strict'
import {project,fit} from './outline.mjs'
import {silhouette} from './shoot.mjs'

const dim=144,views=18,cells=dim*dim
function measure(model,images,count){
  const parts=model.parts().map(m=>({material:m.material,indices:m.i,
    attributes:{POSITION:m.p,TEXCOORD_0:m.uv}}))
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity]
  for(const {attributes:{POSITION:p}} of parts)for(let i=0;i<p.length;i++){
    const j=i%3
    lo[j]=Math.min(lo[j],p[i]);hi[j]=Math.max(hi[j],p[i])
  }
  const frame=fit([{bounds:[lo,hi]}])
  const coverage=new Uint32Array(views),depth=new Uint32Array(cells*views)
  const panels=Array.from({length:count},()=>[])
  const last=new Int32Array(cells)
  assert(images.get('fir')&&model.surfaces.fir.count===4*count,'Expected one mapped quad per shoot')
  for(let view=0;view<views;view++){
    const angle=[11+view*137.507764,Math.asin((view+.5)*2/views-1)*180/Math.PI]
    last.fill(-1)
    const layer={begin(){},hit(part,x,y,a){
      const k=(y>>1)*dim+(x>>1),i=view*cells+k
      if(part.material==='fir'){
        const id=a>>2
        if(last[k]===id)return
        last[k]=id
        panels[id].push(i)
      }
      if(!depth[i]++)coverage[view]++
    }}
    project(parts,images,frame,angle,dim,2,null,layer)
  }
  return {coverage,depth,panels}
}

// Each deletion makes its neighbours more important. Re-evaluate the
// cheapest remaining candidate against the actual number of layers left.
// The loss budget is in covered samples, globally and in each direction.
export function thinPanels({coverage,depth,panels},pinned){
  const samples=coverage.reduce((a,b)=>a+b,0)
  const removed=new Set(),queue=[],change=new Uint32Array(views),lost=new Uint32Array(views)
  let total=0
  function cost(row){
    let value=0
    change.fill(0)
    for(const i of row.pixels){
      const d=depth[i]
      if(d===1){
        value++
        change[Math.floor(i/cells)]++
      }else value+=.28/(d*d)
    }
    return value/Math.max(1,row.pixels.length)**.78
  }
  for(const [id,pixels] of panels.entries())if(!pinned.has(id)){
    const row={id,pixels}
    row.score=cost(row)
    queue.push(row)
  }
  const cmp=(a,b)=>a.score-b.score||a.id-b.id
  queue.sort(cmp)
  while(queue.length&&removed.size<panels.length*.14){
    const row=queue.shift(),score=cost(row)
    if(queue.length&&score>queue[0].score+1e-10){
      row.score=score
      let l=0,h=queue.length
      while(l<h){
        const m=(l+h)>>1
        if(cmp(queue[m],row)<0)l=m+1
        else h=m
      }
      queue.splice(l,0,row)
      continue
    }
    if(change.some((n,k)=>lost[k]+n>.007*coverage[k]))continue
    const n=change.reduce((a,b)=>a+b,0)
    if(total+n>.003*samples)continue
    total+=n
    for(const i of row.pixels)if(!--depth[i])lost[Math.floor(i/cells)]++
    removed.add(row.id)
  }
  return {removed,samples,total,worst:Math.max(...Array.from(lost,(v,i)=>v/(coverage[i]||1)))}
}

export function pruneCrown(graph,frames,models,images){
  const selection=silhouette(graph,frames)
  let required=new Set()
  for(const [level,set] of [[2,selection.far],[1,selection.medium]]){
    const model=models[level],m=model.surfaces.fir
    const shoots=graph.shoots.filter(sh=>set.has(sh))
    const pinned=new Set()
    for(const [i,s] of shoots.entries())if(!s.rank||required.has(s))pinned.add(i)
    assert.equal(m.i.length,6*shoots.length)
    for(const [j,id] of m.i.entries())assert.equal(id>>2,Math.floor(j/6))
    const {removed,samples,total,worst}=thinPanels(measure(model,images,shoots.length),pinned)
    const keep=shoots.filter((_,i)=>!removed.has(i))
    assert(keep.length&&samples)
    required=new Set(keep)
    // The common packing pass discards the unreferenced vertices, keeping
    // positions, normals, UVs and wind weights of the survivors bit exact.
    m.i=m.i.filter(i=>!removed.has(i>>2))
    model.tags.attached=keep.filter(s=>s.parent!=null).length
    model.tags.pruning={views,retained:keep.length,pinned:pinned.size,removed:removed.size,samples,lost:total,worst}
  }
}
