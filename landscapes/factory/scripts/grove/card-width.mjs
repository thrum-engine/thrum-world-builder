// Fit a field of cutouts to the preceding model from independent directions.
// A panel can widen to carry lost neighbours or narrow to restore a gap.
// Keep the attachment, tip, UVs and vertex wind channels fixed. Neither an
// engine nor a route through the finished world is needed for this pass.
import assert from 'node:assert/strict'
import {project,fit} from './outline.mjs'
import {silhouette} from './shoot.mjs'

const dim=236,views=21,cells=dim*dim
const angles=Array.from({length:views},(_,k)=>
  [41.13+137.507764*k,Math.asin((k+.5)*2/views-1)*180/Math.PI])

const parts=model=>model.parts().map(m=>({material:m.material,indices:m.i,
  attributes:{POSITION:m.p,TEXCOORD_0:m.uv}}))
function bounds(ps){
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity]
  for(const {attributes:{POSITION:p}} of ps)for(let i=0;i<p.length;i++){
    const j=i%3
    lo[j]=Math.min(lo[j],p[i]);hi[j]=Math.max(hi[j],p[i])
  }
  return {bounds:[lo,hi]}
}

// Recover the across vector in atlas coordinates. The tight quad is
// generally neither rectangular nor symmetric about the attachment.
export function widthField(p,charts){
  const d=new Float64Array(p.length)
  assert.equal(p.length,charts.length*12)
  for(const [b,frame] of charts.entries()){
    const [[x,t],[u,v],[y],[s,r]]=frame.quad
    const det=(u-x)*(r-t)-(s-x)*(v-t)
    assert(Math.abs(det)>1e-8,'Degenerate branch plane')
    for(let j=0;j<3;j++){
      const a=b*12+j
      const g=((p[a+6]-p[a])*(r-t)-(p[a+3]-p[a])*(v-t))/det
      for(const [k,q] of [x,s,u,y].entries())d[a+3*k]=g*(q-frame[4])
    }
  }
  return d
}

function solve(choices,ratios,aim,fill){
  const count=choices[0].length,selected=new Uint8Array(count)
  // Score changes in the union, with a bias against holes, a coarser
  // penalty on the 2x2 density and a small cost for distorting the panel.
  // Removing the current choice before scoring its alternatives is what
  // lets overlapping sprays change size without paying twice for a hole.
  const delta=new Int16Array(aim.length/4),group=new Uint32Array(aim.length)
  for(let k=0;k<aim.length;k++){
    const g=group[k]=Math.floor(k/(dim*2))*(dim/2)+((k%dim)>>1)
    delta[g]+=(fill[k]?1:0)-aim[k]
  }
  const order=Array.from({length:count},(_,i)=>i).filter(i=>choices[0][i].length)
  order.sort((a,b)=>choices[0][b].length-choices[0][a].length)
  for(let pass=0;pass<2;pass++){
    for(const b of order){
      for(const k of choices[selected[b]][b])if(!--fill[k])delta[group[k]]--
      let best=Infinity,index=0
      for(let j=0;j<ratios.length;j++){
        const row=choices[j][b]
        if(!row)continue
        let score=choices[0][b].length*(.19*(ratios[j]-1)**2+.009*ratios[j])
        for(const k of row)if(!fill[k]){
          score+=aim[k]?-1.42:1
          // Increment of squared error per covered sample, (e+1)^2-e^2.
          score+=.075*(1+2*delta[group[k]]++)
        }
        for(const k of row)if(!fill[k])delta[group[k]]--
        if(score<best){best=score;index=j}
      }
      selected[b]=index
      for(const k of choices[index][b])if(!fill[k]++)delta[group[k]]++
    }
  }
  return selected
}

function fitWidth(previous,current,material,images,width,ratios,vertices=4){
  const out=parts(current),ref=parts(previous),m=current.surfaces[material]
  const frame=fit([bounds(out),bounds(ref)])
  const stride=vertices*3,count=m.p.length/stride
  assert(width.length===m.p.length&&Number.isInteger(count))
  const aim=new Uint8Array(cells*views),fill=new Uint16Array(aim.length)
  function scan(ps,hit){
    for(let i=0;i<views;i++){
      const layer={dense:true,begin(){},hit(part,x,y,a){hit(i*cells+y*dim+x,Math.floor(a/vertices))}}
      project(ps,images,frame,angles[i],dim,1,null,layer)
    }
  }
  assert(ratios[0]===1&&images.get(material))
  scan(ref,k=>{aim[k]=1})
  scan(out.filter(p=>p.material!==material),k=>{fill[k]=1})
  const active=out.filter(p=>p.material===material)
  assert.equal(active.length,1)
  const last=new Int32Array(aim.length),pos=new Float64Array(m.p.length)
  active[0].attributes.POSITION=pos
  const choices=ratios.map((ratio,n)=>{
    const rows=Array.from({length:count},()=>[])
    for(let k=0;k<pos.length;k++)pos[k]=m.p[k]+width[k]*(ratio-1)
    last.fill(-1)
    scan(active,(k,b)=>{
      if(last[k]===b)return
      last[k]=b
      rows[b].push(k)
      if(!n)fill[k]++
    })
    return rows
  })
  // Keep the planted shrub's extent, which also defines its collision
  // survey and the shared inspection frame. Pin the extremal sprigs and
  // reject any other proposal that would expand the original envelope.
  if(material==='verge'){
    const [lo,hi]=bounds(out.map(p=>p.material===material?{attributes:{POSITION:m.p}}:p)).bounds
    for(let i=0;i<width.length;i++){
      const b=Math.floor(i/stride),axis=i%3,here=m.p[i]
      for(let j=1;j<ratios.length;j++){
        const next=here+width[i]*(ratios[j]-1)
        if(here===lo[axis]||here===hi[axis]||next<lo[axis]||next>hi[axis])choices[j][b]=null
      }
    }
  }
  const misses=()=>{
    let n=0
    for(let k=0;k<fill.length;k++)if((fill[k]?1:0)!==aim[k])n++
    return n
  }
  const before=misses(),selected=solve(choices,ratios,aim,fill),after=misses()
  let wider=0,narrower=0
  if(after<before)for(const [i,index] of selected.entries()){
    if(!index)continue
    const ratio=ratios[index]
    for(let k=i*stride;k<(i+1)*stride;k++)m.p[k]+=width[k]*(ratio-1)
    if(ratio>1)wider++
    else narrower++
  }
  return {views,before,after:Math.min(before,after),wider,narrower}
}

export function fitCrown(graph,frames,models,images){
  const {medium,far}=silhouette(graph,frames)
  for(const [level,set] of [[1,medium],[2,far]]){
    const charts=graph.shoots.filter(sh=>set.has(sh)).map(sh=>sh.small?frames.fan:frames.bough)
    const ratios=level===1?[1,.8,.89,.95,1.08,1.16,1.26]:[1,.74,.81,.88,.94,1.09,1.15]
    const width=widthField(models[level].surfaces.fir.p,charts)
    models[level].tags.widthFit=fitWidth(models[level-1],models[level],'fir',images,width,ratios)
  }
}

// A folded sprig has a row at its base and one at its tip. Its two sides
// can have a common offset from the centre due to cupping. Change only
// the component along the across vector, keeping each centre fixed.
export function sprigField(p,columns){
  assert(columns===2||columns===3)
  assert.equal(p.length%(6*columns),0)
  const d=new Float64Array(p.length),stride=3*columns
  for(let i=0;i<p.length;i+=stride)for(let k=0;k<3;k++){
    const half=.5*(p[i+stride-3+k]-p[i+k])
    d[i+k]=-half
    d[i+stride-3+k]=half
  }
  return d
}

export function fitSprigs(models,images){
  for(const [level,columns] of [[2,3],[3,2]]){
    const model=models[level],m=model.surfaces.verge
    const width=sprigField(m.p,columns)
    const ratios=[1,.72,.82,.91,1.08,1.16,1.26]
    model.tags.widthFit=fitWidth(models[level-1],model,'verge',images,width,ratios,2*columns)
  }
}
