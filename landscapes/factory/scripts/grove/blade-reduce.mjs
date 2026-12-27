// A curved leaf needs more divisions than a flat one on the same shoot.
// Evaluate each possible span on the actual cutout after growing the
// plant. Keep the two end ribs, the crease, and the original wind phase.
// Retain a bend any time the shorter strip clips the blade, visibly moves
// it, or introduces a new contact with the wood.
import assert from 'node:assert/strict'
import {Surface} from './mesh.mjs'
import {bladeTest} from './crossings.mjs'

const limits={p:.00085,n:.073,c:12,wind:2}
const fields={p:3,n:3,uv:2,c:4,wind:4}
function strip(a,b){
  const u=3*a,v=3*b
  return [[u,u+1,v],[u+1,v+1,v],[u+1,u+2,v+1],[u+2,v+2,v+1]]
}
function texels(uv,{data,info:{width,height}}){
  const out=[]
  for(let k=0;k<6;k++){
    const a=uv[3*k],b=uv[3*k+3],r=uv[3*k+2],s=uv[3*k+5]
    assert(a[1]>b[1])
    for(let j=Math.ceil(b[1]*height-.5);j<=a[1]*height-.5;j++){
      const v=(j+.5)/height,t=(v-a[1])/(b[1]-a[1])
      const left=a[0]+t*(b[0]-a[0]),right=r[0]+t*(s[0]-r[0])
      let x=Math.ceil(left*width-.5),y=Math.floor(right*width-.5)
      const row=width*j
      while(x<=y&&data[row+x]<48)x++
      while(y>=x&&data[row+y]<48)y--
      // Preserve the source's transparent margin for a bilinear sample.
      if(y>=x)out.push([v,Math.max(left,(x-1.5)/width),Math.min(right,(y+2.5)/width)])
    }
  }
  return out
}
function inside(uv,mask,a,b){
  const [l,v]=uv[3*a],[x,w]=uv[3*b],r=uv[3*a+2][0],y=uv[3*b+2][0]
  for(const [h,lo,hi] of mask){
    if(h>v||h<w)continue
    const t=(h-v)/(w-v)
    if(l+t*(x-l)>lo+1e-8||r+t*(y-r)<hi-1e-8)return false
  }
  return true
}
function bary(uv,[a,b,c]){
  const [x,y]=uv[a],u=uv[b][0]-x,v=uv[b][1]-y,s=uv[c][0]-x,t=uv[c][1]-y
  const det=u*t-v*s
  assert(Math.abs(det)>1e-9)
  return ([px,py])=>{
    const f=((px-x)*t-(py-y)*s)/det,g=(u*(py-y)-v*(px-x))/det
    return [1-f-g,f,g]
  }
}
// In UV space both surfaces are piecewise affine. The maximum difference
// on an overlapping pair of triangles is bounded by the values at the
// corners of their intersection, including crossings of the diagonals.
function comparison(uv,prior,next){
  const a=bary(uv,prior),b=bary(uv,next)
  let polygon=prior.map(i=>uv[i])
  for(let j=0;j<3&&polygon.length;j++){
    const rest=[]
    let p=polygon.at(-1),first=b(p)[j]
    for(const q of polygon){
      const last=b(q)[j]
      if((first>=0)!==(last>=0)){
        const t=first/(first-last)
        rest.push([p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1])])
      }
      if(last>=0)rest.push(q)
      p=q;first=last
    }
    polygon=rest
  }
  return polygon.map(p=>{
    const w=a(p),z=b(p),out=new Map()
    for(let j=0;j<3;j++){
      out.set(prior[j],(out.get(prior[j])??0)+w[j])
      out.set(next[j],(out.get(next[j])??0)-z[j])
    }
    return [...out].filter(([,n])=>Math.abs(n)>1e-10)
  }).filter(c=>c.length)
}
function plan(uv,alpha){
  const mask=texels(uv,alpha),spans=[]
  for(let b=1;b<7;b++){
    spans[b]=[]
    for(let a=0;a<b-1;a++){
      if(!inside(uv,mask,a,b))continue
      const next=strip(a,b),probes=[]
      for(let j=a;j<b;j++)for(const p of strip(j,j+1))for(const q of next)
        probes.push(...comparison(uv,p,q))
      spans[b].push({a,probes})
    }
  }
  return spans
}
function error(src,start,probes,threshold){
  const max={p:0,n:0,wind:0,c:0}
  let worst=0
  for(const [field,limit] of Object.entries(threshold)){
    const w=fields[field],list=src[field]
    for(const probe of probes){
      let sum=0
      for(let j=0;j<w;j++){
        let delta=0
        for(const [i,t] of probe)delta+=t*list[w*(start+i)+j]
        sum+=delta*delta
      }
      if(sum>limit*limit+1e-11)return
      max[field]=Math.max(max[field],Math.sqrt(sum))
    }
    worst=Math.max(worst,max[field]/limit)
  }
  return {worst,max}
}

function shortest(src,start,plans,threshold){
  const best=[{path:[0],cost:0,tests:[]}]
  for(let b=1;b<7;b++){
    const prev=best[b-1]
    let choice={path:[...prev.path,b],cost:prev.cost,tests:prev.tests}
    for(const {a,probes} of plans[b]){
      const q=best[a]
      if(q.path.length+1>choice.path.length)continue
      const verdict=error(src,start,probes,threshold)
      if(!verdict)continue
      const cost=q.cost+verdict.worst
      if(q.path.length+1===choice.path.length&&cost>=choice.cost)continue
      choice={path:[...q.path,b],cost,tests:[...q.tests,verdict.max]}
    }
    best.push(choice)
  }
  return best[6]
}
const full=[0,1,2,3,4,5,6]
function reassemble(source,choices){
  const out=new Surface(source.material)
  for(const [k,{path}] of choices.entries()){
    for(const row of path){
      const first=out.count
      for(const [field,width] of Object.entries(fields)){
        const at=(k*21+row*3)*width
        for(let i=at;i<at+width*3;i++)out[field].push(source[field][i])
      }
      if(row){
        out.quad(first-3,first-2,first+1,first)
        out.quad(first-2,first-1,first+2,first+1)
      }
    }
  }
  return out
}
export function fitBlades(model,kind,alpha,options={}){
  const source=model.surfaces[kind],threshold={...limits,...options}
  assert(['willow','salal'].includes(kind)&&source.count%21===0)
  assert(source.i.length===source.count/21*72,'Expected the authored seven-section blade')
  const charts=new Map(),choices=[]
  for(let i=0;i<source.count;i+=21){
    const key=source.uv.slice(2*i,2*i+42).join('/')
    if(!charts.has(key)){
      const uv=Array.from({length:21},(_,j)=>source.uv.slice(2*(i+j),2*(i+j)+2))
      charts.set(key,plan(uv,alpha))
    }
    choices.push(shortest(source,i,charts.get(key),threshold))
  }
  let out=reassemble(source,choices)
  const audit=bladeTest([out.buffers(),model.surfaces.cane.buffers()],new Map([[kind,alpha]]))
  assert(audit.total===choices.length)
  let retained=0
  for(const [id,q] of choices.entries())if(q.path.length<7&&audit.inspect(id,audit.points(id),.11)){
    choices[id]={path:full,tests:[]}
    retained++
  }
  if(retained)out=reassemble(source,choices)
  model.surfaces[kind]=out
  const max={p:0,n:0,wind:0,c:0},rows={}
  for(const {path,tests} of choices){
    rows[path.length]=(rows[path.length]??0)+1
    for(const test of tests)for(const k of Object.keys(max))max[k]=Math.max(max[k],test[k])
  }
  return model.tags.bladeFit={original:source.i.length/3,triangles:out.i.length/3,leaves:choices.length,
    retained,rows,threshold,max}
}

