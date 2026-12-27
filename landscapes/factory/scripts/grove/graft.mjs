// Grow a continuous fork between two lofts. Cut a window from the actual
// host grid. Both ends of the bridge use the original vertex positions and
// wind weights, even where an angular texture seam crosses the opening.
import {point,arr,plus,mix,blend,clamp} from './math.mjs'
import {strip} from './shell.mjs'
import assert from 'node:assert/strict'
const mod=(n,len)=>(n%len+len)%len

export function nursery(part,rows,level,R){
  const n=rows.at(-1).steps
  const bottom=rows.findLastIndex(r=>r.steps!==n)+1
  const w=[7,4,2][level]
  const used=new Set()
  return function socket(p){
    let best=null,score=1.91*R*R
    const slot=(i,j)=>n*i+mod(j,n)
    // Keep at least one whole edge between holes and keep the transition
    // to the crown untouched. A dense custom form may need a buried shoot.
    for(let i=bottom;i<rows.length-2;i++){
      const row=rows[i]
      for(let j=0;j<n;j++){
        const d=row.grid[j].p.distanceToSquared(p)
        if(d>score)continue
        const dist=h=>row.grid[j].p.distanceTo(rows[h].grid[j].p)
        let lo=i,hi=i
        while(lo>bottom&&dist(lo)<.84*R)lo--
        while(hi<rows.length-2&&dist(hi)<.71*R)hi++
        if(lo===hi)continue
        const start=j-Math.floor(w/2),stop=start+w
        let occupied=false
        for(let x=lo;x<=hi;x++)for(let y=start;y<=stop;y++)if(used.has(slot(x,y)))occupied=true
        if(occupied)continue
        score=d
        best={lo,hi,start,stop}
      }
    }
    if(!best)return
    const {lo,hi,start,stop}=best
    const inside=new Set(),rim=[]
    const add=(i,j)=>{
      const v=rows[i].grid[mod(j,n)]
      const row=rows[i]
      const rootUV=v.uv(part.material,j/n)
      const next=row.grid[mod(j+1,n)],prev=row.grid[mod(j-1,n)]
      const up=rows[i+1].grid[mod(j,n)]
      const a=next.p.clone().sub(prev.p).divideScalar(next.uv(part.material,(j+1)/n)[0]-prev.uv(part.material,(j-1)/n)[0])
      const b=up.p.clone().sub(v.p).divideScalar(up.uv(part.material,j/n)[1]-rootUV[1])
      const tangent=d=>{
        const aa=a.dot(a),bb=b.dot(b),ab=a.dot(b),ad=d.dot(a),bd=d.dot(b)
        const det=aa*bb-ab*ab
        return [(bb*ad-ab*bd)/det,(aa*bd-ab*ad)/det]
      }
      rim.push({...v,rootUV,tangent})
    }
    for(let i=lo;i<=hi;i++)for(let j=start;j<=stop;j++){
      const q=mod(j,n)
      used.add(slot(i,j))
      const face=rows[i].facets.get(part)
      inside.add(face[q])
      if(q===0)inside.add(face[n])
    }
    // Boundary, counterclockwise in the unwrapped host chart.
    for(let j=start;j<stop;j++)add(lo,j)
    for(let i=lo;i<hi;i++)add(i,stop)
    for(let j=stop;j>start;j--)add(hi,j)
    for(let i=hi;i>lo;i--)add(i,start)
    const next=[]
    for(let i=0;i<part.i.length;i+=3){
      const a=part.i[i],b=part.i[i+1],c=part.i[i+2]
      if(!inside.has(a)||!inside.has(b)||!inside.has(c))next.push(a,b,c)
    }
    assert.equal(part.i.length-next.length,6*(hi-lo)*w,'Irregular shell opening')
    part.i=next
    return rim
  }
}

function aim(grid,t){
  const x=grid.length*t,j=Math.floor(x)
  const a=grid[mod(j,grid.length)],b=grid[mod(j+1,grid.length)]
  return a.p.clone().lerp(b.p,x-j)
}

// Find the orientation with the shortest combined travel. This avoids
// spinning the mantle when a fork crosses the cylinder wrap.
function rootPhase(rim,grid){
  let base=0,score=Infinity
  for(let j=0;j<grid.length;j++){
    const d=rim.reduce((s,v,i)=>s+v.p.distanceToSquared(aim(grid,j/grid.length+i/rim.length)),0)
    if(d<score){score=d;base=j}
  }
  return base
}

export function graft(m,rim,rise,direction,R,level){
  const first=m.count,grid=rise.grid,n=rim.length,k=grid.length
  const offset=rootPhase(rim,grid),turn=offset/k
  const [u0,v0]=grid[0].uv(m.material,0)
  const repeat=grid[0].uv(m.material,1)[0]-u0
  const curves=rim.map((r,j)=>{
    const t=j/n+turn,last=aim(grid,t)
    const d=last.clone().sub(r.p)
    const reach=clamp(direction.dot(d),.11*R,1.52*R)
    const run=d.clone().projectOnPlane(r.n).multiplyScalar(.47)
    const a=plus(r.p,run),b=plus(last,direction,-.49*reach)
    const x=mod(Math.round(t*k),k)
    return {r,q:grid[x],a,b,last}
  })
  const paths=curves.map(({r,q,a,b,last})=>s=>{
    const f=1-s
    const p=s?r.p.clone().multiplyScalar(f**3).addScaledVector(a,3*f*f*s)
      .addScaledVector(b,3*f*s*s).addScaledVector(last,s**3):r.p
    return {p,color:blend(r.color,q.color,s),n:r.n.clone().lerp(q.n,s).normalize(),
      wind:r.wind.map((v,k)=>mix(v,q.wind[k],s))}
  })
  const bands=[ [0,.205,.48,.74], [0,.33,.68], [0,.5] ][level]
  // Relax only the collar. Both loops stay fixed on the original lofts.
  let samples=[...bands,1].map(s=>paths.map(p=>p(s)))
  for(let pass=0;pass<9;pass++)samples=samples.map((u,h)=>{
    if(!h||h===samples.length-1)return u
    return u.map(({p,...q},j)=>{
      const centre=p.clone().multiplyScalar(.21)
        .addScaledVector(u[(j+n-1)%n].p,.265).addScaledVector(u[(j+1)%n].p,.265)
        .addScaledVector(samples[h-1][j].p,.13).addScaledVector(samples[h+1][j].p,.13)
      return {...q,p:centre}
    })
  })
  let previous
  for(const [h,s] of bands.entries()){
    const row=arr(n+1,i=>{
      const v=samples[h][i%n]
      const u=u0+(i/n+turn)*repeat
      return m.vertex(v.p,v.n,u,v0+1.32*R*(1-s),v.color,v.wind)
    })
    if(previous)strip(m,previous,row)
    previous=row
  }
  const end=arr(k+1,i=>{
    const j=i+offset,v=grid[j%k]
    return m.vertex(v.p,v.n,u0+repeat*j/k,v0,v.color,v.wind)
  })
  strip(m,previous,end)
  m.charts??=[]
  // Also continue the original grain direction at the lip of the opening.
  const host=rim.map((r,j)=>{
    const d=samples[1][j].p.clone().sub(r.p).divideScalar(bands[1])
    return [...r.rootUV,...r.tangent(d)]
  })
  m.charts.push({first,n,k,bands,host,u0:u0+turn*repeat,v0,repeat,R})
  m.fair??=new Set()
  for(let i=first;i<m.count;i++)m.fair.add(i)
  return {host:n,shoot:k,rows:bands.length}
}


export function shed(part){
  const keep=[...new Set(part.i)].sort((a,b)=>a-b)
  const map=new Map(keep.map((x,j)=>[x,j]))
  for(const [key,n] of Object.entries({p:3,n:3,uv:2,c:4,wind:4})){
    const a=part[key]
    part[key]=keep.flatMap(i=>a.slice(n*i,n*(i+1)))
  }
  part.i=part.i.map(i=>map.get(i))
  if(part.fair){
    recompute(part,keep)
    for(const chart of part.charts)chart.first=map.get(chart.first)
    delete part.fair
  }
}


// Accumulate the two sides of the actual seam together. A diameter alone
// cannot predict its normal on a fluted host. Leave the gills untouched.
function recompute(part,keep){
  const domain=new Map()
  const records=arr(part.count,i=>{
    const p=point().fromArray(part.p,3*i)
    const key=p.toArray().join('/')
    if(!domain.has(key))domain.set(key,{p,n:point(),fair:false})
    if(part.fair.has(keep[i]))domain.get(key).fair=true
    return domain.get(key)
  })
  for(let i=0;i<part.i.length;i+=3){
    const row=part.i.slice(i,i+3).map(x=>records[x])
    for(let k=0;k<3;k++){
      const a=row[k],b=row[(k+1)%3],c=row[(k+2)%3]
      if(!a.fair)continue
      const x=b.p.clone().sub(a.p),y=c.p.clone().sub(a.p)
      const n=point().crossVectors(x,y).normalize()
      a.n.addScaledVector(n,x.angleTo(y))
    }
  }
  for(const [i,{n}] of records.entries()){
    if(!n.lengthSq())continue
    const a=point().fromArray(part.n,3*i)
    a.lerp(n.normalize(),0.83).normalize().toArray(part.n,3*i)
  }
}

