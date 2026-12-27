// A flatter tier should show the same leaf, at the same place. Fit against
// the visible high-detail surface in texture space. Constrain the stalk to
// its real joint on the reduced shoot, even after collision relaxation.
// Compute one transfer matrix per atlas cell, stalk length and row count.
import assert from 'node:assert/strict'
import {point,clamp} from './math.mjs'

const vec=(p,i)=>point().fromArray(p,i*3)
const zeros=n=>new Float64Array(n)
function solve(system,n){
  for(let i=0;i<n;i++){
    let j=i
    for(let k=i+1;k<n;k++)if(Math.abs(system[k][i])>Math.abs(system[j][i]))j=k
    const chosen=system[j],pivot=chosen[i]
    assert(Math.abs(pivot)>1e-10,'Insufficient leaf mask support')
    system[j]=system[i];system[i]=chosen
    for(let k=i;k<chosen.length;k++)chosen[k]/=pivot
    for(let r=0;r<n;r++){
      if(r===i)continue
      const row=system[r],weight=row[i]
      for(let k=i;k<row.length;k++)row[k]-=weight*chosen[k]
    }
  }
  return system.map(row=>row.slice(n))
}

// Surface.quad uses the lower-right to upper-left diagonal.
function lattice(uv,cols){
  const faces=[]
  for(let i=cols;i<uv.length;i++)if(i%cols){
    for(const [a,b,c] of [[i-cols-1,i-cols,i-1],[i-cols,i,i-1]]){
      const [x,y]=uv[a],dx=uv[b][0]-x,dy=uv[b][1]-y
      const ex=uv[c][0]-x,ey=uv[c][1]-y,det=dx*ey-dy*ex
      assert(Math.abs(det)>1e-10)
      faces.push({a,b,c,x,y,m:ey/det,n:-ex/det,p:-dy/det,q:dx/det})
    }
  }
  return (u,v)=>{
    for(const {a,b,c,x,y,m,n,p,q} of faces){
      const r=(u-x)*m+(v-y)*n,s=(u-x)*p+(v-y)*q
      if(r>=-1e-8&&s>=-1e-8&&r+s<=1.00000001)return [[a,1-r-s],[b,r],[c,s]]
    }
  }
}

// Find the tightest pair of straight edges for each half of a strip.
// Try each central inset in pixels. The most restrictive row on either
// side then determines each end, leaving a filter margin around the leaf.
function margins(rows,n,w,h,start,tip,lo,hi){
  const stops=n/2-1,span=(hi-lo)*w
  const samples=rows.map(({a,b,j})=>{
    const f=clamp((start-(j+.5)/h)/(start-tip))*stops
    return {start:f<1,t:Math.abs(1-f),limits:[Math.max(0,a-3-lo*w),Math.max(0,hi*w-b-4)]}
  })
  return [0,1].map(side=>{
    const limit=span*.37
    let best=0,result=[0,0,0]
    for(let i=0;i<=limit;i++){
      let a=limit,b=limit
      for(const row of samples){
        const {t}=row,upper=row.limits[side]-(1-t)*i
        if(upper<0){a=-1;break}
        if(t===0)continue
        if(row.start)a=Math.min(a,upper/t)
        else b=Math.min(b,upper/t)
      }
      if(a<0)break
      const gain=stops===1?a+i:a+i*2+b
      if(gain>best){
        result=[a,i,b];best=gain
      }
    }
    return result.map(p=>side?hi-p/w:lo+p/w)
  })
}
function chart(uv,{data,info:{width:w,height:h}},n,extension){
  const base=uv[1][1],tip=uv.at(-2)[1]
  const x0=Math.floor(w*Math.min(...uv.map(p=>p[0]))),x1=Math.ceil(w*Math.max(...uv.map(p=>p[0])))
  const y0=Math.floor(h*tip),y1=Math.floor(h*base)
  assert(x0>=0&&x1<w&&y0>=0&&y1<h&&y0<y1)
  const rows=[]
  for(let j=y0;j<=Math.min(h-1,y1+Math.round(extension*(y1-y0)));j++){
    let a=x0,b=x1
    while(a<=b&&data[j*w+a]<40)a++
    while(b>=a&&data[j*w+b]<40)b--
    if(b<a){if(j>y1)break;continue}
    rows.push({a,b,j})
  }
  assert(rows.length>1,'Empty leaf chart')
  const last=rows.at(-1),start=Math.max(base,(last.j+.5)/h)
  const root=start===base?uv[1][0]:(last.a+last.b+1)/(2*w)
  const lo=Math.max(x0,Math.min(...rows.map(q=>q.a))-3)/w
  const hi=Math.min(x1,Math.max(...rows.map(q=>q.b))+4)/w
  const edges=margins(rows,n,w,h,start,tip,lo,hi)
  const coords=Array.from({length:n},(_,i)=>[edges[i%2][i>>1],start+(tip-start)*Math.floor(i/2)/(n/2-1)])
  // Accumulate B'B and B'A where A and B interpolate the two meshes.
  // The final equation pins the first rib. A separate unconstrained
  // system transfers shading, which can vary across the leaf base.
  const a=lattice(uv,3),b=lattice(coords,2)
  const system=Array.from({length:n+1},()=>zeros(n+1+uv.length+1))
  const offset=n+1
  for(const {a:left,b:right,j} of rows){
    if(j>y1)continue
    for(let i=left;i<=right;i+=2){
      if(data[j*w+i]<128)continue
      const u=(i+.5)/w,v=(j+.5)/h
      const source=a(u,v)
      if(!source)continue
      const target=b(u,v)
      assert(target,'New strip fails to enclose a visible texel')
      for(const [k,t] of target){
        for(const [l,f] of target)system[k][l]+=t*f
        for(const [l,f] of source)system[k][offset+l]+=t*f
      }
    }
  }
  const shade=solve(system.slice(0,n).map(r=>r.slice()),n).map(r=>r.slice(1,-1))
  const t=(root-coords[0][0])/(coords[1][0]-coords[0][0])
  assert(t>0&&t<1,'Stalk misses the base of its leaf')
  system[0][n]=system[n][0]=1-t
  system[1][n]=system[n][1]=t
  system[n][offset+uv.length]=1
  return {coords,shade,position:solve(system,n+1).slice(0,n)}
}
function accumulate(src,width,at,w,j){
  let x=0
  for(let k=0;k<w.length;k++)x+=w[k]*src[(at+k)*width+j]
  return x
}

export function transferBlades(full,target,alpha,charts=new Map()){
  const count=full.count/21,n=target.count/count
  assert(Number.isInteger(count)&&(n===6||n===4)&&target.material===full.material)
  const stats={leaves:count,unchanged:0}
  for(let id=0;id<count;id++){
    const a=21*id,b=n*id
    const left=target.uv[2*b],right=target.uv[2*b+2],centre=full.uv[2*(a+1)]
    const joint=vec(target.p,b).lerp(vec(target.p,b+1),(centre-left)/(right-left))
    const root=vec(full.p,a+1),tip=vec(full.p,a+19)
    const length=root.distanceTo(tip)
    const extension=clamp(Math.round(32*root.distanceTo(joint)/length),0,6)/32
    const key=[full.material,n,extension,...full.uv.slice(2*a,2*a+42)].join('/')
    if(!charts.has(key)){
      const uv=Array.from({length:21},(_,i)=>full.uv.slice(2*(a+i),2*(a+i+1)))
      charts.set(key,chart(uv,alpha,n,extension))
    }
    const {position,shade,coords}=charts.get(key)
    const p=[],normals=[],c=[]
    for(let i=0;i<n;i++){
      const row=position[i],weights=row.subarray(0,21)
      const pointAt=(array,t)=>point(...[0,1,2].map(j=>accumulate(array,3,a,t,j)))
      p.push(pointAt(full.p,weights).addScaledVector(joint,row[21]))
      normals.push(pointAt(full.n,shade[i]).normalize())
      c.push([0,1,2].map(j=>Math.round(clamp(accumulate(full.c,4,a,shade[i],j),0,255))))
    }
    // A very short terminal blade can point across the reduced petiole.
    // Retain its authored approximation if the fitted strip folds over.
    let ok=true
    for(let i=2;i<n;i+=2)for(const [x,y,z] of [[i-2,i-1,i],[i-1,i+1,i]]){
      const face=p[y].clone().sub(p[x]).cross(p[z].clone().sub(p[x])).normalize()
      if([x,y,z].some(k=>face.dot(normals[k])<.38))ok=false
    }
    if(!ok){stats.unchanged++;continue}
    for(let i=0;i<n;i++){
      p[i].toArray(target.p,3*(b+i))
      normals[i].toArray(target.n,3*(b+i))
      for(let j=0;j<2;j++)target.uv[2*(b+i)+j]=coords[i][j]
      for(let j=0;j<3;j++)target.c[4*(b+i)+j]=c[i][j]
    }
  }
  return stats
}


// Preserve bending about a vein as well as roll across it. Each leaf in
// the same cell uses this small change of basis. Anchor the stalk exactly.
// A light prior keeps corners outside the ink from moving arbitrarily far.
function creaseMap(a,b,cols,pin,{data,info:{width,height}},weight){
  const A=lattice(a,cols),B=lattice(b,3),n=b.length
  const side=axis=>a.map(v=>v[axis])
  const [x0,x1,y0,y1]=[width,height].flatMap((len,k)=>
    [Math.floor(Math.min(...side(k))*len),Math.ceil(Math.max(...side(k))*len)])
  assert(x0>=0&&y0>=0&&x1<=width&&y1<=height)
  const offset=n+1
  const system=Array.from({length:offset},()=>zeros(offset+a.length+n))
  let total=0,lost=0
  for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x+=2){
    if(data[y*width+x]<128)continue
    const u=(x+.5)/width,v=(y+.5)/height,src=A(u,v)
    if(!src)continue
    total++
    const dst=B(u,v)
    if(!dst){lost++;continue}
    for(const [k,f] of dst){
      for(const [i,t] of dst)system[k][i]+=f*t
      for(const [i,t] of src)system[k][offset+i]+=f*t
    }
  }
  assert(total>0&&lost<=total*.002,'Reduced strips clip the leaf')
  for(let i=0;i<n;i++){
    system[i][i]+=total*weight
    system[i][offset+a.length+i]+=total*weight
  }
  system[n][pin]=system[pin][n]=1
  system[n][offset+a.length+pin]=1
  return solve(system,offset).slice(0,n)
}

export function fitCrease(full,target,alpha,charts,{columns,rows,pin,weight=.002,floor=false}){
  const count=columns*rows,total=full.count/count,n=target.count/total
  const stats={leaves:total,unchanged:0}
  assert(Number.isInteger(total)&&Number.isInteger(n)&&n%3===0&&n>=6&&pin<n&&full.material===target.material)
  for(let leaf=0;leaf<total;leaf++){
    const a=leaf*count,b=leaf*n
    const coords=(m,j,k)=>Array.from({length:k},(_,i)=>m.uv.slice(2*(j+i),2*(j+i+1)))
    const uv=coords(full,a,count),next=coords(target,b,n)
    const key=[full.material,columns,rows,pin,weight,uv,next].join('/')
    if(!charts.has(key))charts.set(key,creaseMap(uv,next,columns,pin,alpha,weight))
    const offset=charts.get(key),p=[]
    for(let i=0;i<n;i++){
      const row=offset[i]
      const v=point(...[0,1,2].map(j=>accumulate(full.p,3,a,row.subarray(0,count),j)+accumulate(target.p,3,b,row.subarray(count),j)))
      if(floor)v.y=Math.max(target.p[3*(b+pin)+1],v.y)
      p.push(i===pin?vec(target.p,b+i):v)
    }
    let valid=true
    for(let i=3;i<n;i++)if(i%3)for(const [x,y,z] of [[i-4,i-3,i-1],[i-3,i,i-1]]){
      const face=p[y].clone().sub(p[x]).cross(p[z].clone().sub(p[x])).normalize()
      if([x,y,z].some(k=>face.dot(vec(target.n,b+k))<.38))valid=false
    }
    if(!valid){stats.unchanged++;continue}
    for(const [k,q] of p.entries())q.toArray(target.p,3*(b+k))
  }
  return stats
}
