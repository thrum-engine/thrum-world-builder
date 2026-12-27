// A continuous skin with variable-density cross sections. Material boundaries
// reuse the same positions, normals and motion. Intermediate rings can double
// their sampling density without T junctions. The end fans use planar UVs.
import {point,arr,TAU} from './math.mjs'

// A rolled rim is not planar. A diagonal can fold an otherwise
// continuous surface through itself. Prefer the original split unless
// its shading grazes the wrong side, then compare both triangle pairs.
function patch(m,x,y,z,w){
  function score(i,j,k){
    const a=point().fromArray(m.p,3*i)
    const b=point().fromArray(m.p,3*j).sub(a)
    const c=point().fromArray(m.p,3*k).sub(a)
    const face=b.cross(c).normalize()
    const n=point().fromArray(m.n,3*i).add(a.fromArray(m.n,3*j)).add(c.fromArray(m.n,3*k))
    return face.dot(n)
  }
  const old=Math.min(score(x,y,w),score(y,z,w))
  if(old<.45&&Math.min(score(x,y,z),score(x,z,w))>old+.02)m.quad(y,z,w,x)
  else m.quad(x,y,z,w)
}

export function strip(surface,a,b){
  const n=a.length-1,m=b.length-1
  let i=0,j=0
  while(i<n||j<m){
    const advance=(i+1)*m-(j+1)*n
    if(advance===0){
      if(surface.material==='pileus'||surface.material==='lamella')patch(surface,a[i],b[j],b[j+1],a[i+1])
      else surface.quad(a[i],b[j],b[j+1],a[i+1])
      i++;j++
    }else if(advance<0){
      surface.i.push(a[i],b[j],a[i+1]);i++
    }else{
      surface.i.push(a[i],b[j],b[j+1]);j++
    }
  }
}
function normal(prev,ring,next,t,av){
  const n=ring.steps
  const forward=(t+1/n)%1,back=(t+1-1/n)%1
  const tangent=ring.at(forward).p.sub(ring.at(back).p)
  const p=ring.at(t).p
  const dirA=prev?p.clone().sub(prev.at(t).p).normalize():point()
  const dirB=next?next.at(t).p.sub(p).normalize():point()
  const N=dirA.add(dirB).cross(tangent).normalize()
  if(!N.lengthSq())throw Error('Degenerate shell normal')
  return N
}
export function shell(model,rows,origin,pole){
  const first=rows[0],last=rows.at(-1)
  for(const [i,row] of rows.entries()){
    row.grid=arr(row.steps,j=>{
      const t=j/row.steps,vertex=row.at(t)
      return {...vertex,n:normal(rows[i-1],row,rows[i+1],t)}
    })
  }
  function face(r,mat){
    r.facets??=new Map()
    if(!r.facets.has(mat)){
      const indices=arr(r.steps+1,j=>{
        const {p,n,color,wind,uv}=r.grid[j%r.steps]
        const [u,v]=uv(mat.material,j/r.steps)
        return mat.vertex(p,n,u,v,color,wind)
      })
      r.facets.set(mat,indices)
    }
    return r.facets.get(mat)
  }
  for(let i=1;i<rows.length;i++){
    const mat=model.part(rows[i].material)
    strip(mat,face(rows[i-1],mat),face(rows[i],mat))
  }
  function close(row,tip,mat,top){
    const n=tip.normal??point(0,top?1:-1,0)
    const {p,color,wind,uv}=tip
    const [u,v]=uv(mat.material,0)
    const center=mat.vertex(p,n,u,v,color,wind)
    const edge=top?face(row,mat):row.grid.map(({p:q,wind:w,color:c},i)=>{
      const a=i/row.steps*TAU
      return mat.vertex(q,n,.5+.49*Math.cos(a),.5+.49*Math.sin(a),c,w)
    })
    for(let i=0;i<row.steps;i++){
      const a=edge[i],b=edge[(i+1)%row.steps]
      mat.i.push(center,top?b:a,top?a:b)
    }
  }
  if(origin)close(first,origin,model.part(first.material),false)
  close(last,pole,model.part(last.material),true)
  return rows
}
