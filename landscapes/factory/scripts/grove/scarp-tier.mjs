// The source has separate vertices on the two sides of each vertical joint.
// Collapse entire courses so those seams still meet without changing a cap,
// a footprint or the material chart at a bevel. Work on the float export.
import {Vector3} from 'three'
import assert from 'node:assert/strict'

// Both triangulations cover a rectangle (side, height). Bound the error
// on every vertex of their overlay. The removed vertices alone would miss
// the intersections of the long diagonal with each ring and side diagonal.
export function stripBound(left,right,steps){
  const n=left.length-1
  assert(n>=1&&right.length===n+1&&steps.length===n+1&&steps[0]===0&&steps[n]===1)
  if(n===1)return 0
  let peak=0
  const p=new Vector3(),q=new Vector3()
  function update(a,b,c,d,x,y=x){
    p.lerpVectors(a,b,x);q.lerpVectors(c,d,y)
    peak=Math.max(peak,p.distanceToSquared(q))
  }
  for(let k=1;k<n;k++){
    const t=steps[k]
    update(left[0],left[n],left[k],left[k],t)
    update(right[0],right[n],right[k],right[k],t)
    update(right[0],left[n],right[k],left[k],t)
    if(k<n-1){
      const cross=t/(1+t-steps[k+1])
      update(right[0],left[n],right[k],left[k+1],cross)
    }
  }
  return Math.sqrt(peak)
}
function acceptable(a,b,c,d){
  // The new face must not turn inside out across the diagonal.
  const right=a.clone().sub(b),top=d.clone().sub(c),edge=c.clone().sub(b)
  const l=right.cross(edge),r=edge.clone().cross(top)
  return l.lengthSq()>1e-16&&r.lengthSq()>1e-16&&l.dot(r)>0
}
function reduce(rings,tolerance){
  const height=rings.length,n=rings[0].length
  const dp=[{indices:[0],error:0}]
  function assess(first,last){
    if(first+1===last)return 0
    const a=rings[first],b=rings[last]
    const axis=b.map((p,i)=>p.clone().sub(a[i]))
    const length=axis.reduce((s,p)=>s+p.lengthSq(),0)
    if(length<1e-12)return Infinity
    const steps=[0]
    for(let k=first+1;k<last;k++){
      const t=rings[k].reduce((s,p,i)=>s+p.clone().sub(a[i]).dot(axis[i]),0)/length
      if(t<=steps.at(-1)+1e-4||t>=.9999)return Infinity
      steps.push(t)
    }
    steps.push(1)
    const slice=rings.slice(first,last+1)
    let error=0
    for(let i=0;i<n;i++){
      const j=(i+1)%n
      if(!acceptable(a[i],a[j],b[i],b[j]))return Infinity
      error=Math.max(error,stripBound(slice.map(r=>r[i]),slice.map(r=>r[j]),steps))
      if(error>tolerance)return Infinity
    }
    return error
  }
  for(let last=1;last<height;last++){
    let best
    for(let first=0;first<last;first++){
      const q=dp[first]
      if(best&&q.indices.length+1>best.indices.length)continue
      const error=Math.max(q.error,assess(first,last))
      if(error<=tolerance&&(!best||q.indices.length+1<best.indices.length||error<best.error))
        best={indices:[...q.indices,last],error}
    }
    dp.push(best)
  }
  return dp.at(-1)
}

export function scarpTier(p,i,cuts,tolerance){
  assert(Number.isFinite(tolerance)&&tolerance>0&&tolerance<=.25)
  let current=0,error=0,removed=0
  const indices=[]
  const point=k=>new Vector3().fromArray(p,3*k)
  for(const [offset,n,levels] of cuts){
    const base=6*(levels-1)*n,cap=(n-2)*3
    assert(levels>=2&&n>=3&&offset===i[current])
    if(levels===2)indices.push(...i.slice(current,current+base))
    else{
      const at=(s,v)=>offset+2*(s*levels+v)
      const rings=Array.from({length:levels},(_,k)=>Array.from({length:n},(_,j)=>point(at(j,k))))
      const path=reduce(rings,tolerance)
      removed+=levels-path.indices.length
      error=Math.max(error,path.error)
      for(let s=0;s<n;s++)for(let j=1;j<path.indices.length;j++){
        const a=at(s,path.indices[j-1]),b=at(s,path.indices[j])
        indices.push(a,b,a+1,b,b+1,a+1)
      }
    }
    current+=base
    indices.push(...i.slice(current,current+cap))
    current+=cap
  }
  assert(current===i.length&&indices.length<=i.length&&error<=tolerance)
  return {indices,error,removed}
}

