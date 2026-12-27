// The distant apron and watershed are heightfields. A surface reducer can
// fold a steep ridge over itself in plan view. Contract only interior stars
// that still tile the same footprint and bound the height error over the
// complete old and new triangulations, including edge intersections.
import assert from 'node:assert/strict'

// Split by azimuth about the whole playable region. No preferred direction,
// waypoint or expected view. Boundary vertices keep their original attributes.
export function sectors(p,indices,bounds,count=16){
  assert(Number.isSafeInteger(count)&&count>=4&&count<=64)
  const x=(bounds[0]+bounds[2])*.5,z=(bounds[1]+bounds[3])*.5
  const cells=Array.from({length:count},()=>[])
  for(let i=0;i<indices.length;i+=3){
    const a=indices[i],b=indices[i+1],c=indices[i+2]
    const axis=j=>(p[3*a+j]+p[3*b+j]+p[3*c+j])/3
    const turn=Math.atan2(axis(0)-x,axis(2)-z)/(2*Math.PI)+1
    cells[Math.floor(turn*count)%count].push(a,b,c)
  }
  return cells.filter(ids=>ids.length)
}

const cross=(x,z,u,v)=>z*u-x*v
export function hillTier(p,indices,limit){
  assert(p.length%3===0&&indices.length%3===0&&Number.isFinite(limit)&&limit>0)
  const x=i=>p[3*i],z=i=>p[3*i+2],h=i=>p[3*i+1]
  const area=(a,b,c)=>cross(x(b)-x(a),z(b)-z(a),x(c)-x(a),z(c)-z(a))
  const n=p.length/3,locked=new Uint8Array(n),rings=Array.from({length:n},()=>new Map())
  const errors=new Float64Array(n)
  function join(a,b,c){
    if(rings[a].has(b))locked[a]=1
    rings[a].set(b,c)
  }
  for(let j=0;j<indices.length;j+=3){
    const a=indices[j],b=indices[j+1],c=indices[j+2]
    if(!(area(a,b,c)>0))return
    join(a,b,c);join(b,c,a);join(c,a,b)
  }
  let faces=Array.from(indices),rounds=0,error=0,removed=0
  // Test a fan from one neighbour of v. The height difference is linear
  // within each overlap polygon. Its extrema are at v, on matching rim
  // vertices (zero), or where two spokes cross.
  function cost(v,ring,tip,max){
    const a=ring[tip],dx=x(a)-x(v),dz=z(a)-z(v)
    let e=0,covered=false
    for(let i=0;i<ring.length;i++){
      const b=ring[i],c=ring[(i+1)%ring.length]
      if(b===a||c===a)continue
      const space=area(a,b,c)
      if(space<1e-8)return Infinity
      if(!covered){
        const u=area(v,b,c)/space,s=area(a,v,c)/space,t=1-u-s
        if(u>=-1e-9&&s>=-1e-9&&t>=-1e-9){
          e=Math.abs(h(a)*u+h(b)*s+h(c)*t-h(v))
          if(e>=max)return Infinity
          covered=true
        }
      }
    }
    if(!covered)return Infinity
    for(let j=2;j<ring.length-1;j++){
      const b=ring[(tip+j)%ring.length],bx=x(b)-x(a),bz=z(b)-z(a)
      const num=cross(dx,dz,bx,bz)
      for(const q of ring){
        if(q===a||q===b)continue
        const u=x(q)-x(v),w=z(q)-z(v)
        const den=cross(u,w,bx,bz)
        if(Math.abs(den)<1e-12)continue
        const t=num/den,s=cross(dx,dz,u,w)/den
        if(t<=0||t>=1||s<=0||s>=1)continue
        e=Math.max(e,Math.abs(h(v)-h(a)+(h(q)-h(v))*t-(h(b)-h(a))*s))
        if(e>=max)return Infinity
      }
    }
    return e
  }
  while(rounds<12){
    const candidates=[]
    for(let v=0;v<n;v++){
      const links=rings[v]
      if(locked[v]||links.size<3||links.size>14)continue
      const first=links.keys().next().value,ring=[first]
      let b=links.get(first)
      while(b!=null&&b!==first&&ring.length<links.size){
        ring.push(b);b=links.get(b)
      }
      if(b!==first||ring.length!==links.size){locked[v]=1;continue}
      const prior=errors[v]
      if(prior>=limit)continue
      let best=limit-prior+1e-12,to=-1
      for(let j=0;j<ring.length;j++){
        const d=cost(v,ring,j,best)
        if(d<best){best=d;to=ring[j]}
      }
      if(to>=0)candidates.push({v,to,ring,bound:prior+best})
    }
    if(!candidates.length)break
    // No two stars in a round share a face. Transfer the conservative
    // bound to every neighbour before evaluating another contraction.
    const dest=new Int32Array(n).fill(-1),skip=new Uint8Array(n)
    let accepted=0
    for(const {v,to,ring,bound} of candidates.sort((a,b)=>a.bound-b.bound||a.v-b.v)){
      if(skip[v])continue
      dest[v]=to;accepted++;error=Math.max(error,bound)
      for(const q of ring){skip[q]=1;errors[q]=Math.max(errors[q],bound)}
    }
    const before=faces.length
    for(let i=0;i<n;i++)rings[i].clear()
    let k=0
    const at=i=>dest[faces[i]]<0?faces[i]:dest[faces[i]]
    for(let i=0;i<before;i+=3){
      const a=at(i),b=at(i+1),c=at(i+2)
      if(a===b||b===c||a===c)continue
      assert(area(a,b,c)>0)
      faces[k++]=a;faces[k++]=b;faces[k++]=c
      join(a,b,c);join(b,c,a);join(c,a,b)
    }
    assert.equal(before-k,6*accepted,'Contraction changed the tile boundary')
    faces.length=k
    removed+=accepted;rounds++
    if(accepted<2)break
  }
  return {indices:faces,error,removed,rounds}
}
