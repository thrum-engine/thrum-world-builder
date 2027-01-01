// Is an outfit still whole? Every loose thread against the length it was cut to, and every hem against the cloth above it. One yardstick for the
// trial before publishing (trial.mjs) and for the page itself (pagecheck.js).

const TOO_LONG=1.3,SLACK=.004 // times its cut length and at least so many metres: a few millimetres on a very short thread are no tear
const IN=.045,FOLDED=.55      // a hem is turned up where it lies nearer than this share to the cloth 45 mm further in

// For every point on a hem of loose cloth: the point 45 mm further in on its piece, how far apart the two were cut, and how many metres of hem it stands for.
export function hemsOf(head,A){
  const hems=[]
  for(const g of head.garments){
    const mix=A[g.name+'.mix'],share=A[g.name+'.share'],part=A[g.name+'.part'],uv=A[g.name+'.uv'],on=g.parts.map(()=>new Map())
    for(let i=0;i<part.length;i++)if(share[8*i]>30000&&!on[part[i]].has(mix[8*i]))on[part[i]].set(mix[8*i],[uv[2*i],uv[2*i+1]])
    on.forEach((points,k)=>{
      if(!head.fabrics[g.parts[k].fabric]||head.fabrics[g.parts[k].fabric].tight)return
      const all=[...points],edge=all.filter(([i])=>A.clothDeep[i]<1e-6)
      for(const [i,[u,v]] of all){
        if(!(A.clothDeep[i]<1e-6))continue
        let best=[.012]
        for(const [j,[a,b]] of all){const d=Math.hypot(a-u,b-v-IN);if(d<best[0])best=[d,j,Math.hypot(a-u,b-v)]}
        const [,a=0,b=a]=edge.map(([,[a,b]])=>Math.hypot(a-u,b-v)).sort((a,b)=>a-b)
        if(best.length>1)hems.push({i,j:best[1],l:best[2],wide:(a+b)/2,garment:g.name,part:g.parts[k].name})
      }
    })
  }
  return hems
}

// Every side of a triangle of loose cloth: its two points and how long it was cut. Bands are cut short on purpose, so they are left out.
export function threadsOf(A){
  // Two sides of a triangle on the cutting table are its thread numbers the other way round.
  const E=new Map(),T=A.tri,F=new Float32Array(T.buffer,T.byteOffset,T.length)
  for(let r=0;r<T.length;r+=12){
    const [p,q,u,v]=F.subarray(r+4,r+8),d=p*v-q*u,b=[v/d,-u/d],c=[-q/d,p/d]
    for(const [i,j,l] of [[T[r],T[r+1],Math.hypot(...b)],[T[r],T[r+2],Math.hypot(...c)],[T[r+1],T[r+2],Math.hypot(b[0]-c[0],b[1]-c[1])]])E.set(Math.min(i,j)*65536+Math.max(i,j),[i,j,l])
  }
  return [...E.values()]
}

export function ruler(head,A){
  const threads=threadsOf(A),hems=hemsOf(head,A)
  const far=(x,i,j)=>Math.hypot(x[4*i]-x[4*j],x[4*i+1]-x[4*j+1],x[4*i+2]-x[4*j+2])
  return {threads,hems,
    // x: four numbers a point, as the solver keeps them
    look(x){
      let over=0,longest=0,at=-1
      for(const [i,j,l] of threads){
        const d=far(x,i,j)
        if(d-l<SLACK)continue
        if(!(d<=TOO_LONG*l))over++
        if(!(d/l<=longest)){longest=d/l;at=i}
      }
      const turned=hems.filter(h=>!(far(x,h.i,h.j)>FOLDED*h.l))
      return {over,longest,at,turned}
    }}
}

// Every opening of a garment goes round something: an arm, a leg, the neck, the trunk. `round(x,J,on)` says which of them no longer do, for a cloth `x` on a body with
// the joints `J`. An arm that has come out through its sleeve leaves every thread as long as before, so nothing else would tell. `on`: whether each garment is worn.
export function openingsOf(head,A){
  const T=A.tri,sides=new Map(),out=[]
  for(let r=0;r<T.length;r+=12)for(const [i,j] of [[T[r],T[r+1]],[T[r+1],T[r+2]],[T[r+2],T[r]]])sides.set(i*65536+j,[i,j])
  const next=new Map();for(const [k,[i,j]] of sides)if(!sides.has(j*65536+i))next.set(i,j)
  const ns=A.skinRest.length/4,R=A.skinRest,own=A.ownAt
  while(next.size){
    const loop=[];let i=next.keys().next().value
    while(next.has(i)){loop.push(i);const j=next.get(i);next.delete(i);i=j}
    if(loop.length<12)continue
    const P=loop.map(i=>[own[4*i],own[4*i+1],own[4*i+2]]),c=[0,1,2].map(k=>P.reduce((a,p)=>a+p[k],0)/P.length),n=[0,0,0]
    P.forEach((p,k)=>{const q=P[(k+1)%P.length],a=p.map((v,d)=>v-c[d]),b=q.map((v,d)=>v-c[d]);n[0]+=a[1]*b[2]-a[2]*b[1];n[1]+=a[2]*b[0]-a[0]*b[2];n[2]+=a[0]*b[1]-a[1]*b[0]})
    const l=Math.hypot(...n)||1;for(let k=0;k<3;k++)n[k]/=l
    // The skin it goes round when the garment is put on.
    const core=[];for(let s=0;s<ns;s++){const d=(R[4*s]-c[0])*n[0]+(R[4*s+1]-c[1])*n[1]+(R[4*s+2]-c[2])*n[2];if(Math.abs(d)<.02&&winds(P,[R[4*s],R[4*s+1],R[4*s+2]],n))core.push(s)}
    if(core.length<6||c[1]<head.measures.crotch_y&&Math.abs(c[0])<.03)continue // a skirt goes round two legs, which stride out of its hem and back
    const k=head.garments.findIndex(g=>loop[0]>=g.points[0]&&loop[0]<g.points[1]),side=c[0]>.06?' left':c[0]<-.06?' right':''
    out.push({name:`${head.garments[k]?.name} ${(100*c[1]).toFixed(0)}${side}`,garment:k,loop,core,n})
  }
  return {out,round(x,J,on){
    return out.filter(({garment,loop,core,n})=>{
      if(on&&!on[garment])return false
      const c=[0,0,0],m=[0,0,0]
      for(const s of core)for(let k=4*s;k<4*s+4;k++){const w=A.skinWeight[k]/core.length,b=16*A.skinBone[k];if(w)for(let d=0;d<3;d++){c[d]+=w*(J[b+d]*R[4*s]+J[b+4+d]*R[4*s+1]+J[b+8+d]*R[4*s+2]+J[b+12+d]);m[d]+=w*(J[b+d]*n[0]+J[b+4+d]*n[1]+J[b+8+d]*n[2])}}
      const l=Math.hypot(...m)||1
      return !winds(loop.map(i=>[x[4*i],x[4*i+1],x[4*i+2]]),c,m.map(v=>v/l))
    }).map(o=>o.name)
  }}
}

// Whether a loop goes once round a line through `c` along `n`.
function winds(P,c,n){
  const u=Math.abs(n[0])<.9?[1,0,0]:[0,1,0],d=u[0]*n[0]+u[1]*n[1]+u[2]*n[2];for(let k=0;k<3;k++)u[k]-=d*n[k]
  const l=Math.hypot(...u);for(let k=0;k<3;k++)u[k]/=l
  const v=[n[1]*u[2]-n[2]*u[1],n[2]*u[0]-n[0]*u[2],n[0]*u[1]-n[1]*u[0]],at=p=>{const a=p[0]-c[0],b=p[1]-c[1],e=p[2]-c[2];return Math.atan2(a*v[0]+b*v[1]+e*v[2],a*u[0]+b*u[1]+e*u[2])}
  let sum=0,was=at(P.at(-1))
  for(const p of P){const now=at(p);let d=now-was;d-=2*Math.PI*Math.round(d/(2*Math.PI));sum+=d;was=now}
  return Math.abs(sum)>Math.PI
}
