// Sample a swept organ densely, then spend segments where they can be
// seen. An edge must stay close on every rail (or pose) and must not hide
// a turn or run backwards. The shortest valid path uses the fewest rings.
// Equal counts favour the path with less squared error.
import assert from 'node:assert/strict'
export function stations(rails,{distance,turn,maxSpan=1,pins=[]}){
  const n=rails[0]?.length
  assert(n>=2&&rails.every(r=>r.length===n),'Use matching rail samples')
  assert(distance>0&&turn>0&&turn<=Math.PI*.5&&maxSpan>0&&maxSpan<=1)
  const locks=new Set(pins)
  for(const k of locks)assert(Number.isInteger(k)&&k>=0&&k<n)
  const count=new Uint32Array(n),cost=new Float64Array(n),previous=new Uint32Array(n)
  const span=Math.max(1,Math.floor((n-1)*maxSpan)),limit=distance**2,cos=Math.cos(turn)
  function error(i,j){
    let sum=0
    for(const rail of rails){
      const a=rail[i],b=rail[j]
      const x=b.x-a.x,y=b.y-a.y,z=b.z-a.z
      const length=x*x+y*y+z*z
      if(length<1e-20)return Infinity
      for(let k=i+1;k<=j;k++){
        const p=rail[k],q=rail[k-1],dx=p.x-q.x,dy=p.y-q.y,dz=p.z-q.z
        const aim=x*dx+y*dy+z*dz
        if(aim<0||aim*aim<cos*cos*length*(dx*dx+dy*dy+dz*dz))return Infinity
        if(k===j)continue
        const u=p.x-a.x,v=p.y-a.y,w=p.z-a.z
        const d=(u*x+v*y+w*z)/length
        const e=(u-x*d)**2+(v-y*d)**2+(w-z*d)**2
        if(e>limit)return Infinity
        sum+=e
      }
    }
    return sum
  }
  let anchor=0
  for(let j=1;j<n;j++){
    count[j]=count[j-1]+1;cost[j]=cost[j-1];previous[j]=j-1
    for(let i=j-2;i>=Math.max(anchor,j-span);i--){
      if(count[i]+1>count[j])continue
      const value=cost[i]+error(i,j)
      if(!Number.isFinite(value)||count[i]+1===count[j]&&value>=cost[j])continue
      count[j]=count[i]+1;cost[j]=value;previous[j]=i
    }
    if(locks.has(j))anchor=j
  }
  const result=[]
  for(let j=n-1;j;j=previous[j])result.push(j)
  return result.concat(0).reverse()
}


// Preserve base and tip and fit the inner joints to the whole arc. The
// chord parameter is measured along the strand, because the growth
// parameter may be very slow near the heel. The same parameter for
// both rails keeps the roll from shearing the blade.
export function fitPair(guides,keys,strength=1){
  assert(guides.length===2&&guides[0].length===guides[1].length)
  assert(keys.length>=2&&keys[0]===0&&keys.at(-1)===guides[0].length-1&&
    keys.every((k,i)=>Number.isInteger(k)&&(!i||k>keys[i-1])))
  assert(strength>=0&&strength<=1)
  const n=keys.length,mid=guides[0].map((p,i)=>p.clone().lerp(guides[1][i],.5))
  const diag=new Float64Array(n),off=new Float64Array(n)
  const corrections=guides.map(()=>keys.map(()=>guides[0][0].clone().set(0,0,0)))
  for(let k=1;k<n;k++){
    const a=keys[k-1],b=keys[k]
    const axis=mid[b].clone().sub(mid[a]),length=axis.lengthSq()
    assert(length>1e-18,'The retained rail doubled back on itself')
    for(let i=a;i<=b;i++){
      const left=i>a?mid[i].distanceTo(mid[i-1]):0
      const right=i<b?mid[i].distanceTo(mid[i+1]):0
      const weight=(left+right)*.5
      const t=Math.max(0,Math.min(1,mid[i].clone().sub(mid[a]).dot(axis)/length))
      const u=1-t
      diag[k-1]+=weight*u*u;diag[k]+=weight*t*t;off[k-1]+=weight*u*t
      for(const [j,g] of guides.entries()){
        const delta=g[i].clone().sub(g[a].clone().lerp(g[b],t))
        corrections[j][k-1].addScaledVector(delta,weight*u)
        corrections[j][k].addScaledVector(delta,weight*t)
      }
    }
  }
  // Normal equations are tridiagonal. Each sample touches just the
  // two adjacent stations. End corrections are fixed at zero.
  for(let i=2;i<n-1;i++){
    const f=off[i-1]/diag[i-1]
    diag[i]-=off[i-1]*f
    for(const c of corrections)c[i].addScaledVector(c[i-1],-f)
  }
  for(const c of corrections){
    c[0].set(0,0,0);c[n-1].set(0,0,0)
    for(let i=n-2;i>0;i--)c[i].addScaledVector(c[i+1],-off[i]).multiplyScalar(1/diag[i])
  }
  return new Map(keys.map((k,i)=>[k,guides.map((g,j)=>
    g[k].clone().addScaledVector(corrections[j][i],strength))]))
}

