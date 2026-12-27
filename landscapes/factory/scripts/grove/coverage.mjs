// A playtest can be visually impressive while covering the same small
// piece of ground twice. Measure proximity to real player samples, then
// use the untouched part of the controller's mask for a new walk.
import assert from 'node:assert/strict'
const round=n=>+n.toFixed(3)
const length=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])

export function coverageGrid(reach,mask,margin,wet){
  const {size:[w,h],bounds:[l,t,r,b],cell:[sx,sz]}=reach
  assert(mask.length===w*h&&sx>0&&sz>0&&Math.abs(w*sx-(r-l))<.001&&Math.abs(h*sz-(b-t))<.001,'Invalid reach grid')
  const point=k=>[l+(k%w+.5)*sx,t+(Math.floor(k/w)+.5)*sz]
  const index=(x,z)=>x<l||z<t||x>=r||z>=b?-1:Math.floor((x-l)/sx)+w*Math.floor((z-t)/sz)
  const penalty=new Float32Array(w*h),shore=new Uint8Array(w*h)
  let count=0
  for(let k=0;k<mask.length;k++)if(mask[k]>=2){
    count++
    const [x,z]=point(k)
    const gap=margin?.(x,z)
    penalty[k]=gap==null?0:Math.min(1,Math.max(0,1-gap/5))
    shore[k]=Number(!!wet?.(x,z))
  }
  assert(count>0&&count===reach.reachable,'Unexpected reachable cell count')
  const visit=(hit,points,radius=3)=>{
    assert(hit.length===mask.length&&radius>0)
    const d2=radius**2
    for(const [x,z] of points){
      assert(Number.isFinite(x+z)&&index(x,z)>=0,'Movement outside reach bounds')
      const a=Math.max(0,Math.floor((x-radius-l)/sx)),c=Math.min(w-1,Math.floor((x+radius-l)/sx))
      const q=Math.max(0,Math.floor((z-radius-t)/sz)),p=Math.min(h-1,Math.floor((z+radius-t)/sz))
      for(let j=q;j<=p;j++){
        const d=d2-(t+(j+.5)*sz-z)**2
        for(let i=a;i<=c;i++){
          const k=j*w+i
          if(mask[k]>=2&&!hit[k]&&(l+(i+.5)*sx-x)**2<=d)hit[k]=1
        }
      }
    }
  }
  function area(hit){
    const n=hit.reduce((s,v)=>s+v,0)
    return {cells:n,m2:round(n*sx*sz),percent:round(100*n/count)}
  }
  return {mask,index,point,visit,area,shore,penalty,reach,margin}
}

export function distanceOffTrail(points,margin){
  let travel=0,off=0,furthest=0
  for(let i=1;i<points.length;i++){
    const [x,z]=points[i],last=points[i-1],d=length(points[i],last)
    travel+=d
    if(!margin)continue
    const n=Math.max(1,Math.ceil(d/.15))
    for(let j=0;j<n;j++){
      const u=(j+.5)/n
      const gap=margin(x*u+last[0]*(1-u),z*u+last[1]*(1-u))
      furthest=Math.max(furthest,gap)
      if(gap>3)off+=d/n
    }
  }
  return {sampledM:round(travel),offTrailM:margin?round(off):null,furthestM:margin?round(furthest):null}
}

// Measure a change in heading over a local stretch of path. A small
// angular cost on an A* step alone misses reversals at successive goals.
export function worstTurn(points,span=1.6){
  let worst=0
  for(let i=1;i<points.length-1;i++){
    const [x,z]=points[i]
    let a=i-1,b=i+1
    while(a>0&&length(points[a],points[i])<span)a--
    while(b<points.length-1&&length(points[b],points[i])<span)b++
    const u=x-points[a][0],v=z-points[a][1],h=points[b][0]-x,k=points[b][1]-z
    const theta=Math.abs(Math.atan2(u*k-v*h,u*h+v*k))
    worst=Math.max(worst,theta)
  }
  return round(180*worst/Math.PI)
}

// Score several different directions. A clear endpoint on a mask alone
// cannot guarantee a good walk. Ask the same continuous navigator as
// the game capture for a path and count its gain before accepting.
export function propose(grid,covered,eye,budget,navigate){
  const {mask,index,penalty,shore,visit,area,reach}=grid
  const [l,t,r,b]=reach.bounds
  const spawn=[eye[0],eye[2]]
  assert(index(...spawn)>=0&&budget>=5&&Number.isFinite(budget))
  let hit=covered.slice(),path={points:[spawn],metres:0},stops=[]
  const before=area(covered).cells
  if(before===reach.reachable)return {path,stops,hit}
  visit(hit,[spawn])
  const open=(x,z)=>mask[index(x,z)]>=2
  for(let round=0;round<12;round++){
    const room=budget-path.metres
    if(room<5)break
    const [x,z]=path.points.at(-1),a=path.points.at(-9)??spawn
    const heading=Math.atan2(x-a[0],a[1]-z)
    const candidates=[]
    for(let n=0;n<36;n++){
      const angle=n*Math.PI/18
      const turn=round?Math.cos(heading-angle):1
      if(turn<-.84)continue
      const dx=Math.sin(angle),dz=-Math.cos(angle)
      const span=Math.min(room,17),stride=span/16
      let score=0
      for(let i=1;i<=16;i++){
        const d=stride*i,u=x+dx*d,v=z+dz*d
        if(u<l+1.6||v<t+1.6||u>r-1.6||v>b-1.6)break
        for(const lane of [-1.6,0,1.6]){
          const k=index(u+lane*dz,v-lane*dx)
          if(!(mask[k]>=2)){score-=.21;continue}
          score+=(hit[k]?-.16:1)-.59*shore[k]-.34*penalty[k]
        }
        if(i<10||i%2||!open(u,v)||!open(u+.52,v)||!open(u-.52,v)||!open(u,v+.52)||!open(u,v-.52))continue
        const k=index(u,v)
        // Leave the player room to follow through a turn at the survey
        // edge. They can still look out at, or walk to, the boundary.
        const side=Math.min(u-l,r-u,v-t,b-v)
        const ahead=Math.min(u+dx*4-l,r-u-dx*4,v+dz*4-t,b-v-dz*4)
        const edge=Math.max(0,5-side)+Math.max(0,2-ahead)
        let beyond=0
        for(let j=3;j<=Math.min(room-d,18);j+=3){
          const q=index(u+j*dx,v+j*dz)
          if(mask[q]>=2&&!hit[q])beyond+=1.3
        }
        candidates.push({stop:[+u.toFixed(3),+v.toFixed(3),.9],
          score:score*stride+turn*4-7*shore[k]-5*penalty[k]-6*hit[k]+beyond-3.1*edge})
      }
    }
    const tried=[]
    let selected,best=-Infinity
    for(const row of candidates.sort((a,b)=>b.score-a.score)){
      if(tried.some(q=>length(row.stop,q)<3))continue
      if(tried.length>=7)break
      tried.push(row.stop)
      let goals=[...stops,row.stop]
      let next
      try{next=navigate({eye},goals)}catch(err){
        if(!/No traversable route near/.test(err.message))throw err
        continue
      }
      if(next.metres>budget+.1||next.metres<path.metres+2)continue
      // A hard turn often means we reached the end of a little corridor
      // and doubled straight back. Relax the previous goal, never the
      // collision checks, and keep the new goal if the approach improves.
      if(stops.length&&Math.max(worstTurn(next.points),worstTurn(next.points,0))>90){
        const relaxed=goals.slice()
        relaxed[relaxed.length-2]=[...goals.at(-2).slice(0,2),3.6]
        try{
          const alt=navigate({eye},relaxed)
          if(alt.metres<=budget+.1&&alt.metres>=path.metres+2&&Math.max(worstTurn(alt.points),worstTurn(alt.points,0))<
            Math.max(worstTurn(next.points),worstTurn(next.points,0))){next=alt;goals=relaxed}
        }catch(error){if(!/No traversable route near/.test(error.message))throw error}
      }
      const fresh=covered.slice()
      visit(fresh,next.points)
      const gain=area(fresh).m2-area(hit).m2
      if(gain<1.5&&room<23)continue
      const bend=worstTurn(next.points),tip=worstTurn(next.points,0)
      if(bend>108||tip>115)continue
      const merit=gain-.9*Math.max(0,bend-59)-.65*Math.max(0,tip-52)
      if(merit>best){
        best=merit
        selected={path:next,stops:goals,hit:fresh}
      }
      if(bend<70&&tip<65)break
    }
    if(!selected)break
    ;({path,stops,hit}=selected)
  }
  if(area(hit).cells<=before)return {path:{points:[spawn],metres:0},stops:[],hit:covered.slice()}
  return {path,stops,hit}
}
