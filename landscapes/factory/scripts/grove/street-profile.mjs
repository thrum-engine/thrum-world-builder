// Street design and independent travel checks, in metres. A station is
// the distance along the centreline. A positive offset is on the right
// when walking in increasing station order (+X east, -Z north).
import {clamp,mix} from './math.mjs'
import {sample} from '../world/terrain.mjs'
import {requireValue} from './problems.mjs'
import {traverse} from './path-profile.mjs'

const length=([x,z],[a,b])=>Math.hypot(a-x,b-z)
export function lineOf(points){
  const stations=[0],segments=[]
  for(let i=1;i<points.length;i++){
    const [x,z]=points[i-1],[a,b]=points[i],run=length(points[i-1],points[i])
    const start=stations.at(-1),end=start+run
    segments.push({start,end,x,z,tx:(a-x)/run,tz:(b-z)/run})
    stations.push(end)
  }
  function at(station,offset=0){
    const s=clamp(station,0,stations.at(-1))
    let l=0,r=segments.length-1
    while(l<r){
      const m=(l+r)>>1
      if(segments[m].end<s)l=m+1
      else r=m
    }
    const {x,z,tx,tz,start}=segments[l]
    return [x+tx*(s-start)-tz*offset,z+tz*(s-start)+tx*offset]
  }
  return {at,points,segments,stations,length:stations.at(-1)}
}

export function tangent(line,s,span=1){
  const [a,b]=line.at(s-span),[x,z]=line.at(s+span),run=Math.hypot(a-x,b-z)
  return [(x-a)/run,(z-b)/run]
}

// Alternating tangent straights joined by semicircles. The ends and
// their elevations stay pinned as extra road length is added to a climb.
function zigzag(a,b,distance,bends,sign){
  const d=length(a,b),u=(b[0]-a[0])/d,v=(b[1]-a[1])/d
  const radius=d/(2*bends)
  const reach=Math.max(0,(distance-Math.PI*d/2)/(2*bends))
  const points=[a]
  const add=(x,z)=>points.push([a[0]+x*u-z*v,a[1]+x*v+z*u])
  const samples=Math.max(12,Math.ceil(Math.PI*radius/2))
  for(let i=0;i<bends;i++){
    if(reach>0)add(2*i*radius,sign*reach)
    for(let j=1;j<=samples;j++){
      if(j===samples&&!reach&&i===bends-1)break
      const t=Math.PI*j/samples
      add((2*i+1-Math.cos(t))*radius,sign*(reach+Math.sin(t)*radius))
    }
    sign*=-1
  }
  points.push(b)
  return lineOf(points)
}

function roundedCorners(points,width){
  const out=[points[0]]
  for(let i=1;i<points.length-1;i++){
    const a=points[i-1],b=points[i],c=points[i+1]
    const left=length(a,b),right=length(b,c)
    const cut=Math.min(left*.43,right*.43,width*1.6)
    const incoming=b.map((v,k)=>mix(v,a[k],cut/left))
    const outgoing=b.map((v,k)=>mix(v,c[k],cut/right))
    const n=Math.max(2,Math.ceil(cut*1.5))
    for(let j=0;j<=n;j++){
      const t=j/n
      out.push(b.map((v,k)=>mix(mix(incoming[k],v,t),mix(v,outgoing[k],t),t)))
    }
  }
  out.push(points.at(-1))
  return out
}

function initial(street,world,data){
  const line=lineOf(street.kind==='road'?roundedCorners(street.points,street.width):street.points)
  const ground=([x,z])=>sample(data,world,x,z)
  const a=street.points[0],b=street.points.at(-1),start=ground(a),end=ground(b)
  const rise=Math.abs(end-start)
  if(street.kind!=='road'||rise<=line.length*street.maxGrade*.9||street.points.length!==2||street.switchbacks===false)return {line,bends:0}
  const {origin:[x,z],width,length:extent}=world.grid
  const margin=street.width/2+1,wet=world.river.enabled!==false
  let best
  for(let n=1;n<=6&&line.length/(2*n)>=1.25*street.width;n++){
    for(const dir of [1,-1]){
      // The inner tyre follows a shorter radius than the centreline.
      // Leave one grid diagonal plus the wheel offset before fitting a
      // climb. Otherwise a lawful centre can hide a steep inside wheel.
      const radius=line.length/(2*n),marginSlope=(radius-2.25)/radius
      const target=rise/(street.maxGrade*.91*marginSlope)
      const trial=zigzag(a,b,target,n,dir)
      let cost=0,clear=true
      for(let s=0;s<trial.length&&clear;s++){
        const [u,v]=trial.at(s)
        if(u<x+margin||u>x+width-margin||v<z+margin||v>z+extent-margin){clear=false;break}
        const level=ground([u,v])
        if(wet&&level<=(world.river.datum??0)-v*world.river.fall){clear=false;break}
        cost+=Math.abs(level-mix(start,end,s/trial.length))
      }
      cost+=n*street.width
      if(clear&&(!best||cost<best.cost))best={line:trial,bends:n,cost}
    }
  }
  return best??{line,bends:0}
}

// Fit a gentle vertical curve, pinning terminal elevations. At each
// station stay inside both the permitted rise since the last station and
// the cone of heights still able to reach the final one. Heat smoothing
// then averages neighbouring slopes without crossing the grade limit.
function fitted(line,ground,street){
  const n=Math.ceil(line.length),step=line.length/n
  const heights=Array.from({length:n+1},(_,i)=>ground(...line.at(i*step)))
  const a=heights[0],b=heights[n]
  const base=(b-a)/line.length
  requireValue(Math.abs(base)<street.maxGrade*.95,street.id+' needs more run for the elevation change.',
    'STREET_GRADE','settlement/streets/'+street.id,Math.abs(base),street.maxGrade,
    'Extend the route along the contours, move an endpoint or enable switchbacks.',{unit:'rise/run'})
  const cap=Math.max(street.maxGrade*.76,Math.abs(base))
  for(let i=1;i<n;i++){
    const reach=step*cap,remaining=(n-i)*reach
    heights[i]=clamp(heights[i],Math.max(heights[i-1]-reach,b-remaining),Math.min(heights[i-1]+reach,b+remaining))
  }
  for(let pass=0;pass<22;pass++){
    let left=heights[0]
    for(let i=1;i<n;i++){
      const y=heights[i]
      heights[i]=.25*(left+2*y+heights[i+1])
      left=y
    }
  }
  const residual=heights.map((y,i)=>y-mix(a,b,i/n))
  let gain=1
  for(let i=1;i<=n;i++){
    if(i===n||street.kind!=='road')continue
    const curvature=(residual[i-1]+residual[i+1]-2*residual[i])/(step*step)
    if(curvature===0)continue
    const acceleration=curvature<0?10:17
    gain=Math.min(gain,.58*acceleration/(street.speed*street.speed*Math.abs(curvature)))
  }
  const levels=residual.map((v,i)=>mix(a,b,i/n)+gain*v)
  function level(m){
    const t=clamp(m/step,0,n),i=Math.min(n-1,Math.floor(t))
    return mix(levels[i],levels[i+1],t-i)
  }
  return {level,steps:n,step}
}

export function designStreet(street,world,data){
  const {line,bends}=initial(street,world,data)
  const profile=fitted(line,(x,z)=>sample(data,world,x,z),street)
  if(bends){
    const a=profile.level(0),b=profile.level(line.length)
    profile.level=d=>mix(a,b,clamp(d/line.length))
  }
  return {street,line,bends,...profile}
}

export function inspectStreet(design,world,ground,resolution=1){
  const {street,line,bends,steps,step}=design
  const {id,kind,width,speed,maxGrade:limit}=street
  const centerline=Array.from({length:steps+1},(_,i)=>{
    const [x,z]=line.at(i*step)
    return [x,ground(x,z),z]
  })
  let minCrest=Infinity,minDip=Infinity,maxGrade=0,worst=null,crestAt=null,dipAt=null
  // Check continuous ascent over every triangle along the two wheel
  // tracks. Measure changes in pitch over a one-metre suspension span.
  for(const offset of [0,-Math.min(.83,width*.26),Math.min(.83,width*.26)]){
    for(let i=1;i<line.stations.length;i++){
      const s=line.stations[i-1],t=line.stations[i]
      const a=line.at(s),b=line.at(t),u=(b[0]-a[0])/(t-s),v=(b[1]-a[1])/(t-s)
      const shift=([x,z])=>[x-v*offset,z+u*offset]
      let prior
      traverse(world.grid,shift(a),shift(b),(x,z,fraction)=>{
        const y=ground(x,z)
        if(prior){
          const grade=Math.abs(y-prior.y)/((fraction-prior.fraction)*(t-s))
          if(grade>maxGrade){maxGrade=grade;worst=[x,z]}
        }
        prior={y,fraction}
      },resolution)
    }
  }
  for(let i=1;i<steps;i++){
    const dy=centerline[i-1][1]+centerline[i+1][1]-2*centerline[i][1]
    if(Math.abs(dy)<1e-6)continue
    const radius=step*step/Math.abs(dy)
    if(dy>0&&radius<minDip){minDip=radius;dipAt=line.at(i*step)}
    if(dy<0&&radius<minCrest){minCrest=radius;crestAt=line.at(i*step)}
  }
  const finite=v=>Number.isFinite(v)?v:null
  const limits=kind==='road'?{crest:speed*speed/10,dip:speed*speed/17}:null
  const clear=maxGrade<=limit+1e-6&&(!limits||minCrest>=limits.crest&&minDip>=limits.dip)
  return {id,kind,width,speed,length:line.length,bends,centerline,maxGrade,worst,limit,
    minCrest:finite(minCrest),minDip:finite(minDip),crestAt,dipAt,limits,clear}
}
