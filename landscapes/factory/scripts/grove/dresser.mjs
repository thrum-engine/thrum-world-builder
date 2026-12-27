// A line is measured in plan, in metres. Walking uphill changes the length
// of a rail but never the station of a gate. Positive offsets lie to the
// right when following the points on the +Z-down map.
import assert from 'node:assert/strict'
import {mix} from './math.mjs'
import {crossingSpan} from './line-clearance.mjs'

const glb=file=>typeof file==='string'&&/\.glb$/i.test(file)
const modules=asset=>glb(asset)||Array.isArray(asset)&&asset.length>0&&asset.every(glb)
const finite=Number.isFinite
const epsilon=1e-7

function course(id,points,offset){
  const edges=points.slice(1).map(([a,b],i)=>{
    const [x,z]=points[i],d=Math.hypot(a-x,b-z)
    assert(d>=.01,id+' has coincident points')
    return {u:(a-x)/d,v:(b-z)/d}
  })
  // Intersect adjoining offset tangents, keeping every post at a corner
  // attached to both rails. Reject an inside turn which folds back.
  const line=points.map(([x,z],i)=>{
    const a=edges[i-1]??edges[i],b=edges[i]??a
    const dot=a.u*b.u+a.v*b.v
    assert(dot>-.99999,id+' doubles back at point '+i)
    const k=offset/(1+dot)
    return [x-k*(a.v+b.v),z+k*(a.u+b.u)]
  })
  let length=0
  const segments=edges.map(({u,v},i)=>{
    const [x,z]=line[i],[a,b]=line[i+1],start=length
    assert((a-x)*u+(b-z)*v>=.01,id+' folds at point '+i+'. Reduce the offset or open the bend.')
    length+=Math.hypot(a-x,b-z)
    return {x,z,a,b,u,v,start,end:length}
  })
  return {segments,length}
}

export function dresser(f,routes,inside){
  const {id,asset,rail,wall,spacing,radius,scale=1,yaw=0,offset=0,start=0,gaps=[]}=f
  const reference=routes.find(p=>p.id===f.path)
  assert((f.points!==undefined)!==(f.path!==undefined),id+' needs either points or a path ID')
  if(f.path!==undefined)assert(reference,id+' refers to unknown path '+f.path)
  const points=reference?.points??f.points
  assert(Array.isArray(points)&&points.length>=2&&points.every(inside),id+' needs at least two points in the survey')
  assert(modules(asset)&&finite(scale)&&scale>0&&finite(yaw)&&finite(offset),
    id+' needs a post GLB, positive scale and finite yaw and offset')
  assert(finite(radius)&&radius>=.025&&finite(spacing)&&spacing>2*radius&&spacing<=16,
    id+' needs a radius of at least 0.025 m and spacing greater than the diameter and at most 16 m')
  if(rail!==undefined){
    assert(rail&&modules(rail.asset)&&Object.keys(rail).every(k=>['asset','heights','scale'].includes(k))&&
      (rail.scale===undefined||finite(rail.scale)&&rail.scale>0),id+' rail needs a GLB and positive scale')
    assert(Array.isArray(rail.heights)&&rail.heights.length&&rail.heights.every((h,i)=>
      finite(h)&&h>0&&(!i||h>rail.heights[i-1])),id+' needs increasing positive rail heights')
  }
  if(wall!==undefined){
    assert(!rail&&wall&&modules(wall.asset)&&Object.keys(wall).every(k=>
      ['asset','height','step','datum','cap','scale','maxCourseChange'].includes(k)),id+' needs either a rail or a wall panel GLB')
    const {height,step,datum=0,cap=.08,scale=1}=wall
    assert([height,step,datum,cap,scale].every(finite)&&height>0&&step>=.01&&cap>=0&&scale>0,
      id+' needs positive wall height, step of at least 0.01 m, finite datum, non-negative cap and positive scale')
    assert(wall.maxCourseChange===undefined||Number.isSafeInteger(wall.maxCourseChange)&&wall.maxCourseChange>=0,
      id+' maxCourseChange must be a non-negative whole number of courses')
  }
  const member=wall?'panel':rail?'rail':null
  const {length,segments}=course(id,points,offset)
  const {end=length}=f
  assert(finite(start)&&finite(end)&&start>=0&&end<=length+epsilon&&end>start,id+' must fit within '+length+' m')
  assert(Array.isArray(gaps),id+' gaps must be pairs of distances along the line')
  const runs=[]
  let from=start
  for(const gap of gaps){
    assert(Array.isArray(gap)&&gap.length===2&&gap.every(finite)&&gap[0]>from+radius&&gap[1]>gap[0]&&gap[1]+radius<end,
      id+' gaps must be ordered openings between start and end')
    runs.push([from,gap[0]-radius])
    from=gap[1]+radius
  }
  runs.push([from,end])
  const posts=[],spans=[],bodies=[]
  // Rails meet at a post on every bend. Freestanding signs can span a
  // bend without forcing an extra pair of signs around a short segment.
  let edge=0,corner=0
  for(const [lo,hi] of runs){
    const stops=[lo]
    if(member)while(segments[corner]?.end<hi-epsilon){
      const {end}=segments[corner++]
      if(end>lo+epsilon)stops.push(end)
    }
    stops.push(hi)
    let prev
    for(let i=1;i<stops.length;i++){
      const a=stops[i-1],b=stops[i],count=Math.max(1,Math.ceil((b-a)/spacing-epsilon))
      for(let j=prev?1:0;j<=count;j++){
        const station=mix(a,b,j/count)
        while(edge+1<segments.length&&segments[edge].end<station-epsilon)edge++
        const e=segments[edge]
        const t=(station-e.start)/(e.end-e.start)
        const x=mix(e.x,e.a,t),z=mix(e.z,e.b,t)
        const angle=Math.atan2(e.v,e.u)*180/Math.PI+yaw
        assert(inside([x-radius,z-radius])&&inside([x+radius,z+radius]),id+' post outside survey at '+station+' m')
        const index=posts.length
        const p={id:id+'--post-'+index,center:[x,z],yaw:angle,station}
        if(prev&&member){
          const [u,v]=prev.center
          bodies.push({x:u,z:v,endX:x,endZ:z,id:member+'/'+id+'/'+spans.length,asset:member,owner:id,radius})
          spans.push([index-1,index])
        }else if(!member)bodies.push({x,z,id:'post/'+id+'/'+index,asset:'post',owner:id,radius})
        posts.push(p)
        prev=p
      }
    }
  }
  // A short remainder between a corner and a gate must not silently
  // produce coincident posts. Also reject overlap across distant runs.
  const bins=new Map(),cell=x=>Math.floor(x/(radius*2))
  for(const {center:[x,z],station} of posts){
    for(let i=cell(x)-1;i<=cell(x)+1;i++)for(let j=cell(z)-1;j<=cell(z)+1;j++)
      for(const [u,v] of bins.get(i+','+j)??[])
        assert(Math.hypot(u-x,v-z)>2*radius-epsilon,id+' posts overlap near '+station+' m. Move the gap or adjust spacing.')
    const key=cell(x)+','+cell(z)
    if(!bins.has(key))bins.set(key,[])
    bins.get(key).push([x,z])
  }
  const crossed=member&&crossingSpan(bodies)
  assert(!crossed,id+' crosses itself at '+crossed?.id+'. Open the bend or leave a gap.')
  return {...f,scale,length,posts,spans,bodies}
}
