// The game sets the top of the boards at each turn, in world metres.
// Equal levels make a deck. A change of level makes a flight of stairs
// with a full horizontal tread at each end, including on the inside bend.
import assert from 'node:assert/strict'
import {deckPoint,deckCorners,topOf} from '../world/deck.mjs'
import {mix} from './math.mjs'
import {crossingSpan} from './line-clearance.mjs'
import {requireValue} from './problems.mjs'

const finite=Number.isFinite
const glb=s=>typeof s==='string'&&/\.glb$/i.test(s)
const eps=1e-7

// Opposite sides of a tight switchback must not put different decks
// above the same point. Touching edges are fine.
function separate(a,b){
  return a.some(([x,z],i)=>{
    const [u,v]=a[(i+1)%4]
    return b.every(([p,q])=>(u-x)*(q-z)-(v-z)*(p-x)<=eps)
  })
}
function miter(a,b,u,v){
  if(!a||!b)return 0
  const denominator=1+a.u*b.u+a.v*b.v
  assert(denominator>.00001,'A walkway cannot double back. Open the bend.')
  return (v*(a.u+b.u)-u*(a.v+b.v))/denominator||0
}

export function walkway(f,routes,inside){
  const {id,width,tread,boardGap=0,asset,support:s,elevation,levels}=f
  const path=routes.find(p=>p.id===f.path)
  assert((f.points!==undefined)!==(f.path!==undefined)&&(!f.path||path),
    id+' needs points or a known path ID')
  const points=path?.points??f.points
  assert(Array.isArray(points)&&points.length>=2&&points.every(inside),id+' needs at least two points in the survey')
  assert(finite(width)&&width>=.7&&width<=12&&finite(tread)&&tread>=.15&&tread<=4,
    id+' needs width 0.7–12 m and tread 0.15–4 m')
  requireValue(boardGap===0||finite(boardGap)&&boardGap>=.001&&boardGap<=.012,
    id+' needs closed joints or a board gap of 1–12 mm','WALKWAY_GAP','features/'+id+'/boardGap',
    boardGap,{closed:0,min:.001,max:.012},'Omit boardGap or enter the opening in metres, e.g. 0.008.',{unit:'m'})
  assert(glb(asset)||Array.isArray(asset)&&asset.length&&asset.every(glb),id+' needs a board GLB or sequence')
  assert(s&&Object.keys(s).every(k=>['asset','spacing','inset','scale','braces'].includes(k))&&glb(s.asset)&&
    finite(s.spacing)&&s.spacing>=.5&&s.spacing<=8&&finite(s.inset)&&s.inset>0&&s.inset<width/2&&
    (s.braces===undefined||typeof s.braces==='boolean')&&
    (s.scale===undefined||finite(s.scale)&&s.scale>0),id+' needs a support GLB, spacing 0.5–8 m and inset from each side')
  assert(levels===undefined?finite(elevation):
    elevation===undefined&&Array.isArray(levels)&&levels.length===points.length&&levels.every(finite),
    id+' needs one elevation or a level at every point')
  const heights=levels??points.map(()=>elevation),half=width/2
  const runs=points.slice(1).map(([a,b],i)=>{
    const [x,z]=points[i],length=Math.hypot(a-x,b-z)
    assert(length>=.15,id+' has a short or zero span at point '+i)
    const count=Math.ceil(length/tread-eps),level=heights[i],dy=heights[i+1]-level
    assert(count>=2||!dy,id+' needs at least two treads for stairs at point '+i)
    return {x,z,u:(a-x)/length,v:(b-z)/length,length,half,level,count,rise:dy?dy/(count-1):0}
  })
  const bodies=[],corners=[]
  let boards=0
  for(const [i,r] of runs.entries()){
    const {x,z,u,v,length,count}=r
    r.enter=miter(runs[i-1],r,u,v)
    r.leave=miter(r,runs[i+1],u,v)
    const short=length-half*Math.abs(r.leave-r.enter)
    // At a turn and at a landing the end of the run stays flush.
    // Two boards lose half a gap each. An interior board loses a full gap.
    const trim=r.rise||count===1?0:count===2?boardGap/2:boardGap
    requireValue(short/count-trim>=.15-eps,id+' has a tread below 0.15 m at run '+i,
      'WALKWAY_TREAD','features/'+id+'/tread',short/count-trim,.15,
      'Open the bend, increase the tread or reduce the board gap.',{run:i,unit:'m'})
    const face=deckCorners(r)
    assert(face.every(inside),id+' extends outside the survey on run '+i)
    for(let j=0;j<i-1;j++)assert(separate(face,corners[j])||separate(corners[j],face),
      id+' overlaps itself at runs '+j+' and '+i)
    corners.push(face)
    const lo=-Math.abs(r.enter)*half,hi=length+Math.abs(r.leave)*half
    // Reserve room for the visible bridge, including the mitred corners.
    // This sweep clears growth. It never becomes a player obstacle.
    bodies.push({x:x+u*lo,z:z+v*lo,endX:x+u*hi,endZ:z+v*hi,radius:half,id:id+'--run-'+i,owner:id})
    boards+=count
  }
  const profile={...f,points,runs,bodies,boards,maxGrade:path?.maxGrade}
  if(f.guard!==undefined)profile.guards=guards(profile)
  return profile
}

// Minimise post count first, then the sum of squared lengths. At a fixed
// count this minimises variance, avoiding a long rail followed by a stub.
// In a flight only the centres of complete treads are valid stations.
function stairStops(id,a,b,count,short,long,spacing,diameter){
  const stations=[a]
  for(let i=0;i<count;i++){
    const t=(i+.5)/count
    if(t>a&&t<b)stations.push(t)
  }
  stations.push(b)
  const best=[{n:0,cost:0}]
  for(let i=1;i<stations.length;i++){
    for(let j=i-1;j>=0;j--){
      const step=stations[i]-stations[j]
      if(step*long>spacing+eps)break
      if(step*short<diameter||!best[j])continue
      const n=best[j].n+1,cost=best[j].cost+step*step
      if(!best[i]||n<best[i].n||n===best[i].n&&cost<best[i].cost)best[i]={n,cost,prev:j}
    }
  }
  const stops=[]
  for(let i=stations.length-1;i>0;i=best[i].prev){
    assert(best[i],id+' guard spacing must reach the next tread without overlapping posts')
    stops.push(stations[i])
  }
  return stops.reverse()
}

// Keep posts over solid wood. A deck with drainage gaps needs the same
// full treads under posts as a flight of stairs. At a shared cut the
// two adjacent treads are level and the pair of runs shares one post.
function guards({id,guard:g,runs,width,support,boardGap=0}){
  const valid=k=>k===undefined||finite(k)&&k>0
  assert(g&&Object.keys(g).every(k=>['side','inset','radius','asset','scale','rail'].includes(k))&&
    ['left','right','both'].includes(g.side)&&glb(g.asset)&&valid(g.scale)&&
    finite(g.radius)&&g.radius>=.025&&finite(g.inset)&&g.inset>=g.radius&&g.inset+g.radius<width/2,
    id+' needs a guard side, GLB and enough inset for the post radius')
  const {rail,radius,inset}=g
  assert(rail&&Object.keys(rail).every(k=>['asset','heights','scale'].includes(k))&&
    glb(rail.asset)&&valid(rail.scale)&&Array.isArray(rail.heights)&&rail.heights.length&&
    rail.heights.every((h,i)=>finite(h)&&h>0&&(!i||h>rail.heights[i-1])),
    id+' guard needs a rail GLB and increasing positive heights')
  const posts=[],bodies=[],spacing=support.spacing
  for(const sign of g.side==='both'?[-1,1]:[g.side==='left'?-1:1]){
    const side=sign*(width/2-inset)
    let prev
    for(const [index,r] of runs.entries()){
      const {count,u,v}=r
      const d=(r.leave-r.enter)*side
      const short=r.length+(g.side==='both'?-Math.abs(d):d)
      const long=r.length+(g.side==='both'?Math.abs(d):d)
      const a=index?0:.5/count,b=index===runs.length-1?1-.5/count:1
      assert(b>a,id+' guard needs two or more boards')
      const pitch=Math.hypot(1,Math.max(Math.abs(r.enter),Math.abs(r.leave)))
      const gap=r.rise||count===1?0:boardGap
      if(r.rise||gap||!index||index===runs.length-1)assert(short/count-gap>=2*radius*pitch-1e-6,
        id+' guard overhangs its board. Use a smaller post or a deeper tread.')
      const stops=[]
      if(!index)stops.push(a)
      if(!r.rise&&!gap){
        const n=Math.ceil((b-a)*long/spacing)
        for(let i=1;i<=n;i++)stops.push(mix(a,b,i/n))
      }else stops.push(...stairStops(id,a,b,count,short,long,spacing,2*radius))
      for(const t of stops){
        const [x,z]=deckPoint(r,t,side)
        const p={x,z,u,v,level:topOf(r,t)}
        if(prev){
          assert(Math.hypot(x-prev.x,z-prev.z)>=radius*2,id+' guard posts overlap. Increase spacing.')
          bodies.push({x:prev.x,z:prev.z,endX:x,endZ:z,radius,asset:'rail',owner:id,
            id:'rail/'+id+'/'+bodies.length,start:posts.length-1,end:posts.length,deck:true,step:Math.abs(r.rise)})
        }
        posts.push(p)
        prev=p
      }
    }
  }
  assert(!crossingSpan(bodies),id+' guard rails cross. Open the bend.')
  return {posts,bodies}
}
