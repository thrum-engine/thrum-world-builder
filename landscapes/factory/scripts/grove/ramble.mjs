// A playtest can ask to start at a landmark and visit rough areas of
// interest. Find a low-cost walk in the finished landscape. A failure is
// reported to the caller, never solved by moving a tree or grading the bank.
import assert from 'node:assert/strict'
import {read} from './read.mjs'
import {scout} from './scout.mjs'
import {lineOfSight} from './sight.mjs'
import {walkingSurface} from './layout.mjs'
import {deckPoint} from '../world/deck.mjs'
import {requireValue} from './problems.mjs'
import {visitStops,constrainStop} from './visit.mjs'

const length=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])
const offsets=[[0,-1],[-1,-1],[1,-1],[-1,0],[1,0],[-1,1],[1,1],[0,1]]
export function queue(){
  const nodes=[]
  return {
    add(point){
      let j=nodes.length
      while(j>0){
        const i=(j-1)>>1
        if(nodes[i].priority<=point.priority)break
        nodes[j]=nodes[i];j=i
      }
      nodes[j]=point
    },
    take(){
      if(!nodes.length)return
      const result=nodes[0],swap=nodes.pop()
      if(nodes.length){
        let j=0
        while(j*2+1<nodes.length){
          let i=j*2+1
          if(i+1<nodes.length&&nodes[i+1].priority<nodes[i].priority)i++
          if(nodes[i].priority>=swap.priority)break
          nodes[j]=nodes[i];j=i
        }
        nodes[j]=swap
      }
      return result
    }
  }
}

// A path can follow a contour line on a rock face with zero measured
// rise. The controller still sees a wall. Check both gradients under
// the moving foot and leave clearance for its uphill shoulder.
export function footing(height,a,b,radius,maxGrade=1,grid,admits,onSlope){
  const reach=Math.min(.126,radius*.46)
  const limit=(2*reach*maxGrade)**2
  const dx=b[0]-a[0],dz=b[1]-a[1]
  function check(t){
    const x=a[0]+t*dx,z=a[1]+t*dz
    if(admits&&!admits(x,z))return false
    // Board pitch and step height are checked over each complete tread.
    // A riser is a step, never a slope inferred from a terrain gradient.
    if(height.deck?.(x,z)!==undefined)return true
    const ground=height.ground??height
    const u=ground(x+reach,z)-ground(x-reach,z)
    const v=ground(x,z+reach)-ground(x,z-reach)
    const squared=u*u+v*v
    if(squared<=limit)return true
    onSlope?.(x,z,Math.sqrt(squared)/(2*reach))
    return false
  }
  if(!check(0)||!check(1))return false
  if(!grid){
    const n=Math.max(1,Math.ceil(length(a,b)/reach))
    for(let i=1;i<n;i++)if(!check(i/n))return false
    return true
  }
  // Each of the four probes moves across a triangulated heightfield.
  // Between its grid or 00–11 diagonal crossings each gradient component
  // is affine, so the maximum gradient magnitude occurs at an endpoint.
  // A uniform sampling interval can miss the corner of a steep terrace.
  const {step,origin:[l,t]}=grid
  assert(step>0&&Number.isFinite(step))
  const x=a[0]-l,z=a[1]-t
  function cross(p,d){
    const u=p/step,v=(p+d)/step
    for(let i=Math.floor(Math.min(u,v))+1;i<Math.max(u,v);i++)
      if(!check((i*step-p)/d))return false
    return true
  }
  // Depth under the foot can peak on a diagonal between the grade probes.
  return cross(x,dx)&&cross(z,dz)&&(!admits||cross(x-z,dx-dz))
    &&cross(x-reach,dx)&&cross(x+reach,dx)
    &&cross(z-reach,dz)&&cross(z+reach,dz)
    &&cross(x-z-reach,dx-dz)&&cross(x-z+reach,dx-dz)
}

// Prevent an automated walker from choosing to walk face-first into a
// thicket when a nearby clear shoulder exists. This is a graded preference,
// never a collision. A destination inside the brush can still be visited.
export function brushCost(hidden,height,eye){
  const directions=Array.from({length:8},(_,k)=>[Math.cos(k*Math.PI/4),Math.sin(k*Math.PI/4)])
  return (x,z)=>{
    const y=height(x,z)+eye
    let pressure=hidden(x,y,z,.22,true)?3.4:0
    for(const [u,v] of directions){
      if(hidden(x+u*.44,y-.06,z+v*.44,.205,true))pressure+=.38
      else if(hidden(x+u*.91,y-.1,z+v*.91,.165,true))pressure+=.087
    }
    return pressure
  }
}

// A narrow guarded turn may pass between every point of the search grid.
// Connect the actual centreline in both directions. These are candidates,
// subject to the same swept clearance, footing and visibility as the grid.
function deckLinks(runs,origin,step){
  if(!runs)return
  const links=new Map()
  function add([i,j],p){
    const key=i+'/'+j
    if(!links.has(key)){
      const neighbours=Number.isInteger(i)&&Number.isInteger(j)?offsets.map(([u,v])=>[i+u,j+v]):[]
      links.set(key,neighbours)
    }
    const targets=links.get(key)
    if(!targets.some(([a,b])=>p[0]===a&&p[1]===b))targets.push(p)
  }
  function join(a,b){
    if(length(a,b)<1e-6)return
    add(a,b);add(b,a)
  }
  for(const r of runs){
    const n=Math.ceil(r.length/step)
    let prev
    for(let k=0;k<=n;k++){
      // Round the grid coordinates so adjacent runs share a single node.
      const p=deckPoint(r,k/n,0).map((v,d)=>Number(((v-origin[d])/step).toFixed(9)))
      if(prev)join(prev,p)
      prev=p
      for(let i=Math.round(p[0])-1;i<=Math.round(p[0])+1;i++)
        for(let j=Math.round(p[1])-1;j<=Math.round(p[1])+1;j++)
          if(length(p,[i,j])<=Math.SQRT2)join(p,[i,j])
    }
  }
  return links
}

export function through({clearance,free:clear,brush,grid},height,bounds,radius,start,stops,step=.5,maxGrade=1){
  assert(Number.isFinite(radius)&&radius>0&&Number.isFinite(step)&&step>0)
  const free=(a,b,m)=>clear(a,b,m)&&footing(height,a,b,radius,maxGrade,grid)
  const [l,t,r,b]=bounds,margin=radius+.11
  const inside=[l+margin,t+margin,r-margin,b-margin]
  const allowed=([x,z])=>x>=inside[0]&&x<=inside[2]&&z>=inside[1]&&z<=inside[3]
  requireValue(start.every(Number.isFinite)&&allowed(start),'Opening outside play bounds','VISIT_BOUNDS','opening',
    start,inside,'Move the opening inward to leave room for the player.',{unit:'m'})
  const room=clearance(...start)
  requireValue(room>margin,'Unsafe starting point','VISIT_CLEARANCE','opening',room,margin,
    'Move the opening clear of solids and the edge of the play area.',{at:start,unit:'m'})
  // Keep the coarse frontier intact during bounded, finer retries.
  // A pass between two steep triangles can be narrower than the grid.
  function search(origin,{target,tolerance},spacing){
    const open=queue(),seen=new Map()
    const links=deckLinks(height.runs,origin,spacing)
    const first={p:origin,i:0,j:0,cost:0,priority:0,h:height(...origin)}
    open.add(first);seen.set('0/0',first)
    function advance(limit){
      for(let n=0;n<limit;n++){
        const q=open.take()
        if(!q)break
        if(seen.get(q.i+'/'+q.j)!==q)continue
        if(length(q.p,target)<=tolerance)return q
        const linked=links?.get(q.i+'/'+q.j)
        for(const [a,b] of linked??offsets){
          const i=linked?a:q.i+a,j=linked?b:q.j+b,key=i+'/'+j
          const u=i-q.i,v=j-q.j
          const p=[origin[0]+spacing*i,origin[1]+spacing*j]
          if(!allowed(p))continue
          const last=seen.get(key),dist=spacing*Math.hypot(u,v)
          if(last&&last.cost<=q.cost+dist)continue
          const gap=clearance(...p)
          if(gap<margin)continue
          const h=height(...p),slope=Math.abs(q.h-h)/dist
          const bend=q.back?Math.hypot(q.i-q.back.i-u,q.j-q.back.j-v):0
          const cost=q.cost+dist*(1+.19/(gap*gap+.07)+2*slope*slope+.13*bend+(brush?.(...p)??0))
          if(slope>maxGrade&&height.deck?.(...q.p)===undefined&&height.deck?.(...p)===undefined)continue
          if(last&&last.cost<=cost||!free(q.p,p,margin))continue
          const item={i,j,p,h,cost,priority:cost+length(p,target),back:q}
          seen.set(key,item);open.add(item)
        }
      }
    }
    return {advance,seen}
  }
  const checkpoints=visitStops(stops,inside,step),anchors=new Map()
  const points=[start]
  for(const [index,stop] of checkpoints.entries()){
    const {target,tolerance}=stop,origin=points.at(-1)
    const main=search(origin,stop,step),attempts=[main]
    let goal=main.advance(4096)
    for(let depth=1;!goal&&depth<=2;depth++){
      const spacing=step/2**depth
      const fine=search(origin,stop,spacing)
      attempts.push(fine)
      goal=fine.advance(16384)
      if(goal)stop.refinedStep=spacing
    }
    if(!goal)goal=main.advance(200000-4096)
    if(!goal){
      let closest=origin,offset=length(closest,target)
      for(const {seen} of attempts)for(const {p} of seen.values()){
        const distance=length(p,target)
        if(distance<offset){closest=p;offset=distance}
      }
      requireValue(false,'No traversable route near '+target.join(', ')+' inside the play area',
        'VISIT_UNREACHABLE','visit/'+index,offset,tolerance,
        'Check the slope, water and obstacles between the last stop and this one. Try an intermediate stop or a larger radius.',
        {at:target,closest,unit:'m',searched:attempts.reduce((n,a)=>n+a.seen.size,0)})
    }
    const path=[]
    for(;goal.back;goal=goal.back)path.push(goal.p)
    points.push(...path.reverse())
    stop.knot=points.length-1
    if(!anchors.has(stop.knot))anchors.set(stop.knot,[])
    anchors.get(stop.knot).push(stop)
  }
  requireValue(points.length>1,'Choose a longer walk','VISIT_LENGTH','visit',points.length,2,
    'Choose a destination outside the arrival radius of the opening.',{unit:'points'})
  // Smooth without shaving obstacle corners or teleporting through slopes.
  for(let n=0;n<13;n++){
    for(let i=1;i<points.length-1;i++){
      const a=points[i-1],p=points[i],b=points[i+1]
      const q=constrainStop(p.map((v,k)=>.41*v+.295*(a[k]+b[k])),anchors.get(i))
      if(!q||!allowed(q)||length(q,a)<.12||length(q,b)<.12)continue
      if(brush&&brush(...q)>brush(...p)+.12)continue
      if(free(a,q,margin)&&free(q,b,margin))points[i]=q
    }
  }
  let metres=0,gap=room
  for(let i=0;i<points.length;i++){
    if(i){
      assert(free(points[i-1],points[i],margin))
      metres+=length(points[i-1],points[i])
      gap=Math.min(gap,clearance(...points[i]))
    }
    for(const stop of anchors.get(i)??[]){
      stop.metres=metres
      stop.offset=length(points[i],stop.target)
      assert(stop.offset<=stop.tolerance,'Lost a visit during smoothing')
    }
  }
  return {points,metres,gap,checkpoints}
}

export function trek(products,id,bounds,opening,stops){
  return navigatorFor(products,id,bounds)(opening,stops)
}

export function navigatorFor(products,id,bounds){
  const s=read(products,id,[0,0,0,0],{rootFilter:()=>false})
  const {world,layout,game,stream}=s.scene
  const hidden=lineOfSight({dir:s.kit,registry:s.registry,models:s.models},s.area,stream.names,
    {layout,page:s.detail.page})
  const height=walkingSurface(world,s.ground)
  const test=scout(world,layout,{height,page:s.detail.page},world.seed,game.player,hidden)
  test.grid={origin:world.grid.origin,step:s.scene.ground.step}
  const brush=brushCost(hidden,height,game.player.eyeHeight)
  const {free}=test,{river}=world,{wadingDepth,stepHeight}=game.player
  // Give dry ground a preference, while allowing a river to be crossed
  // anywhere the actual controller can wade. Leave a small sampling margin.
  const wade=Math.max(0,wadingDepth-.019)
  test.free=(a,b,m)=>free(a,b,m,true,wade,Math.min(.098,stepHeight))
  test.brush=(x,z)=>brush(x,z)+(river.enabled===false?0:Math.max(0,(river.datum??0)-z*river.fall-height(x,z))*.87)
  return (opening,stops)=>{
    const [x,,z]=opening.eye
    return through(test,height,bounds,game.player.radius,[x,z],stops,.5,.995*(game.player.maxGrade??1))
  }
}
