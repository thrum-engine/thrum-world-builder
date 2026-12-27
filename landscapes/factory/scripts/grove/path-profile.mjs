// Split a straight line at grid edges and the survey's 00–11 diagonals.
// Within each span elevation is affine, so a short steep face cannot hide
// between regularly spaced probes.
import {sample} from '../world/terrain.mjs'
import {mix,rounded} from './math.mjs'
import {layoutFor} from './layout.mjs'
import {section} from './survey.mjs'
import {footing} from './ramble.mjs'
import {deckPoint} from '../world/deck.mjs'

const mm=v=>rounded(v,3)
export function traverse(grid,[x,z],[a,b],visit,resolution=1){
  const [ox,oz]=grid.origin,dx=a-x,dz=b-z
  const times=[0,1]
  function cuts(start,delta){
    if(!delta)return
    for(let i=Math.floor(Math.min(start,start+delta))+1;i<Math.max(start,start+delta);i++)
      times.push((i-start)/delta)
  }
  cuts((x-ox)*resolution,dx*resolution)
  cuts((z-oz)*resolution,dz*resolution)
  cuts((x-ox-z+oz)*resolution,(dx-dz)*resolution)
  let last=-1
  for(const t of times.sort((a,b)=>a-b)){
    if(t-last>1e-9)visit(x+t*dx,z+t*dz,t)
    last=t
  }
}

export function pathProfiles(world,data,player={},{includeTrail=true,height,resolution=1}={}){
  const {maxGrade=1,wadingDepth=.36,radius=.24}=player
  const {origin:[ax,az],width,length}=world.grid
  const {routes,walkways}=layoutFor(world)
  const paths=[...routes]
  if(includeTrail&&world.trail.enabled!==false){
    paths.unshift({id:'trail',kind:'trail',width:world.trail.width,
      points:data.rows.map((row,i)=>[row.path,az+i])})
  }
  const ground=height??((x,z)=>sample(data,world,x,z))
  return paths.map(path=>{
    const limit=Math.min(path.maxGrade??Infinity,maxGrade)
    const deck=walkways.find(f=>f.path===path.id)
    if(deck)return deckProfile(path,deck,limit)
    let metres=0,ascent=0,descent=0,peak=0,deepest=0,worst=null
    const samples=[],issues=[],blocked=[]
    const flag=(code,x,z,actual,budget)=>{
      let issue=issues.find(e=>e.code===code)
      if(!issue){issue={code,path:path.id,limit:budget};issues.push(issue)}
      if(!issue.at||actual>issue.actual)Object.assign(issue,{at:[mm(x),mm(z)],actual})
    }
    const start=path.points[0]
    if(path.width<2*radius)flag('width',...start,path.width,2*radius)
    for(let i=1;i<path.points.length;i++){
      const a=path.points[i-1],b=path.points[i],dx=b[0]-a[0],dz=b[1]-a[1]
      const len=Math.hypot(dx,dz)
      for(const offset of [0,-radius,radius]){
        const shift=([x,z])=>[x-offset*dz/len,z+offset*dx/len]
        let prev
        traverse(world.grid,shift(a),shift(b),(x,z,t)=>{
          const outside=Math.max(ax-x,x-ax-width,az-z,z-az-length)
          // The legacy through-trail terminates at the map boundary. Its
          // two transverse probes can legitimately extend past the last row.
          if(outside>1e-7){
            if(path.kind!=='trail'||!offset)flag('bounds',x,z,outside,0)
            prev=null
            return
          }
          const y=ground(x,z),depth=world.river.enabled===false?0:Math.max(0,section(world,z).stage-y)
          if(depth>wadingDepth)flag('depth',x,z,depth,wadingDepth)
          deepest=Math.max(deepest,depth)
          if(prev){
            const dy=y-prev.y,grade=Math.abs(dy)/((t-prev.t)*len)
            if(grade>peak){peak=grade;worst=[mm(x),mm(z)]}
            if(grade>limit+1e-6)flag('grade',x,z,grade,limit)
            if(grade>limit+1e-6||Math.max(depth,prev.depth)>wadingDepth)
              blocked.push([metres+prev.t*len,metres+t*len])
            if(!offset){
              ascent+=Math.max(0,dy);descent+=Math.max(0,-dy)
              samples.push({x,z,y,s:metres+t*len})
            }
          }else if(!offset&&!samples.length)samples.push({x,z,y,s:0})
          prev={y,t,depth}
        },resolution)
      }
      // The path's own limit describes ascent. Separately test the game's
      // footing on both axes, including a traverse across a steep hillside.
      if(path.kind!=='trail')footing(ground,a,b,radius,maxGrade,
        {origin:world.grid.origin,step:1/resolution},undefined,
        (x,z,actual)=>flag('footing',x,z,actual,maxGrade))
      metres+=len
    }
    blocked.sort((a,b)=>a[0]-b[0])
    let k=0
    for(let i=1;i<samples.length;i++){
      while(k<blocked.length&&blocked[k][1]<=samples[i-1].s)k++
      samples[i].blocked=k<blocked.length&&blocked[k][0]<samples[i].s
    }
    const summary={id:path.id,kind:path.kind,width:path.width,points:path.points.map(p=>p.map(mm)),length:mm(metres),ascent:mm(ascent),
      descent:mm(descent),maxGrade:rounded(peak,5),gradeLimit:limit,steepest:worst,
      maxDepth:mm(deepest),issues:issues.map(e=>({...e,actual:rounded(e.actual,6)}))}
    return {summary,samples}
  })
}

// Vertical edges are discontinuities. Measure the pitch over a complete
// tread at the shorter side and draw the actual stair outline in section.
function deckProfile(path,deck,limit){
  const samples=[]
  let length=0,ascent=0,descent=0,peak=0,steepest=null
  for(const r of deck.runs){
    const dy=(r.count-1)*r.rise
    ascent+=Math.max(dy,0);descent+=Math.max(-dy,0)
    const pitch=Math.abs(r.rise)*r.count/(r.length-r.half*Math.abs(r.leave-r.enter))
    if(pitch>peak){
      peak=pitch
      steepest=deckPoint(r,.5,Math.sign(r.enter-r.leave)*r.half).map(mm)
    }
    for(let i=0;i<r.count;i++)for(const t of [i/r.count,(i+1)/r.count]){
      const [x,z]=deckPoint(r,t,0)
      samples.push({x,z,s:length+t*r.length,y:r.level+i*r.rise})
    }
    length+=r.length
  }
  const summary={id:path.id,kind:path.kind,width:deck.width,points:path.points.map(p=>p.map(mm)),
    length:mm(length),ascent:mm(ascent),descent:mm(descent),maxGrade:rounded(peak,5),
    gradeLimit:limit,steepest,maxDepth:0,issues:[]}
  return {summary,samples}
}

// Measure the water above the final bed. Because stage and height are
// affine on a triangle, the minimum over a span occurs at an endpoint.
export function waterProfiles(world,data,{height,resolution=1}={}){
  const ground=height??((x,z)=>sample(data,world,x,z))
  return layoutFor(world).water.map(f=>{
    let min=Infinity,max=-Infinity,at,samples=0
    function probe(x,z){
      const depth=section(world,z).stage-ground(x,z)
      if(depth<min){min=depth;at=[mm(x),mm(z)]}
      max=Math.max(max,depth)
      samples++
    }
    if(f.center)probe(...f.center)
    else for(let i=1;i<f.points.length;i++){
      traverse(world.grid,f.points[i-1],f.points[i],(x,z,t)=>{
        if(i===1||t>0)probe(x,z)
      },resolution)
    }
    return {id:f.id,kind:f.kind,samples,shallowest:at,minDepth:mm(min),maxDepth:mm(max),wet:min>0}
  })
}

export function sightline(world,data,view){
  const {origin:[ax,az],width,length}=world.grid
  const {x,z,height,yaw,pitch,name}=view
  const a=yaw*Math.PI/180,dx=Math.sin(a),dz=-Math.cos(a),slope=Math.tan(pitch*Math.PI/180)
  const edge=(x,d,low,w)=>Math.abs(d)<1e-12?Infinity:((d>0?low+w:low)-x)/d
  const far=Math.min(edge(x,dx,ax,width),edge(z,dz,az,length))
  const y=sample(data,world,x,z)+height
  let hit=far,kind='boundary',prior
  traverse(world.grid,[x,z],[x+dx*far,z+dz*far],(a,b,t)=>{
    const d=t*far,eye=y+slope*d
    const gaps=[eye-sample(data,world,a,b)]
    if(world.river.enabled!==false)gaps.push(eye-section(world,b).stage)
    for(const [i,gap] of gaps.entries())if(gap<=0){
      const cross=prior&&prior.gaps[i]>0?mix(prior.d,d,prior.gaps[i]/(prior.gaps[i]-gap)):d
      if(cross<hit){hit=cross;kind=i?'water':'ground'}
    }
    prior={d,gaps}
  })
  return {name:name??'View',from:[x,z],to:[mm(x+dx*hit),mm(z+dz*hit)],distance:mm(hit),hit:kind}
}
