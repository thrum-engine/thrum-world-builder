// Boats route through connected, usable water. Wheeled traffic can only
// use actual road edges, even when a pedestrian shortcut is shorter.
import {queue} from '../ramble.mjs'
import {lineOf} from '../street-profile.mjs'
import {arr,clamp,mix} from '../math.mjs'
import {box} from './site.mjs'

const distance=([x,z],[a,b])=>Math.hypot(x-a,z-b)
const pair=([x,,z])=>[x,z]
const direction=([x,z],yaw,d)=>[x-d*Math.sin(yaw),z-d*Math.cos(yaw)]

function search(origin,target,neighbours,limit){
  const pending=queue(),seen=new Map()
  function offer(node,cost=0,previous){
    if((seen.get(node.key)??Infinity)<=cost)return
    seen.set(node.key,cost)
    pending.add({...node,previous,cost,priority:cost+distance(node.p,target.p)})
  }
  offer(origin)
  let node
  while((node=pending.take())){
    if(node.cost>seen.get(node.key))continue
    if(node.key===target.key){
      const path=[]
      for(;node;node=node.previous)path.push(node)
      return path.reverse()
    }
    if(seen.size>limit)return
    neighbours(node,(next,weight=1)=>offer(next,node.cost+distance(node.p,next.p)*weight,node))
  }
}

export function nearestRoad(roads,[x,z]){
  let closest,d2=Infinity
  for(const road of roads){
    const [a,b]=road.a,[u,v]=road.b
    // Outside the segment bounds, skip the division when neither
    // endpoint can bring its projection into the current search disc.
    const ox=Math.max(Math.min(a,u)-x,x-Math.max(a,u),0)
    const oz=Math.max(Math.min(b,v)-z,z-Math.max(b,v),0)
    if(ox*ox+oz*oz>d2)continue
    const dx=u-a,dz=v-b,f=clamp(((x-a)*dx+(z-b)*dz)/(dx*dx+dz*dz))
    const cx=a+f*dx,cz=b+f*dz,q=(x-cx)**2+(z-cz)**2
    if(q<d2){d2=q;closest={p:[cx,cz],f,road}}
  }
  if(closest)closest.d=Math.sqrt(d2)
  return closest
}

export function roadNetwork(settlement){
  const graph=settlement?.graph
  if(!graph)return []
  const limits=new Map(settlement.streets.map(s=>[s.id,{speed:s.speed,grade:s.limit}]))
  return graph.edges.filter(e=>e.kind==='road').map(e=>({...e,...limits.get(e.id),
    a:pair(graph.nodes[e.from]),b:pair(graph.nodes[e.to])}))
}

function roads(site,kit,{start,end}){
  const half=Math.max(...kit.footprint.map(([x])=>Math.abs(x)))
  const network=roadNetwork(site.settlement).filter(e=>e.width>=2*half+.4)
  if(!network.length)return {error:'NO_ROADS'}
  const nodes=site.settlement.graph.nodes.map((p,key)=>({p:pair(p),key,edges:[]}))
  const pins=[start,end].map(p=>{
    const pin=nearestRoad(network,p)
    const node={key:nodes.length,p:pin.p,edges:[]}
    nodes.push(node)
    return {...pin,node}
  })
  for(const e of network){
    const stops=[nodes[e.from],...pins.filter(k=>k.road===e).sort((a,b)=>a.f-b.f).map(k=>k.node),nodes[e.to]]
    for(let i=1;i<stops.length;i++){
      const a=stops[i-1],b=stops[i]
      a.edges.push({node:b,edge:e})
      b.edges.push({node:a,edge:e})
    }
  }
  const path=search(pins[0].node,pins[1].node,(n,add)=>{
    for(const {node,edge} of n.edges)add({...node,edge})
  },nodes.length)
  if(!path)return {error:'ROADS_DISCONNECTED'}
  const adjusted=[],points=path.map(n=>n.p)
  // Blend a depot start or parking stop into the lane over several
  // vehicle lengths. A point off the carriageway snaps to the centre.
  const line=lineOf(distinct(points))
  if(!line.length)return {error:'ZERO_DISTANCE'}
  const density=Math.ceil(line.length)
  const waypoints=arr(density+1,i=>{
    const station=line.length*i/density
    const pos=line.at(station)
    for(const [j,{road,d,p}] of pins.entries()){
      if(d+half+.32>road.width/2)continue
      const t=clamp((j?line.length-station:station)/Math.min(11,line.length*.5))
      const f=1-t*t*(3-2*t)
      const point=j?end:start
      for(let k=0;k<2;k++)pos[k]+=f*(point[k]-p[k])
    }
    return pos
  })
  for(const [j,{road,d,p}] of pins.entries())if(d+half+.32>road.width/2){
    adjusted.push({which:j?'end':'start',from:j?end:start,to:p,metres:d,street:road.id})
  }
  return {points:waypoints,network,adjusted,streets:[...new Set(path.slice(1).map(n=>n.edge.id))]}
}

const neighbours=[[0,-1],[-1,0],[1,0],[0,1],[1,-1],[-1,-1],[1,1],[-1,1]]
function channel(site,kit,request){
  const {start,end,yaw,endYaw}=request,{beam,clearDepth,hullLength}=kit.physics
  if(!site.wet)return {error:'NO_WATER'}
  const lead=Math.min(distance(start,end)*.28,hullLength*1.65)
  const a=yaw===undefined?start:direction(start,yaw,lead)
  const b=endYaw===undefined?end:direction(end,endYaw,-lead)
  const cell=clamp(beam*.6,.5,1.5),pad=beam*.5+.26,cache=new Map()
  const origin={key:0,p:a,i:0,j:0},target={key:'target',p:b}
  function cost([x,z]){
    if(!site.inside(x,z,pad))return Infinity
    const depth=Math.min(site.depth(x,z),site.depth(x-pad,z),site.depth(x+pad,z),site.depth(x,z-pad),site.depth(x,z+pad))
    if(depth<clearDepth+.08)return Infinity
    const {gap}=site.gap(box('probe',x,z,pad*2,pad*2))
    if(gap<.15)return Infinity
    return 1+.8*clamp((clearDepth+.95-depth)/.95)**2+1.5*clamp((1.7-gap)/1.7)**2
  }
  const path=search(origin,target,({p,i,j},offer)=>{
    if(distance(p,b)<cell*1.41)offer(target)
    for(const [dx,dz] of neighbours){
      const u=i+dx,v=j+dz,key=u+v*16384
      const q=[a[0]+u*cell,a[1]+v*cell]
      if(!cache.has(key))cache.set(key,cost(q))
      const weight=cache.get(key)
      if(Number.isFinite(weight))offer({p:q,i:u,j:v,key},weight)
    }
  },500000)
  if(!path)return {error:'NO_NAVIGABLE_CHANNEL'}
  return {points:distinct([start,...path.map(n=>n.p),end]),sampled:cache.size}
}

function distinct(points){
  return points.filter((p,i)=>!i||distance(p,points[i-1])>1e-6)
}

export function navigate(site,kit,request){
  if(distance(request.start,request.end)<.3)return {error:'ZERO_DISTANCE'}
  const result=kit.type==='car'?roads(site,kit,request):channel(site,kit,request)
  if(result.error)return result
  const line=lineOf(result.points),n=Math.ceil(line.length/.5)
  // Smooth the 8-neighbour grid direction changes without moving the
  // endpoints. Every resulting pose is independently tested on terrain.
  const radius=kit.type==='boat'?3.1:1.75
  const points=arr(n+1,i=>{
    const s=i*line.length/n,r=Math.min(radius,s,line.length-s)
    const a=line.at(s-r),b=line.at(s),c=line.at(s+r)
    return b.map((p,k)=>mix(p,(a[k]+c[k])/2,.47))
  })
  return {...result,line:lineOf(points)}
}
