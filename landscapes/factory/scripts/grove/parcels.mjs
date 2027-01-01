// Divide either side of an open street into parcels. The numbered
// addresses belong to the frontage, so rejecting one site never shifts
// every building downstream. Game-owned kit IDs have no meaning here.
import {featureDistance,layoutFor} from './layout.mjs'
import {mix,random} from './math.mjs'
import {tangent} from './street-profile.mjs'
import {requireValue} from './problems.mjs'

const fieldNames=['id','side','from','to','frontage','depth','setback','kit','footprint','porch','maxCut','omit','variation']
const key=s=>typeof s==='string'&&/^[a-z][a-z0-9-]{0,40}$/.test(s)
const range=(v,lo,hi)=>Number.isFinite(v)&&v>=lo&&v<=hi
function controls(request,line,id){
  const check=(ok,name,value,advice)=>requireValue(ok,advice,'STREET_LOTS','settlement/streets/'+id+'/lots/'+name,value,null,advice)
  check(request&&typeof request==='object'&&!Array.isArray(request),'',null,'Supply a frontage specification.')
  for(const name of Object.keys(request))check(fieldNames.includes(name),name,name,'Use a listed frontage field.')
  const {side='both',from=0,to=line.length,frontage=12,depth=12,setback=4,porch=1.2,
    footprint=[frontage-4,Math.min(7,depth-setback-.5)],maxCut=4,omit=[],variation=.065,kit}=request
  check(key(request.id??id),'id',request.id,'Name a frontage with up to 41 lowercase letters, digits or dashes.')
  check(['left','right','both'].includes(side),'side',side,'Choose left, right or both, facing down the street.')
  check(range(from,0,line.length)&&range(to,from+1,line.length+.0001),'from',[from,to],'Use increasing stations within the street.')
  check(range(frontage,5,80)&&range(depth,4,96),'frontage',frontage,'Use a 5–80 m frontage and 4–96 m depth.')
  check(range(setback,2,32)&&range(porch,0,setback-.6),'setback',setback,'Leave at least 2 m of setback and 0.6 m beyond the porch.')
  check(Array.isArray(footprint)&&footprint.length===2&&range(footprint[0],1.51,Math.min(48,frontage))&&range(footprint[1],.5,Math.min(48,depth-setback)),
    'footprint',footprint,'Fit the building inside its 48 m envelope and setback. Leave room for a 1.2 m doorway.')
  check(range(maxCut,0,96)&&range(variation,0,.25),'maxCut',maxCut,'Use a cut or fill up to 96 m and variation in [0,0.25].')
  check(kit===undefined||key(kit)||Array.isArray(kit)&&kit.length>0&&kit.every(key),'kit',kit,'Name a kit or list a cycle of kit IDs.')
  check(Array.isArray(omit)&&omit.every(k=>typeof k==='string'),'omit',omit,'List the addresses to leave open.')
  return {id:request.id??id,side,from,to,frontage,depth,setback,porch,footprint,maxCut,omit,variation,kit}
}

const cross=([x,z],[a,b],[u,v])=>(a-x)*(v-z)-(b-z)*(u-x)
function inside(polygon,p){
  let sign=0
  for(let i=0;i<polygon.length;i++){
    const d=cross(polygon[i],polygon[(i+1)%polygon.length],p)
    if(Math.abs(d)<1e-7)continue
    if(sign*d<0)return false
    sign=d
  }
  return true
}

// Two streets facing the same block can both claim the rear garden.
// Only trim parcels that actually overlap. Bisect the widest empty gap
// between their bearing rectangles, preserving each house and porch.
function partition(lots,pads){
  const project=([x,z])=>([a,b])=>x*a+z*b
  const axes=points=>points.map(([x,z],i)=>{
    const [a,b]=points[(i+1)%points.length],d=Math.hypot(a-x,b-z)
    return [(z-b)/d,(a-x)/d]
  })
  function trim(points,dist){
    const result=[]
    let a=points.at(-1),u=dist(a)
    for(const b of points){
      const v=dist(b)
      if(u*v<0){
        const t=u/(u-v)
        result.push([mix(a[0],b[0],t),mix(a[1],b[1],t)])
      }
      if(v<=0)result.push(b)
      a=b;u=v
    }
    return result
  }
  const boxes=lots.map((lot,i)=>{
    const xs=lot.polygon.map(p=>p[0]),zs=lot.polygon.map(p=>p[1])
    const {center:[x,z],size:[w,d],yaw}=pads[i]
    const angle=yaw*Math.PI/180,c=Math.cos(angle),s=Math.sin(angle)
    const body=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([u,v])=>[x+(u*w*c-v*d*s)/2,z+(u*w*s+v*d*c)/2])
    return {lot,body,l:Math.min(...xs),r:Math.max(...xs),t:Math.min(...zs),b:Math.max(...zs)}
  }).sort((a,b)=>a.l-b.l)
  let active=[]
  for(const a of boxes){
    active=active.filter(b=>b.r>a.l)
    pairs:for(const b of active){
      if(b.b<=a.t||a.b<=b.t)continue
      const p=a.lot.polygon,q=b.lot.polygon
      for(const axis of [...axes(p),...axes(q)]){
        const u=p.map(project(axis)),v=q.map(project(axis))
        if(Math.max(...u)<=Math.min(...v)+1e-6||Math.max(...v)<=Math.min(...u)+1e-6)continue pairs
      }
      let widest=0,dist
      for(const axis of [...axes(a.body),...axes(b.body)]){
        const dot=project(axis),hi=Math.max(...a.body.map(dot)),lo=Math.min(...b.body.map(dot))
        if(lo-hi>widest){widest=lo-hi;dist=p=>dot(p)-(lo+hi)/2}
      }
      requireValue(dist,'Two neighbouring foundations overlap.','STREET_OVERLAP','settlement/streets',
        [a.lot.address,b.lot.address],0,'Reduce the building width or omit one address.')
      a.lot.polygon=trim(p,dist)
      b.lot.polygon=trim(q,p=>-dist(p))
    }
    active.push(a)
  }
}

function shape(line,s,half,sign,params){
  const {footprint:[w,d],setback,porch}=params
  const [tx,tz]=tangent(line,s,w/2)
  const nx=-tz*sign,nz=tx*sign,[x,z]=line.at(s)
  const at=(u,offset)=>[x+tx*u+nx*offset,z+tz*u+nz*offset]
  const front=half+setback
  const start=half+Math.min(setback-porch,2.4)
  const back=front+d
  const pad=[[-w/2,start],[w/2,start],[w/2,back],[-w/2,back]].map(([u,v])=>at(u,v))
  const yaw=Math.atan2(-sign*tz,-sign*tx)*180/Math.PI
  return {center:at(0,front+d/2),entry:at(0,front),approach:at(0,half),yaw,
    pad,padCenter:at(0,(start+back)/2),padSize:[w,back-start],tx,tz}
}

// A conservative one-diagonal halo also covers grid vertices supporting
// the pad's rotated outer triangles. Test every such vertex, not just
// the four corners, before adding work to the shared layout grader.
function surveyLot(slot,world,data,design,layouts,occupied,protectedSites){
  const {grid:{origin:[x0,z0],width,length}}=world
  const {padCenter:[x,z],padSize:[w,d],tx,tz,elevation,polygon,pad}=slot
  const r=Math.hypot(w,d)/2+Math.SQRT2
  if(polygon.some(([a,b])=>a<x0||a>x0+width||b<z0||b>z0+length))return {reason:'bounds'}
  if(pad.some(p=>!inside(polygon,p)))return {reason:'corner'}
  const body={center:[x,z],size:[w,d],cos:tx,sin:tz}
  for(const [a,b,size] of protectedSites)if(featureDistance(body,a,b)<size+1.5)return {reason:'reserved'}
  const cells=[]
  let cut=0,fill=0
  for(let j=Math.max(0,Math.floor(z-z0-r));j<=Math.min(length,z-z0+r);j++){
    for(let i=Math.max(0,Math.floor(x-x0-r));i<=Math.min(width,x-x0+r);i++){
      const a=i+x0,b=j+z0
      if(featureDistance(body,a,b)>Math.SQRT2)continue
      const k=data.nx*j+i,y=data.h[k]
      if(occupied.has(k))return {reason:'neighbour'}
      if(layouts.reserved(a,b,1.45))return {reason:'reserved'}
      if((layouts.nearest(a,b,true)?.edge??10)<.12)return {reason:'road'}
      if(world.river.enabled!==false&&Math.min(y,elevation)<=data.rows[j].stage)return {reason:'water'}
      cut=Math.max(cut,y-elevation);fill=Math.max(fill,elevation-y)
      if(Math.max(cut,fill)>design.maxCut)return {reason:'earthwork'}
      cells.push(k)
    }
  }
  for(const k of cells)occupied.add(k)
  return {cut,fill}
}

export function subdivide(world,data,streets,spec){
  const lots=[],rejected=[],pads=[],occupied=new Set(),ids=new Set()
  const layout=layoutFor(world)
  const protectedSites=[...spec.reserved??[],...(spec.anchors??[]).map(([,id,x,z])=>[x,z,1]),
    ...(spec.decisions??[]).filter(q=>q.action==='keep').map(q=>[q.x,q.z,1])]
  for(const {street,line,level} of streets){
    const requests=street.lots
    if(requests===undefined)continue
    const list=Array.isArray(requests)?requests:[requests]
    for(const request of list){
      const params=controls(request,line,street.id)
      const {id,side,frontage,from,to,depth,variation}=params
      const count=Math.floor((to-from)/frontage),pitch=(to-from)/Math.max(count,1)
      requireValue(count>0&&count<=512,'A frontage needs at least one complete lot.',
        'STREET_LENGTH','settlement/streets/'+street.id+'/lots',to-from,frontage,'Lengthen this frontage or reduce the lot width.',{unit:'m'})
      for(const sign of side==='both'?[1,-1]:[side==='left'?-1:1]){
        const half=street.width/2
        function boundary(i){
          const offset=i===0||i===count?0:random(world.seed,id,sign,i)(-variation,variation)
          const s=from+(i+offset)*pitch
          const [tx,tz]=tangent(line,s,2),[x,z]=line.at(s)
          const at=distance=>[x-tz*sign*distance,z+tx*sign*distance]
          return {s,front:at(half),back:at(half+depth)}
        }
        let a=boundary(0)
        for(let i=1;i<=count;i++){
          const b=boundary(i),s=(a.s+b.s)/2
          const label=(sign===1?'R':'L')+String(i).padStart(2,'0')
          const address=id+'/'+label,slot=id+'-'+label.toLowerCase()
          requireValue(!ids.has(address),'Duplicate frontage address '+address,'STREET_ADDRESS','settlement/streets/'+street.id+'/lots',
            address,null,'Give each frontage a unique ID.')
          ids.add(address)
          const polygon=[a.front,b.front,b.back,a.back]
          a=b
          const shapeAt=shape(line,s,half,sign,params)
          const elevation=level(s)
          const outcome=params.omit.includes(address)?{reason:'omitted'}:
            surveyLot({...shapeAt,polygon,elevation},world,data,params,layout,occupied,protectedSites)
          if(outcome.reason){
            rejected.push({address,reason:outcome.reason,polygon})
            continue
          }
          const {yaw,center,entry,approach,padCenter,padSize}=shapeAt
          const kit=Array.isArray(params.kit)?params.kit[(i-1)%params.kit.length]:params.kit
          lots.push({id:slot,address,street:street.id,station:s,...(kit?{kit}:{}),center,size:params.footprint,entry,
            approach,yaw,elevation,polygon,cut:outcome.cut,fill:outcome.fill})
          pads.push({id:slot,kind:'pad',center:padCenter,size:padSize,yaw,elevation,feather:2.6})
        }
      }
    }
  }
  partition(lots,pads)
  return {lots,rejected,pads}
}
