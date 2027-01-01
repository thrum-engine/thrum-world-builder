// Optional world-space layers. The survey is immutable. Every path samples the
// same pad-adjusted field so branch order cannot change a junction's height.
import assert from 'node:assert/strict'
import {failure,issue,requireValue} from './problems.mjs'
import {clamp,mix,ramp} from './math.mjs'
import {sample} from '../world/terrain.mjs'
import {liftLedges,cutWater} from './landforms.mjs'
import {foundation,foundationDistance,bearingMargin,terraceAt,measureTerraces} from './foundation.mjs'
import {dresser} from './dresser.mjs'
import {walkway} from './walkway.mjs'
import {deckSurface} from '../world/deck.mjs'
import {obstacleIndex,touches,trailConflict} from './line-clearance.mjs'
import {fitApproach} from './approach.mjs'

const byId=(a,b)=>a.id<b.id?-1:a.id>b.id?1:0
export const hasLayout=w=>!!(w.paths?.length||w.features?.length)
const positive=x=>Number.isFinite(x)&&x>0
const boxes=new Set(['pad','terrace','parcel','plaza','embed'])
const flat=new Set(['pad','terrace','plaza','embed'])
const kinds=new Set([...boxes,'clearing','meadow','sightline','boulders','ledge','pond','stream','line','walkway'])
function spans(points){
  return points.slice(1).map(([a,b],i)=>{
    const [x,z]=points[i],dx=a-x,dz=b-z
    return {x,z,dx,dz,length:Math.hypot(dx,dz)}
  })
}
function projection(s,x,z){
  return clamp(((x-s.x)*s.dx+(z-s.z)*s.dz)/(s.length*s.length))
}
function distance(s,x,z,t=projection(s,x,z)){
  return Math.hypot(x-s.x-s.dx*t,z-s.z-s.dz*t)
}
export function featureDistance(f,x,z){
  if(f.kind==='embed')return foundationDistance(f,x,z)
  if(f.segments){
    let d=Infinity
    for(const s of f.segments)d=Math.min(d,distance(s,x,z))
    return d-f.width/2
  }
  const a=x-f.center[0],b=z-f.center[1]
  if(!f.size)return Math.hypot(a,b)-f.radius
  if(f.kind==='pond'){
    const r=Math.hypot(a,b)
    if(!r)return -Math.min(...f.size)/2
    return r-r/Math.hypot((a*f.cos+b*f.sin)*2/f.size[0],(b*f.cos-a*f.sin)*2/f.size[1])
  }
  const u=Math.abs(a*f.cos+b*f.sin)-f.size[0]/2,v=Math.abs(b*f.cos-a*f.sin)-f.size[1]/2
  return Math.hypot(Math.max(0,u),Math.max(0,v))+Math.min(0,Math.max(u,v))
}

// A sample contributes to six triangles in the 00–11 grid. Their union is
// a hexagon with three edge normals (x, z and x-z). Test those axes and
// both pad axes for overlap of the two convex polygons. Lock only vertices
// that contribute inside the pad. An edge that just touches has zero weight.
function supportsPad(f,x,z,step){
  const [w,h]=f.size,a=w/2,b=h/2,c=f.cos,s=f.sin
  const dx=x-f.center[0],dz=z-f.center[1],u=Math.abs(c),v=Math.abs(s)
  const margin=step-1e-10
  return Math.abs(dx)<a*u+b*v+margin&&Math.abs(dz)<a*v+b*u+margin&&
    Math.abs(dx-dz)<a*Math.abs(c-s)+b*Math.abs(c+s)+margin&&
    Math.abs(dx*c+dz*s)<a+margin*Math.max(u,v,Math.abs(c+s))&&
    Math.abs(dz*c-dx*s)<b+margin*Math.max(u,v,Math.abs(c-s))
}

export function compileLayout(world){
  const {grid:{origin:[x,z],width,length},paths=[],features=[]}=world
  const inside=p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)&&
    p[0]>=x&&p[0]<=x+width&&p[1]>=z&&p[1]<=z+length
  requireValue(Array.isArray(paths)&&Array.isArray(features),'Expected paths and features arrays',
    'LAYOUT_ARRAY',Array.isArray(paths)?'features':'paths',null,'array','Use a JSON array, even for one element.')
  const ids=new Set(['trail'])
  const where=row=>(paths.includes(row)?'paths/':'features/')+row?.id
  function check(row,keys){
    requireValue(typeof row?.id==='string'&&/^[a-z][a-z0-9-]{0,62}$/.test(row.id)&&!ids.has(row.id),
      'Duplicate or invalid layout id '+row?.id+' (trail is reserved)','LAYOUT_ID',where(row)+'/id',row?.id,null,
      'Give each path and feature a unique lowercase ID. The name trail is reserved.')
    ids.add(row.id)
    const allowed=['id','kind',...keys]
    for(const k of Object.keys(row))requireValue(allowed.includes(k),'Unknown layout field '+row.id+'.'+k,
      'LAYOUT_FIELD',where(row)+'/'+k,k,allowed,'Remove the unknown field or choose one of the listed names.')
  }
  function line(row){
    requireValue(Array.isArray(row.points)&&row.points.length>=2,
      row.id+' needs at least two [x,z] points inside the survey','LAYOUT_POINTS',where(row)+'/points',row.points?.length,2,
      'Supply at least two [x,z] points in metres.')
    for(const [i,p] of row.points.entries())requireValue(inside(p),row.id+' needs at least two [x,z] points inside the survey',
      'LAYOUT_BOUNDS',where(row)+'/points/'+i,p,[x,z,x+width,z+length],'Move this point inside the survey in [x,z] metres.')
    requireValue(positive(row.width)&&row.width<=64,row.id+' width must be in (0,64] metres',
      'LAYOUT_WIDTH',where(row)+'/width',row.width,64,'Use a positive width up to 64 m.',{unit:'m'})
    const segments=spans(row.points)
    for(const [i,s] of segments.entries())requireValue(s.length>=.01,row.id+' has duplicate or coincident points',
      'LAYOUT_SEGMENT',where(row)+'/points/'+(i+1),s.length,.01,'Keep adjacent points at least 1 cm apart.',{unit:'m'})
    return segments
  }
  const routes=paths.map(p=>{
    check(p,['points','width','shoulder','maxGrade','crossing'])
    const {kind='footpath',shoulder=kind==='road'?4:2}=p
    assert(['road','footpath'].includes(kind)&&positive(shoulder)&&shoulder<=64,'Invalid path type or shoulder on '+p.id)
    requireValue(p.width>=1,p.id+' needs at least one survey interval of width',
      'PATH_WIDTH',where(p)+'/width',p.width,1,'Use a width of at least one survey interval.',{unit:'m'})
    assert(p.crossing===undefined||p.crossing==='ford','Use crossing "ford" to preserve the stream bed at '+p.id)
    requireValue(p.maxGrade===undefined||positive(p.maxGrade),p.id+' maxGrade must be a positive rise/run ratio',
      'PATH_GRADE',where(p)+'/maxGrade',p.maxGrade,0,'Set a positive rise/run ratio or omit it to use the player limit.',{unit:'rise/run'})
    return {...p,kind,shoulder,segments:line(p)}
  }).sort(byId)
  const sites=features.map(f=>{
    assert(f&&typeof f==='object','Expected a layout feature object')
    const {kind,feather=3,yaw=0}=f
    requireValue(kinds.has(kind),'Unknown feature kind '+kind,'FEATURE_KIND',where(f)+'/kind',kind,[...kinds],
      'Use one of the feature kinds in describe schema feature.')
    if(kind==='line'){
      check(f,['asset','points','path','spacing','radius','offset','yaw','scale','rail','wall','gaps','start','end'])
      return dresser(f,routes,inside)
    }
    if(kind==='walkway'){
      check(f,['points','path','width','tread','boardGap','asset','support','levels','elevation','guard'])
      return walkway(f,routes,inside)
    }
    if(kind==='boulders'){
      check(f,['center','radius','count','scale','yaw'])
      const {radius,count=5,scale=Math.min(1.6,radius*.32)}=f
      assert(inside(f.center)&&positive(radius)&&radius>=1&&Number.isFinite(yaw),
        f.id+' needs a survey centre, radius of at least 1 m and finite yaw')
      assert(Number.isInteger(count)&&count>=1&&count<=64,f.id+' needs 1–64 boulders')
      assert(positive(scale)&&scale>=.3&&scale<=Math.min(radius,3),f.id+' needs scale in [0.3,3] within its radius')
      return {...f,count,scale}
    }
    assert(positive(feather)&&feather<=64,'Invalid feather on '+f.id)
    if(kind==='embed'){
      check(f,['asset','center','size','elevation','scale','feather','yaw','entry','talus','terraces'])
      assert(f.talus===undefined||Number.isFinite(f.talus)&&f.talus>=0&&f.talus<=2,
        f.id+' needs a talus density between 0 and 2')
      return foundation(f,inside)
    }
    if(kind==='pond'||kind==='stream'){
      const pond=kind==='pond'
      check(f,['depth','feather',...(pond?['center','radius','size','yaw']:['points','width'])])
      assert(world.river&&world.river.enabled!==false,f.id+' needs an active river stage')
      const {width,depth,speed=.64}=world.river
      assert(positive(width)&&positive(depth)&&Number.isFinite(speed)&&speed>=0,
        f.id+' needs positive river width and depth and a non-negative speed')
      assert(positive(f.depth)&&f.depth>=.12&&f.depth<=12&&feather>=1,
        f.id+' needs depth in [0.12,12] m and feather of at least 1 m')
      if(pond){
        const valid=f.size===undefined?positive(f.radius)&&f.radius>=2:
          f.radius===undefined&&Array.isArray(f.size)&&f.size.length===2&&f.size.every(n=>Number.isFinite(n)&&n>=4)
        assert(inside(f.center)&&valid&&Number.isFinite(yaw),
          f.id+' needs a survey centre, finite yaw and either radius ≥ 2 m or two dimensions ≥ 4 m')
        return {...f,feather,cos:Math.cos(yaw*Math.PI/180),sin:Math.sin(yaw*Math.PI/180)}
      }
      assert(f.width>=3,f.id+' needs at least 3 m of width on the survey grid')
      return {...f,feather,segments:line(f)}
    }
    if(kind==='sightline'){
      check(f,['points','width','feather'])
      return {...f,feather,segments:line(f)}
    }
    if(kind==='ledge'){
      check(f,['points','width','feather','face','rise'])
      assert(['left','right'].includes(f.face),f.id+' needs a left or right cliff face')
      assert(f.width>=2&&positive(f.rise)&&f.rise<=24&&feather>=1,
        f.id+' needs a width of at least 2 m, rise in (0,24] m and feather of at least 1 m')
      return {...f,feather,segments:line(f)}
    }
    const box=boxes.has(kind)
    check(f,['center','feather',...(box?['size','yaw']:['radius']),...(flat.has(kind)?['elevation']:[])])
    requireValue(inside(f.center),f.id+' needs a center [x,z] inside the survey','LAYOUT_BOUNDS',where(f)+'/center',
      f.center,[x,z,x+width,z+length],'Move the feature centre inside the survey in [x,z] metres.')
    assert(box?Array.isArray(f.size)&&f.size.length===2&&f.size.every(positive)&&Number.isFinite(yaw):
      positive(f.radius),'Invalid feature dimensions on '+f.id)
    assert(f.elevation===undefined||Number.isFinite(f.elevation),'Invalid elevation on '+f.id)
    if(flat.has(kind)){
      const [a,b]=f.size.map(v=>v/2),c=Math.cos(yaw*Math.PI/180),s=Math.sin(yaw*Math.PI/180)
      const [u,v]=f.center
      requireValue([[-a,-b],[a,-b],[a,b],[-a,b]].every(([i,j])=>inside([u+c*i-s*j,v+s*i+c*j])),
        f.id+' footprint extends outside the survey','LAYOUT_BOUNDS',where(f)+'/size',
        f.size,[x,z,x+width,z+length],'Keep all four corners of the level pad inside the survey.')
    }
    return {...f,feather,cos:Math.cos(yaw*Math.PI/180),sin:Math.sin(yaw*Math.PI/180)}
  }).sort(byId)
  // Population and surface passes make millions of local queries. Index
  // only the zone of influence. Site queries still get exact distances
  // outside that zone, including the direction to the nearest path.
  const cells=new Map(),stride=24
  const col=v=>Math.floor((v-x)/stride),row=v=>Math.floor((v-z)/stride)
  const cell=(x,z)=>col(x)+row(z)*1024
  // An elevated route uses the boards as its tread. Cutting a dirt
  // road underneath a bridge would change the channel it crosses.
  const walkways=sites.filter(f=>f.kind==='walkway')
  const surfaceRoutes=routes.filter(p=>!walkways.some(f=>f.path===p.id))
  const all=surfaceRoutes.flatMap(p=>p.segments.map(s=>({p,s})))
  for(const entry of all){
    const {p,s}=entry,pad=p.width/2+Math.max(12,p.shoulder+1)
    const a=col(s.x+Math.min(s.dx,0)-pad),b=col(s.x+Math.max(s.dx,0)+pad)
    const c=row(s.z+Math.min(s.dz,0)-pad),d=row(s.z+Math.max(s.dz,0)+pad)
    for(let i=a;i<=b;i++)for(let j=c;j<=d;j++){
      const key=i+1024*j
      if(!cells.has(key))cells.set(key,[])
      cells.get(key).push(entry)
    }
  }
  function nearest(x,z,local=false){
    let edge=Infinity,hit
    const candidates=local?cells.get(cell(x,z)):all
    if(!candidates)return
    for(const {p,s} of candidates){
      const t=projection(s,x,z),d=distance(s,x,z,t)-p.width/2
      if(d<edge){
        edge=d
        hit={edge,x:s.x+s.dx*t,z:s.z+s.dz*t,path:p,segment:s}
      }
    }
    return hit
  }
  // Return disjoint rectangles for a world-space seed grid. A single cell
  // owns each source even when several paths meet or a road doubles back.
  function windows([l,t,r,b]){
    const result=[]
    for(let i=col(l);i<=col(r);i++)for(let j=row(t);j<=row(b);j++){
      if(!cells.has(i+1024*j))continue
      const a=x+i*stride,c=z+j*stride
      result.push([Math.max(l,a),Math.max(t,c),Math.min(r,a+stride),Math.min(b,c+stride)])
    }
    return result
  }
  const lines=sites.filter(f=>f.kind==='line')
  const lineHit=lines.length||walkways.length?obstacleIndex([...lines,...walkways]):null
  const deckHit=walkways.length?obstacleIndex(walkways):null
  for(const f of walkways)for(const edge of f.bodies){
    const conflict=lineHit(edge)
    assert(!conflict,f.id+' overlaps '+conflict+'. Leave room for the deck or adjust the offset.')
  }
  const unchanged={canopy:1,floor:1,level:0,meadow:0}
  const envelopes=sites.filter(f=>boxes.has(f.kind)||['clearing','meadow','sightline'].includes(f.kind)).map(f=>{
    const r=(f.reach??(f.size?Math.hypot(...f.size)/2:f.radius??f.width/2))+Math.max(f.feather,Math.SQRT2)
    const points=f.points??[f.center]
    const box={f,l:Infinity,t:Infinity,r:-Infinity,b:-Infinity}
    for(const [x,z] of points){
      box.l=Math.min(box.l,x-r);box.t=Math.min(box.t,z-r)
      box.r=Math.max(box.r,x+r);box.b=Math.max(box.b,z+r)
    }
    return box
  })
  function cover(x,z,step=0){
    let canopy=1,floor=1,level=0,meadow=0
    if(lineHit?.({x,z,radius:0}))canopy=floor=0
    for(const box of envelopes){
      if(x<box.l||x>box.r||z<box.t||z>box.b)continue
      const {f}=box
      const d=featureDistance(f,x,z),weight=ramp(0,f.feather,d)
      if(f.kind==='embed'){
        // Keep the doorway bare. Short ground cover can meet the wall.
        canopy=Math.min(canopy,weight)
        floor=Math.min(floor,ramp(0,.68,d))
        level=Math.max(level,1-ramp(bearingMargin,bearingMargin+f.feather,d))
        if(f.benches&&d<bearingMargin+f.feather)level=Math.max(level,terraceAt(f,x,z)?.weight??0)
        continue
      }
      if(f.kind==='meadow')meadow=Math.max(meadow,1-weight)
      canopy=Math.min(canopy,weight)
      if(flat.has(f.kind)||f.kind==='parcel')floor=Math.min(floor,weight)
      if(flat.has(f.kind)){
        const bearing=step>0&&d>0&&d<Math.SQRT2*step&&supportsPad(f,x,z,step)
        level=bearing?1:Math.max(level,1-weight)
      }
    }
    return canopy===1&&!level?unchanged:{canopy,floor,level,meadow}
  }
  const footprints=sites.filter(f=>boxes.has(f.kind))
  const barriers=[...routes,...footprints.map(f=>{
    if(f.rectangles)return {id:f.id,width:0,segments:f.rectangles.flatMap(points=>spans([...points,points[0]]))}
    const [a,b]=f.size.map(v=>v*.5),[x,z]=f.center
    const corners=[[-a,-b],[a,-b],[a,b],[-a,b],[-a,-b]].map(([u,v])=>
      [x+u*f.cos-v*f.sin,z+u*f.sin+v*f.cos])
    return {id:f.id,width:0,segments:spans(corners)}
  })]
  // A guard may occupy its own path and the two grading pads containing
  // its endpoints. Other routes, structures and parcels stay protected.
  const landings=new Map(walkways.map(f=>{
    const allowed=new Set(f.path?[f.path]:[])
    for(const p of footprints)if(['pad','terrace'].includes(p.kind)&&
      [f.points[0],f.points.at(-1)].some(q=>featureDistance(p,...q)<=0))allowed.add(p.id)
    return [f.id,allowed]
  }))
  function reserved(x,z,radius=0,owner,allowed){
    for(const f of footprints)if(f.id!==owner&&!allowed?.has(f.id)&&featureDistance(f,x,z)<=radius)return f.id
    return lineHit?.({x,z,radius,owner})
  }
  // Check full swept cylinders, including a log whose ends both lie off
  // the route or pad. Non-intersecting segments are closest at an endpoint.
  function blocker({x,z,endX=x,endZ=z,radius=0,owner,deck}){
    const allowed=deck?landings.get(owner):undefined
    const site=reserved(x,z,radius,owner,allowed)
    if(site)return site
    if(endX===x&&endZ===z){
      const hit=nearest(x,z,radius<=12)
      return hit&&hit.edge<radius?hit.path.id:undefined
    }
    const crossing=lineHit?.({x,z,endX,endZ,radius,owner})
    if(crossing)return crossing
    const dx=endX-x,dz=endZ-z,log={x,z,dx,dz,length:Math.hypot(dx,dz)}
    for(const p of barriers)if(p.id!==owner&&!allowed?.has(p.id))for(const s of p.segments){
      const margin=radius+p.width/2
      if(distance(s,x,z)<margin||distance(s,endX,endZ)<margin)return p.id
      if(distance(log,s.x,s.z)<margin||distance(log,s.x+s.dx,s.z+s.dz)<margin)return p.id
      const det=dx*s.dz-dz*s.dx
      if(!det)continue
      const a=s.x-x,b=s.z-z,u=(a*s.dz-b*s.dx)/det,v=(a*dz-b*dx)/det
      if(u>=0&&u<=1&&v>=0&&v<=1)return p.id
    }
  }
  const water=sites.filter(f=>f.kind==='pond'||f.kind==='stream')
  const grades=surfaceRoutes.length>0||water.length>0||sites.some(f=>flat.has(f.kind)||f.kind==='ledge')
  const embeds=sites.filter(f=>f.kind==='embed')
  for(const f of walkways)for(const edge of f.guards?.bodies??[]){
    const hit=blocker(edge)??trailConflict(world,edge)
    assert(!hit,edge.id+' crosses '+hit+'. Keep the guard clear of other routes and buildings.')
  }
  // A terrace must not step across a tread. Compare complete edges,
  // including corners that fall between adjacent survey rows.
  for(const f of embeds)if(f.benches){
    for(const p of routes)assert(!p.points.some(([x,z])=>terraceAt(f,x,z)?.core),
      f.id+' terraces cross '+p.id)
    for(const {corners} of f.benches.tiers)for(const [i,[x,z]] of corners.entries()){
      const [endX,endZ]=corners[(i+1)%4]
      const edge={x,z,endX,endZ,radius:0}
      assert(!trailConflict(world,edge),f.id+' terraces cross the trail')
      for(const {p,s} of all)assert(!touches(edge,
        {x:s.x,z:s.z,endX:s.x+s.dx,endZ:s.z+s.dz,radius:p.width/2}),f.id+' terraces cross '+p.id)
    }
  }
  return {routes,surfaceRoutes,sites,water,embeds,footprints,lines,walkways,lineHit,deckHit,grades,nearest,windows,cover,reserved,blocker}
}

// Pedestrians favour the centre. On a cart road the wheel tracks compact
// faster than the strip between them. The world grain breaks the margins
// continuously, including at a bend and across a delivery page boundary.
export function treadWear({edge,path},macro,crease,fine,grain){
  const half=path.width/2
  const margin=edge+.49*macro+.25*crease+.2*fine+.076*grain
  const verge=1-ramp(-.18,path.shoulder*.67,margin)
  let wear=1-ramp(-Math.min(.62,half*.59),.24,margin)
  if(path.kind==='road'&&path.width>=2.4){
    const gauge=Math.min(.83,half*.51)
    const rut=Math.abs(edge+half-gauge+.23*macro+.089*crease)
    const compact=1-ramp(.105,.4,rut)
    wear*=clamp(.65+.4*compact+.31*crease+.25*grain)
  }
  return {wear,verge}
}

// Cache only a parsed, immutable game recipe, never terrain-dependent levels.
const layouts=new WeakMap()
export function layoutFor(world){
  if(!layouts.has(world))layouts.set(world,compileLayout(world))
  return layouts.get(world)
}
export function walkingSurface(world,ground){
  if(!world?.features?.some(f=>f.kind==='walkway'))return ground
  return deckSurface(layoutFor(world).walkways.flatMap(f=>f.runs),ground)
}
export function trailEdge(world,row,x,z,local=false){
  const legacy=world.trail.enabled===false?Infinity:Math.abs(x-row.path)-world.trail.width/2
  return world.paths?.length?Math.min(legacy,layoutFor(world).nearest(x,z,local)?.edge??Infinity):legacy
}

export function gradeLayout(world,data,profiles,minima){
  const {surfaceRoutes:routes,sites,water}=layoutFor(world)
  const {grid:{origin:[ax,az],width,length}}=world
  const {nx,h,rows}=data,graded=h.slice()
  function visit(l,t,r,b,fn){
    const j1=Math.min(length,Math.floor(b-az)),i1=Math.min(width,Math.floor(r-ax))
    for(let j=Math.max(0,Math.ceil(t-az));j<=j1;j++)for(let i=Math.max(0,Math.ceil(l-ax));i<=i1;i++)
      fn(i+nx*j,ax+i,az+j,rows[j])
  }
  liftLedges(world,data,sites,graded,visit)
  cutWater(world,water,graded,visit)
  const base={...data,h:graded}
  const pads=sites.filter(f=>flat.has(f.kind)).map(f=>({...f,y:f.elevation??sample(base,world,...f.center)}))
  const occupied=new Map()
  for(const f of pads){
    const [x,z]=f.center,r=(f.reach??Math.hypot(...f.size)/2)+Math.max(f.feather,Math.SQRT2)
    visit(x-r,z-r,x+r,z+r,(k,a,b,row)=>{
      let d=featureDistance(f,a,b)-(f.kind==='embed'?bearingMargin:0)
      if(f.kind!=='embed'&&d>0&&d<Math.SQRT2&&supportsPad(f,a,b,1))d=0
      if(d>=f.feather)return
      const tier=f.benches&&d>0?terraceAt(f,a,b):null
      const core=d<=0||tier?.core
      let level=mix(f.y,graded[k],ramp(0,f.feather,d))
      if(tier)level=mix(level,f.y+tier.offset,tier.weight)
      if(world.river.enabled!==false){
        const wet=graded[k]<=row.stage
        if(core&&(wet||level<=row.stage))throw failure(f.id+' pad enters water at '+a+','+b,
          issue('PAD_WATER','features/'+f.id,Math.min(graded[k],level),row.stage,
            'Move the footprint and bearing margin onto dry ground above the river stage.',{at:[a,b],unit:'m'}))
        if(wet)return
        if(tier&&level<=row.stage)throw failure(f.id+' terrace enters water at '+a+','+b,
          issue('TERRACE_WATER','features/'+f.id+'/terraces',level,row.stage,
            'Raise the tier or move its full width inland.',{at:[a,b],unit:'m'}))
      }
      if(core){
        if(occupied.has(k))throw failure('Overlapping pad interiors at '+f.id+' and '+occupied.get(k),
          issue('PAD_OVERLAP','features/'+f.id,occupied.get(k),null,
            'Separate the pads, including foundation margins and approach aprons.',{at:[a,b]}))
        occupied.set(k,f.id)
      }
      if(!occupied.has(k)||core)graded[k]=level
    })
    if(f.benches)measureTerraces(f,(u,v)=>sample(base,world,u,v),f.y,world.grid)
  }
  if(!routes.length)return graded
  let blend=new Map()
  function apply(){
    // At a junction a ford may follow the water. Its taper must not
    // pull an elevated evacuation route back below its design level.
    for(const [k,b] of blend)graded[k]=Math.max(minima?.get(k)??-Infinity,mix(graded[k],b.sum/b.weight,b.influence))
    blend=new Map()
  }
  function contribute(k,y,w){
    const b=blend.get(k)??{sum:0,weight:0,influence:0}
    b.sum+=y*w*w;b.weight+=w*w;b.influence=Math.max(b.influence,w)
    blend.set(k,b)
  }
  // Fit the vehicle corridors first. A footpath approaching the kerb
  // samples the new elevation but may not move the vehicle surface.
  const vehicle=p=>profiles?.has(p.id)&&p.kind==='road'
  const road=new Map(),vehicles=new Map()
  function gradePath(path){
    const half=path.width/2,r=half+path.shoulder
    const approach=profiles&&!profiles.has(path.id)&&path.kind==='footpath'&&path.crossing!=='ford'
    const fit=approach?fitApproach(world,base,path,occupied,road):profiles?.get(path.id)
    const nearest=fit?new Map():null
    let start=0
    for(const s of path.segments){
      // A level every four metres follows switchbacks without tracing every
      // bump in the relief. The nearest point on a segment owns its crossfall.
      const n=Math.ceil(s.length/4),levels=[]
      if(!fit)for(let i=0;i<=n;i++)levels.push(sample(base,world,s.x+s.dx*i/n,s.z+s.dz*i/n))
      visit(s.x+Math.min(s.dx,0)-r,s.z+Math.min(s.dz,0)-r,
        s.x+Math.max(s.dx,0)+r,s.z+Math.max(s.dz,0)+r,(k,x,z,row)=>{
          const u=projection(s,x,z),d=distance(s,x,z,u)
          if(d>=r||occupied.has(k))return
          let w=1-ramp(half,r,d)
          if(road.has(k))w*=1-(approach?Number(road.get(k)===1):road.get(k))
          if(world.river.enabled!==false){
            const dy=graded[k]-row.stage
            if(d<=half&&dy<=0&&path.crossing!=='ford')throw failure(path.id+' enters water at '+x+','+z+'; mark a ford or reroute',
              issue('PATH_WATER','paths/'+path.id,-dy,0,
                'Reroute onto land or mark a shallow ford and check the player wading limit.',{at:[x,z],unit:'m'}))
            w*=fit?ramp(0,.18,dy):ramp(0,.52,dy)
          }
          if(!w)return
          if(fit){
            // A station belongs to one span at a bend. Averaging the
            // two endpoints makes a false crest on each side of a turn.
            if(!nearest.has(k)||nearest.get(k).d>d)nearest.set(k,{d,y:fit.level(start+u*s.length),w})
          }else{
            const j=Math.min(n-1,Math.floor(u*n))
            contribute(k,mix(levels[j],levels[j+1],u*n-j),w)
          }
        })
      start+=s.length
    }
    if(fit)for(const [k,b] of nearest){
      if(!vehicle(path))contribute(k,b.y,b.w)
      else if(!vehicles.has(k)||b.d<vehicles.get(k).d)vehicles.set(k,b)
    }
  }
  if(profiles){
    for(const path of routes)if(vehicle(path))gradePath(path)
    // At shared ends the nearer span owns the tread. A second road's
    // rounded end cap must not flatten the first road's last metres.
    for(const [k,{y,w}] of vehicles){contribute(k,y,w);road.set(k,w)}
    apply()
  }
  for(const path of routes)if(!vehicle(path))gradePath(path)
  apply()
  return graded
}
