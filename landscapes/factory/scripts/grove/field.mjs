import {trailEdge} from './layout.mjs'
// A headless map survey for an agent, an art review and a repeatable camera
// list. Read a page at a time. This code cannot alter the population.
import {join} from 'node:path'
import {readFileSync,mkdirSync} from 'node:fs'
import assert from 'node:assert/strict'
import {terrainAccess} from './read.mjs'
import {stride} from './stream.mjs'
import {section} from './survey.mjs'
import {clamp,rounded} from './math.mjs'
import {fileHash,json,save,stamp,tools} from './files.mjs'
import {drawField} from './field-draw.mjs'

const p3=x=>rounded(x,3)
export function fieldGrid(grid,window){
  const {origin:[x,z],width,length}=grid
  const [l,t,r,b]=window??[x,z,x+width,z+length]
  assert((!window||window.length===4)&&[l,t,r,b].every(Number.isFinite)&&
    l>=x&&t>=z&&r<=x+width&&b<=z+length&&r-l>=4&&b-t>=4,
    'Choose --bounds=x0,z0,x1,z1 within the survey and at least 4 m across')
  const pitch=Math.max(.15,Math.max(r-l,b-t)/960)
  const nx=Math.ceil((r-l)/pitch),nz=Math.ceil((b-t)/pitch)
  const dx=(r-l)/nx,dz=(b-t)/nz
  const coords=k=>[l+(k%nx+.5)*dx,t+(Math.floor(k/nx)+.5)*dz]
  const index=(x,z)=>x<l||x>=r||z<t||z>=b?-1:
    Math.min(nx-1,Math.floor((x-l)/dx))+nx*Math.min(nz-1,Math.floor((z-t)/dz))
  return {nx,nz,dx,dz,bounds:[l,t,r,b],n:nx*nz,coords,index}
}

// Burn a standing rock, a log, or a tree into the clearance map. Each end
// is a world position. Never substitute a circle around a log's midpoint.
function stampShape(g,{x,z,endX=x,endZ=z},radius,paint){
  const {dx,dz,nx,nz,bounds:[l,t]}=g
  const u=endX-x,v=endZ-z,den=Math.max(u*u+v*v,1e-10)
  const a=Math.max(0,Math.floor((Math.min(x,endX)-radius-l)/dx))
  const b=Math.min(nx,Math.ceil((Math.max(x,endX)+radius-l)/dx))
  const c=Math.max(0,Math.floor((Math.min(z,endZ)-radius-t)/dz))
  const d=Math.min(nz,Math.ceil((Math.max(z,endZ)+radius-t)/dz))
  for(let j=c;j<d;j++)for(let i=a;i<b;i++){
    const p=(i+.5)*dx+l-x,q=(j+.5)*dz+t-z,h=clamp((p*u+q*v)/den)
    const w=(p-u*h)**2+(q-v*h)**2
    if(w<radius*radius)paint(i+j*nx,w/(radius*radius))
  }
}

export function scanSites(g,names,select){
  const {n,dx,dz}=g
  const quantity=new Float32Array(n),sites=new Uint8Array(n),solids=new Uint8Array(n)
  const counts={},seen=new Set()
  const blur=Math.max(1.54,Math.max(dx,dz)*2)
  const tall=new Set(['fir','parasol','maple','willow'])
  const mineral=new Set(['column','rock'])
  const coarse=new Set(['fall','windthrow','stump'])
  const kind=names.map(s=>s.split('-')[0])
  let hits=0
  function scan(raw){
    assert(raw.byteLength%stride===0,'Short placement data')
    const samples=new DataView(raw.buffer,raw.byteOffset,raw.byteLength)
    for(let i=0;i<raw.byteLength;i+=stride){
      const x=samples.getFloat32(i,true),z=samples.getFloat32(i+8,true)
      const idx=g.index(x,z)
      const key=samples.getUint16(i+28,true),type=kind[key]
      assert(type,'Unknown species in placement page')
      const s=samples.getUint16(i+16,true)/4096
      const point={x,z}
      if(idx>=0)counts[type]=(counts[type]??0)+1
      const tree=tall.has(type),rock=mineral.has(type),wood=coarse.has(type)
      if(tree||wood||rock&&s>.22){
        const code=type==='column'?5:wood?4:tree?3:2
        const reach=rock?.88*s:tree?(type==='willow'?.33:.86)*s:.45*s
        stampShape(g,point,Math.max(reach,dx*.69),k=>{sites[k]=Math.max(sites[k],code)})
      }
      if(select?type!==select:tree||rock||wood||type==='litter')continue
      if(idx>=0)hits++
      // A circular parabolic kernel reduces sensitivity to cell boundaries.
      // Its integral is pi*r^2/2. Count plants, not blades or submeshes.
      stampShape(g,point,blur,(k,w)=>{quantity[k]+=(1-w)*2/(Math.PI*blur*blur)})
    }
  }
  function block(list,margin){
    for(const s of list)if(!seen.has(s.id)){
      seen.add(s.id)
      stampShape(g,s,s.radius+margin,k=>{solids[k]=1})
    }
  }
  return {scan,block,quantity,sites,solids,counts,blur,hits:()=>hits}
}

export function components(g,open){
  const {n,nx}=g,queue=new Int32Array(n),region=new Uint32Array(n)
  const parts=[]
  for(let k=0;k<n;k++){
    if(!open[k]||region[k])continue
    const id=parts.length+1
    let a=0,b=0
    function add(i){
      if(open[i]&&!region[i]){
        queue[b++]=i;region[i]=id
      }
    }
    add(k)
    while(a<b){
      const j=queue[a++]
      if(j%nx>0)add(j-1)
      if(j%nx<nx-1)add(j+1)
      if(j>=nx)add(j-nx)
      if(j<n-nx)add(j+nx)
    }
    parts.push({id,cells:b})
  }
  parts.sort((a,b)=>b.cells-a.cells)
  return {parts,region}
}

export function climateAt(climate,grid,x,z){
  const {nx,nz,step,origin:[l,t]}=grid
  const ix=clamp(Math.round((x-l)/step),0,nx-1),iz=clamp(Math.round((z-t)/step),0,nz-1)
  const p=4*(ix+iz*nx)
  return [climate[p]/255,climate[p+1]/255,climate[p+2]/255,climate[p+3]/255]
}

export function readField(area,scene,g,focus){
  const {world,layout,stream,game,ground:{habitat}}=scene
  const {bounds:[l,t,r,b],n,nx,dx,dz}=g
  const climate=readFileSync(join(area,'habitat.rgba'))
  assert.equal(climate.length,4*habitat.nx*habitat.nz)
  const ground=terrainAccess(area,world,layout)
  const s=scanSites(g,stream.names,focus)
  const [elevation,grade,wet,sun,shelter,decay,light,trail,water]=Array.from({length:9},()=>new Float32Array(n))
  const [open,flag]=[new Uint8Array(n),new Uint8Array(n)]
  const {radius,wadingDepth,eyeHeight,maxGrade=1}=game?.player??{radius:.24,wadingDepth:.36,eyeHeight:1.65}
  const major=readFileSync(join(area,'placements.bin'))
  s.scan(major)
  const pad=Math.max(4,s.blur)
  const pages=[]
  for(const [name,v] of Object.entries(layout.index)){
    if(v.x>r+pad||v.z>b+pad||v.x+v.w<l-pad||v.z+v.h<t-pad)continue
    const tile=ground.page(name)
    s.block(tile.meta.solids,radius)
    s.scan(tile.points)
    pages.push({name,x:v.x,z:v.z,compressedBytes:v.bytes,fine:v.count})
  }
  if(focus)assert(stream.names.some(s=>s.startsWith(focus+'-')),'Unknown family for this world')
  const peaks=[],dry=world.river.enabled===false
  let sampled=0,walkable=0,hmin=Infinity,hmax=-Infinity,onTrail=0
  const reasons={water:0,solid:0,steep:0,free:0}
  const {origin:[ax,az],width,length}=world.grid
  for(let j=0;j<g.nz;j++){
    const z=t+(j+.5)*dz
    const row=section(world,z)
    for(let i=0;i<nx;i++){
      const k=i+j*nx,x=l+(i+.5)*dx
      // The centre-to-centre sample is a map diagnostic. The real motor
      // integrates substeps on fitted triangles and remains authoritative.
      const y=ground.height(x,z)
      const span=Math.min(.126,radius*.46)
      const ddx=(ground.height(Math.min(x+span,ax+width),z)-ground.height(Math.max(ax,x-span),z))/(2*span)
      const ddz=(ground.height(x,Math.min(z+span,az+length))-ground.height(x,Math.max(az,z-span)))/(2*span)
      const slope=Math.hypot(ddx,ddz)
      elevation[k]=y;grade[k]=slope
      hmin=Math.min(hmin,y);hmax=Math.max(hmax,y)
      light[k]=clamp((.69+.48*ddx+.52*ddz)/Math.sqrt(1+slope*slope))
      trail[k]=Math.min(10000,trailEdge(world,row,x,z))
      water[k]=dry?-10000:row.stage-y
      const [m,a,c,d]=climateAt(climate,habitat,x,z)
      wet[k]=m;sun[k]=a;shelter[k]=c;decay[k]=d
      if(water[k]<=0){peaks.push(s.quantity[k]);sampled++}
      const why=water[k]>wadingDepth?1:s.solids[k]?2:slope>maxGrade?3:0
      flag[k]=why
      if(!why){open[k]=1;walkable++;onTrail+=Number(trail[k]<=0)}
      reasons[['free','water','solid','steep'][why]]++
    }
  }
  const distribution=peaks.sort((a,b)=>a-b)
  const quantile=q=>p3(distribution[Math.floor(q*(distribution.length-1))]??0)
  const {parts,region}=components(g,open)
  const info={
    bounds:g.bounds,sampleMetres:[p3(dx),p3(dz)],samples:n,pages:pages.length,
    pageBytes:pages.reduce((total,row)=>total+row.compressedBytes,0),
    elevationM:[p3(hmin),p3(hmax)],counts:s.counts,
    density:{focus:focus??'understory',count:s.hits(),kernelM:s.blur,drySamples:sampled,
      perSquareMetre:{p10:quantile(.1),p50:quantile(.5),p90:quantile(.9),p99:quantile(.99)}},
    mobility:{gridReasons:reasons,likelyOpenM2:p3(walkable*dx*dz),offPathM2:p3((walkable-onTrail)*dx*dz),
      regions:parts.length,largestM2:parts.slice(0,5).map(q=>p3(q.cells*dx*dz))},
    caveats:'Density uses a quadratic distance kernel. Open cells are estimated from cylinders, water and local grade, independent of facing, step integration, barriers in neighbouring cells, and other game geometry. Verify discoveries in play.'
  }
  return {g,elevation,grade,wet,sun,shelter,decay,light,trail,water,flag,region,parts,
    info,pages,eyeHeight,open,quantity:s.quantity,sites:s.sites}
}

export function stations(f){
  const {g,open,region,parts,water,grade,trail,decay,sun,quantity,elevation,eyeHeight}=f
  const {nx,nz,n,dx,dz,bounds:[l,t,r,b]}=g
  const spacing=Math.min(19,Math.min(r-l,b-t)/5)
  const sites=[]
  if(nx<7||nz<7)return sites
  const inland=Math.min(5,spacing*.66)
  const tx=Math.max(2,Math.ceil(.84/dx),Math.ceil(.043*nx)),tz=Math.max(2,Math.ceil(.84/dz),Math.ceil(.043*nz))
  const valid=new Uint8Array(n)
  const minRegion=Math.min(1024,Math.max(1,n*.003))
  const big=new Set(parts.filter(row=>row.cells>=minRegion).map(row=>row.id))
  const candidates=[]
  for(let j=tz;j<nz-tz;j++)for(let i=tx;i<nx-tx;i++){
    const k=j*nx+i
    if(!open[k]||!big.has(region[k])||grade[k]>.78||water[k]>.04)continue
    let checks=0
    const spanX=Math.min(tx,Math.ceil(.84/dx)),spanZ=Math.min(tz,Math.ceil(.84/dz))
    for(const offset of [1,-1,nx,-nx,spanX,-spanX,spanZ*nx,-spanZ*nx])checks+=open[k+offset]
    if(checks<7)continue
    valid[k]=1
    candidates.push(k)
  }
  function choose(name,score){
    let best=-Infinity,index=-1
    for(const k of candidates){
      if(!valid[k])continue
      const value=score(k)-grade[k]*.16
      if(value>best){best=value;index=k}
    }
    if(index<0||!Number.isFinite(best))return
    const [x,z]=g.coords(index),y=elevation[index]
    const tx=clamp(Math.round(2.4/dx),1,14),tz=clamp(Math.round(2.4/dz),1,14)
    // Face across the fall line so a single frame shows foreground contact
    // and elevation change. Aim into the survey at the outer boundary.
    const u=elevation[index+1]-elevation[index-1],v=elevation[index+nx]-elevation[index-nx]
    const a=-(v+.46*u),c=u-.46*v
    const inward=x<l+tx*dx||x>r-tx*dx||z<t+tz*dz||z>b-tz*dz
    const yaw=inward?Math.atan2(l+r-2*x,2*z-b-t):Math.atan2(a,-c)
    const pitch=(name==='high'?-17:name==='cover'?-27:-6)*Math.PI/180
    sites.push({name,x:p3(x),y:p3(y),z:p3(z),region:region[index],grade:p3(grade[index]),
      density:p3(quantity[index]),offPathMetres:p3(trail[index]),pose:[x,y+eyeHeight,z,-yaw,pitch,0].map(v=>rounded(v,6))})
    stampShape(g,{x,z},spacing,k=>{valid[k]=0})
  }
  choose('bank',k=>water[k]>-2?water[k]*1.2+Math.min(trail[k],1.6)*.16:-Infinity)
  choose('cover',k=>Math.log1p(quantity[k])+.48*decay[k])
  choose('high',k=>elevation[k]*.5)
  choose('shade',k=>trail[k]>inland?1-sun[k]+.23*decay[k]:-Infinity)
  choose('open',k=>trail[k]>inland?sun[k]-.34*Math.log1p(quantity[k]):-Infinity)
  choose('slope',k=>trail[k]>inland?grade[k]:-Infinity)
  return sites
}

export async function field(base,id,bounds,focus,{history=false}={}){
  const out=join(base,'products')
  const descriptor=json(join(out,id+'.json'))
  assert.equal(descriptor.id,id)
  assert(/^site-[a-f0-9]{20}$/.test(descriptor.site)&&/^area-[a-f0-9]{20}$/.test(descriptor.area))
  const scene=json(join(out,descriptor.site,'scene.json'))
  assert.equal(scene.region,descriptor.area)
  const grid=fieldGrid(scene.world.grid,bounds)
  const data=readField(join(out,descriptor.area),scene,grid,focus)
  const stationsHere=stations(data)
  const extra=history?['history-map','land','formation','rooting','patch','neighbours','read','survey','math','stream']:[]
  const key=stamp([descriptor,grid.bounds,focus,...['field','field-draw',...extra].map(name=>fileHash(join(tools,name+'.mjs')))])
  const dir=join(base,'checks',id,'field-'+key)
  mkdirSync(dir,{recursive:true})
  if(history){
    assert(/^kit-[a-f0-9]{20}$/.test(descriptor.kit))
    const {drawHistory}=await import('./history-map.mjs')
    data.info.history=await drawHistory(dir,join(out,descriptor.area),join(out,descriptor.kit),scene,grid.bounds)
  }
  const report={world:id,descriptor,...data.info,stations:stationsHere,pages:data.pages}
  save(join(dir,'survey.json'),report)
  save(join(dir,'stations.json'),{world:id,renderer:'Grove / analytical survey',fps:1,fov:57,pose:stationsHere.map(q=>q.pose)})
  if(stationsHere.length)save(join(dir,'views.json'),{world:id,motion:'stations.json',frames:stationsHere.map((_,k)=>k)})
  await drawField(data,scene.name,stationsHere,join(dir,'map.png'))
  return {out:dir,stations:stationsHere.length,...data.info}
}

