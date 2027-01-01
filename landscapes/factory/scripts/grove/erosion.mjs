// One optional native step on the existing Grove survey. The worker is
// compiled from project-local source on demand, with no Cargo registry,
// network, player dependency or changes to the host's compiler settings.
import {spawnSync} from 'node:child_process'
import {join} from 'node:path'
import {closeSync,existsSync,mkdirSync,mkdtempSync,openSync,readFileSync,renameSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {fileHash,repo,sha,stamp,tools} from './files.mjs'
import {requireValue} from './problems.mjs'
import {clamp,ramp} from './math.mjs'
import {carveTrough,floodplain} from './floodplain.mjs'
import {sample} from '../world/terrain.mjs'
import {traverse} from './path-profile.mjs'
import {featureDistance,layoutFor} from './layout.mjs'

const bytes=h=>Buffer.from(h.buffer,h.byteOffset,h.byteLength)
const digest=h=>sha(bytes(h))
const kernel=join(tools,'erosion')
const system=(ok,message,details)=>requireValue(ok,message,'EROSION_TOOL','erosion',details,'rustc',
  'Install the stable Rust compiler on PATH for erosion, or omit erosion and use a precomputed survey.')
function worker(){
  const key=stamp([process.platform,process.arch,...['kernel.rs','main.rs','water.rs'].map(f=>fileHash(join(kernel,f)))])
  const dir=join(repo,'tmp','erosion'),name=process.platform==='win32'?'solve.exe':'solve'
  const cache=join(dir,key),file=join(cache,name)
  if(existsSync(file))return file
  mkdirSync(dir,{recursive:true})
  const scratch=mkdtempSync(join(dir,'.compile-'))
  try{
    const result=spawnSync('rustc',['--edition','2021','-C','opt-level=3','-C','codegen-units=1',
      join(kernel,'main.rs'),'-o',join(scratch,name)],{encoding:'utf8'})
    system(result.status===0,'Cannot compile the physical terrain solver.',result.error?.code??result.stderr)
    try{renameSync(scratch,cache)}
    catch(e){if(!existsSync(file)||!['ENOTEMPTY','EEXIST','EPERM'].includes(e.code))throw e}
    return file
  }finally{if(existsSync(scratch))rmSync(scratch,{recursive:true,force:true})}
}

export function solve(mode,world,{nx,nz,rows,h},controls,inputs,metrics,layers){
  const {passes,rain,erodibility,repose,coast,wind,bearing,sun}=controls
  const header=new Float32Array([nx,nz,world.river.enabled!==false,passes,rain,erodibility,repose,coast,wind,bearing,sun,0])
  const stages=Float32Array.from(rows,q=>q.stage)
  const file=worker(),tmp=mkdtempSync(join(tmpdir(),'grove-flow-')),output=join(tmp,'result')
  try{
    // Large fields travel directly to a private file to avoid spawnSync's
    // output-buffer ceiling and retaining a second in-memory copy.
    const input=Buffer.concat([header,stages,h,...inputs].map(bytes))
    const fd=openSync(output,'wx')
    try{
      const result=spawnSync(file,[mode],{input,stdio:['pipe',fd,'pipe']})
      system(result.status===0,'Could not solve '+mode+' on this survey.',result.error?.code??String(result.stderr))
    }finally{closeSync(fd)}
    const raw=readFileSync(output)
    const n=nx*nz,expected=metrics.length*8+layers.length*4*n
    system(raw.length===expected,'Incomplete physical terrain result.',{actual:raw.length,expected})
    const values={}
    for(const [i,name] of metrics.entries())values[name]=raw.readDoubleLE(i*8)
    for(const [i,name] of layers.entries())values[name]=new Float32Array(raw.buffer,raw.byteOffset+metrics.length*8+i*4*n,n)
    return values
  }finally{rmSync(tmp,{recursive:true,force:true})}
}

function check(ok,path,actual,limit,how){
  requireValue(ok,how,'EROSION','erosion'+(path?'/'+path:''),actual,limit,how)
}
function record(request,path,limits,extra=[]){
  const names=[...Object.keys(limits),...extra]
  check(request&&typeof request==='object'&&!Array.isArray(request),path,null,names,'Supply an object of erosion controls.')
  const child=k=>path?path+'/'+k:k
  for(const key of Object.keys(request))check(names.includes(key),child(key),key,names,'Use a listed erosion control.')
  const result={}
  for(const [key,[min,max,defaultValue]] of Object.entries(limits)){
    const value=request[key]===undefined?defaultValue:request[key]
    check(Number.isFinite(value)&&value>=min&&value<=max&&(!['passes','braids'].includes(key)||Number.isSafeInteger(value)),
      child(key),value,[min,max],'Choose '+key+' in ['+min+', '+max+'].')
    result[key]=value
  }
  return result
}

export function erosionControls(world,request,sun=188){
  const options=record(request,'',{passes:[0,96,3],rain:[0,10,1],erodibility:[0,2,.28],repose:[10,85,34],
    coast:[0,2,0],wind:[0,3,0],bearing:[-360,360,90]},['floodplain','glacier'])
  check(Number.isFinite(sun),'sun',sun,null,'Use a finite climate.sun azimuth in degrees.')
  options.sun=sun%360
  if(request.floodplain!==undefined){
    const {width:riverWidth}=world.river
    options.floodplain=record(request.floodplain,'floodplain',{
      width:[5,1024,30],relief:[0,3,.32],braids:[0,Math.min(64,Math.floor(world.grid.length/8)),Math.min(3,Math.floor(world.grid.length/8))],
      depth:[.12,12,.64],armWidth:[3,64,clamp(.37*riverWidth,3.8,12)]
    })
  }
  if(request.glacier!==undefined)options.glacier=record(request.glacier,'glacier',{width:[4,2048,80],depth:[.01,256,12]})
  if(options.floodplain||options.coast>0)check(world.river.enabled!==false,'',null,'river',
    'Enable the river before carving a floodplain or abrading a shore.')
  return options
}

function mobility(world,{h,nx,nz,rows},decisions){
  const mask=new Uint8Array(h.length).fill(255,nx,h.length-nx)
  const {grid:{origin:[ax,az]},trail}=world
  for(let j=1;j<nz-1;j++){
    mask[j*nx]=0;mask[(j+1)*nx-1]=0
    if(trail?.enabled===false||!trail)continue
    const x=rows[j].path-ax,half=trail.width/2
    for(let i=Math.max(1,Math.floor(x-half-4));i<=Math.min(nx-2,x+half+4);i++){
      mask[j*nx+i]=Math.round(255*ramp(1,4,Math.abs(i-x)-half))
    }
  }
  // Keep the entire support polygon of a dry pad, including door aprons,
  // and a survey diagonal around dry routes. A ford or elevated deck
  // deliberately leaves the channel beneath it open.
  function protect(x,z,r,distance){
    for(let j=Math.max(1,Math.floor(z-az-r));j<=Math.min(nz-2,z-az+r);j++)
      for(let i=Math.max(1,Math.floor(x-ax-r));i<=Math.min(nx-2,x-ax+r);i++){
        const w=Math.round(255*ramp(Math.SQRT2,Math.SQRT2+2,distance(ax+i,az+j)))
        mask[j*nx+i]=Math.min(mask[j*nx+i],w)
      }
  }
  if(world.paths?.length||world.features?.length){
    const layout=layoutFor(world)
    for(const f of layout.footprints)if(f.kind!=='parcel'){
      const r=f.reach??Math.hypot(...f.size)/2
      protect(...f.center,r+4,(x,z)=>featureDistance(f,x,z))
    }
    for(const p of layout.surfaceRoutes)if(p.crossing!=='ford')for(const s of p.segments){
      const {x,z,dx,dz,length}=s
      const half=p.width/2
      // Traverse short bounding boxes even for a kilometre-long diagonal.
      const steps=Math.ceil(length/20)
      for(let i=0;i<steps;i++){
        const t=(i+.5)/steps
        protect(x+t*dx,z+t*dz,half+4+length/(2*steps),(u,v)=>{
          const a=clamp(((u-x)*dx+(v-z)*dz)/(length*length))
          return Math.hypot(u-x-a*dx,v-z-a*dz)-half
        })
      }
    }
  }
  // Existing sculpt edits and held trees remain the designer's decisions.
  for(const {x,z,radius=1} of [...world.edits??[],...decisions.filter(t=>t.action==='keep')]){
    for(let j=Math.max(1,Math.floor(z-az-radius-2));j<=Math.min(nz-2,z-az+radius+2);j++)
      for(let i=Math.max(1,Math.floor(x-ax-radius-2));i<=Math.min(nx-2,x-ax+radius+2);i++){
        const w=Math.round(255*ramp(radius,radius+2,Math.hypot(ax+i-x,az+j-z)))
        mask[j*nx+i]=Math.min(mask[j*nx+i],w)
      }
  }
  return mask
}

// Dipping resistant beds continue below the visible surface. Reuse the
// terrain's physical bedding controls rather than introducing a second
// independent strike or dip in the weathering recipe.
function resistance(world,{h,nx,nz},mask){
  const beds=world.transects?.beds
  if(!beds?.strength)return
  const {interval,strength,above=0,strike=0,dip=0}=beds,[x,z]=world.grid.origin
  const angle=strike*Math.PI/180,gradient=Math.tan(dip*Math.PI/180)
  const dx=Math.sin(angle)*gradient,dz=-Math.cos(angle)*gradient
  for(let j=1;j<nz-1;j++)for(let i=1;i<nx-1;i++){
    const p=j*nx+i,y=h[p]
    if(y<=above)continue
    const plane=(y-dx*(x+i)-dz*(z+j))/interval
    const hard=ramp(.1,.45,plane-Math.floor(plane))*ramp(above,above+interval,y)
    mask[p]=Math.round(mask[p]*(1-.82*strength*hard))
  }
}

const quantities=['erodedM3','depositedM3','exportedM3','suspendedM3','slumpedM3','saltationM3','abrasionM3']
export function hydraulicMobility(world,data,decisions=[]){
  const mask=mobility(world,data,decisions)
  resistance(world,data,mask)
  return mask
}
export function erode(world,data,request,{climate,decisions=[]}={}){
  const controls=erosionControls(world,request,climate?.sun)
  const input={...data,h:data.h.slice()}
  const mask=mobility(world,input,decisions)
  if(controls.glacier)carveTrough(world,input,mask,controls.glacier)
  const arms=controls.floodplain?floodplain(world,input,mask,controls.floodplain):undefined
  resistance(world,input,mask)
  const {h,sediment_depth,talus,...budget}=solve('erode',world,input,controls,[mask],quantities,['h','sediment_depth','talus'])
  let net=0,changed=0,maxCut=0,maxFill=0
  for(let i=0;i<h.length;i++){
    const dy=h[i]-input.h[i]
    if(!dy)continue
    net+=dy;changed++;maxCut=Math.max(maxCut,-dy);maxFill=Math.max(maxFill,dy)
  }
  const report={parent:digest(data.h),prepared:digest(input.h),eroded:digest(h),controls,
    changed,maxCut,maxFill,netM3:net,...budget,roundoffM3:net+budget.exportedM3+budget.suspendedM3}
  return {h,sediment_depth,talus,parent:input.h,rows:data.rows,arms,report}
}

export function measureErosion(world,source,erosion){
  const {width,length}=world.grid
  const {parent,report}=erosion
  const {h}=source
  const sediment_depth=h===erosion.h?erosion.sediment_depth:erosion.sediment_depth.slice()
  const talus=h===erosion.h?erosion.talus:erosion.talus.slice()
  // Deposits refer to what remains after roads and building pads. Do not
  // bury a removed fan under a new road or show fill as fresh alluvium.
  if(h!==erosion.h)for(let k=0;k<h.length;k++)if(h[k]!==erosion.h[k]){
    const cut=erosion.h[k]-h[k]
    talus[k]=cut<0?0:Math.max(0,talus[k]-Math.max(0,cut-sediment_depth[k]))
    sediment_depth[k]=cut<0?0:Math.max(0,sediment_depth[k]-cut)
  }
  const data={h,nx:width+1,nz:length+1,rows:erosion.rows}
  const {sinks,...layers}=solve('fields',world,data,report.controls,[parent,sediment_depth,talus],['sinks'],
    ['flow','wetness','slope','insolation','bedrock_exposure'])
  const fields={...layers,sediment_depth,talus}
  const hashes=Object.fromEntries(Object.entries(fields).map(([name,field])=>[name,digest(field)]))
  const arms=erosion.arms?.map(points=>{
    let length=0,minDepth=Infinity,at=null
    for(let i=1;i<points.length;i++){
      const [x,z]=points[i],a=points[i-1]
      length+=Math.hypot(x-a[0],z-a[1])
      traverse(world.grid,a,points[i],(x,z)=>{
        const depth=(world.river.datum??0)-world.river.fall*z-sample(data,world,x,z)
        if(depth<minDepth){minDepth=depth;at=[x,z]}
      })
    }
    return {start:points[0],end:points.at(-1),length,minDepth,at,wet:minDepth>0}
  })
  return {fields,erosionReport:{...report,result:digest(h),sinks,hashes,...(arms?{arms}:{})}}
}
