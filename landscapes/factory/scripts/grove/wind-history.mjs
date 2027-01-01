// A directional site study, in metres. Trace the same world-space gust through
// topography, optional built mass and connected water. These are art-direction
// indices, not a wind tunnel, a salinity model or an engineering load rating.
import {sha} from './files.mjs'
import {requireValue} from './problems.mjs'
import {clamp,ramp} from './math.mjs'
import {sample} from './survey.mjs'

const options=['gust','years','recover','lee','stage','roof','breaks']
const falloff=.6

// Invert the surveyed ground exposure to find the height of the wind
// shadow. A sapling can be in the lee of a ridge that its parent's crown
// clears. A sample inside a solid obstruction stays fully sheltered.
export function windAbove(exposure,metres){
  if(exposure<=0)return 0
  const shelter=(1/exposure-1)/falloff
  return 1/(1+Math.max(0,shelter-Math.max(0,metres))*falloff)
}
function expect(ok,path,actual,limit,how) {
  requireValue(ok,how,'WIND_HISTORY','weatherHistory/'+path,actual,limit,how)
}

function controls(input) {
  const valid=input&&typeof input==='object'&&!Array.isArray(input)
  expect(valid&&Object.keys(input).every(k=>options.includes(k)),'',input,options,'Use the weatherHistory schema.')
  const {gust,years=0,recover=12,lee=12,stage='surge',roof=0,breaks=[]}=input
  const pair=v=>Array.isArray(v)&&v.length===2&&v.every(Number.isFinite)
  expect(pair(gust)&&Math.hypot(...gust)>0&&Math.hypot(...gust)<=150,'gust',gust,150,
    'Supply [east,south] wind in metres per second, with speed above 0 and at most 150.')
  for(const [key,value,a,b] of [['years',years,0,5000],['recover',recover,.1,5000],['lee',lee,1,80],['roof',roof,0,1000]])
    expect(Number.isFinite(value)&&value>=a&&value<=b,key,value,[a,b],'Choose '+key+' in ['+a+', '+b+'].')
  expect(['high','surge'].includes(stage),'stage',stage,['high','surge'],'Choose the water stage during the event.')
  expect(Array.isArray(breaks)&&breaks.length<=512,'breaks',breaks,512,'List up to 512 windbreaks.')
  for(const [i,b] of breaks.entries()){
    expect(b&&Object.keys(b).every(k=>['at','size','yaw','top'].includes(k))&&pair(b.at)&&pair(b.size)&&
      b.size.every(s=>s>0&&s<=4096)&&Number.isFinite(b.top)&&Math.abs(b.top)<=20000&&Number.isFinite(b.yaw??0),
      'breaks/'+i,b,null,'Give centre at [x,z], size [width,depth], optional yaw in degrees and absolute top in metres.')
  }
  return {gust,years,recover,lee,stage,roof,breaks}
}

// Supply an approximate roof rise for planned lots, even before buildings are
// chosen. Other obstructions, such as a forest belt or a wall, have a surveyed top.
function obstacles({origin:[x0,z0],step},nx,nz,lots,{roof,breaks}) {
  if(!breaks.length&&!(lots.length&&roof))return
  const result=new Float32Array(nx*nz).fill(-Infinity)
  function add([x,z],[w,d],degrees,top) {
    const a=degrees*Math.PI/180,c=Math.cos(a),s=Math.sin(a)
    const radius=Math.hypot(w,d)/2
    const l=Math.max(0,Math.ceil((x-radius-x0)/step)),r=Math.min(nx-1,Math.floor((x+radius-x0)/step))
    const b=Math.max(0,Math.ceil((z-radius-z0)/step)),t=Math.min(nz-1,Math.floor((z+radius-z0)/step))
    for(let j=b;j<=t;j++)for(let i=l;i<=r;i++){
      const dx=x0+i*step-x,dz=z0+j*step-z
      if(Math.abs(c*dx+s*dz)<=w/2&&Math.abs(c*dz-s*dx)<=d/2){
        const p=j*nx+i
        result[p]=Math.max(result[p],top)
      }
    }
  }
  if(roof)for(const lot of lots)add(lot.center,lot.size,lot.yaw,lot.elevation+roof)
  // SDK yaw is clockwise around +Y when viewed from below. The settlement
  // survey records the angle of the local X basis towards +Z.
  for(const b of breaks)add(b.at,b.size,-(b.yaw??0),b.top)
  return result
}

// Sweep one grid line at a time. Each ray has a single upwind parent. Interpolating
// fetch between two parents would leak a fraction of a long channel across a bank.
// The digital line stays within half a sample of the requested bearing.
export function windHistory(world,data,input,lots=[]) {
  const {nx,nz,h,fields={}}=data
  const config=controls(input)
  const {gust:[x,z],years,recover,stage,lee}=config
  const roof=obstacles(world.grid,nx,nz,lots,config)
  const sea=fields[stage+'_water'],sill=fields.flood_threshold
  const speed=Math.hypot(x,z),alongX=Math.abs(x)>=Math.abs(z)
  const major=alongX?x:z,minor=alongX?z:x
  const n=alongX?nx:nz,m=alongX?nz:nx,sign=Math.sign(major)
  const metres=world.grid.step*speed/Math.abs(major)
  const shadow=new Float32Array(m),last=new Float32Array(m)
  const length=new Float32Array(m),carry=new Float32Array(m)
  const mist=new Float32Array(m),plume=new Float32Array(m)
  const wind_exposure=new Float32Array(h.length),fetch=new Float32Array(h.length)
  const spray=new Float32Array(h.length),storm_damage=new Float32Array(h.length)
  const age=clamp(years/recover),residual=1-ramp(0,1,age)
  const shift=i=>Math.round(i*minor/major)
  // Shelter decays one metre for each 'lee' metres downstream. Only connected
  // wetted ground produces spray. Inland transport decays in still or sheltered air.
  const drying=Math.exp(-metres/Math.max(1,speed*.86))
  let open=0,sheltered=0,maximum=0,damaged=0
  for(let row=0;row<n;row++){
    const i=sign>0?row:n-1-row,delta=shift(i)-shift(i-sign)
    for(let j=0;j<m;j++) {
      const p=alongX?j*nx+i:i*nx+j
      const up=j-delta,prior=row>0&&up>=0&&up<m
      const wet=sea&&sill&&sill[p]<=sea[p]+1e-6&&sea[p]>h[p]+1e-5
      const ground=wet?sea[p]:h[p]
      const top=Math.max(ground,roof?.[p]??-Infinity)
      const lid=prior?last[up]-metres/lee:-Infinity
      shadow[j]=Math.max(top,lid)
      const obstructed=top>ground+.01
      const exposure=obstructed?0:1/(1+Math.max(0,lid-ground)*falloff)
      const from=prior?carry[up]:0
      length[j]=wet&&!obstructed?(from?from+metres:metres*.5):0
      const run=length[j]===0?0:Math.max(0,length[j]-metres*.5)
      const incoming=prior?plume[up]*drying:0
      const squall=clamp(speed/24)**2
      const spraySource=wet?(1-Math.exp(-run/22))*squall:0
      mist[j]=Math.max(spraySource,incoming)*exposure
      wind_exposure[p]=exposure
      fetch[p]=run
      spray[p]=mist[j]
      // An index of lost cover. Keep rocky sites less sensitive than flooded,
      // soft banks. Recovery removes the gap but not the wind or water history.
      const softness=1-.42*(fields.bedrock_exposure?.[p]??0)
      const saturation=wet?1:fields.wetness?.[p]??0
      const load=(speed*exposure/24)**2*(.68+.32*saturation)*softness
      const damage=ramp(.12,1.08,load)*residual
      storm_damage[p]=damage
      maximum=Math.max(maximum,run)
      if(!obstructed){
        open+=exposure>.85
        sheltered+=exposure<.5
        damaged+=damage
      }
    }
    last.set(shadow)
    carry.set(length)
    plume.set(mist)
  }
  const maps={wind_exposure,fetch,spray,storm_damage}
  const hashes=Object.fromEntries(Object.entries(maps).map(([id,f])=>[id,sha(Buffer.from(f.buffer))]))
  const report={controls:config,speed,bearing:Math.atan2(z,x),age,hashes,
    plannedRoofs:config.roof?lots.length:0,water:!!(sill&&sea),maximumFetch:maximum,
    openSamples:open,shelteredSamples:sheltered,meanDamage:damaged/h.length}
  return {fields:maps,report}
}

// Give site damage the same contract as the optional hand-directed windthrow
// patches. Do not disturb the random stream, IDs or exclusions of surviving plants.
export function weatherScars(world,data,patch) {
  const report=data.weatherReport
  if(!report||report.age>=1||!data.fields?.storm_damage)return patch
  const {age,bearing:angle}=report
  const loss={h:data.fields.storm_damage,nx:data.nx,nz:data.nz}
  return (x,z)=>{
    const prior=patch?.(x,z)
    const strength=sample(loss,world,x,z)
    if(strength<.001)return prior
    const wood=strength*(1-ramp(.12,.95,age))
    const opening=strength*(1-ramp(.04,.67,age))
    const local={angle,wood,opening,density:1-.73*opening,ageMultiplier:1-.52*strength,
      pioneer:1+strength*1.35*ramp(0,.28,age)*(1-ramp(.54,1,age))}
    if(!prior)return local
    const combine=(a,b)=>a+b-a*b
    return {angle:wood>prior.wood?angle:prior.angle,opening:combine(opening,prior.opening),
      wood:combine(wood,prior.wood),density:prior.density*local.density,
      ageMultiplier:prior.ageMultiplier*local.ageMultiplier,pioneer:Math.max(prior.pioneer,local.pioneer)}
  }
}
