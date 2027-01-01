// A game owns the wall line and the approach to a door. Keep both in the
// same local XZ frame from the first survey through player collision.
import assert from 'node:assert/strict'
import {failure,issue,requireValue} from './problems.mjs'
import {ramp} from './math.mjs'

const finite=Number.isFinite
const sides={'+x':[1,0],'-x':[-1,0],'+z':[0,1],'-z':[0,-1]}
export const bearingMargin=Math.SQRT2
const wallRadius=.075
export function localXZ(f,x,z){
  const u=x-f.center[0],v=z-f.center[1]
  return [u*f.cos+v*f.sin,v*f.cos-u*f.sin]
}
export function worldXZ(f,u,v){
  return [f.center[0]+u*f.cos-v*f.sin,f.center[1]+u*f.sin+v*f.cos]
}
function corners([u,v],[w,d]){
  return [[u-w/2,v-d/2],[u+w/2,v-d/2],[u+w/2,v+d/2],[u-w/2,v+d/2]]
}
function rectDistance(u,v,[w,d]){
  const x=Math.abs(u)-w/2,z=Math.abs(v)-d/2
  return Math.hypot(Math.max(0,x),Math.max(0,z))+Math.min(0,Math.max(x,z))
}
export function foundationDistance(f,x,z){
  const [u,v]=localXZ(f,x,z)
  const a=f.apron,body=rectDistance(u,v,f.size)
  return a?Math.min(body,rectDistance(u-a.center[0],v-a.center[1],a.size)):body
}
export function foundation(f,inside){
  assert(typeof f.asset==='string'&&/\.glb$/i.test(f.asset),f.id+' needs a game-local GLB asset')
  return foundationPlan(f,inside)
}

// A parcel can be surveyed before a building kit is selected.
export function foundationPlan(f,inside){
  const {id,entry,size,scale=1,yaw=0,feather=3}=f
  assert(inside(f.center)&&Array.isArray(size)&&size.length===2&&size.every(v=>finite(v)&&v>=.3&&v<=48),
    id+' needs a centre and a wall footprint of 0.3–48 m per side')
  assert(finite(scale)&&scale>0&&finite(yaw)&&feather>=1&&
    (f.elevation===undefined||finite(f.elevation)),id+' needs a positive scale, finite angle and level, and feather ≥ 1 m')
  const radians=yaw*Math.PI/180
  const site={...f,cos:Math.cos(radians),sin:Math.sin(radians),scale,feather}
  const [w,d]=size
  if(entry!==undefined){
    assert(entry&&Object.hasOwn(sides,entry.side)&&Object.keys(entry).every(k=>['side','width','depth','offset'].includes(k)),
      id+' entry takes side (+x, -x, +z or -z), width, depth and optional offset')
    const [dx,dz]=sides[entry.side],{width,depth,offset=0}=entry
    assert(finite(width)&&finite(depth)&&finite(offset)&&width>0&&depth>=.5&&depth<=16&&
      Math.abs(offset)+width/2<=(dx?d:w)/2-2*wallRadius,id+' entry must fit between the corners and be 0.5–16 m deep')
    const center=dx?[dx*(w+depth)/2,offset]:[offset,dz*(d+depth)/2]
    site.apron={center,size:dx?[depth,width]:[width,depth],dx,dz,offset}
  }
  const apron=site.apron
  site.rectangles=[corners([0,0],size),...(apron?[corners(apron.center,apron.size)]:[])]
    .map(points=>points.map(([u,v])=>worldXZ(site,u,v)))
  assert(site.rectangles.flat().every(inside),id+' foundation or entry is outside the survey')
  site.reach=Math.max(...site.rectangles.flat().map(([x,z])=>Math.hypot(x-f.center[0],z-f.center[1])))+bearingMargin
  if(f.terraces!==undefined)site.benches=benches(site,inside)
  return site
}

// Begin outside the bearing margin so even a rotated wall keeps all
// three vertices of every triangle under its feet at the floor level.
function benches(f,inside){
  const {terraces:t,id,size:[w,d]}=f
  assert(t&&Object.hasOwn(sides,t.side)&&Object.keys(t).every(k=>['side','width','rise','count'].includes(k)),
    id+' terraces take side (+x, -x, +z or -z), width, rise and optional count')
  assert(t.side!==f.entry?.side,id+' terraces cannot cross the entrance')
  const {width,rise,count=1}=t
  assert(Number.isInteger(count)&&count>=1&&finite(width)&&width>=1.5&&width*count+1<=f.feather,
    id+' needs whole terraces at least 1.5 m wide, with 1 m or more of feather left beyond the last')
  assert(finite(rise)&&Math.abs(rise)>=.01&&Math.abs(rise)*count<=24,
    id+' needs a signed terrace rise of at least 0.01 m and at most 24 m of total relief')
  const [dx,dz]=sides[t.side],base=(dx?w:d)/2+bearingMargin,half=(dx?d:w)/2
  const edge=(t,q)=>worldXZ(f,dx?dx*(base+t):q,dz?dz*(base+t):q)
  const tiers=Array.from({length:count},(_,i)=>{
    const lo=i*width,hi=(i+1)*width
    const corners=[edge(lo,-half),edge(hi,-half),edge(hi,half),edge(lo,half)]
    assert(corners.every(inside),id+' terrace '+(i+1)+' is outside the survey')
    return {corners,offset:(i+1)*rise}
  })
  return {dx,dz,base,half,width,end:count*width,tiers}
}

export function terraceAt(f,x,z){
  const [u,v]=localXZ(f,x,z)
  const {dx,dz,base,half,width,end,tiers}=f.benches
  const t=u*dx+v*dz-base,cross=Math.abs(dx?v:u)
  if(t<=1e-8||t>=f.feather)return
  const lateral=1-ramp(half,half+Math.min(1.7,f.feather-end),cross)
  if(!lateral)return
  const index=Math.min(tiers.length-1,Math.floor((t-1e-8)/width))
  const core=t<=end+1e-8&&cross<=half+1e-8
  return {index,offset:tiers[index].offset,core,weight:core?1:lateral*(1-ramp(end,f.feather,t))}
}

// Count only complete 00–11 survey triangles on each tier. Sampling
// their refined vertices catches material displacement inside a flat
// triangle even if the metre grid is untouched.
export function measureTerraces(f,ground,level,grid,resolution=1){
  const {origin:[ax,az]}=grid
  const at=(i,j)=>terraceAt(f,ax+i,az+j)
  return f.benches.tiers.map(({offset,corners},index)=>{
    const xs=corners.map(([x])=>x-ax),zs=corners.map(([,z])=>z-az)
    const y=level+offset,seen=new Set()
    let areaM2=0,maxError=0
    const belongs=(i,j)=>{
      const t=at(i,j)
      return t?.core===true&&t.index===index
    }
    const inspect=(i,j)=>{
      const key=j*resolution*(grid.width*resolution+1)+i*resolution
      if(seen.has(key))return
      seen.add(key)
      maxError=Math.max(maxError,Math.abs(ground(ax+i,az+j)-y))
    }
    for(let j=Math.floor(Math.min(...zs));j<=Math.ceil(Math.max(...zs));j++)
      for(let i=Math.floor(Math.min(...xs));i<=Math.ceil(Math.max(...xs));i++){
        if(!belongs(i,j))continue
        inspect(i,j)
        if(!belongs(i+1,j+1))continue
        const east=belongs(i+1,j),south=belongs(i,j+1)
        if(!east&&!south)continue
        areaM2+=.5*(Number(east)+Number(south))
        for(let v=0;v<=resolution;v++)for(let u=0;u<=resolution;u++){
          if(u%resolution===0&&v%resolution===0)continue
          if(east&&u>=v||south&&u<=v)inspect(i+u/resolution,j+v/resolution)
        }
      }
    const name=f.id+' terrace '+(index+1)
    assert(areaM2>0,name+' has no complete level triangle. Widen it or move it relative to the survey grid.')
    requireValue(maxError<=.001,name+' differs from the requested level by '+maxError+' m',
      'TERRACE_CONTACT','features/'+f.id+'/terraces',maxError,.001,'Move the tier clear of adjacent grading.',{unit:'m'})
    return {level:y,areaM2,samples:seen.size,maxError}
  })
}

// Walls are the same swept cylinders as fallen timber. Split the entry
// wall at the jambs and offset each end cap away from the opening.
export function wallBodies(f){
  const [w,d]=f.size,bodies=[]
  for(const [side,[dx,dz]] of Object.entries(sides)){
    const point=k=>dx?worldXZ(f,dx*w/2,k):worldXZ(f,k,dz*d/2)
    const half=(dx?d:w)/2
    function wall(a,b){
      // The collision reader loads one neighbouring page. Keep each span
      // within a minimum 24 m page, including its clearance search.
      const count=Math.ceil((b-a)/20)
      for(let i=0;i<count;i++){
        const [x,z]=point(a+(b-a)*i/count),[endX,endZ]=point(a+(b-a)*(i+1)/count)
        bodies.push({x,z,endX,endZ,id:'wall/'+f.id+'/'+bodies.length,owner:f.id,asset:'wall',radius:wallRadius})
      }
    }
    if(side===f.entry?.side){
      const {offset=0,width}=f.entry
      wall(-half,offset-width/2-wallRadius)
      wall(offset+width/2+wallRadius,half)
    }else wall(-half,half)
  }
  return bodies
}

// A structure sits on the level survey. Independently sample the actual
// triangles delivered to the game under each corner, jamb and threshold.
export function bearing(f,ground,level,grid,resolution){
  const points=f.rectangles.flat()
  const checks=points.map(([x,z])=>({x,z,delta:ground(x,z)-level}))
  const maxError=Math.max(...checks.map(p=>Math.abs(p.delta)))
  if(maxError>.001){
    const {x,z}=checks.find(c=>Math.abs(c.delta)===maxError)
    throw failure(f.id+' foundation differs from the delivered ground by '+maxError+' m',
      issue('FOUNDATION_CONTACT','features/'+f.id,maxError,.001,
        'Check the graded extent and overlapping features at the worst corner or jamb.',{at:[x,z],unit:'m'}))
  }
  if(!f.benches)return {checks,maxError}
  const terraces=measureTerraces(f,ground,level,grid,resolution)
  return {checks,terraces,maxError:Math.max(maxError,...terraces.map(t=>t.maxError))}
}
