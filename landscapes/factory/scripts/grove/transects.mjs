// Shape a valley with surveyed cross sections. West is negative and east
// positive. Wet profiles start at their respective water's edge. A dry
// course uses one continuous profile through the centre of the wash.
import {section} from '../world/terrain.mjs'
import {clamp,mix,noise,ramp} from './math.mjs'
import {requireValue} from './problems.mjs'

const finite=Number.isFinite
const within=(n,a,b)=>finite(n)&&n>=a&&n<=b
const point=p=>Array.isArray(p)&&p.length===2&&p.every(finite)
const valid=(ok,name,actual,limit,advice)=>requireValue(ok,'Invalid '+name+'. '+advice,
  'TERRAIN_PROFILE',name,actual,limit,advice)
function fields(value,path,allowed){
  valid(value&&typeof value==='object'&&!Array.isArray(value),path,null,allowed,'Supply an object.')
  for(const name of Object.keys(value))valid(allowed.includes(name),path+'/'+name,name,allowed,'Choose a listed terrain control.')
}
function ordered(rows){
  return Array.isArray(rows)&&rows.length>=2&&rows.every((p,i)=>point(p)&&(!i||p[0]>rows[i-1][0]))
}

function controls({profiles,warp=0,scale=36,grain=0,spurs=[],beds},wet){
  valid(Array.isArray(profiles)&&profiles.length,'transects/profiles',profiles?.length,1,'Supply at least one cross section.')
  for(const [i,p] of profiles.entries()){
    const path='transects/profiles/'+i
    fields(p,path,['z','knots'])
    valid(finite(p.z)&&(!i||p.z>profiles[i-1].z),path+'/z',p.z,profiles[i-1]?.z,'Order sections from low to high Z.')
    valid(ordered(p.knots),path+'/knots',null,null,'Supply at least two [offset, height] pairs in increasing offset order.')
    if(wet)valid(p.knots.some(([x,h])=>x===0&&h===0)&&p.knots.every(([x,h])=>x===0||h>0)&&
      p.knots[0][0]<0&&p.knots.at(-1)[0]>0,path+'/knots',null,[0,0],
      'Meet the river at [0,0] and give both banks positive heights above the water.')
  }
  valid(within(warp,0,128),'transects/warp',warp,[0,128],'Set the lateral variation in metres.')
  valid(within(scale,4,512),'transects/scale',scale,[4,512],'Use a wavelength between 4 and 512 m.')
  valid(within(grain,0,20),'transects/grain',grain,[0,20],'Set the vertical roughness in metres.')
  valid(Array.isArray(spurs),'transects/spurs',null,'array','Supply an array of ridges or gullies.')
  if(beds!==undefined){
    fields(beds,'transects/beds',['interval','strength','above','strike','dip'])
    const {interval,strength,above=0,strike=0,dip=0}=beds
    valid(within(interval,.5,64)&&within(strength,0,1)&&finite(above)&&finite(strike)&&within(dip,-60,60),
      'transects/beds',beds,null,'Set interval to 0.5–64 m, strength to 0–1 and dip to ±60 degrees.')
  }
  const axes=spurs.map((s,i)=>{
    const path='transects/spurs/'+i
    fields(s,path,['points','radius','crest','rise'])
    const {points,radius,crest=0,rise}=s
    valid(Array.isArray(points)&&points.length>=2&&points.every(point),path+'/points',null,2,
      'Give each axis at least two [x,z] points.')
    valid(within(radius,1,2048)&&within(crest,0,.95)&&within(rise,-1024,1024),
      path,s,null,'Use a positive radius in metres, a crest fraction of 0–0.95 and a signed rise.')
    const edges=points.slice(1).map(([a,b],n)=>{
      const [x,z]=points[n],dx=a-x,dz=b-z,den=dx*dx+dz*dz
      valid(den>1e-6,path+'/points/'+(n+1),[a,b],null,'Space adjacent points apart.')
      return {x,z,dx,dz,den}
    })
    return {edges,radius,crest,rise}
  })
  return {profiles,warp,scale,grain,axes,beds}
}

// Linear across beds keeps the surveyed breaks in slope at their actual
// offsets. Smooth interpolation along the course tangents the stations.
function interpolate(knots,x){
  let a=0,b=knots.length-1
  if(x<=knots[a][0])return knots[a][1]
  if(x>=knots[b][0])return knots[b][1]
  while(b-a>1){
    const c=(a+b)>>1
    if(knots[c][0]<x)a=c
    else b=c
  }
  return mix(knots[a][1],knots[b][1],(x-knots[a][0])/(knots[b][0]-knots[a][0]))
}
function rowAt(profiles,z){
  const next=profiles.findIndex(p=>p.z>=z)
  if(next<=0){
    const {knots}=profiles[next===0?0:profiles.length-1]
    return x=>interpolate(knots,x)
  }
  const a=profiles[next-1],b=profiles[next],t=ramp(a.z,b.z,z)
  return x=>mix(interpolate(a.knots,x),interpolate(b.knots,x),t)
}
function distance(edges,x,z){
  let best=Infinity
  for(const e of edges){
    const u=x-e.x,v=z-e.z,t=clamp((u*e.dx+v*e.dz)/e.den)
    best=Math.min(best,(u-e.dx*t)**2+(v-e.dz*t)**2)
  }
  return Math.sqrt(best)
}

export function transects(world){
  const {grid:{origin:[x0,z0],width,length},seed,trail}=world
  valid(world.river===undefined||world.river&&typeof world.river==='object'&&!Array.isArray(world.river)&&
    (world.river.enabled===undefined||typeof world.river.enabled==='boolean'),
    'river',null,null,'Supply a river object or omit it for a dry valley.')
  const wet=!!world.river&&world.river.enabled!==false
  valid(trail.enabled===false||(trail.enabled===undefined||trail.enabled===true)&&[-1,1].includes(trail.side)&&
    finite(trail.width)&&trail.width>0&&finite(trail.offset)&&trail.offset>0,
    'trail',trail,null,'Set side to -1 or 1 and use a positive width and offset.')
  valid(world.bars===undefined||Array.isArray(world.bars)&&(!world.bars.length||wet)&&world.bars.every(b=>
    b&&[-1,1].includes(b.side)&&finite(b.z)&&finite(b.width)&&b.width>0&&finite(b.length)&&b.length>0),
    'bars',null,null,'Use bars with a positive length and width on either bank of an enabled river.')
  valid(world.edits===undefined||Array.isArray(world.edits),'edits',null,null,'Supply an array of terrain edits.')
  const nx=width+1,h=new Float32Array(nx*(length+1))
  fields(world.transects,'transects',['profiles','warp','scale','grain','spurs','beds'])
  const {profiles,warp,scale,grain,axes,beds}=controls(world.transects,wet)
  const {course=[[z0,x0+width/2],[z0+length,x0+width/2]],datum}=world.river??{}
  valid(ordered(course)&&course[0][0]<=z0&&course.at(-1)[0]>=z0+length,'river/course',null,[z0,z0+length],
    'Order [z,x] knots across the full grid length.')
  // The working world is a private copy. Set a dry datum only once, after
  // measuring the full height range. Never reinterpret the source recipe.
  const river=world.river=wet?{fall:0,...world.river,course}:{enabled:false,width:0,depth:0,fall:0,course}
  if(wet)valid(within(river.width,3,2048)&&within(river.depth,.1,128)&&finite(river.fall)&&river.fall>=0,
    'river',null,null,'Use a width of at least 3 m, a depth of at least 0.1 m and nonnegative fall.')
  const rad=Math.PI/180
  const strike=(beds?.strike??0)*rad,dip=Math.tan((beds?.dip??0)*rad)
  // Strike follows a bed from +X toward +Z. Positive dip lowers the bed
  // on the right when walking along that strike.
  const dx=Math.sin(strike)*dip,dz=-Math.cos(strike)*dip
  const rows=[]
  for(let j=0;j<=length;j++){
    const z=z0+j,row=section(world,z),base=rowAt(profiles,z)
    rows.push(row)
    const {center,half}=row,stage=row.stage+(datum??0)
    const lane=trail.enabled!==false?base((row.path-center)-trail.side*half):0
    const bars=(world.bars??[]).map(b=>({side:b.side,amount:b.width*Math.exp(-(((z-b.z)/b.length)**2))}))
    for(let i=0;i<=width;i++){
      const x=x0+i,u=x-center
      const n=(scale,id)=>2*noise(x/scale,z/scale,seed+id)-1
      let margin=Math.abs(u)-half
      if(wet){
        for(const bar of bars)if(u*bar.side>0)margin+=bar.amount
        if(margin<=0){
          h[j*nx+i]=stage-river.depth*ramp(0,half*.84,-margin)
          continue
        }
      }
      const fade=wet?ramp(0,5,margin):1
      // Correlate strata and ridgeline erosion. Small scales have smaller
      // amplitudes so a full-size shoulder doesn't dissolve at a cliff.
      const offset=warp*fade*(.65*n(scale,7)+.24*n(scale*.38,11)+.11*n(scale*.14,13))
      const v=warp&&axes.length?warp*fade*(.44*n(scale,17)+.15*n(scale*.29,19)):0
      const cross=wet?Math.sign(u)*Math.max(.001,margin+offset):u+offset
      let y=base(cross)
      for(const {edges,radius,crest,rise} of axes)
        y+=rise*fade*ramp(radius,radius*crest,distance(edges,x+offset,z+v))
      if(beds){
        const {interval,strength,above=0}=beds
        const phase=(y-x*dx-z*dz)/interval,part=phase-Math.floor(phase)
        const lift=interval*(ramp(.3,.7,part)-part)
        y+=strength*lift*fade*ramp(above,above+interval,y)
      }
      if(grain)y+=grain*fade*(.53*n(15,34)+.27*n(6,37)+.15*n(2.7,41)+.05*n(1.34,47))
      if(trail.enabled!==false)y=mix(lane,y,ramp(0,3.2,Math.abs(x-row.path)-trail.width/2))
      h[j*nx+i]=wet?stage+Math.max(.001,y):y
    }
  }
  for(const e of world.edits??[]){
    const {x,z,radius,raise=0,planting=1}=e??{}
    valid([x,z,radius,raise,planting].every(finite)&&radius>0&&planting>=0&&within(x,x0,x0+width)&&within(z,z0,z0+length)&&
      (e.unlock===undefined||typeof e.unlock==='boolean'),
      'edits',e,null,'Use a centre inside the grid, positive radius and nonnegative planting.')
    for(let j=Math.max(0,Math.floor(z-z0-radius));j<=Math.min(length,z-z0+radius);j++){
      const {center,half,path}=rows[j]
      for(let i=Math.max(0,Math.floor(x-x0-radius));i<=Math.min(width,x-x0+radius);i++){
        const bank=wet?ramp(2,8,Math.abs(x0+i-center)-half):1
        const lane=trail.enabled!==false?ramp(1,5,Math.abs(x0+i-path)-trail.width/2):1
        h[j*nx+i]+=raise*ramp(radius,0,Math.hypot(x0+i-x,z0+j-z))*(e.unlock===true?1:bank*lane)
      }
    }
  }
  let minimum=Infinity
  for(const y of h){
    if(!finite(y))valid(false,'transects',null,null,'Check the heights, course and controls for non-finite values.')
    minimum=Math.min(minimum,y)
  }
  if(!wet){
    valid(datum===undefined||datum<minimum,'river/datum',datum,minimum,'Keep the disabled water datum below the survey.')
    river.datum=datum??minimum-2.5
  }
  return {h}
}
