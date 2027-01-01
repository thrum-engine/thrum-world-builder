// Opt-in engineered fill lies above natural bank history and below normal
// grading. A named causeway can reclaim wet ground. Fords and elevated
// boardwalks leave the channel open, and never turn into embankments.
import {sample} from '../world/terrain.mjs'
import {featureDistance,layoutFor} from './layout.mjs'
import {clamp,ramp} from './math.mjs'
import {requireValue} from './problems.mjs'
import {clearance} from './support.mjs'
import {firstConnectedStage} from './water-surface.mjs'

const kinds=new Set(['pad','terrace','plaza','embed'])
function check(ok,path,actual,limit,how){
  requireValue(ok,how,'DRY_ACCESS','hydrology/raise'+path,actual,limit,how)
}

export function raiseControls(request){
  check(request&&typeof request==='object'&&!Array.isArray(request)&&
    Object.keys(request).every(k=>['to','pads','paths'].includes(k)),'',request,null,'Name dry pads and paths to raise.')
  const {to='surge',pads=[],paths=[]}=request
  check(['high','surge'].includes(to),'/to',to,['high','surge'],'Raise to high water or storm surge.')
  for(const [key,ids] of Object.entries({pads,paths})){
    check(Array.isArray(ids)&&ids.every(id=>typeof id==='string'&&/^[a-z][a-z0-9-]{0,62}$/.test(id))&&
      new Set(ids).size===ids.length,'/'+key,ids,null,'List unique '+key+' IDs.')
  }
  check(pads.length+paths.length>0,'',request,null,'Choose at least one pad or path.')
  return {to,pads:[...pads].sort(),paths:[...paths].sort()}
}

export function raiseDry(world,data,controls){
  const {raise:{to,pads,paths},freeboard,kind}=controls
  const layout=layoutFor(world)
  const {origin:[ax,az],width,length}=world.grid
  const {h:base,nx}=data,h=base.slice(),levels=new Map(),minima=new Map()
  const crest=z=>controls[to]+freeboard+(kind==='river'?(world.river.datum??0)-world.river.fall*z:0)
  const each=(l,t,r,b,visit)=>{
    const hi=Math.min(width,Math.floor(r-ax)),last=Math.min(length,Math.floor(b-az))
    for(let j=Math.max(0,Math.ceil(t-az));j<=last;j++)
      for(let i=Math.max(0,Math.ceil(l-ax));i<=hi;i++)visit(j*nx+i,ax+i,az+j)
  }
  // An extra cell diagonal supports every triangle clipped by the
  // requested bearing polygon, including a rotated corner or hairpin.
  function lift(k,d,level,feather){
    if(level<=base[k])return
    const weight=1-ramp(Math.SQRT2,Math.SQRT2+feather,d)
    h[k]=Math.max(h[k],base[k]+weight*(level-base[k]))
  }
  for(const id of pads){
    const f=layout.sites.find(f=>f.id===id&&kinds.has(f.kind))
    check(f,'/pads',id,null,'Choose a pad, terrace, plaza or embed from the layout.')
    const [x,z]=f.center
    const upstream=f.reach??(Math.abs(f.sin)*f.size[0]+Math.abs(f.cos)*f.size[1])/2
    const level=Math.max(crest(z-upstream),f.elevation??sample(data,world,x,z))
    levels.set(id,level)
    const feather=Math.max(2,f.feather),r=(f.reach??Math.hypot(...f.size)/2)+Math.SQRT2+feather
    each(x-r,z-r,x+r,z+r,(k,u,v)=>lift(k,featureDistance(f,u,v),level,feather))
  }
  for(const id of paths){
    const path=layout.surfaceRoutes.find(p=>p.id===id&&p.crossing!=='ford')
    check(path,'/paths',id,null,'Choose an ordinary surface path. A ford or boardwalk must leave the watercourse open.')
    const half=path.width/2,feather=Math.max(2.5,path.shoulder),r=half+Math.SQRT2+feather
    for(const {x,z,dx,dz,length:run} of path.segments){
      // Do not scan square kilometres for a long diagonal street.
      const n=Math.ceil(run/16)
      for(let k=0;k<n;k++){
        const a=x+dx*(k+.5)/n,b=z+dz*(k+.5)/n,m=r+run/(2*n)
        each(a-m,b-m,a+m,b+m,(p,u,v)=>{
          const t=clamp(((u-x)*dx+(v-z)*dz)/(run*run))
          const d=Math.hypot(u-x-dx*t,v-z-dz*t)
          const level=crest(v)
          if(d<=half+Math.SQRT2)minima.set(p,level)
          lift(p,d-half,level,feather)
        })
      }
    }
  }
  let fillM3=0,areaM2=0,maxFill=0
  for(let k=0;k<h.length;k++)if(h[k]>base[k]){
    fillM3+=h[k]-base[k];areaM2++;maxFill=Math.max(maxFill,h[k]-base[k])
  }
  const features=world.features?.map(f=>levels.has(f.id)?{...f,elevation:levels.get(f.id)}:f)
  return {world:features?{...world,features}:world,h,minima,report:{fillM3,areaM2,maxFill}}
}

// Check actual post-grading support, including stair decks at board
// height. An intentionally flooded path is useful information, not a
// generation failure. The location of its worst depth lets us re-grade
// a small section instead of lifting a whole district.
export function accessSurvey(data,world,profiles,observe){
  if(!data.hydrologyReport)return []
  const {controls}=data.hydrologyReport
  const {nx,nz,fields}=data
  const at=(h,x,z)=>sample({h,nx,nz},world,x,z)
  function checkSite(id,kind){
    const item={id,kind,highDepth:0,surgeDepth:0,needed:0,worst:null}
    const selected=controls.raise?.[kind==='path'?'paths':'pads'].includes(id)
    const target=selected?controls.raise.to:'surge'
    function visit(x,z,y){
      const high=at(fields.high_water,x,z),surge=at(fields.surge_water,x,z)
      const crest=firstConnectedStage(data,world,x,z)
      observe?.(id,x,z,y,crest,high-controls.high)
      if(crest<=high+1e-6)item.highDepth=Math.max(item.highDepth,high-y)
      if(crest<=surge+1e-6)item.surgeDepth=Math.max(item.surgeDepth,surge-y)
      const level=target==='high'?high:surge
      const required=level+controls.freeboard-y
      if((selected||crest<=level+1e-6)&&required>item.needed+1e-5){
        item.needed=required;item.worst=[x,z]
      }
      return y
    }
    return {item,visit}
  }
  const report=[]
  for(const f of layoutFor(world).sites)if(kinds.has(f.kind)){
    const [x,z]=f.center,{item,visit}=checkSite(f.id,'pad')
    clearance(world.grid,1,(u,v)=>visit(u,v,sample(data,world,u,v)),
      {x,z,u:f.cos,v:f.sin,half:f.size[0]/2,width:f.size[1]/2})
    report.push(item)
  }
  for(const {summary,samples} of profiles){
    const {item,visit}=checkSite(summary.id,'path')
    for(const {x,z,y} of samples)visit(x,z,y)
    report.push(item)
  }
  return report
}
