// Resolve the footprint of mobile gravel independently of player movement,
// plant order and chunk order. A candidate always competes against its
// larger neighbours, including neighbours which themselves lose. This
// makes the dependency a single hop across the halo of a page.
import {clamp,ramp,noise,random} from './math.mjs'
const sizes={tuft:.055,sorrel:.052,flower:.039,salal:.122,fern:.092,glass:.068,willow:.136,litter:.022}
const stone=p=>p.asset.startsWith('rock-')
const footprint=(entry,p,fixed)=>{
  const [a,b]=entry.levels[0].bounds
  const [x,y,z]=p.scale,k=Math.cbrt(x*y*z)
  // Fit both the authoring stretch and the uniform scale of a compact
  // instance. The shoulders taper before the maximum extent of the mesh.
  const u=(b[0]-a[0])*.5*(.48*x+.52*k),v=(b[2]-a[2])*.5*(.48*z+.52*k)
  const c=Math.cos(p.yaw),s=Math.sin(p.yaw)
  return {x:p.x,z:p.z,c,s,u,v,id:p.id,span:Math.max(u,v),area:fixed?Infinity:u*v}
}
// Radial distance of a ray intersecting the rotated ellipse.
function reach(item,x,z){
  const u=(item.c*x-item.s*z)/item.u,v=(item.s*x+item.c*z)/item.v
  return 1/Math.sqrt(u*u+v*v)
}
// The survey chooses habitat. The final quarter- or eighth-metre relief
// chooses which shoots take hold and where mobile material can settle.
// A sheltered pocket can retain a little more than a convex shoulder.
// All probes fit inside the fine bake halo, including adjacent-page AO.
export function retention(fine,ground,core,seed){
  const stats={shedStones:0,shedShoots:0,shedCatch:0}
  const [l,t,bx,bz]=core
  const rows=fine.filter(p=>{
    const mineral=stone(p)
    const leaves=p.asset.startsWith('litter-')
    if(!mineral&&!leaves&&!p.asset.startsWith('tuft-')&&!p.asset.startsWith('glass-'))return true
    const {x,z}=p,d=mineral?clamp(.65*p.scale[0],.109,.269):.171
    const left=ground(x-d,z),right=ground(x+d,z),far=ground(x,z-d),near=ground(x,z+d)
    const grade=Math.hypot(right-left,near-far)/(.000001+2*d)
    if(grade<.32)return true
    const hollow=clamp(((left+right+far+near)*.25-ground(x,z))/d,-.14,.155)
    const patch=noise(.77*x,.77*z,seed+154)
    const limit=(mineral?.56:leaves?.631:.704)+.33*(patch-.5)+.952*hollow
    const loss=ramp(limit-.131,limit+.219,grade)
    if(loss===0||loss<1&&random('shelter',seed,p.id)()>=loss)return true
    if(x>=l&&z>=t&&x<bx&&z<bz){
      if(mineral)stats.shedStones++
      else stats.shedShoots++
      if(p.id.startsWith('catch/'))stats.shedCatch++
    }
    return false
  })
  return {rows,stats}
}
export function settleGravel(registry,landmarks,fine,core){
  const grid=new Map(),mobile=new Map()
  // The largest loose stone is 0.52 m in scale. Keep 0.8 m of search
  // radius even before including the neighbouring stone itself.
  let margin=.8
  for(const p of fine)if(stone(p)){
    const f=footprint(registry[p.asset],p,false)
    mobile.set(p,f);margin=Math.max(margin,f.span)
  }
  const stats={loose:0,underRock:0,crowded:0,plantsInside:0,catchRemoved:0}
  const index=(x,z)=>Math.floor(x)+','+Math.floor(z)
  function register(f){
    const r=f.span+margin
    if(core&&(f.x+r<core[0]-3||f.x-r>core[2]+3||f.z+r<core[1]-3||f.z-r>core[3]+3))return
    for(let i=Math.floor(f.x-r);i<=f.x+r;i++)for(let j=Math.floor(f.z-r);j<=f.z+r;j++){
      const key=index(i,j)
      if(!grid.has(key))grid.set(key,[])
      grid.get(key).push(f)
    }
  }
  for(const p of landmarks)if(stone(p))register(footprint(registry[p.asset],p,true))
  for(const f of mobile.values())register(f)
  function accept(p){
    const {x,z}=p,f=mobile.get(p)
    const owned=!core||x>=core[0]&&z>=core[1]&&x<core[2]&&z<core[3]
    if(owned&&f)stats.loose++
    const near=grid.get(index(x,z))
    if(!near)return true
    let pad=0
    if(!f){
      const k=p.asset.split('-')[0]
      if(!Object.hasOwn(sizes,k))return true
      pad=clamp(sizes[k]*p.scale[0],.01,.22)
    }
    for(const n of near){
      if(f&&(n.area<f.area||n.area===f.area&&n.id>=p.id))continue
      if(!f&&n.span<.031)continue
      const u=x-n.x,v=z-n.z,r2=u*u+v*v
      if(r2>(n.span+(f?.span??pad))**2)continue
      const d=Math.sqrt(r2)
      if(d>0){
        const a=u/d,b=v/d
        const occupied=reach(n,a,b)
        const extra=f?reach(f,a,b)*.849:pad
        if(d>=(n.area===Infinity?.862:.889)*occupied+extra)continue
      }
      if(owned){
        if(p.id.startsWith('catch/'))stats.catchRemoved++
        if(!f)stats.plantsInside++
        else if(n.area===Infinity)stats.underRock++
        else stats.crowded++
      }
      return false
    }
    return true
  }
  return {rows:fine.filter(accept),stats}
}
