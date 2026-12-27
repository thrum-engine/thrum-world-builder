import {hash,section,build} from './terrain.mjs'
import {inspect} from './inspect.mjs'

// A choice of generator, never a hand-edited list of points in the brief.
// The resulting recipe is complete and editable even without this module.
export function variation(base,{mode='valley',seed,bends=5,swing=55,strength=100}) {
  if(!['valley','ridges'].includes(mode) ||
     ![seed,bends,swing,strength].every(Number.isInteger) ||
     seed<1||seed>2147483647||bends<2||bends>10||swing<10||swing>95||strength<50||strength>160)
    throw Error('Invalid variation controls')
  const r=structuredClone(base)
  r.study={mode,seed,bends,swing,strength}
  r.uplands={seed:seed+31,strength:strength/100}
  if(mode==='ridges') return r

  const {width,length,origin:[x0,z0]}=r.grid
  const room=width/2-r.river.width*.62-r.trail.offset-r.trail.width-5
  if(room<=0) throw Error('Widen the grid to leave room for the trail')
  r.seed=seed
  const random=(i,s)=>hash(i,s,seed)
  const span=length/(bends+1),amplitude=Math.min(room,span*.82)*swing/100
  const mid=x0+width/2, sign=random(0,7)>.5?1:-1
  const round=x=>Math.round(x*100)/100
  r.river.course=[]
  r.bars=[]
  for(let i=0;i<bends+2;i++){
    const side=sign*(i%2===0?1:-1)
    const end=i===0||i===bends+1
    const z=round(z0+span*(i+(end?0:(random(i,2)-.5)*.44)))
    const x=round(mid+side*amplitude*(.37+.63*random(i,1)))
    r.river.course.push([i===0?z0:i===bends+1?z0+length:z,x])
    if(!end)r.bars.push({z,side:-side,length:round(span*(.14+.09*random(i,4))),
      width:round(r.river.width*(.10+.12*random(i,3)))})
  }
  // Cameras are relative to the generated reach. Look upstream toward the next bend.
  const mark=r.bars.at(-1), z=mark.z, side=r.trail.side
  const at=(z,offset)=>section(r,z).center+offset
  function eye(name,z,x,height,pitch){
    const focus=Math.max(z0,z-span*.58)
    return {name,x:round(x),z:round(z),height,pitch,
      yaw:round(Math.atan2(at(focus,0)-x,z-focus)*180/Math.PI)}
  }
  const bank=(z,dir)=>at(z,dir*(section(r,z).half+2.6))
  const start=Math.min(z0+length,z+span*.43)
  r.views=[eye('Opening',start,bank(start,side),1.65,4),
    eye('Trail',start,section(r,start).path,1.65,-4),
    eye('Gravel bar',z,bank(z,mark.side),1.65,2),
    eye('Overlook',start,section(r,start).path,Math.min(90,length*.14),-32)]
  return r
}

export function evaluate(recipe,{maxGrade=.15}={}){
  if(!Number.isFinite(maxGrade)||maxGrade<=0)throw Error("Invalid trail grade")
  const data=build(recipe), checks=inspect(recipe,data)
  const issues=[]
  if(!(checks.minChannelDepth>0))issues.push('Exposed channel centre')
  if(!(checks.minTrailClearance>0))issues.push('Flooded trail')
  if(!(checks.maxTrailGrade<=maxGrade))issues.push('Trail above grade limit')
  if(checks.views.some(v=>!(v.dryMetres>0)))issues.push('Wet viewpoint')
  const {origin:[x],width}=recipe.grid
  if(data.rows.some(s=>s.center-s.half<=x||s.center+s.half>=x+width||
    s.path-recipe.trail.width/2<=x||s.path+recipe.trail.width/2>=x+width))issues.push('Bank outside grid')
  return {data,checks,issues}
}
