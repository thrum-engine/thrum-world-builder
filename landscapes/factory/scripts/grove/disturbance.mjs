// A field of windthrow and subsequent recovery. Each elliptical scar belongs
// to one world-space cell. Querying in a different order or extracting a
// smaller map never moves it. The field only changes growth opportunities.
// Player and art exclusions, collisions and explicit trees remain upstream.
import assert from 'node:assert/strict'
import {mix,ramp,noise,random} from './math.mjs'

const supported=new Set(['spacing','radius','bearing','recovery','seed'])
export function disturbance(seed,config){
  if(config==null)return
  assert(typeof config==='object'&&!Array.isArray(config)&&Object.keys(config).every(k=>supported.has(k)),
    'Expected spacing, radius, bearing, recovery and an optional seed for forest disturbance')
  const {spacing=32,radius=8,bearing=35,recovery=.43,seed:family=seed}=config
  assert(Number.isSafeInteger(family)&&[spacing,radius,bearing,recovery].every(Number.isFinite),'Invalid disturbance number')
  assert(spacing>=8&&spacing<=1024&&radius>=1&&radius<=spacing*.4,'Disturbance radius must fit within 40% of the spacing')
  assert(recovery>=0&&recovery<=1,'Forest recovery is 0–1')
  if(recovery===1)return
  const cells=new Map()
  function scar(i,j){
    const id=i+'/'+j
    if(!cells.has(id)){
      const r=random(family,'windthrow',i,j)
      const x=(i+r(.07,.93))*spacing,z=(j+r(.07,.93))*spacing
      const angle=bearing*Math.PI/180+r(-.55,.55)
      const across=radius*r(.65,1.14),along=across*r(1.36,2.1)
      // The longest possible radius is .4 × 1.14 × 2.1 cell widths.
      const strength=r(.69,1)
      cells.set(id,{x,z,c:Math.cos(angle),s:Math.sin(angle),across,along,angle,strength})
    }
    return cells.get(id)
  }
  return (x,z)=>{
    const a=Math.floor(x/spacing),b=Math.floor(z/spacing)
    let weight=0,axis
    for(let i=a-1;i<=a+1;i++)for(let j=b-1;j<=b+1;j++){
      const p=scar(i,j),dx=x-p.x,dz=z-p.z
      if(Math.abs(dx)>p.along||Math.abs(dz)>p.along)continue
      const d=((dx*p.c+dz*p.s)/p.along)**2+((dz*p.c-dx*p.s)/p.across)**2
      if(d>=1)continue
      const v=p.strength*ramp(1,.17,d)
      if(v>weight){weight=v;axis=p.angle}
    }
    if(!weight)return
    const age=recovery*mix(.72,1.21,noise(x/spacing,z/spacing,family+131))
    // Let the recovering margin keep some older trees. At full recovery
    // every selector converges to the undisturbed input, including deadwood.
    const influence=weight*(1-ramp(.61,1,recovery))
    const young=ramp(.04,.77,age)
    const gap=influence*(1-ramp(.04,.39,age))
    const residue=(1-ramp(.03,.81,age))*influence
    return {angle:axis,opening:gap,wood:residue,
      density:1-.85*gap+.17*influence*young,
      ageMultiplier:1-influence*(1.17-.93*young),
      pioneer:1+influence*1.52*ramp(0,.27,age)*(1-ramp(.52,1,age))}
  }
}
