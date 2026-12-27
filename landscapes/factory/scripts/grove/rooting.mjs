// Carrying capacity for a tree or a colony. This is a conservative art
// model, not an allometric law. The pre-canopy field prevents a tree from
// justifying its own size with the shade and debris it would produce.
import {clamp,ramp} from './math.mjs'
import {patchProbe} from './patch.mjs'

export function rooting(at,kind){
  const colony=kind==='parasol'
  const radius=colony?2.1:2.5
  const viable=s=>s&&s.soilDepth>=(colony?.065:.14)&&s.bedrock<=(colony?.88:.76)
  const patch=patchProbe(radius,(x,z)=>{
    const s=at(x,z)
    return viable(s)?s:null
  },5)
  return (x,z,grade)=>{
    const centre=at(x,z),room=patch(x,z),rock=at.nearest?.(x,z)
    // Each resource limits growth independently. A damp seam with a deep
    // reservoir on one side can still have a very poor hold at the stem.
    const potential=colony?34:43
    const max=(a,b,v)=>1.4+potential*ramp(a,b,v)**.67
    const limits={
      depth:viable(centre)?max(colony?.057:.124,colony?.66:1,centre.soilDepth):0,
      grade:potential*ramp(colony?1.19:1.04,colony?.46:.39,grade)**1.37,
      spread:1.4+potential*room.coverage**(colony?2.16:2.86),
      purchase:1.4+potential*room.balance**(colony?.94:1.24),
      supply:max(colony?.07:.31,colony?4.3:9.6,room.reserve)
    }
    // A trunk needs purchase for its flare in addition to the usable
    // soil in the rest of the disk. Neighbouring stones can limit age.
    if(rock)limits.clearance=potential*ramp(.09,colony?1.52:1.88,rock.distance)
    // The exposed shoulders must fit before the long roots can find seams.
    // A neighbouring slab can be close even if most of the patch is lush.
    const plate=at.plates?.id(x,z)
    const gap=Math.min(rock?.distance??Infinity,room.firstBarrier!=null?
      Math.max(0,room.firstBarrier-.39*room.interval):Infinity)
    if(Number.isFinite(gap))limits.shoulder=Math.max(0,(gap-.076)/(colony?.109:.049))
    const limiting=Object.keys(limits).reduce((a,b)=>limits[a]<=limits[b]?a:b)
    const limit=limits[limiting]
    const survival=limit>0&&viable(centre)&&room.coverage>.08&&room.balance>.025?clamp(.17+.83*ramp(1.1,10.5,limit)):0
    return {centre,grade,rock,plate,radius,room,limits,limiting,limit,survival}
  }
}

// Pick a real younger form. A minimum retained scale keeps poor terrain
// from producing a bonsai with veteran bark. The taller of the two axes
// covers both nonuniform instances and uniform engine adapters.
export function fitGrowth(forms,desired,s,sy,limit){
  const reach=Math.max(s,sy)+1/8192
  if(forms[desired].height*reach<=limit)return {asset:desired,s,sy}
  const capacity=limit/reach
  let asset
  for(const [id,e] of Object.entries(forms)){
    if(e.role==='snag'||e.height>capacity/.79||e.height>forms[desired].height)continue
    if(!asset||forms[asset].height<e.height)asset=id
  }
  if(!asset)return
  const amount=Math.min(1,capacity/forms[asset].height)
  return {asset,s:s*amount,sy:sy*amount}
}
