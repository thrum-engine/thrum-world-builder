// A named lighting setup can ask for more structure in a shallow deck,
// smoother pooling over slopes or a cooler skylight in shade. Work on
// the resolved lighting only. None of this changes a planting decision.
import assert from 'node:assert/strict'
import {clamp,mix,ramp} from './math.mjs'

export function daylight(scene,controls){
  if(controls==null)return
  assert(typeof controls==='object'&&!Array.isArray(controls),'Specify daylight controls by name')
  for(const [k,v] of Object.entries(controls)){
    assert(['brokenSky','softMist','coolShade'].includes(k)&&Number.isFinite(v)&&v>=0&&v<=1,
      'Daylight uses brokenSky, softMist and coolShade from zero to one')
  }
  const {brokenSky=0,softMist=0,coolShade=0}=controls
  const w=scene.weather
  if(w&&brokenSky){
    // Leave clear skies and deep storm decks alone. At partial cover,
    // a deeper field of smaller broken cloud can admit fingers of light.
    const blend=brokenSky*ramp(.18,.62,w.coverage)*ramp(1,.89,w.coverage)*ramp(.95,.48,w.depth_scale)
    if(blend){
      w.coverage=mix(w.coverage,Math.min(.94,w.coverage+.075),blend)
      w.kind=mix(w.kind,Math.max(w.kind,.39),blend)
      w.deck=mix(w.deck??.5,Math.max(w.deck??.5,.74),blend)
      w.depth_scale=mix(w.depth_scale,Math.max(w.depth_scale,.775),blend)
    }
  }
  if(w&&softMist){
    // A ground bank can be many times deeper than a thread of mist
    // above moving water. Express the softness and noise scale in terms
    // of that depth, keeping mass, altitude and advection unchanged.
    w.variation=mix(w.variation??2,Math.min(w.variation??2,1.38),softMist)
    if(w.banks)w.banks=w.banks.map(b=>{
      const atLeast=(a,b)=>mix(a,Math.max(a,b),softMist)
      const erosion=b.erosion??.8
      if(b.affinity==='water')return {...b,
        granularity:atLeast(b.granularity,Math.min(b.depth*1.72,b.granularity*1.35)),
        erosion:mix(erosion,erosion*.69,softMist)}
      if(b.affinity!=='land')return b
      return {...b,softness:atLeast(b.softness,b.depth*.64),
        granularity:atLeast(b.granularity,b.depth*.82),pooling:atLeast(b.pooling??.33,.25),
        erosion:mix(erosion,Math.min(erosion,.24),softMist)}
    })
  }
  if(coolShade){
    // Grade only after validating the game's own controls. Preserve the
    // highlights and roll-off so the sun keeps its chosen colour.
    const look=scene.look??{contrast:1,saturation:1,shadow:[1,1,1],mid:[1,1,1],sunlit:[1,1,1],roll:0}
    const balance=(rgb,target)=>rgb.map((v,i)=>clamp(v*mix(1,target[i],coolShade),.25,2))
    scene.look={...look,contrast:Math.min(1.5,look.contrast*(1+.036*coolShade)),
      saturation:look.saturation*(1-.033*coolShade),shadow:balance(look.shadow,[1.064,1.154,1.178]),
      mid:balance(look.mid,[.917,1.128,1.079])}
  }
}
