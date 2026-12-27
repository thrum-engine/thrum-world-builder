// Offline estimate of Thrum's radial foliage detail contract. The game
// supplies zero hysteresis, one placement key across parts and adjoining
// mesh levels, and a separate, optional direction/depth crown atlas.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {existsSync,readFileSync} from 'node:fs'

export const radial='radial-720-v1'
const focal=360/Math.tan(29*Math.PI/180)
const quantize=x=>Math.round(x*65535)/65535

// Retained runs predate the scene tag. Match the engine used for the
// four-starter study explicitly. Older planar captures stay reproducible.
export function referenceFor(checkout,revision){
  if(revision==='822bd8fe4f97d0acee6c1136e00b633a391b15ee')return radial
  if(!checkout)return
  const file=join(checkout,'crates/thrum-asset-gpu/src/foliage/tiers.rs')
  if(!existsSync(file))return
  const text=readFileSync(file,'utf8')
  const expected={FOLIAGE_REFERENCE_HEIGHT_PX:720,DEFAULT_CROSSOVER_FRACTION:.15,DEFAULT_DISPERSION:.15,TERMINAL_FADE:.3}
  if(text.includes('RadialView')&&Object.entries(expected).every(([name,x])=>
    Number(text.match(new RegExp(name+': f32 = ([0-9.]+);'))?.[1])===x))return radial
}

// Fixed per-placement spread of the terminal cutoff. Evaluate once at
// bind time, never per camera, frame, material or requested render scale.
export function spread(id){
  const mix=(x,k)=>BigInt.asUintN(64,(x^(x>>33n))*k)
  const x=mix(mix(id,0xff51afd7ed558ccdn),0xc4ceb9fe1a85ec53n)
  return .15*(2*Number((x^(x>>33n))>>40n)/16777215-1)
}

// Interleaved gradient noise is anchored to the pixel, not the plant.
export function dither(x,y){
  const f=Math.fround
  const p=f(f(f(.06711056)*x)+f(f(.00583715)*y))
  const v=f(f(52.9829189)*(p-Math.floor(p)))
  return v-Math.floor(v)
}

export function referenceFocal(fov){
  assert(fov>0&&fov<180,'Expected a perspective camera')
  return 360/Math.tan(fov*Math.PI/360)
}

function weight([a,b],px){
  if(px>=b)return 1
  if(px<=a)return 0
  const t=(px-a)/(b-a)
  return t*t*(3-2*t)
}

// Plants farther from the play area can be absent from the start of
// the ladder. A bank is a set of nested prefixes of a single record list.
export function tierIndex(scene,bytes){
  if(scene.foliageReplay!==radial)return
  const groups=new Map(),index=new Map(),cutoffs=new Float32Array(bytes.length/28)
  function add(draw,lo,hi,crown=false){
    const [start,n]=draw.bank
    assert(start>=0&&n>=1&&(start+n)*28<=bytes.length,'Invalid plant bank')
    const group=groups.get(start)??new Map()
    const key=[lo,hi,crown].join('/')
    const tier=group.get(key)??{n,lo,hi,crown,items:[]}
    assert(tier.n===n,'Unequal material counts within a detail tier')
    tier.items.push(draw)
    group.set(key,tier)
    groups.set(start,group)
  }
  for(const d of scene.draws)if(d.bank&&d.band){
    const [height,,near,far]=d.band
    add(d,focal*height/far,near?focal*height/near:Infinity)
  }
  for(const d of scene.impostors??[])if(d.bank)add(d,0,d.threshold,true)
  for(const [start,group] of groups){
    const list=[...group.values()].sort((a,b)=>b.lo-a.lo||b.hi-a.hi)
    for(const tier of list){
      const byPlant=new Array(tier.n)
      for(const d of tier.items)index.set(d,byPlant)
    }
    let first=0
    for(const end of [...new Set(list.map(t=>t.n))].sort((a,b)=>a-b)){
      const levels=list.filter(t=>t.n>=end),ramps=[]
      for(let i=1;i<levels.length;i++){
        const {crown,hi,items}=levels[i],at=levels[i-1].lo
        ramps.push(crown?(items[0].transition??[hi,hi]):[at*.925,at*1.075])
      }
      for(const [k,{lo,hi,crown,items}] of levels.entries()){
        const fade=k===ramps.length&&!crown&&lo>0
        const rule={lower:ramps[k]?.[0]??lo,upper:ramps[k-1]?.[1]??hi,
          first:k===0&&!crown,fade,ramps,k}
        index.get(items[0]).fill(rule,first,end)
        if(fade)for(let i=start+first;i<start+end;i++)cutoffs[i]=lo*(1+spread(bytes.readBigUInt64LE(i*28)))
      }
      first=end
    }
  }
  return {index,cutoffs}
}

export function projected(pxFocal,dx,dy,dz,height,scale){
  const squared=dx*dx+dy*dy+dz*dz
  return squared<=.0025?Infinity:pxFocal*height*scale/Math.sqrt(squared)
}

// A tier owns [lo, hi) of the pixel noise. Overlapping crossovers
// allocate successive shares of the remaining coverage. Model the three
// normalised 16-bit values uploaded for the view, including the root sink.
export function coverage(rules,slot,px,cutoffs,out){
  const {lower,upper,first,fade,ramps,k}=rules
  if(px>upper||first&&upper!==Infinity&&px===upper)return false
  let sink=1
  if(fade){
    const cut=cutoffs[slot]
    if(px<cut*.7||px<=0)return false
    if(px<cut)sink=weight([cut*.7,cut],px)
  }else if(px<lower)return false
  let rest=1
  for(let i=0;i<k;i++)rest*=1-weight(ramps[i],px)
  out.lo=quantize(1-rest)
  out.hi=ramps[k]?quantize(1-rest*(1-weight(ramps[k],px))):1
  out.sink=quantize(sink)
  return true
}
