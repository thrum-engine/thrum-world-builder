// Opens what thrum_pipeline.sculpt.joint.hair wrote (see Pack there) and draws the lots that were left to chance.

import * as T from 'three'
import {inflate} from '../unpack.js'

const KINDS={f4:Float32Array,f2:Uint16Array,i4:Int32Array,u4:Uint32Array,u2:Uint16Array,u1:Uint8Array}
const half=T.DataUtils.toHalfFloat

function column(bytes,v,out){
  const wide=v.shape.length>1?v.shape.at(-1):1,N=v.shape.reduce((a,b)=>a*b,1),n=N/wide,{at,planes,step}=v
  const bits=v.type==='f4'&&!step?new Uint32Array(out.buffer):out
  for(let c=0;c<wide;c++){
    let last=0
    for(let i=0;i<n;i++){
      const o=at+c*n+i
      let z=bytes[o]
      for(let p=1,f=256;p<planes;p++,f*=256)z+=bytes[o+p*N]*f
      if(v.signed)z=z&1?-(z+1)/2:z/2
      if(v.delta)last=z+=last
      bits[i*wide+c]=step?(v.type==='f2'?half(z*step):z*step):z
    }
  }
  return out
}

export async function unpack(file,list){
  const bytes=await inflate(new Uint8Array(file)),out={}
  for(const [name,v] of Object.entries(list))out[name]=column(bytes,v,new KINDS[v.type](v.shape.reduce((a,b)=>a*b,1)))
  return out
}

// Even chances, the same on every visit.
const dice=seed=>()=>{seed=seed+0x6d2b79f5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296}

// All short hairs in one set of arrays, whatever each kind had to store.
export function short(parts,A){
  const N=parts.reduce((s,p)=>s+p.count,0),o={corner:new Uint32Array(3*N),frame:new Uint32Array(3*N),bary:new Float32Array(2*N),look:new Uint16Array(4*N)}
  for(const k of ['mid','tip','tuft'])o[k]=new Uint16Array(3*N)
  for(const {kind,first,count,absorbs} of parts){
    const get=k=>A[`${kind}.${k}`],c=get('corner'),f=get('frame')
    for(let i=0;i<count;i++){
      const a=3*i,b=3*(first+i)
      o.corner[b]=c[a];o.corner[b+1]=c[a]+c[a+1];o.corner[b+2]=c[a]+c[a+2]
      for(let k=0;k<3;k++)o.frame[b+k]=o.corner[b+k]+(f?f[a+k]:0)
    }
    o.bary.set(get('bary'),2*first)
    if(kind!=='down'){for(const k of ['mid','tip','tuft'])o[k].set(get(k),3*first);o.look.set(get('look'),4*first);continue}
    // Down: 0.7 to 2 mm long and 0.02 to 0.03 mm thick, rising from the skin at 5 to 16 degrees and then lying over.
    const roll=dice(11),way=get('way')
    for(let i=0;i<count;i++){
      const long=.7+1.3*roll(),rise=(5+11*roll())*Math.PI/180,x=Math.cos(way[i]),y=Math.sin(way[i]),b=3*(first+i),l=4*(first+i)
      const m=.5*long*Math.cos(rise),z=.5*long*Math.sin(rise),t=m+.5*long*Math.cos(.4*rise)
      o.mid.set([half(m*x),half(m*y),half(z)],b)
      o.tip.set([half(t*x),half(t*y),half(z+.5*long*Math.sin(.4*rise))],b)
      o.tuft.set([half(.92*long*x),half(.92*long*y),half(.05)],b)
      o.look.set([half(.010+.005*roll()),...absorbs.map(half)],l)
    }
  }
  return o
}
