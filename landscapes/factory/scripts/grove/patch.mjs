// Sample a horizontal footprint in world space. Only ground connected to
// the anchor is usable. A diagonal corner or a pocket across a cut is not
// a bridge. Sample spacing is explicit so callers can judge small features.
import assert from 'node:assert/strict'
import {clamp} from './math.mjs'

const patterns=new Map()
function disk(n){
  if(patterns.has(n))return patterns.get(n)
  const points=[],side=n*2+3,index=new Int32Array(side*side).fill(-1)
  for(let i=-n;i<=n;i++)for(let j=-n;j<=n;j++){
    if(i*i+j*j>n*n)continue
    const p=(n+1+i)*side+n+1+j
    index[p]=points.length
    points.push({p,u:i/n,v:j/n})
  }
  for(const s of points)s.next=[-1,1,-side,side].map(d=>index[s.p+d]).filter(i=>i>=0)
  const pattern={points,centre:index[(n+1)*(side+1)]}
  patterns.set(n,pattern)
  return pattern
}

// A probe returns a record for usable ground, null for a barrier. Depth
// integrates to cubic metres. The balance of the support uses its two
// principal moments about the footprint centre, penalising both a thin
// strip and a patch displaced to one side. Full, even cover scores one.
export function patchProbe(radius,probe,rings=4){
  assert(Number.isFinite(radius)&&radius>0&&Number.isInteger(rings)&&rings>=2&&rings<=32,'Choose a positive radius and 2–32 intervals per radius')
  const {points,centre}=disk(rings),count=points.length
  const queue=new Int32Array(count),seen=new Uint8Array(count)
  const cell=Math.PI*radius*radius/count
  const expected=points.reduce((s,p)=>s+p.u*p.u,0)/count
  return (x,z)=>{
    seen.fill(0);seen[centre]=1;queue[0]=centre
    let size=1,used=0,depth=0,store=0,u=0,v=0,uu=0,vv=0,uv=0,firstBarrier=Infinity
    for(let i=0;i<size;i++){
      const p=points[queue[i]]
      const sample=probe(x+radius*p.u,z+radius*p.v)
      if(!sample){firstBarrier=Math.min(firstBarrier,radius*Math.hypot(p.u,p.v));continue}
      const d=sample.soilDepth??0
      depth+=d
      store+=d*(sample.fertility??1)*(.35+.65*(sample.wetness??1))
      used++;u+=p.u;v+=p.v;uu+=p.u*p.u;vv+=p.v*p.v;uv+=p.u*p.v
      for(const q of p.next)if(!seen[q]){
        queue[size++]=q
        seen[q]=1
      }
    }
    const a=used||1
    const xx=uu/a-(u/a)**2,yy=vv/a-(v/a)**2,xy=uv/a-u*v/(a*a)
    const minor=.5*(xx+yy-Math.hypot(xx-yy,2*xy))
    return {coverage:used/count,area:used*cell,balance:clamp(minor/expected),
      soilVolume:depth*cell,reserve:store*cell,samples:count,interval:radius/rings,
      ...(Number.isFinite(firstBarrier)?{firstBarrier}:{})}
  }
}
