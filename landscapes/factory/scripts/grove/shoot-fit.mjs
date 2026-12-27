import assert from 'node:assert/strict'
import {point} from './math.mjs'

// Least squares on the rendered high-detail triangles, weighted by the
// opacity mask. Each visible texel contributes its barycentric weights to
// two linear combinations of the original vertices. Solve once per chart.
// Coordinates are along the stem (t) and across the needles (x), with
// zero at the stem attachment. The intercept is fixed to the new pivot.
export function planeFit(strips,frame,rgba,side,gutter){
  const width=side-2*gutter,pivot=frame[4],end=frame[5]
  const vertices=strips.flatMap(([t,l,r])=>[l,pivot,r].map(u=>({t,x:u-pivot,a:0,b:0})))
  let tt=0,tx=0,xx=0
  for(let i=3;i<vertices.length;i++)if(i%3){
    for(const [j,k,l] of [[i-4,i-3,i-1],[i-3,i,i-1]]){
      const a=vertices[j],b=vertices[k],c=vertices[l]
      const dx=b.x-a.x,dy=b.t-a.t,ex=c.x-a.x,ey=c.t-a.t
      const det=dx*ey-dy*ex
      const minU=Math.max(0,Math.floor(side*(pivot+Math.min(a.x,b.x,c.x))-gutter))
      const maxU=Math.min(width,Math.ceil(side*(pivot+Math.max(a.x,b.x,c.x))-gutter))
      const minV=Math.max(0,Math.floor(side*end*(1-Math.max(a.t,b.t,c.t))-gutter))
      const maxV=Math.min(width,Math.ceil(side*end*(1-Math.min(a.t,b.t,c.t))-gutter))
      for(let v=minV;v<maxV;v++){
        const t=1-(v+gutter+.5)/(side*end)
        for(let u=minU;u<maxU;u++){
          if(rgba[(v*width+u)*4+3]<128)continue
          const x=(u+gutter+.5)/side-pivot
          const r=((x-a.x)*ey-(t-a.t)*ex)/det
          const s=((t-a.t)*dx-(x-a.x)*dy)/det
          if(r<0||s<0||r+s>1)continue
          tt+=t*t;tx+=t*x;xx+=x*x
          a.a+=t*(1-r-s);a.b+=x*(1-r-s)
          b.a+=t*r;b.b+=x*r
          c.a+=t*s;c.b+=x*s
        }
      }
    }
  }
  const d=tt*xx-tx*tx
  assert(d>1.e-10,'Needle image has no opaque area to fit')
  return vertices.map(({t,x,a,b})=>({t,x,a:(xx*a-tx*b)/d,b:(tt*b-tx*a)/d}))
}

export function representative(coefficients,sh,rest,tilt,twist){
  const forward=sh.along.clone().normalize(),width=sh.across.length()
  const origin=sh.base.clone().sub(rest)
  const axis=point(),across=point()
  const p=point(),side=point(),up=point()
  let row
  for(const {t,x,a,b} of coefficients){
    if(row!==t){
      side.copy(sh.across).applyAxisAngle(forward,twist*t)
      up.copy(sh.normal).applyAxisAngle(forward,twist*t)
      row=t
    }
    const u=x*sh.flip
    p.copy(origin).addScaledVector(sh.along,t).addScaledVector(sh.across,sh.roll*t*t)
      .addScaledVector(sh.normal,sh.tip*t*t).addScaledVector(side,u)
      .addScaledVector(up,-tilt*width*u*u)
    axis.addScaledVector(p,a)
    across.addScaledVector(p,b*sh.flip)
  }
  return {axis,across}
}

// Split the chart into small patches for crown thinning. Empty texels
// cannot protect an otherwise invisible branch in the selection pass.
export function patches(frame,rgba,side,gutter,n=9){
  const blocks=new Map(),pivot=frame[4],end=frame[5],w=side-2*gutter
  for(let y=0;y<w;y+=2)for(let x=0;x<w;x+=2){
    if(rgba[(y*w+x)*4+3]<128)continue
    const t=1-(y+.5+gutter)/(side*end)
    if(t<0)continue
    const u=(x+.5+gutter)/side
    const key=Math.floor(t*n)*n+Math.floor(u*n)
    const b=blocks.get(key)??{x:0,t:0,count:0}
    b.count++;b.t+=t;b.x+=u-pivot
    blocks.set(key,b)
  }
  const slots=[]
  for(const p of blocks.values()){
    const area=p.count*4/(side*side*end)
    if(area*n*n<.059)continue
    slots.push({t:p.t/p.count,x:p.x/p.count})
  }
  return slots
}
