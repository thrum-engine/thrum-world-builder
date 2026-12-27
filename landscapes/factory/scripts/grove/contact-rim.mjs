// The pivot tells us very little about where an asymmetric or tilted
// solid touches the soil. Intersect the actual placed surface with the
// receiving height field. Use the resulting segments on both sides of
// each ground tile. Contact is static, independent of sun and observer.
import {clamp} from './math.mjs'

const scratch=new WeakMap()
export function contactRim(part,matrix,ground){
  const {attributes:{POSITION:p},indices}=part
  let buf=scratch.get(part)
  if(!buf){buf=new Float64Array(p.length);scratch.set(part,buf)}
  const m=matrix.elements
  let min=Infinity,max=-Infinity
  for(let i=0;i<p.length;i+=3){
    const u=p[i],v=p[i+1],w=p[i+2]
    const x=m[0]*u+m[4]*v+m[8]*w+m[12],z=m[2]*u+m[6]*v+m[10]*w+m[14]
    const d=m[1]*u+m[5]*v+m[9]*w+m[13]-ground(x,z)
    buf[i]=x;buf[i+1]=d;buf[i+2]=z
    min=Math.min(min,d);max=Math.max(max,d)
  }
  if(min>0||max<.0001)return
  let l=Infinity,r=-Infinity,t=Infinity,b=-Infinity
  const lines=[]
  for(let k=0;k<indices.length;k+=3){
    let a=3*indices[k],j=3*indices[k+1],c=3*indices[k+2]
    const A=buf[a+1]>0,B=buf[j+1]>0,C=buf[c+1]>0
    if(A===B&&B===C)continue
    // Put the lone corner in A. Both crossing edges now start there.
    if(A===B){const tmp=a;a=c;c=tmp}
    else if(A===C){const tmp=a;a=j;j=tmp}
    const h=buf[a+1],f=h/(h-buf[j+1]),g=h/(h-buf[c+1])
    const x=buf[a]+f*(buf[j]-buf[a]),z=buf[a+2]+f*(buf[j+2]-buf[a+2])
    const u=buf[a]+g*(buf[c]-buf[a]),v=buf[a+2]+g*(buf[c+2]-buf[a+2])
    if(x===u&&z===v)continue
    l=Math.min(l,x,u);r=Math.max(r,x,u)
    t=Math.min(t,z,v);b=Math.max(b,z,v)
    lines.push(x,z,u,v)
  }
  if(!lines.length)return
  // Scale by exposed height, limited by the actual width on this slope.
  const extent=Math.min(max*1.41,Math.hypot(r-l,b-t)*.65)
  return {l,t,r,b,lines,core:Math.min(.056,extent*.232),width:Math.min(.218,extent*.716)}
}

// A sub-texel seam should fade, not turn into a large dark patch. The
// closest segment wins. Many triangles meeting at a corner cost no more
// light than one straight edge. Shadows never compound between meshes.
export function rimShade(rims,patch,side,gutter=0){
  const [x0,z0,x1,z1]=patch
  const dx=(side-2*gutter)/(x1-x0),dz=(side-2*gutter)/(z1-z0)
  const data=new Float32Array(side*side)
  const halo=.5*Math.hypot(1/dx,1/dz)
  for(const q of rims){
    const radius=Math.hypot(q.width,halo)
    if(q.l-radius>x1+gutter/dx||q.r+radius<x0-gutter/dx||q.t-radius>z1+gutter/dz||q.b+radius<z0-gutter/dz)continue
    const core=Math.hypot(q.core,halo),a=.535*q.core/core,b=.34*q.width/radius
    const lines=q.lines
    for(let k=0;k<lines.length;k+=4){
      const x=lines[k],z=lines[k+1],u=lines[k+2],v=lines[k+3]
      const X=u-x,Z=v-z,sq=X*X+Z*Z
      if(sq<=1e-18)continue
      const l=Math.max(0,Math.ceil((Math.min(x,u)-radius-x0)*dx+gutter-.5))
      const t=Math.max(0,Math.ceil((Math.min(z,v)-radius-z0)*dz+gutter-.5))
      const r=Math.min(side-1,Math.floor((Math.max(x,u)+radius-x0)*dx+gutter-.5))
      const w=Math.min(side-1,Math.floor((Math.max(z,v)+radius-z0)*dz+gutter-.5))
      for(let j=t;j<=w;j++){
        const V=z0+(j+.5-gutter)/dz-z
        for(let i=l;i<=r;i++){
          const U=x0+(i+.5-gutter)/dx-x
          const f=clamp((X*U+Z*V)/sq)
          const d=(U-f*X)**2+(V-f*Z)**2
          if(d>=radius*radius)continue
          const h=Math.max(0,1-d/(core*core)),g=1-d/(radius*radius)
          const index=j*side+i
          data[index]=Math.max(data[index],a*h*h+b*g*g)
        }
      }
    }
  }
  return data
}

