// Bake the way a fitted solid shelters its immediate surroundings. Project
// only faces above the receiving surface. Buried spalls leave no dark discs.
// World-space samples and a guard band keep the same contact across pages,
// even where neighbouring pages use different texture sizes.
import {clamp,mix} from './math.mjs'

const pitch=1/16
const pad=6
const size=16
function blur(src,w,h,r){
  const dst=new Float32Array(w*h),row=new Float32Array(w*h),area=(2*r+1)**2
  for(let j=0;j<h;j++){
    const k=j*w
    let s=0
    for(let i=0;i<2*r;i++)s+=src[k+i]
    for(let i=r;i<w-r;i++){
      s+=src[k+i+r]
      row[k+i]=s
      s-=src[k+i-r]
    }
  }
  for(let i=r;i<w-r;i++){
    let s=0
    for(let j=0;j<2*r;j++)s+=row[j*w+i]
    for(let j=r;j<h-r;j++){
      s+=row[(j+r)*w+i]
      dst[j*w+i]=s/area
      s-=row[(j-r)*w+i]
    }
  }
  return dst
}

function bounds({positions:p}){
  let x0=Infinity,z0=Infinity,x1=-Infinity,z1=-Infinity
  for(let i=0;i<p.length;i+=3){
    x0=Math.min(x0,p[i]);x1=Math.max(x1,p[i])
    z0=Math.min(z0,p[i+2]);z1=Math.max(z1,p[i+2])
  }
  return {x0,z0,x1,z1}
}

export function meshContact(tiles,ground){
  const groups=Array.from(tiles,mesh=>({...bounds(mesh),mesh}))
  const cells=new Map()
  function bake(i,j){
    const x0=i*size-pad*pitch,z0=j*size-pad*pitch
    const n=size/pitch+1+2*pad,x1=x0+(n-1)*pitch,z1=z0+(n-1)*pitch
    const data=new Float32Array(n*n)
    for(const group of groups){
      if(group.x0>x1||group.x1<x0||group.z0>z1||group.z1<z0)continue
      const {positions:p,indices:idx}=group.mesh
      for(let f=0;f<idx.length;f+=3){
        const a=idx[f]*3,b=idx[f+1]*3,c=idx[f+2]*3
        const x=p[a],z=p[a+2],x2=p[b],z2=p[b+2],x3=p[c],z3=p[c+2]
        const l=Math.min(x,x2,x3),t=Math.min(z,z2,z3)
        if(l>x1||t>z1)continue
        const r=Math.max(x,x2,x3),s=Math.max(z,z2,z3)
        if(r<x0||s<z0)continue
        const dx=x2-x,dz=z2-z,ex=x3-x,ez=z3-z,det=dx*ez-ex*dz
        if(Math.abs(det)<1e-10)continue
        const endX=Math.min(n-1,Math.floor((r-x0)/pitch)),endZ=Math.min(n-1,Math.floor((s-z0)/pitch))
        for(let v=Math.max(0,Math.ceil((t-z0)/pitch));v<=endZ;v++){
          const Z=z0+v*pitch
          for(let u=Math.max(0,Math.ceil((l-x0)/pitch));u<=endX;u++){
            const X=x0+u*pitch
            const q=((X-x)*ez-(Z-z)*ex)/det,h=(dx*(Z-z)-dz*(X-x))/det
            if(q<0||h<0||q+h>1)continue
            const relief=p[a+1]*(1-q-h)+p[b+1]*q+p[c+1]*h-ground(X,Z)
            const k=u+v*n
            data[k]=Math.max(data[k],clamp(relief*7))
          }
        }
      }
    }
    const near=blur(data,n,n,1),wide=blur(data,n,n,5)
    for(let k=0;k<data.length;k++)data[k]=clamp(near[k]*.94+wide[k]*.53)
    return {x0,z0,data,n}
  }
  return (x,z)=>{
    const i=Math.floor(x/size),j=Math.floor(z/size),id=i+','+j
    if(!cells.has(id)){
      if(cells.size>=12)cells.delete(cells.keys().next().value)
      cells.set(id,bake(i,j))
    }
    const {x0,z0,data,n}=cells.get(id)
    const a=(x-x0)/pitch,b=(z-z0)/pitch,u=Math.floor(a),v=Math.floor(b)
    const k=u+v*n
    return mix(mix(data[k],data[k+1],a-u),mix(data[k+n],data[k+n+1],a-u),b-v)
  }
}
