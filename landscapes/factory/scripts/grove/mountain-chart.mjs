// One chart spans the visible survey and its outer ridges. Interpolate
// world position and normal over the actual triangles, including the
// stitched border. The inner area has its own detailed ground tiles.
import assert from 'node:assert/strict'
import {clamp} from './math.mjs'

export function mountainChart(grid,outer,range,side){
  const {origin:[x0,z0],width,length}=grid
  const rim=4/side,apron=.132
  const axis=(a,size,p,k)=>{
    let edge=1
    for(let i=k;i<p.length;i+=3)edge=Math.max(edge,a-p[i],p[i]-a-size)
    const scale=(apron-rim)/Math.log1p(edge/28)
    return x=>x<a?apron-scale*Math.log1p((a-x)/28):
      x>a+size?1-apron+scale*Math.log1p((x-a-size)/28):
      apron+(x-a)/size*(1-2*apron)
  }
  const u=axis(x0,width,range.pos,0),v=axis(z0,length,range.pos,2)
  function coords(p){
    const uv=new Float32Array(p.length/3*2)
    for(let i=0,j=0;i<p.length;i+=3){
      uv[j++]=u(p[i])
      uv[j++]=v(p[i+2])
    }
    return uv
  }
  return {apron:coords(outer.positions),ridges:coords(range.pos),u,v}
}

// Centre-sample each texel once. Keeping the UV interpolant linear on
// every triangle also works outside the rectilinear part of the survey.
export function paintFaces({positions:p,indices,uv,normals:n},side,covered,paint){
  let count=0
  for(let i=0;i<indices.length;i+=3){
    const a=indices[i],b=indices[i+1],c=indices[i+2]
    const x=uv[2*a]*side-.5,y=uv[2*a+1]*side-.5
    const l=uv[2*b]*side-.5,m=uv[2*b+1]*side-.5
    const r=uv[2*c]*side-.5,h=uv[2*c+1]*side-.5
    const dx=l-x,dy=m-y,ex=r-x,ey=h-y,det=dx*ey-dy*ex
    if(Math.abs(det)<1e-12)continue
    const left=Math.max(0,Math.ceil(Math.min(x,l,r))),right=Math.min(side-1,Math.floor(Math.max(x,l,r)))
    const top=Math.max(0,Math.ceil(Math.min(y,m,h))),bottom=Math.min(side-1,Math.floor(Math.max(y,m,h)))
    const u=a*3,v=b*3,w=c*3
    for(let j=top;j<=bottom;j++)for(let k=left;k<=right;k++){
      const index=j*side+k
      if(covered[index])continue
      const B=((k-x)*ey-(j-y)*ex)/det,C=((j-y)*dx-(k-x)*dy)/det,A=1-B-C
      if(Math.min(A,B,C)<-1e-7)continue
      const X=A*p[u]+B*p[v]+C*p[w],Y=A*p[u+1]+B*p[v+1]+C*p[w+1],Z=A*p[u+2]+B*p[v+2]+C*p[w+2]
      const nx=A*n[u]+B*n[v]+C*n[w],ny=A*n[u+1]+B*n[v+1]+C*n[w+1],nz=A*n[u+2]+B*n[v+2]+C*n[w+2]
      const norm=1/Math.max(.0001,Math.sqrt(nx*nx+ny*ny+nz*nz))
      paint(index*3,X,Y,Z,nx*norm,clamp(ny*norm),nz*norm)
      covered[index]=1
      count++
    }
  }
  return count
}

// A hidden interior and four border texels protect filtering and mips.
// Fill each empty interval from the closer edge, then fill missing rows.
export function padChart(rgb,mask,side){
  let last=-1
  const row=side*3
  for(let y=0;y<side;y++){
    const start=y*side,end=start+side
    let a=start
    while(a<end&&!mask[a])a++
    if(a===end)continue
    if(a>start)rgb.fill(rgb.subarray(3*a,3*a+3),3*start,3*a)
    while(a<end){
      let b=a+1
      while(b<end&&!mask[b])b++
      if(b>a+1){
        const mid=b===end?end:Math.ceil(.5*(a+b))
        rgb.fill(rgb.subarray(3*a,3*a+3),3*(a+1),3*mid)
        if(b<end)rgb.fill(rgb.subarray(3*b,3*b+3),3*mid,3*b)
      }
      a=b
    }
    if(y>last+1){
      for(let j=last+1;j<y;j++){
        const q=last>=0&&j-last<y-j?last:y
        rgb.copy(rgb,j*row,q*row,(q+1)*row)
      }
    }
    last=y
  }
  assert(last>=0,'The distant terrain has no visible texels')
  for(let y=last+1;y<side;y++)rgb.copy(rgb,y*row,last*row,(last+1)*row)
}
