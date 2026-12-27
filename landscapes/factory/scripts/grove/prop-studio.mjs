// Fixed studio illumination for inspecting GLB paint on its actual mesh.
// The two broad reflectors make roughness and normal direction legible
// across the six cameras. Local lamps stay off in this material review.
import {basis} from './basis.mjs'
import {clamp} from './math.mjs'

const colour=Float64Array.from({length:256},(_,i)=>i<=10?i/3294.6:((i/255+.055)/1.055)**2.4)
const data=Float64Array.from({length:256},(_,i)=>i/255)
const display=Uint8Array.from({length:65536},(_,i)=>{
  const x=i/65535
  return Math.round(255*(x<=.0031308?12.92*x:1.055*x**(1/2.4)-.055))
})
function film(value){
  const x=Math.max(0,value*1.22)
  return display[Math.round(65535*Math.min(1,x*(1+x/36)/(1+x)))]
}

// GPU-style repeat and bilinear sampling. Decode the four sRGB texels
// before interpolating, even for an emissive image used as a mask.
function sample({w,h,data:d},lookup,u,v,out){
  const x=u*w-.5,y=v*h-.5,i=Math.floor(x),j=Math.floor(y),a=x-i,b=y-j
  const l=(i%w+w)%w,r=(l+1)%w,t=(j%h+h)%h,s=(t+1)%h
  const A=4*(t*w+l),B=4*(t*w+r),C=4*(s*w+l),D=4*(s*w+r)
  for(let k=0;k<3;k++)out[k]=(1-b)*((1-a)*lookup[d[A+k]]+a*lookup[d[B+k]])+
    b*((1-a)*lookup[d[C+k]]+a*lookup[d[D+k]])
}

function panel(cos,width,blur){
  const variance=width+blur
  return width/variance*Math.exp((cos-1)/variance)
}

export function studioPart(part,model,textures){
  const {slot,indices,attributes}=part,paint=model.paints.get(slot)
  const base=textures[paint.color],normal=textures[paint.normal],surface=textures[paint.orm]
  const emission=textures[paint.emissive],glow=paint.emission??[0,0,0]
  const count=attributes.POSITION.length/3
  const fitted=normal&&!attributes.TANGENT?basis({indices,attributes:{...attributes,TANGENT:new Float32Array(count*4)}}):part
  const {POSITION:p,NORMAL:n,TANGENT:t,TEXCOORD_0:uv,COLOR_0:colors}=fitted.attributes
  const albedo=[1,1,1],orm=[1,1,1],grain=[0,0,1],light=[1,1,1]
  function shade(buf,offset,eye,i,j,k,a,b,c,back){
    const u=a*uv[2*i]+b*uv[2*j]+c*uv[2*k],v=a*uv[2*i+1]+b*uv[2*j+1]+c*uv[2*k+1]
    sample(base,colour,u,v,albedo)
    if(surface)sample(surface,data,u,v,orm)
    if(emission)sample(emission,colour,u,v,light)
    let nx=a*n[3*i]+b*n[3*j]+c*n[3*k]
    let ny=a*n[3*i+1]+b*n[3*j+1]+c*n[3*k+1]
    let nz=a*n[3*i+2]+b*n[3*j+2]+c*n[3*k+2]
    const length=Math.hypot(nx,ny,nz)||1
    nx/=length;ny/=length;nz/=length
    if(normal){
      sample(normal,data,u,v,grain)
      const x=a*t[4*i]+b*t[4*j]+c*t[4*k]
      const y=a*t[4*i+1]+b*t[4*j+1]+c*t[4*k+1]
      const z=a*t[4*i+2]+b*t[4*j+2]+c*t[4*k+2]
      const dot=nx*x+ny*y+nz*z
      const tx=x-nx*dot,ty=y-ny*dot,tz=z-nz*dot
      const scale=paint.relief[1]/(Math.hypot(tx,ty,tz)||1)
      const red=(2*grain[0]-1)*scale,green=(2*grain[1]-1)*scale*t[4*i+3],blue=2*grain[2]-1
      const dx=tx*red+(ny*tz-nz*ty)*green+nx*blue
      const dy=ty*red+(nz*tx-nx*tz)*green+ny*blue
      const dz=tz*red+(nx*ty-ny*tx)*green+nz*blue
      const d=Math.hypot(dx,dy,dz)||1
      nx=dx/d;ny=dy/d;nz=dz/d
    }
    if(back){nx=-nx;ny=-ny;nz=-nz}
    const vx=eye.x-(a*p[3*i]+b*p[3*j]+c*p[3*k])
    const vy=eye.y-(a*p[3*i+1]+b*p[3*j+1]+c*p[3*k+1])
    const vz=eye.z-(a*p[3*i+2]+b*p[3*j+2]+c*p[3*k+2])
    const inv=1/(Math.hypot(vx,vy,vz)||1)
    const facing=clamp((nx*vx+ny*vy+nz*vz)*inv,0,1)
    const rx=2*facing*nx-vx*inv,ry=2*facing*ny-vy*inv,rz=2*facing*nz-vz*inv
    const rough=paint.rough*orm[1],metal=paint.metal*orm[2],blur=.45*rough**4
    const key=Math.max(0,-.48*nx+.64*ny-.6*nz),rim=Math.max(0,.8*nx+.36*ny+.48*nz)
    const diffuse=(1-metal)*(.35+.15*ny+.93*key+.52*rim)
    const specular=.21+.13*ry+3.1*panel(-.48*rx+.64*ry-.6*rz,.064,blur)+
      4.2*panel(.8*rx+.36*ry+.48*rz,.029,blur)
    const grazing=(1-facing)**5*(1-.72*rough)
    for(let d=0;d<3;d++){
      const tint=colors?(a*colors[i*4+d]+b*colors[j*4+d]+c*colors[k*4+d])/255:1
      const pigment=albedo[d]*paint.tint[d]*tint
      const f0=.04*(1-metal)+pigment*metal
      const reflected=f0+(1-f0)*grazing
      const occlusion=paint.occlusion===undefined?orm[0]:1+paint.occlusion*(orm[0]-1)
      const lit=(diffuse*pigment*(1-reflected)+specular*reflected)*occlusion
      buf[offset+d]=film(lit+glow[d]*(paint.energy??1)*light[d])
    }
  }
  return {material:String(slot),p,n,uv,i:fitted.indices,count:p.length/3,paint,
    frontOnly:!model.sided.has(slot),shade}
}
