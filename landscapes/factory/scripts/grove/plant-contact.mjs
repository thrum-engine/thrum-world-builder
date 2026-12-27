// Approximate the fraction of diffuse light blocked close to the ground
// by one botanical mesh. Project its low triangles along a cosine-weighted
// hemisphere. Multiple leaves on one ray can only hide that ray once.
// All dimensions are local metres. The terrain bake applies placement yaw
// and scale. The result costs no runtime draw, texture or sampler.
import {join} from 'node:path'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {json} from './files.mjs'
import {clamp} from './math.mjs'

const side=64,rays=24,height=.34
const stamps=Symbol('plant contacts')

function visible(mask,u,v){
  const {width,height,data,cutoff}=mask
  return data[Math.floor((v-Math.floor(v))*height)*width+Math.floor((u-Math.floor(u))*width)]>=cutoff
}

function project(part,mask,buffer,scale,sunX,sunZ){
  const {POSITION:p,TEXCOORD_0:uv}=part.attributes,indices=part.indices
  const screen=new Float32Array(p.length/3*2)
  for(let i=0,k=0;i<p.length;i+=3,k+=2){
    screen[k]=side/2+scale*(p[i]-sunX*p[i+1])
    screen[k+1]=side/2+scale*(p[i+2]-sunZ*p[i+1])
  }
  const incline=Math.hypot(1,sunX,sunZ)
  for(let t=0;t<indices.length;t+=3){
    const a=indices[t],b=indices[t+1],c=indices[t+2]
    const ya=p[3*a+1],yb=p[3*b+1],yc=p[3*c+1]
    if(Math.min(ya,yb,yc)*incline>=height||Math.max(ya,yb,yc)<=0)continue
    const x=screen[2*a],z=screen[2*a+1],u=screen[2*b],v=screen[2*b+1],m=screen[2*c],n=screen[2*c+1]
    const l=Math.max(0,Math.ceil(Math.min(x,u,m)-.5)),r=Math.min(side-1,Math.floor(Math.max(x,u,m)-.5))
    const top=Math.max(0,Math.ceil(Math.min(z,v,n)-.5)),bottom=Math.min(side-1,Math.floor(Math.max(z,v,n)-.5))
    if(l>r||top>bottom)continue
    const det=(u-x)*(n-z)-(m-x)*(v-z)
    if(Math.abs(det)<1e-8)continue
    for(let j=top;j<=bottom;j++)for(let i=l;i<=r;i++){
      const dx=i+.5-x,dz=j+.5-z
      const B=(dx*(n-z)-dz*(m-x))/det,C=(dz*(u-x)-dx*(v-z))/det,A=1-B-C
      if(A<0||B<0||C<0)continue
      const distance=(A*ya+B*yb+C*yc)*incline
      if(distance<=0||distance>=height)continue
      const k=j*side+i,shade=(1-(distance/height)**2)**2
      if(buffer[k]>=shade)continue
      if(mask&&!visible(mask,A*uv[2*a]+B*uv[2*b]+C*uv[2*c],A*uv[2*a+1]+B*uv[2*b+1]+C*uv[2*c+1]))continue
      buffer[k]=shade
    }
  }
}

export function plantStamp(model,masks=new Map()){
  let width=0
  for(const {attributes:{POSITION:p}} of model.parts){
    for(let k=0;k<p.length;k+=3)if(Math.abs(p[k+1])<height)
      width=Math.max(width,Math.abs(p[k]),Math.abs(p[k+2]))
  }
  const radius=clamp(width+.18,.21,1.35),scale=.5*side/radius
  const data=new Float32Array(side*side),buffer=new Float32Array(side*side)
  for(let i=0;i<rays;i++){
    const f=(i+.5)/rays,angle=2.39996323*i,tan=Math.sqrt(f/(1-f))
    buffer.fill(0)
    for(const part of model.parts)project(part,masks.get(part.material),buffer,scale,tan*Math.cos(angle),tan*Math.sin(angle))
    for(let k=0;k<data.length;k++)data[k]+=.82*buffer[k]/rays
  }
  // Soften the angular sample pattern before building a mip pyramid.
  buffer.fill(0)
  for(let j=1;j<side-1;j++)for(let i=1;i<side-1;i++){
    const k=j*side+i
    buffer[k]=(2*data[k]+data[k-1]+data[k+1])*.25
  }
  for(let k=0;k<data.length;k++){
    const i=k%side,j=Math.floor(k/side)
    const edge=clamp(Math.min(i,j,side-1-i,side-1-j)/5)
    data[k]=edge?(2*buffer[k]+buffer[k-side]+buffer[k+side])*.25*edge:0
  }
  const levels=[data]
  for(let n=side;n>2;n/=2){
    const a=levels.at(-1),b=new Float32Array(n*n/4)
    for(let j=0;j<n;j+=2)for(let i=0;i<n;i+=2){
      const k=j*n+i
      b[j*n/4+i/2]=(a[k]+a[k+1]+a[k+n]+a[k+n+1])*.25
    }
    levels.push(b)
  }
  return {levels,radius}
}

// Use the delivered masks so transparent holes remain open even if the
// receiving game or its authoring registry is no longer available.
export async function plantContacts(source,cache){
  if(cache?.has(stamps))return cache.get(stamps)
  const rows=Object.entries(source.registry).filter(([,e])=>e.species&&e.archetype&&!e.canopy)
  const result=new Map()
  if(rows.length){
    const doc=json(join(source.kit,'library.gltf')),masks=new Map()
    const materials=new Set(rows.flatMap(([,e])=>source.models[e.levels[0].name].parts.map(p=>p.material)))
    for(const m of doc.materials){
      if(!materials.has(m.name)||m.alphaMode!=='MASK')continue
      const texture=doc.textures[m.pbrMetallicRoughness.baseColorTexture.index]
      const file=doc.images[texture.source].uri
      assert(/^[a-zA-Z0-9._-]+\.png$/.test(file),'Expected a local botanical mask')
      const {data,info:{width,height}}=await sharp(join(source.kit,file)).extractChannel('alpha').raw().toBuffer({resolveWithObject:true})
      masks.set(m.name,{width,height,data,cutoff:(m.alphaCutoff??.5)*255})
    }
    for(const [id,e] of rows)result.set(id,plantStamp(source.models[e.levels[0].name],masks))
  }
  cache?.set(stamps,result)
  return result
}

function bilinear(data,n,u,v){
  const x=clamp(u*n-.5,0,n-1),z=clamp(v*n-.5,0,n-1)
  const i=Math.min(n-2,Math.floor(x)),j=Math.min(n-2,Math.floor(z)),k=i+n*j
  const a=x-i,b=z-j
  return (1-b)*((1-a)*data[k]+a*data[k+1])+b*((1-a)*data[k+n]+a*data[k+n+1])
}

export function printPlant(data,size,dx,dz,u,v,p,{radius,levels}){
  const [sx,,sz]=p.scale,c=Math.cos(p.yaw),s=Math.sin(p.yaw)
  const halfX=radius*(Math.abs(c)*sx+Math.abs(s)*sz)
  const halfZ=radius*(Math.abs(c)*sz+Math.abs(s)*sx)
  const l=Math.max(0,Math.ceil(u-halfX*dx)),r=Math.min(size-1,Math.floor(u+halfX*dx))
  const t=Math.max(0,Math.ceil(v-halfZ*dz)),b=Math.min(size-1,Math.floor(v+halfZ*dz))
  if(l>r||t>b)return
  const area=4*radius**2*dx*dz*sx*sz
  const lod=clamp(Math.log2(side/Math.sqrt(area)),0,levels.length-1)
  const level=Math.min(levels.length-2,Math.floor(lod)),f=lod-level,n=side>>level
  const density=Math.min(1,area)
  for(let j=t;j<=b;j++)for(let i=l;i<=r;i++){
    const x=(i-u)/dx,z=(j-v)/dz
    const a=.5+(c*x-s*z)/(2*radius*sx),h=.5+(s*x+c*z)/(2*radius*sz)
    if(a<=0||h<=0||a>=1||h>=1)continue
    const shade=(1-f)*bilinear(levels[level],n,a,h)+f*bilinear(levels[level+1],n/2,a,h)
    const k=j*size+i
    data[k]=Math.max(.26,data[k]*(1-shade*density))
  }
}
