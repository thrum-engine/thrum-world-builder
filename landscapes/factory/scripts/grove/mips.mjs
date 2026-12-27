// Linear-light downsampling, tangent-space normalisation and RMS roughness.
// Where a leaf only covers part of a footprint, foliage contributes colour
// in proportion to coverage. Empty texels retain the padded edge colour.
import {join} from 'node:path'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import sharp from 'sharp'

const linear=Float64Array.from({length:256},(_,i)=>i<=10?i/3294.6:((i/255+.055)/1.055)**2.4)
const gamma=Uint8Array.from({length:65536},(_,i)=>Math.round(255*(i<=205?12.92*i/65535:1.055*(i/65535)**(1/2.4)-.055)))
export function reduceLevel(src,mw,mh,mode){
  assert(mw*mh*4===src.length&&mw>0&&mh>0)
  const w=Math.max(1,mw>>1),h=Math.max(1,mh>>1)
  const target=Buffer.alloc(w*h*4)
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const a=4*(j*2*mw+i*2),b=mw>1?a+4:a,c=mh>1?a+4*mw:a,d=b+c-a,k=4*(j*w+i)
    const alpha=src[a+3]+src[b+3]+src[c+3]+src[d+3]
    target[k+3]=(alpha+2)>>2
    if(mode==='normal'){
      const x=src[a]+src[b]+src[c]+src[d]-510
      const y=src[a+1]+src[b+1]+src[c+1]+src[d+1]-510
      const z=src[a+2]+src[b+2]+src[c+2]+src[d+2]-510
      const r=127.5/(Math.sqrt(x*x+y*y+z*z)||1)
      target[k]=Math.round(127.5+x*r)
      target[k+1]=Math.round(127.5+y*r)
      target[k+2]=Math.round(127.5+z*r)
      if(!x&&!y&&!z)target[k+2]=255
      continue
    }
    for(let n=0;n<3;n++){
      const r=src[a+n],s=src[b+n],t=src[c+n],u=src[d+n]
      if(mode==='orm'||mode==='linear'){
        target[k+n]=mode==='orm'&&n===1?Math.round(.5*Math.sqrt(r*r+s*s+t*t+u*u)):(r+s+t+u+2)>>2
      }else{
        // Coverage applies only to cutouts. A terrain plate's fourth
        // channel is the share of gravel, independent of colour.
        const v=mode==='mask'&&alpha&&alpha<1020?
          (linear[r]*src[a+3]+linear[s]*src[b+3]+linear[t]*src[c+3]+linear[u]*src[d+3])/alpha:
          (linear[r]+linear[s]+linear[t]+linear[u])*.25
        target[k+n]=gamma[Math.round(v*65535)]
      }
    }
  }
  return target
}
export function role(file){
  return file.includes('.normal.')?'normal':file.includes('.orm.')?'orm':file.includes('.cutout.')?'mask':file.includes('.linear.')?'linear':'color'
}
export async function fullChain(dir,file){
  const mode=role(file)
  const {data,info:{width,height}}=await sharp(join(dir,file)).ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const levels=[],parts=[data]
  if(mode==='mask')parts.push(readFileSync(join(dir,file+'.mips')))
  let bytes=0,bc=0
  for(let w=width,h=height;;w=Math.max(1,w>>1),h=Math.max(1,h>>1)){
    levels.push({w,h,start:bytes})
    bytes+=4*w*h;bc+=16*Math.ceil(w/4)*Math.ceil(h/4)
    if(w===1&&h===1)break
    if(mode!=='mask')parts.push(reduceLevel(parts.at(-1),w,h,mode))
  }
  const pixels=Buffer.concat(parts)
  assert.equal(bytes,pixels.length)
  return {mode,width,height,pixels,levels,bc}
}
export function compareChain(ref,decoded){
  assert.equal(ref.pixels.length,decoded.length)
  const source=ref.pixels
  return ref.levels.map(({w,h,start})=>{
    const end=start+w*h*4
    let changed=0,rmse=0,angle=0,before=0,after=0
    for(let i=start;i<end;i+=4){
      const on=source[i+3]>=128
      if(on)before++
      if(decoded[i+3]>=128)after++
      if(on!==(decoded[i+3]>=128))changed++
      if(ref.mode==='normal'){
        const x=source[i]-127.5,y=source[i+1]-127.5,z=source[i+2]-127.5
        const u=decoded[i]-127.5,v=decoded[i+1]-127.5,t=decoded[i+2]-127.5
        const c=(x*u+y*v+z*t)/Math.sqrt((x*x+y*y+z*z)*(u*u+v*v+t*t))
        angle+=Math.acos(Math.max(-1,Math.min(1,c)))
      }
      for(let f=0;f<3;f++)rmse+=(source[i+f]-decoded[i+f])**2
    }
    const n=w*h,round=x=>Number(x.toFixed(7))
    return {w,h,rmse:round(Math.sqrt(rmse/(3*n))),
      ...(ref.mode==='normal'?{meanAngleDeg:round(angle*180/Math.PI/n)}:{}),
      ...(ref.mode==='mask'?{before:round(before/n),after:round(after/n),changed:round(changed/n)}:{})}
  })
}

// Area filtering for intermediate-size foliage. Weight in linear light by
// the exact covered area of each source pixel, including fractional edges.
// A fully empty footprint keeps padded colour for later bilinear reads.
export function filterMask(src,w,h,width,height,coverage=true){
  assert(Number.isInteger(width)&&Number.isInteger(height)&&width>0&&height>0&&w>=width&&h>=height&&src.length===4*w*h)
  const dst=Buffer.alloc(width*height*4),sx=w/width,sy=h/height
  const encode=v=>gamma[Math.min(65535,Math.round(v*65535))]
  for(let j=0;j<height;j++)for(let i=0;i<width;i++){
    const l=i*sx,t=j*sy,r=Math.min(w,(i+1)*sx),b=Math.min(h,(j+1)*sy)
    let alpha=0,red=0,green=0,blue=0,pr=0,pg=0,pb=0
    for(let y=Math.floor(t);y<b;y++)for(let x=Math.floor(l);x<r;x++){
      const n=(x+y*w)*4
      const area=(Math.min(r,x+1)-Math.max(l,x))*(Math.min(b,y+1)-Math.max(t,y))
      const weight=area*src[n+3]
      const a=linear[src[n]],c=linear[src[n+1]],d=linear[src[n+2]]
      alpha+=weight;red+=a*weight;green+=c*weight;blue+=d*weight
      pr+=a*area;pg+=c*area;pb+=d*area
    }
    const p=(j*width+i)*4,area=sx*sy
    dst[p]=encode(coverage&&alpha?red/alpha:pr/area)
    dst[p+1]=encode(coverage&&alpha?green/alpha:pg/area)
    dst[p+2]=encode(coverage&&alpha?blue/alpha:pb/area)
    dst[p+3]=Math.round(alpha/area)
  }
  return dst
}
