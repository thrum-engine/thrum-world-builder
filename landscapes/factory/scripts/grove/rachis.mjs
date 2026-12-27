// A pair of isolated pressed fronds. Follow the continuous, warm midrib
// through each silhouette so every cutout bends along its actual stem.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {sources} from './files.mjs'
import {clamp,mix} from './math.mjs'
import {bleed,rawImage} from './materials.mjs'

export function midrib(data,w,h){
  assert.equal(w*h*4,data.length)
  const first=new Int32Array(h).fill(w),last=new Int32Array(h).fill(-1)
  let top=h,base=-1
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    if(data[(y*w+x)*4+3]<120)continue
    first[y]=Math.min(first[y],x)
    last[y]=x
    top=Math.min(y,top)
    base=Math.max(y,base)
  }
  assert(base-top>h*.79&&top>0&&base<h-1,'Keep the frond inside its half and leave margins')
  const previous=new Float64Array(w),current=new Float64Array(w)
  const choice=new Int8Array(w*h),path=new Float64Array(h)
  const margin=x=>clamp(x,0,w-1)
  for(let y=top;y<=base;y++){
    for(let i=0;i<w;i++){
      const n=(y*w+i)*4
      const a=data[n+3]/255
      const centre=((first[y]+last[y])*.5-i)/w
      const green=(data[n+1]-data[n])/(data[n+1]+7)
      const loss=6*(1-a)**2+.124*green+.61*centre**2
      let min=Infinity,step=0
      for(let d=-2;d<=2;d++){
        const score=previous[margin(i+d)]+.038*d*d
        if(score<min){min=score;step=d}
      }
      current[i]=min+loss
      choice[y*w+i]=step
    }
    previous.set(current)
  }
  let x=previous.indexOf(Math.min(...previous)),span=0,gaps=0
  for(let y=base;y>=top;y--){
    path[y]=x
    if(data[(y*w+x)*4+3]<100)gaps++
    x=margin(x+choice[y*w+x])
  }
  assert(gaps<3,'Inspect the disconnected midrib')
  // Smooth the path without straightening the leaflet margins.
  const centre=new Float64Array(h)
  for(let y=top;y<=base;y++){
    for(let j=-9;j<=9;j++)centre[y]+=path[clamp(y+j,top,base)]*(10-Math.abs(j))*.01
    span=Math.max(span,centre[y]-first[y],last[y]-centre[y])
  }
  assert(span/w>.17&&span/w<.48)
  return {top,base,centre,span,gaps}
}
export async function swordPigment(dir){
  const file=join(sources,'swordpair.png'),w=1024,h=w*2
  const {width,height,channels}=await sharp(file).metadata()
  assert.equal(channels,4)
  const pixels=Buffer.alloc(w*h*4)
  const metrics=[]
  for(let half=0;half<2;half++){
    const side=width/2
    const raw=await sharp(file).extract({left:side*half,top:0,width:side,height}).raw().toBuffer()
    const {top,base,centre,span,gaps}=midrib(raw,side,height)
    metrics.push({top,base,gaps,span:Math.round(span),axis:[top,(top+base)>>1,base].map(y=>Math.round(centre[y]))})
    const count=w/2,step=span/(count*.48)
    for(let j=20;j<2025;j++){
      const y=mix(top,base,(j-20)/2004),y0=Math.floor(y),v=y-y0
      for(let i=0;i<count;i++){
        const k=(j*w+half*count+i)*4
        const local=(i+.5-count*.5)*step
        let r=0,g=0,b=0,a=0
        for(let l=0;l<=1;l++)for(const d of [-.25,.25]){
          const row=Math.min(base,y0+l)
          const u=centre[row]+local+step*d
          if(u<0||u>=side-1)continue
          const x=Math.floor(u),f=u-x
          for(let s=0;s<2;s++){
            const t=4*(row*side+x+s),weight=(s?f:1-f)*(l?v:1-v)*.5*raw[t+3]
            a+=weight;r+=weight*raw[t];g+=weight*raw[t+1];b+=weight*raw[t+2]
          }
        }
        if(a<=.5)continue
        const value=(r*.29+g*.58+b*.13)/a
        // Both specimens should share the same overcast exposure.
        const gain=half?.87:1.04
        const tone=(v,k)=>clamp(Math.round(gain*mix(v/a,value,k)),0,255)
        pixels[k]=tone(r,.12)
        pixels[k+1]=tone(g,.12)
        pixels[k+2]=tone(b,.18)
        pixels[k+3]=Math.round(a)
      }
    }
  }
  await rawImage(bleed(pixels,w,12),w,4).png().toFile(join(dir,'sword.cutout.png'))
  return {metrics,span:frondSpans(pixels,w,h)}
}

// Enclose the occupied rows of each pressed frond in the smallest strip
// we can safely interpolate. At both ends of a segment retain the whole
// swept silhouette, plus a filter guard. Keep the centreline stationary.
export function frondSpans(pixels,w,h){
  assert(w>0&&w%2===0&&h>1&&pixels.length===w*h*4)
  const half=w/2,shapes=[]
  for(let id=0;id<2;id++){
    const radius=new Float32Array(h)
    for(let y=0;y<h;y++){
      let extent=0
      for(let x=0;x<half;x++){
        if(pixels[(y*w+x+id*half)*4+3]<8)continue
        extent=Math.max(extent,Math.abs((x+.5)-half*.5))
      }
      radius[y]=clamp((extent+4.5)/(half*.5),.09,1)
    }
    shapes.push(radius)
  }
  return (halfOffset,rows,wear)=>{
    const shape=shapes[halfOffset*2],out=new Float64Array(rows+1).fill(.09)
    const row=j=>(1012-1006*(j/rows)*(1-wear))*h/1024
    for(let j=1;j<=rows;j++){
      const lo=Math.max(0,Math.floor(row(j))-2)
      const hi=Math.min(h-1,Math.ceil(row(j-1))+1)
      let width=0
      for(let y=lo;y<=hi;y++)width=Math.max(width,shape[y])
      out[j-1]=Math.max(out[j-1],width)
      out[j]=Math.max(out[j],width)
    }
    return out
  }
}
