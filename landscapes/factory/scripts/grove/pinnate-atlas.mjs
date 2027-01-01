// Tile individual scanned leaflets and twig clusters on one cutout.
import {join} from 'node:path'
import {bleed,rawImage} from './materials.mjs'
import {clamp,mix} from './math.mjs'

const side=512,pad=8,span=side-pad*2
export function pinnateRect(i){
  const u=(i%2)*.5,v=Math.floor(i/2)*.5,g=pad/(side*2)
  return [u+g,v+g,u+.5-g,v+.5-g]
}

// Work in the leaf's own axes, base at (.5,0), tip at (.5,1).
export const step=([x,y],a,len)=>[x+len*Math.sin(a),y+len*Math.cos(a)]
export function cell(){
  const data=Buffer.alloc(side*side*4)
  function plot(x,y,color,opacity,gain){
    if(opacity<=0||x<2||y<2||x>=side-2||y>=side-2)return
    const to=((side-1-y)*side+x)*4
    const under=(1-opacity)*data[to+3]/255
    for(let k=0;k<3;k++)data[to+k]=clamp(Math.round(
      (opacity*color[k]*gain+under*data[to+k])/(opacity+under)),0,255)
    data[to+3]=Math.round(255*(opacity+under))
  }
  function line(a,b,w0,w1,rgb){
    const dx=b[0]-a[0],dy=b[1]-a[1]
    const len=Math.max(1,Math.ceil(Math.hypot(dx,dy)*span*1.25))
    for(let i=0;i<=len;i++){
      const t=i/len,r=mix(w0,w1,t)*span
      const x=pad+span*(a[0]+t*dx),y=pad+span*(a[1]+t*dy)
      for(let j=Math.floor(y-r);j<=y+r+1;j++)for(let k=Math.floor(x-r);k<=x+r+1;k++){
        const d=Math.hypot(k+.5-x,j+.5-y)
        plot(k,j,rgb,clamp(r+.61-d),.75+.23*(1-d/(r+1))+.15*t)
      }
    }
  }
  // Rasterise an oriented source into the shared leaf. Keep the source
  // alpha edge, surface detail, holes, petiole and asymmetry.
  function stamp({data:p,info:{width:w,height:h}},base,a,len,width,gain){
    const s=Math.sin(a),c=Math.cos(a),end=step(base,a,len)
    const lo=i=>Math.max(0,Math.floor(pad+span*(Math.min(base[i],end[i])-.5*width)))
    const hi=i=>Math.min(side,Math.ceil(pad+span*(Math.max(base[i],end[i])+.5*width)))
    const x0=lo(0),x1=hi(0),y0=lo(1),y1=hi(1)
    for(let j=y0;j<y1;j++)for(let i=x0;i<x1;i++){
      const x=(i+.5-pad)/span-base[0],y=(j+.5-pad)/span-base[1]
      const u=Math.floor((.5+(c*x-s*y)/width)*w)
      const v=Math.floor((1-(x*s+y*c)/len)*h)
      if(u<0||u>=w||v<0||v>=h)continue
      const k=(v*w+u)*4
      if(p[k+3])plot(i,j,[p[k],p[k+1],p[k+2]],p[k+3]/255,gain)
    }
  }
  return {data,line,stamp}
}

export async function compoundSheet(dir,file,cells){
  const data=Buffer.alloc(16*side*side)
  for(const [i,tile] of cells.entries())for(let j=0;j<side;j++){
    const dst=4*side*(2*j+(i%2)+2*side*Math.floor(i/2))
    tile.copy(data,dst,4*side*j,4*side*(j+1))
  }
  await rawImage(bleed(data,side*2),side*2,4).png().toFile(join(dir,file))
  return {width:side*2,height:side*2,file}
}
