// Extract detached flat specimens from an authored or generated sheet.
// No inferred lighting, image-plane geometry or repeated billboards.
// Each blade grows along its midline. Row profiles and registered colour
// come from the same component even if the input sheet isn't a regular grid.
import assert from 'node:assert/strict'
import {clamp,mix} from './math.mjs'

export function specimens(image,count){
  const {data,info:{width:w,height:h,channels}}=image
  assert(channels===4&&w*h*4===data.length&&Number.isInteger(count)&&count>0)
  const seen=new Uint8Array(w*h),queue=new Int32Array(w*h),pieces=[]
  for(let i=0;i<seen.length;i++){
    if(seen[i]||data[i*4+3]<128)continue
    let n=1,x0=w,x1=-1,y0=h,y1=-1
    queue[0]=i;seen[i]=1
    for(let k=0;k<n;k++){
      const index=queue[k],x=index%w,y=Math.floor(index/w)
      x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)
      for(let j=Math.max(0,y-1);j<=Math.min(h-1,y+1);j++){
        for(let l=Math.max(0,x-1);l<=Math.min(w-1,x+1);l++){
          const p=j*w+l
          if(!seen[p]&&data[p*4+3]>=128){seen[p]=1;queue[n++]=p}
        }
      }
    }
    if(n<w*h*.002)continue
    const rows=Array.from({length:y1-y0+1},()=>[w,-1])
    for(let k=0;k<n;k++){
      const i=queue[k],a=rows[Math.floor(i/w)-y0],x=i%w
      a[0]=Math.min(a[0],x);a[1]=Math.max(a[1],x)
    }
    pieces.push({x0,x1,y0,y1,rows,area:n})
  }
  assert.equal(pieces.length,count,'Expected '+count+' detached specimens, received '+pieces.length)
  pieces.sort((a,b)=>a.x0-b.x0)
  return pieces.map(({x0,x1,y0,y1,rows,area},k)=>{
    assert(x0>0&&x1<w-1&&y0>0&&y1<h-1&&x1>x0&&y1>y0,'Specimen touches the image edge or collapses')
    assert(!k||pieces[k-1].x1<x0,'Separate the specimens horizontally')
    const width=x1-x0+1,height=y1-y0+1
    function rowAt(t){
      const f=clamp(1-t)*(height-1),a=Math.floor(f),p=rows[a],q=rows[Math.min(a+1,height-1)]
      return [mix(p[0],q[0],f-a),mix(p[1],q[1],f-a)]
    }
    // A small averaging window keeps a single stray hair from stretching
    // the whole strip. The midrib is registered independently of the size.
    function profile(t){
      let sum=0,centre=0
      for(let d=-3;d<=3;d++){
        const [l,r]=rowAt(t+d/height)
        sum+=r-l+1;centre+=(l+r)*.5
      }
      return {width:clamp(sum/(7*width),.045,1),offset:(centre/7-(x0+x1)/2)/width}
    }
    function colour(u,t){
      const y=y0+Math.round(clamp(1-t)*(height-1))
      const [l,r]=rows[y-y0],margin=Math.min((r-l)>>2,3)
      const x=Math.round(mix(l+margin,r-margin,clamp(u)))
      // A tiny notch at the tip can expose transparent RGB. Choose the
      // nearest specimen pixel on that scanline before reducing the image.
      let j=x
      for(let d=0;data[4*(y*w+j)+3]<128;d++){
        if(x-d>=l&&data[4*(y*w+x-d)+3]>=128)j=x-d
        else if(x+d<=r)j=x+d
      }
      const p=4*(y*w+j)
      return [data[p],data[p+1],data[p+2]]
    }
    return {box:[x0,y0,x1,y1],width,height,area,profile,colour}
  })
}

// Straighten a variable-width component into a rectangular patch, including
// its padded texels. The geometry puts it back into growth space.
export function paint(target,size,col,row,source,gain=1){
  const side=size/2,pad=.04
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const u=((x+.5)/side-pad)/(1-2*pad),v=((y+.5)/side-pad)/(1-2*pad)
    const rgb=source.colour(u,1-v)
    const i=3*((row*side+y)*size+col*side+x)
    for(let c=0;c<3;c++)target[i+c]=clamp(Math.round(gain*rgb[c]),0,255)
  }
}
