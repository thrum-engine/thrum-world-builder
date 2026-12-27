// A tile can have a perfect seam and still show the same stone or twig
// twice inside the period. Compare translated overlaps in an unwrapped,
// band-pass thumbnail. The score is a review cue, never a rejection rule.
import sharp from 'sharp'
import assert from 'node:assert/strict'
const round=n=>+n.toFixed(4)
export function period(field,size=64){
  assert(Number.isInteger(size)&&size>=32&&size<=128&&field.length===size*size)
  const low=Math.floor(size*.18),limit=Math.floor(.69*size),min=size*size*.156
  let best=0,shift=null,overlap=0
  for(let y=0;y<=limit;y++)for(let x=y?-limit:low;x<=limit;x++){
    if(x*x+y*y<low*low)continue
    const width=size-Math.abs(x),h=size-y,n=width*h
    if(n<min)continue
    const start=Math.max(0,-x),delta=y*size+x
    let a=0,b=0,c=0,d=0,e=0
    for(let i=0;i<h;i++){
      const left=i*size+start,right=left+width
      for(let j=left;j<right;j++){
        const u=field[j],v=field[j+delta]
        a+=u;b+=v;c+=u*v;d+=u*u;e+=v*v
      }
    }
    const da=d-a*a/n,db=e-b*b/n
    if(Math.min(da,db)<n*.04)continue
    const score=(c-a*b/n)/Math.sqrt(da*db)
    if(score>best){
      best=score;shift=[x/size,y/size];overlap=n/(size*size)
    }
  }
  return {peak:round(best),shift,overlap:round(overlap)}
}
export async function texturePeriod(input){
  // 72 resolves half-shifts both before and after the 1/6 seam overlap.
  const n=72
  const pixels=await sharp(input,{limitInputPixels:8192**2}).removeAlpha().greyscale()
    .resize(n,n,{fit:'fill'}).raw().toBuffer()
  const tone=new Float32Array(n*n)
  const clamp=k=>Math.min(n-1,Math.max(0,k)),at=(u,v)=>pixels[clamp(v)*n+clamp(u)]
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    let sum=0
    for(let i=-2;i<=2;i++)for(let j=-2;j<=2;j++)sum+=at(x+i,y+j)
    tone[x+y*n]=at(x,y)-sum/25
  }
  return period(tone,n)
}

