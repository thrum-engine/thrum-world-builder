// Alternate, short-petioled leaves grow singly on the exposed tips and in
// branching sprays deeper in the crown. Assemble both from one blade chart.
import {join} from 'node:path'
import sharp from 'sharp'
import {bladeAtlas} from './blade-atlas.mjs'
import {bleed,rawImage} from './materials.mjs'
import {clamp,mix,random,ramp} from './math.mjs'

const side=256,n=4,size=side*n,pad=8,span=side-2*pad
export function cell(k){
  const x=k%n*side,y=Math.floor(k/n)*side
  return [(x+pad)/size,(y+pad)/size,(x+side-pad)/size,(y+side-pad-.5)/size]
}

export function leafyChart(name,stages,colours){
  const file=name+'.cutout.png'
  return {file,width:size,height:size,rgba8Mips:5592405,blockMips:1398101,cutout:true,
    sources:stages.map(s=>s.source),windGrid:0,traceGrid:4,compile:dir=>compile(join(dir,file),stages,colours)}
}

async function compile(file,stages,{stem=[117,59,39],flush=1,tissue}={}){
  await bladeAtlas(file,stages,side)
  const leaves=await sharp(file).ensureAlpha().raw().toBuffer()
  const pixels=Buffer.alloc(size*size*4)
  const read=(k,i,j)=>((Math.floor(k/2)*side+j)*side*2+k%2*side+i)*4
  const to=(k,i,j)=>((Math.floor(k/n)*side+j)*size+k%n*side+i)*4
  for(let k=0;k<4;k++)for(let j=0;j<side;j++)for(let i=0;i<side;i++){
    const src=read(k,i,j),dst=to(k,i,j)
    if(!leaves[src+3])continue
    // A very fine red margin on old leaves, flush pink on young ones.
    const tip=1-j/side
    const edge=!leaves[src-5]||!leaves[src+11]
    const red=(edge?.58:.08)*ramp(.04,.77,tip)+(k===1?.4:.14)*ramp(.79,1,tip)
    const blush=[196,55,28]
    for(let c=0;c<3;c++)pixels[dst+c]=mix(leaves[src+c],blush[c],red*flush)
    pixels[dst+3]=255
  }
  for(let k=4;k<15;k++){
    const r=random('shoot',k)
    const place=(i,j)=>to(k,i,side-1-j)
    function stalk(x,y,u,v,radius){
      const length=Math.ceil(Math.hypot(u-x,v-y))
      for(let j=0;j<=length;j++){
        const a=mix(x,u,j/length),b=mix(y,v,j/length)
        for(let i=Math.floor(a-radius);i<=a+radius;i++)for(let h=Math.floor(b-radius);h<=b+radius;h++){
          if(Math.hypot(i-a,h-b)<=radius)pixels.set([stem[0]+8*(i-a),stem[1],stem[2],255],place(i,h))
        }
      }
    }
    function leaf(x,y,angle,length,slot,gain){
      const c=Math.cos(angle),s=Math.sin(angle)
      const reach=.14*length
      const u=x+c*reach,v=y+s*reach
      stalk(x,y,u,v,.96)
      for(let i=Math.floor(u-length);i<=u+length;i++)for(let j=Math.floor(v-length);j<=v+length;j++){
        if(i<pad||i>=side-pad||j<pad||j>=side-pad)continue
        const t=((i-u)*c+(j-v)*s)/length
        const a=.5+((i-u)*s-(j-v)*c)/length
        if(t<0||t>1||a<0||a>=1)continue
        const src=to(slot,pad+Math.round(span*a),side-1-pad-Math.round(t*span))
        if(!pixels[src+3])continue
        const dst=place(i,j)
        for(let ch=0;ch<3;ch++)pixels[dst+ch]=clamp(Math.round(pixels[src+ch]*gain*(.81+.21*t)),0,255)
        pixels[dst+3]=255
      }
    }
    function shoot(x,y,az,length,count){
      const end=[x+length*Math.cos(az),y+length*Math.sin(az)]
      stalk(x,y,...end,1.8)
      for(let i=0;i<count;i++){
        const t=mix(.18,1,i/(count-1)),sign=i%2?1:-1
        const dir=az+sign*r(.77,1.39)*(1-.68*t**3)
        const slot=i===count-1&&r()<.65?1:r()<.44?0:r()<.62?2:3
        leaf(mix(x,end[0],t),mix(y,end[1],t),dir,r(44,61)*(1-.2*t**5),slot,r(.75,1.14))
      }
    }
    const x=side/2,low=pad+1
    const skew=r(-.13,.13),up=Math.PI/2+skew
    const reach=span*.72
    for(const sign of [-1,1]){
      const t=r(.15,.43)*reach
      shoot(x+t*Math.cos(up),low+t*Math.sin(up),up+sign*r(.53,.86),r(60,79),6)
    }
    shoot(x,low,up,reach,9)
  }
  // An opaque tissue sample on the same material for bells and drupes.
  for(let i=pad;i<side-pad;i++)for(let j=pad;j<side-pad;j++)
    pixels.set(tissue?tissue(i-pad,j-pad,span):[255,244,226,255],to(15,i,j))
  await rawImage(bleed(pixels,size,6),size,4).png().toFile(file)
  return {file,width:size,height:size}
}
