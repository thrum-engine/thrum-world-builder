import sharp from 'sharp'
import {join} from 'node:path'
import {trace} from './broadleaf.mjs'
import {sources} from './files.mjs'
import {random,clamp,mix,ramp,TAU} from './math.mjs'
import {bleed,rawImage} from './materials.mjs'
const svg=(w,h,body)=>Buffer.from('<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" viewBox="0 0 '+w+' '+h+'">'+body+'</svg>')
const f=v=>v.toFixed(2)
const xy=(x,y)=>f(x)+' '+f(y)
const stroke=(d,color,size)=>'<path d="'+d+'" stroke="'+color+'" stroke-width="'+size+'" fill="none" stroke-linecap="round"/>'
const shape=(d,fill)=>'<path d="'+d+'" fill="'+fill+'"/>'
const paint=(rgb,k=1)=>'rgb('+rgb.map(x=>Math.round(clamp(x*k,0,255))).join(',')+')'

// Two separately seeded pinna arrangements. UV0 also indexes the two-channel
// Thrum mask. The root is at 1012/1024, with a quiet band below the living frond.
function frond(variant){
  const r=random('pinnae',variant),stem=t=>128+Math.sin(t*7)*4*t
  const rows=variant?38:49,leaf=variant?[107,142,58]:[83,126,60]
  let body='',rib=''
  for(let n=0;n<rows*2;n++){
    const t=(n+r(-.15,.15))/(rows*2)
    const s=n%2===0?-1:1,baseY=mix(845,53,t),baseX=stem(t)
    const spread=(variant?.69:.58)+.32*Math.sin(t*3.2)
    const l=95*r(.87,1.08)*spread*(1-.82*ramp(.68,1,t))*(variant?.95:1.04)
    const bend=r(-6,9),dy=l*(.23+.6*t*t+r(.02,.26)),width=(variant?13:9)*r(.76,1.1)*(1-.66*ramp(.78,1,t))
    const color=(.78+.38*t)*r(.84,1.14)
    const pos=(u,k)=>xy(baseX+s*l*u,baseY-u*dy+bend*Math.sin(Math.PI*u)+k*width)
    for(const sign of [-1,1]){
      let d='M'+pos(0,0)
      for(let j=1;j<=24;j++){
        const u=j/24
        const flare=sign<0&&j===3?.57:0
        const h=(.65+flare+.36*Math.sin(Math.PI*u**.56)+(j%2?.089:-.048))*(1-u**1.5)**.77
        d+=' L'+pos(u,h*sign)
      }
      body+=shape(d+' Q'+pos(.46,.13)+' '+pos(0,0)+' Z',paint(leaf,color*(sign<0?1.08:.89)))
      for(let k=1;k<11;k++){
        const u=k/13
        body+=stroke('M'+pos(u,0)+' L'+pos(u+.065,sign*.42*(1-u**1.5)),paint(leaf,color*1.17),.52)
      }
    }
    body+=stroke('M'+pos(0,0)+' Q'+pos(.46,.13)+' '+pos(.94,0),paint([163,180,79],color),.92)
  }
  for(let i=0;i<100;i++){
    const t=i/100,x=stem(t),y=mix(1012,28,t),next=stem(t+.01)
    const w=1.2+5.9*(1-t)
    rib+=stroke('M'+xy(x,y)+' L'+xy(next,y-10),paint([116,126,48],.7+.51*t),w)
    rib+=stroke('M'+xy(x-.22*w,y)+' L'+xy(next-.22*w,y-10),paint([183,188,94],.67+.4*t),w*.26)
  }
  return '<g transform="translate('+variant*256+' 0)">'+body+rib+'</g>'
}

export async function swordAtlas(dir){
  const w=512,h=1024
  const data=await sharp(svg(w,h,frond(0)+frond(1))).ensureAlpha().raw().toBuffer()
  const mask=Buffer.alloc(w*h*3)
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const t=clamp((1012-j)/984),k=3*(j*w+i)
    mask[k]=Math.round(255*spine(t));mask[k+1]=Math.round(255*tip(t))
  }
  await rawImage(mask,w).png().toFile(join(dir,'sword-motion.linear.png'))
  await rawImage(bleed(data,w),w,4).png().toFile(join(dir,'sword.cutout.png'))
}
export const spine=t=>.38*t*t,tip=t=>.9*t*t*t

// Exposed quadrants belong to grass, sedge and leafy sprigs. The fourth
// is free for one fallen leaf when that family is present in the game.
export async function vergeAtlas(dir,fallen=false){
  const w=1024
  const scans=await Promise.all(['meadow','rush','sprig'].map(async(name,i)=>({
    input:await sharp(join(sources,name+'.png')).resize(506,506).png().toBuffer(),
    left:(i%2)*512+3,top:Math.floor(i/2)*512+3
  })))
  const bytes=await sharp(svg(w,w,'')).ensureAlpha().composite(scans).raw().toBuffer()
  let shape
  if(fallen){
    const {mesh,data}=await trace('patina',512)
    shape=mesh.map(({t,v,samples})=>({t,v:.5+.5*v,samples:samples.map(p=>({...p,u:.5+.5*p.u}))}))
    // Retain scars, speckles and the vein network while the chlorophyll fades.
    const byte=x=>Math.round(clamp(x,0,255))
    for(let y=0;y<512;y++)for(let x=0;x<512;x++){
      const i=4*(x+y*512),j=4*(x+512+(y+512)*w)
      const r=data[i],g=data[i+1],b=data[i+2]
      const light=.43*r+.51*g+.06*b
      const dry=.51+.29*Math.sin(.028*x+.019*y)+.18*Math.cos(.038*y-.041*x)
      bytes[j]=byte((1.12+.31*dry)*light+.37*(r-g))
      bytes[j+1]=byte((.99-.12*dry)*light+.51*(g-r))
      bytes[j+2]=byte(.55*light+.28*(b-g)+6)
      bytes[j+3]=data[i+3]
    }
  }
  await rawImage(bleed(bytes,w),w,4).png().toFile(join(dir,'verge.cutout.png'))
  return shape
}

// Coverage at a fixed mask threshold. Store explicit softened RGB edge padding
// and rebuild the coverage-adjusted chain from mip zero on the target.
export function coverage(rgba){
  let count=0
  for(let i=3;i<rgba.length;i+=4)if(rgba[i]>=128)count++
  return 4*count/rgba.length
}

export {bladeAtlas} from './sward.mjs'

