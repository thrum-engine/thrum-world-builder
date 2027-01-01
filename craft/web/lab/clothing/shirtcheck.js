// Our shirt against the one in the photographs, on the page beside.html (?c=<id>&wear=portrait). From the console or a script:
//   const s=await import('/lab/clothing/shirtcheck.js'); await s.shirts()      numbers, and both shirts side by side over the page; s.shirts(null) clears it
// It looks where the ray through a pixel meets our cloth and the photograph shows something as grey as cloth, so nothing is pointed out by hand.

import {unfilm} from '../skin/film.js'

const LIN=Float64Array.from({length:256},(_,v)=>{v/=255;return v<=.04045?v/12.92:((v+.055)/1.055)**2.4}),f=t=>t>.008856?Math.cbrt(t):7.787*t+16/116
const lab=(r,g,b)=>{const X=f((.4124*r+.3576*g+.1805*b)/.9505),Y=f(.2126*r+.7152*g+.0722*b),Z=f((.0193*r+.1192*g+.9505*b)/1.089);return [116*Y-16,500*(X-Y),200*(Y-Z)]}

// The lower part of a picture once: light in three colours, lightness, and whether a pixel is as grey as cloth.
function read(canvas,from){
  const w=canvas.width,h=canvas.height-from,d=canvas.getContext('2d').getImageData(0,from,w,h).data,n=w*h,rgb=new Float32Array(3*n),L=new Float32Array(n),grey=new Uint8Array(n)
  for(let i=0;i<n;i++){const c=[LIN[d[4*i]],LIN[d[4*i+1]],LIN[d[4*i+2]]],[l,a,b]=lab(...c);rgb.set(c,3*i);L[i]=l;grey[i]=+(l>40&&l<96&&Math.hypot(a,b)<16)}
  return {w,h,rgb,L,grey}
}

// One patch, w by h pixels of px millimetres: its colour, and how uneven its lightness is once it is averaged over pieces so many millimetres wide and high.
const PIECES=[[0,0],[.5,.5],[1.4,.5],[3,.5],[6,.5],[0,2],[0,4],[1.4,2],[3,3],[6,6]]
export const ORDER='L a b | uneven, in L, over pieces of (mm wide x high): pixel .5x.5 | along the yarn 1.4 3 6 x .5 | along the columns pixel x 2 4 | 1.4x2 3x3 6x6'
function patch(P,x0,y0,w,h,px){
  const L=new Float32Array(w*h),s=[0,0,0];let ok=0
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=(y0+y)*P.w+x0+x;L[y*w+x]=P.L[i];ok+=P.grey[i];for(let k=0;k<3;k++)s[k]+=P.rgb[3*i+k]}
  if(ok<.985*w*h)return null // skin or hair in it, or the backdrop
  const uneven=([wide,high])=>{
    const nx=Math.max(1,Math.round(wide/px)),ny=Math.max(1,Math.round(high/px)),W=Math.floor(w/nx),H=Math.floor(h/ny),q=new Float64Array(W*H)
    let m=0,sx=0,sxx=0,sy=0,syy=0,e=0
    for(let j=0;j<H;j++)for(let i=0;i<W;i++){let t=0;for(let b=0;b<ny;b++)for(let a=0;a<nx;a++)t+=L[(j*ny+b)*w+i*nx+a];q[j*W+i]=t/nx/ny;m+=q[j*W+i]/W/H}
    const each=g=>{for(let j=0;j<H;j++)for(let i=0;i<W;i++)g(q[j*W+i]-m,i-(W-1)/2,j-(H-1)/2)}
    each((v,u,t)=>{sx+=u*v;sxx+=u*u;sy+=t*v;syy+=t*t}) // the light falls off over the patch: a slope is not unevenness
    each((v,u,t)=>{e+=(v-u*sx/(sxx||1)-t*sy/(syy||1))**2})
    return Math.sqrt(e/W/H)
  }
  return [...unfilm(s.map(v=>v/w/h)),...lab(...s.map(v=>v/w/h)),...PIECES.map(uneven)]
}

export async function shirts(o={}){
  document.getElementById('shirts')?.remove()
  if(!o)return
  const {high=1600,from=.70,wide=26,tall=20,names=Object.keys(beside.book).filter(k=>/^hair_front|neutral/.test(k))}=o,{stage,book,T}=beside,cloth=stage.others.clothing,ray=new T.Raycaster(),out={order:ORDER},shown=[],all=[]
  const add=(a,b)=>a.map((v,i)=>v+b[i])
  for(const name of names){
    await beside.show(name)
    const q=beside.pair(high),top=Math.round(from*q.high),P=[q.photo,q.ours].map(x=>read(x,top)),sum=[null,null];let n=0
    shown.push([name,q])
    const at=(x,y)=>{ray.setFromCamera(new T.Vector2(2*x/q.w-1,1-2*y/q.high),stage.camera);return cloth.touch({ray:ray.ray})}
    for(let y=top;y<q.high-8;y+=36)for(let x=8;x<q.w-8;x+=48){
      const d=at(x,y);if(d==null)continue
      const px=2000*Math.tan(stage.camera.fov*Math.PI/360)*d/q.high*(stage.camera.view?.enabled?stage.camera.view.height/stage.camera.view.fullHeight:1),w=Math.round(wide/px),h=Math.round(tall/px)
      if(x+w>q.w||y+h>q.high||[[w,0],[0,h],[w,h],[w/2,h/2]].some(([a,b])=>at(x+a,y+b)==null))continue
      const r=[];for(const p of P){const v=patch(p,x,y-top,w,h,px);if(!v)break;r.push(v)}
      if(r.length<2)continue
      n++;r.forEach((v,k)=>{sum[k]=sum[k]?add(sum[k],v):v})
    }
    if(n)['photo','ours'].forEach((who,k)=>{out[`${name} ${who}`]=sum[k].slice(3).map(v=>+(v/n).toFixed(1)).join(' ')})
    if(n){const share=[0,1,2].map(c=>sum[0][c]/sum[1][c]);all.push(share);out[name+' light']=share.map(v=>v.toFixed(2)).join(' ')} // how much more light the photograph has there, before the film curve
    out[name+' patches']=n
  }
  // The dye may only be one for all her portraits: what is left in single ones is their lamp.
  {const {names:of,uniforms:u}=cloth.fabric;out.worn='#'+u.dye.value[of.indexOf(cloth.head.garments.at(-1).parts[0].fabric)].getHexString()}
  if(all.length)out.dye=[0,1,2].map(c=>Math.exp(all.reduce((a,v)=>a+Math.log(v[c]),0)/all.length)).map(v=>v.toFixed(3)).join(' ')
  const W=innerWidth,H=innerHeight,box=document.createElement('canvas'),g=box.getContext('2d'),h=H/shown.length
  box.id='shirts';box.width=W;box.height=H;box.style.cssText=`position:fixed;inset:0;width:${W}px;height:${H}px;z-index:99999;background:#222`
  shown.forEach(([,q],i)=>{const sh=(1-from)*q.high,sw=Math.min(q.w,sh*(W/2-4)/(h-6)),sx=(q.w-sw)/2;[q.photo,q.ours].forEach((x,k)=>g.drawImage(x,sx,from*q.high,sw,sh,k*(W/2+4),i*h,W/2-4,h-6))})
  document.body.append(box);window.SHOWN=shown
  return out
}

// One place of the last comparison at full size, photograph left: x, y and width as shares of the picture.
export function close(k,x,y,w){
  const q=SHOWN[k][1],W=innerWidth,H=innerHeight,box=document.getElementById('shirts'),g=box.getContext('2d'),sw=w*q.w,sh=sw*H/(W/2-4)
  g.fillStyle='#222';g.fillRect(0,0,W,H);g.imageSmoothingQuality='high'
  ;[q.photo,q.ours].forEach((c,i)=>g.drawImage(c,x*q.w,y*q.high,sw,sh,i*(W/2+4),0,W/2-4,H))
}
