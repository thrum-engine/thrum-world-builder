// Tsuga heterophylla in the seedling layer. Two unequal ranks of long
// needles and occasional short dorsal needles leave the twig visible.
// Use the straight shoot on the bending leader, forked shoots on laterals.
import {bleed,rawImage} from './materials.mjs'
import {spray} from './mesh.mjs'
import {blend,clamp,mix,plus,point,random,ramp,scale,TAU,UP} from './math.mjs'

const shadeWidth=96
const shoots=[{left:352,width:96},{left:448,width:64}]

// Keep the old shade spray at its full length. All the older-age tiles
// still sample the same image, including their original attachment points.
export function shadeRect([u,v,s,t,...tail]){
  const shrink=x=>.5+(x-.5)*shadeWidth/256
  return [shrink(u),v,shrink(s),t,...tail]
}

function drawShoot(width,forked){
  const r=random('Tsuga',width),data=Buffer.alloc(4*width*256)
  // Taper the pen continuously. Both the dark edge and pale longitudinal
  // ridge follow the needle through its rounded end.
  function stroke(a,b,r0,r1,low,high){
    const dx=b.x-a.x,dy=b.y-a.y,len=Math.hypot(dx,dy),pad=Math.max(r0,r1)+1
    const l=Math.max(0,Math.floor(Math.min(a.x,b.x)-pad)),right=Math.min(width,Math.max(a.x,b.x)+pad)
    const top=Math.max(0,Math.floor(Math.min(a.y,b.y)-pad)),bottom=Math.min(256,Math.max(a.y,b.y)+pad)
    for(let y=top;y<bottom;y++)for(let x=l;x<right;x++){
      const u=x+.5-a.x,v=y+.5-a.y,t=clamp((dx*u+dy*v)/(len*len))
      const radius=mix(r0,r1,t),dist=Math.hypot(u-dx*t,v-dy*t)
      const alpha=clamp(radius+.5-dist)
      if(!alpha)continue
      const k=4*(width*y+x),old=data[k+3]/255*(1-alpha),sum=alpha+old
      const rib=(u*dy-v*dx)/(len*radius)
      const gain=.88+.24*Math.exp(-5*(rib+.28)**2)-.14*rib*rib
      for(let c=0;c<3;c++)data[k+c]=clamp(Math.round(
        (mix(low[c],high[c],t)*gain*alpha+data[k+c]*old)/sum),0,255)
      data[k+3]=Math.round(255*sum)
    }
  }
  function twig(a,b,n,wide,main){
    const dx=b.x-a.x,dy=b.y-a.y,h=Math.hypot(dx,dy)
    const nx=-dy/h,ny=dx/h,wave=r(-1.7,1.7)
    const at=t=>{
      const bow=Math.sin(t*TAU)*wave
      return {x:a.x+dx*t+nx*bow,y:a.y+dy*t+ny*bow}
    }
    const bark=[118,81,39],bud=[174,149,71]
    for(let i=0;i<n;i++){
      const t=i/n
      stroke(at(t),at((i+1)/n),main?1.9-t*.7:1.04,main?1.72-t*.68:.96,bark,bud)
    }
    for(let i=0;i<n*2;i++){
      const t=.034+.96*(i+r(.02,.99))/(2*n),side=i%2?1:-1
      const p=at(t),flush=ramp(.71,1,t),short=i%5===1||i%9===2
      const length=wide*r(.69,1.12)*(short?.56:1)*(1-.32*flush)
      const angle=r(.17,.79)+flush*.44
      const sideLength=side*length*Math.cos(angle),along=length*Math.sin(angle)
      const end={x:p.x+nx*sideLength+ny*along,y:p.y+ny*sideLength-nx*along}
      const sheen=r()<.17
      const base=blend(sheen?[95,128,96]:[45,84,54],[141,173,68],flush)
      const top=blend(sheen?[125,162,133]:[85,139,92],[195,221,94],flush)
      const size=r(1.5,2.17)*(main?1:.93)
      stroke(p,end,size*.81,size,scale(base,r(.68,1.1)),scale(top,r(.81,1.11)))
    }
    return at
  }
  const axis=twig({x:width/2,y:247},{x:width/2,y:23},forked?31:34,forked?17.2:24,true)
  if(forked)for(const [i,t] of [.15,.28,.49,.59,.78].entries()){
    const p=axis(t),sign=i%2?1:-1
    const run=i===4?34:r(51,72)
    twig(p,{x:width/2+sign*r(24,29),y:p.y-run},Math.round(run/7),14.7,false)
  }
  return bleed(data,width,5)
}

export async function fillHemlockShade(out,tile){
  const shade=await rawImage(tile,256,4).resize(shadeWidth,256,{fit:'fill'}).raw().toBuffer()
  const put=(left,width,img)=>{
    for(let j=0;j<256;j++)img.copy(out,4*((j+256)*512+left),4*j*width,4*(j+1)*width)
  }
  put(256,shadeWidth,shade)
  for(const [i,{left,width}] of shoots.entries())put(left,width,drawShoot(width,!i))
}

// Every tier starts at the same socket, keeps the same free tip and
// samples the same bend curve. The finest tier adds a shallow crease.
function sprig(ctx,r,base,dir,span,bank,plain,h,b,phase,light,sag){
  const {helpers,leaf,lod,wind}=ctx
  const {along,across,normal}=helpers.sprayFrame(dir,UP)
  across.applyAxisAngle(along,bank)
  normal.crossVectors(across,along)
  const {left,width}=shoots[plain?1:0]
  const rect=[(left+2)/512,260/512,(left+width-2)/512,500/512]
  const wide=span*(plain?.38:.68)*r(.89,1.09)
  const hue=scale([r(.73,.97),r(.83,1.02),r(.74,.97)],light)
  const delay=r(-.2,.2)
  // Keep the entire lowest shoot clear of the root plane, including
  // the coarse, unfolded edges and a small allowance for gusts.
  const end=along.clone().multiplyScalar(span)
  const floor=base.y+end.y-span*sag*Math.max(0,normal.y)-.61*wide*Math.abs(across.y)
  end.y+=Math.max(0,.086-floor)
  // The secondary gust phase depends on world position. Feather it in
  // above the socket so the two edges of a wide base stay together.
  // The seven youngest shoots carry the crest. Losing their middle
  // fold can shift the height used for the entire plant's sway period.
  const crest=plain&&h>=.925
  const cols=lod===0||crest?2:1,rows=lod===1&&sag<.11?1:[3,2,1][lod]
  spray(leaf,rect,base,end,across.multiplyScalar(wide),normal,
    hue,t=>helpers.windTuple(wind,h,(.08+.085*b)*t*t,.70*t,phase+delay*t),{
      rows,cols,cup:wide*.063,arc:-span*sag,turn:r(-.11,.11),flip:r()<.5?1:-1,
      edges:crest?undefined:ctx.margins?.(3,rect,rows)
    })
}

// On a tall tree the nodding shoot can be several metres long. Clothe
// each bend in unequal ranks of needles at the size of nursery shoots.
export function leaderSprigs(ctx,r,ap,tang,side,h,phase,interval){
  const run=clamp(interval,.11,.44)
  for(const sign of [-1,1]){
    const dir=plus(tang,side,sign*r(.46,1.26)).addScaledVector(UP,r(-.25,.25)).normalize()
    const span=run*r(.71,1.28)
    sprig(ctx,r,ap,dir,span,sign*r(.08,.72),true,h,.26,phase,r(.89,1.07),r(.09,.18))
  }
  const along=plus(tang,UP,r(.04,.21)).normalize()
  sprig(ctx,r,ap,along,run*1.24,r(-.61,.58),true,h,.23,phase,1.04,.082)
}

export function nurseBough(ctx,rec){
  const {bPath,bRad,bPhase,hT,len,idx,crownT}=rec
  const r=random('hemlock-lateral',idx)
  const pairs=Math.max(2,Math.round(len*4.46))
  for(let i=0;i<2*pairs+1;i++){
    const last=i===2*pairs,side=i%2?1:-1
    const u=last?.965:.136+.793*(i+r(.1,.91))/(2*pairs)
    const {p,tang}=ctx.samplePath(bPath,bRad,u)
    const cross=point(-tang.z,0,tang.x).normalize()
    const yaw=last?r(-.13,.14):side*(r(.68,1.03)-.23*u)
    const pitch=(last?-.12:r(-.39,.24))+.06*crownT
    const d=plus(tang,cross,Math.tan(yaw)).addScaledVector(UP,pitch).normalize()
    const span=clamp(len*(last?.454:.699-.33*u)*r(.86,1.15),.185,.647)
    const simple=!last&&(i+idx)%4===0
    const light=mix(.72,1.11,.42*hT+.58*u)
    sprig(ctx,r,p,d,span,side*r(.085,.65),simple,hT,.92*u,bPhase,light,r(.078,.22))
  }
  // The youngest shoots turn up over the older hanging ranks. Keep
  // their bases inside wood instead of stacking parallel cards.
  const inner=len>.82?2:1
  for(let i=0;i<inner;i++){
    const u=i?r(.63,.85):r(.22,.41)
    const {p,tang}=ctx.samplePath(bPath,bRad,u)
    const cross=point(-tang.z,0,tang.x).normalize()
    const d=plus(tang,cross,r(-.65,.65)).addScaledVector(UP,r(.24,.56)).normalize()
    const span=clamp(len*r(.35,.52),.17,.515)
    sprig(ctx,r,p,d,span,r(-.54,.66),false,hT,.92*u,bPhase,1.05,r(.07,.105))
  }
}

export function nurseLeader(ctx,trunkAt,nodLat,phase){
  const r=random('hemlock-whip')
  for(let i=0;i<12;i++){
    const f=i/11,h=mix(.53,.885,f),{p}=trunkAt(h)
    const az=2.4*i+r(-.42,.42)
    const d=point(Math.cos(az),r(-.49,.12),Math.sin(az)).normalize()
    sprig(ctx,r,p,d,mix(.434,.22,f),r(-.47,.41),false,h,0,phase,.89,r(.11,.26))
  }
  for(let i=0;i<17;i++){
    const f=i/16,h=mix(.825,.992,f),{p,tang}=trunkAt(h)
    const side=i%2?1:-1
    const d=plus(tang,nodLat,side*mix(1.38,.05,f)).addScaledVector(UP,-.12*f).normalize()
    const span=mix(.262,.118,f)*r(.83,1.14)
    sprig(ctx,r,p,d,span,side*r(.09,.71),f>.36,h,0,phase,1.02,r(.066,.17))
  }
}
