// Reuse one cell of a leaf sheet for short, opposite-paired inner shoots.
// The terminal sprays remain separate blades. Interior clusters bend about
// the exposed stem and shade independently on either side of the crease.
import sharp from 'sharp'
import {bleed,rawImage} from './materials.mjs'
import {clamp,mix,plus,scale} from './math.mjs'

export async function shootCell(file){
  const {data,info}=await sharp(file).ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const width=info.width,n=width/2
  const p=(x,y)=>(n+y)*width*4+(n+x)*4
  for(let y=0;y<n;y++)data.fill(0,p(0,y),p(n,y))
  // The axis is straight in UV space. Its actual growth is defined by
  // the mesh, keeping the visible base and its wind vertex coincident.
  for(let y=Math.floor(n*.31);y<=n-8;y++){
    const half=Math.round(mix(.9,2.2,y/n))
    for(let i=-half;i<=half;i++)data.set([117+9*i,123+8*i,53,255],p(n/2+i,y))
  }
  function blade(y,angle,len,index,gain){
    const c=Math.cos(angle),s=Math.sin(angle)
    const ox=index%2*n,oy=Math.floor(index/2)*n
    for(let j=0;j<n;j++)for(let i=0;i<n;i++){
      const dx=i+.5-n/2,dy=y-j-.5
      const t=(dx*c+dy*s)/len
      const across=(dx*s-dy*c)/len
      if(t<0||t>1||Math.abs(across)>.35)continue
      const dst=p(i,j)
      if(t<.078){
        if(Math.abs(across)<.016)data.set([126,146,56,255],dst)
        continue
      }
      const col=ox+Math.floor(n*(.5+across))
      const row=oy+Math.round(mix(n-9,7,(t-.078)/.922))
      const src=(row*width+col)*4
      if(data[src+3]===0)continue
      for(let k=0;k<3;k++)data[dst+k]=clamp(Math.round(data[src+k]*gain*(.81+.23*t)),0,255)
      data[dst+3]=255
    }
  }
  const pairs=[
    [.80,-.22,.433,.15,.46],[.67,.18,.46,.39,.45],[.56,.67,.43,.65,.445],
    [.435,.91,.39,.91,.398],[.33,1.30,.305,1.39,.31]
  ]
  for(const [i,[height,a,len,b,right]] of pairs.entries()){
    blade(n*height,Math.PI-a,n*len,i===4?1:0,i===0?.73:.97)
    blade(n*height,b,n*right,i===4?1:0,i%2===0?.96:.84)
  }
  await rawImage(bleed(data,width,6),width,4).png().toFile(file)
}

// Measure only shoots that could raise the crown. Each cross section has
// a midrib and two bent edges. The higher edge contributes half the span
// times the vertical components of the bank and cup. The far shoot has no
// middle row or raised base, so retain those folds if they set the height.
function crestRow(crown,base,{along,normal,across},size,curl,cupping,turn){
  if(base.y+1.3*size<=crown.top)return
  let row
  for(const t of [0,.5,1]){
    const side=across.clone().applyAxisAngle(along,turn*t)
    const up=normal.clone().applyAxisAngle(along,turn*t)
    const edge=.5*Math.max(0,Math.abs(side.y)+up.y*cupping)
    const peak=base.y+size*(along.y*t+normal.y*curl*t*t+edge)
    if(peak>crown.top){crown.top=peak;row=t}
  }
  return row
}

// A crease, a curved spine and varying bank along the shoot break up
// coplanar leaves. The same seed gives the same pose on all three tiers.
export function shootMesh(part,base,frame,size,colour,paint,lod,curl,cupping,turn,flutter,crown,keep=true){
  const crest=lod&&crown?crestRow(crown,base,frame,size,curl,cupping,turn):undefined
  if(!keep&&crest===undefined)return false
  if(crest===0||crest===.5)lod=0
  // The cutout narrows above the widest leaf pair. Trim empty corners,
  // leaving the full tip on a height-setting shoot. A single far edge
  // approximates the two sides of the crease at their average lift.
  const trim=lod&&crest===undefined
  const lift=lod===2&&trim ? .65 : 1
  const {along,normal,across}=frame
  const first=part.count
  const steps=lod===0?2:1
  for(let i=0;i<=steps;i++){
    const t=i/steps
    const side=across.clone().applyAxisAngle(along,turn*t)
    const up=normal.clone().applyAxisAngle(along,turn*t)
    const mid=plus(base,along,size*t).addScaledVector(normal,size*curl*t*t)
    for(let k=0;k<3;k++){
      if(lod===2&&k===1)continue
      const x=(k-1)*.5*(trim?1-.125*t:1)
      const pos=plus(mid,side,size*x).addScaledVector(up,lod===2&&!i?0:size*cupping*Math.abs(x)*lift)
      const n=plus(up,side,-cupping*(k-1)).addScaledVector(along,-2*curl*t-turn*x).normalize()
      const pigment=scale(colour,(.69+.38*t)*(k===1?.93:1))
      const wind=[paint[0],paint[1],lod===2&&!i?0:flutter*(.62*t+.52*Math.abs(x)),paint[3]]
      const j=part.vertex(pos,n,.75+x*.49,.984375-t*.48,pigment,wind)
      if(lod===2){
        if(i&&k===2)part.quad(j-3,j-2,j,j-1)
      }else if(j>=first+3&&k)part.quad(j-4,j-3,j,j-1)
    }
  }
  return true
}
