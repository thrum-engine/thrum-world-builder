import {petiole} from './petiole.mjs'
import sharp from 'sharp'
import {join} from 'node:path'
import {point,plus,ramp,scale,random,walkPath,blend} from './math.mjs'
import {Model,limb} from './mesh.mjs'
import {bleed,rawImage} from './materials.mjs'
import {sources} from './files.mjs'
import assert from 'node:assert/strict'

// A cutout of one leaf, petiole at the bottom. Trace the outline and remap
// each strip onto the blade. Keep a little transparent margin for serrations.
// The midrib becomes a line of vertices, so it can fold independently of curl.
export async function trace(name,size){
  const {data,info}=await sharp(join(sources,name+'.png')).resize(size,size,{fit:'contain',
    background:{r:0,g:0,b:0,alpha:0}}).ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const rows=[]
  assert.equal(info.channels,4)
  for(let j=size-1;j>=0;j--){
    let l=size,r=-1
    for(let i=0;i<size;i++)if(data[(j*size+i)*4+3]>127){l=Math.min(i,l);r=i}
    if(r>=0)rows.push({l,r,j,w:r-l+1})
  }
  assert(rows.length>size*.6,'Need one vertical isolated leaf')
  const width=Math.max(...rows.map(p=>p.w))
  const neck=rows.findIndex(p=>p.w>width*.15)
  assert(neck>2&&neck<rows.length*.35,'Expected a short petiole')
  const base=neck-2,last=rows.length-1,span=last-base
  const mesh=[0,.081,.29,.54,.79,.94,1].map((t,i)=>{
    const row=rows[base+Math.floor(span*t)]
    const centre=(row.l+row.r+1)*.5
    // Capture the flare of the blade just above the petiole.
    const extra=i===0?width*.26:i===6?width*.049:width*.063
    return {t,v:(row.j+.5)/size,samples:[row.l-extra,centre,row.r+1+extra]
      .map(pixel=>({u:pixel/size,x:(pixel-centre)/span}))}
  })
  return {data:bleed(data,size,9),mesh}
}

// The atlas keeps distinct life stages at a known scale. UV coordinates,
// shape and wind move together. No extra material changes at runtime.
export async function broadleaf(dir,name,size=name==='salal'?384:512){
  const names=name==='salal'?['salal','flush','patina','notch']:[name]
  const cols=Math.sqrt(names.length),width=cols*size
  const pixels=Buffer.alloc(width*width*4),forms=[]
  for(const [index,sample] of names.entries()){
    const x=index%cols,y=Math.floor(index/cols)
    const {mesh,data}=await trace(sample,size)
    for(let i=0;i<size;i++)data.copy(pixels,4*((y*size+i)*width+x*size),4*i*size,4*(i+1)*size)
    forms.push(mesh.map(({t,v,samples})=>({t,v:(v+y)/cols,samples:samples.map(p=>({...p,u:(p.u+x)/cols}))})))
  }
  await rawImage(pixels,width,4).png().toFile(join(dir,name+'.cutout.png'))
  return names.length===1?forms[0]:forms
}

export function leaf(m,shape,start,run,side,normal,rgb,motion,curl,cupping,turn){
  const along=run.clone().normalize(),length=run.length()
  for(let i=0;i<shape.length;i++){
    const {t,samples,v}=shape[i]
    const axis=side.clone().applyAxisAngle(along,turn*t)
    const n=normal.clone().applyAxisAngle(along,turn*t)
    const mid=plus(start,run,t).addScaledVector(normal,length*curl*t*t)
    for(let k=0;k<3;k++){
      const {x,u}=samples[k]
      const q=plus(mid,axis,x*length).addScaledVector(n,length*cupping*Math.abs(x)*(.31+.69*ramp(0,.28,t)))
      const N=plus(n,axis,-cupping*(k-1)).addScaledVector(along,-2*curl*t).normalize()
      const a=scale(rgb,(.68+.37*ramp(-.07,.95,t))*(k===1?1.03:.955))
      m.vertex(q,N,u,v,a,[motion[0],motion[1],motion[2]+t*.19,motion[3]])
      const j=m.count-1
      if(i&&k)m.quad(j-4,j-3,j,j-1)
    }
  }
}

// Alternate leaves and one terminal bud. Farther away the complete twig
// switches to a bent sprig card using the very same parent base and axis.
export function twigPath(anchor,dir,side,normal,arc,turn){
  return Array.from({length:7},(_,i)=>{
    const t=i/6*.796
    return plus(anchor,dir,t).addScaledVector(normal,arc*t*t)
      .addScaledVector(side,turn*t*t+.016*Math.sin(i*3.86))
  })
}
export function twigRadius(length,t,light=false){
  return Math.hypot(length*.0094*(1-.59*t),light?.00171:.00071)
}
export function twig(b,l,forms,anchor,dir,side,normal,color,motion,arc,turn,key,review,light,space,aged){
  const length=dir.length(),f=random(...key,'petiole')
  const up=dir.clone().normalize(),east=side.clone().normalize(),h=normal
  const full=twigPath(anchor,dir,side,normal,arc,turn)
  const path=light?full.filter((_,i)=>!(i%2)):full,segments=path.length-1
  const wind=t=>[motion[0],motion[1],t*.54,motion[3]]
  const stem=[.131,.061,.028]
  limb(b,path,path.map((p,i)=>twigRadius(length,i/segments,light)),3,{wind,color:stem,cap:!light,tile:.031,u:motion[3],v:anchor.y})
  for(let i=0;i<7;i++){
    const t=i===6?1:.13+i*.135
    const origin=walkPath(path,t),w=wind(t),sign=i===6?0:i%2?-1:1
    const axis=plus(plus(up,east,sign*f(1.13,2.4)),h,f(-.42,.61)).normalize()
    const len=length*(i===6?.231:f(.305,.412))*(1-i*.012)
    const span=point().crossVectors(axis,h).normalize().applyAxisAngle(axis,f(-.61,.64))
    const normal0=point().crossVectors(span,axis).normalize()
    const pigment=scale(blend(color,[.92,.74,.225],i===6?.26:.03),f(.69,1.15))
    const curl=f(-.27,.13),cup=f(.034,.32),twist=f(-.37,.37)
    const stage=random(...key,i,'leaf stage')()
    const slot=i===6&&stage<.76?1:stage<(aged?.37:.077)?3:stage<(aged?.86:i<2?.53:.27)?2:stage>.94?1:0
    const shape=forms[slot]
    const width=[.28,.246,.256,.269][slot]
    // Decide against the full axis just once per growth, at the same
    // positions in both representations. Emit on the rendered parent.
    const bud=light?walkPath(full,t):origin
    const {dir:direction,size,across,face,reach}=space.sprout(bud,{
      dir:axis,size:len,across:span,face:normal0,width,curl})

    const end=plus(bud,direction,size*reach)
    // Keep an explicit stalk when folding it into the blade would move the
    // leaf away from its original joint on a simplified parent.
    const retain=!light||origin.distanceTo(end)>.019
    if(retain){
      // The terminal petiole takes purchase inside the final internode.
      // Its first ring must fit through the narrow tip of the twig.
      const root=i===6?walkPath(path,.987):origin
      const w0=i===6?wind(.987):w
      const width=light?.00191:length*.0047
      const start=i===6?Math.min(width,twigRadius(length,1,light)*.53):width
      limb(b,[root,plus(end,direction,size*.016)],[start,light?.00149:length*.0036],3,
        {color:stem,wind:t=>t?w:w0,tile:.022,u:t,v:anchor.y})
    }
    if(light){
      foldedLeaf(l,shape,retain?end:origin,direction.multiplyScalar(size*(retain?1.012:1.017+reach)),across,face,pigment,w,curl,twist)
      continue
    }
    leaf(l,shape,end,direction.multiplyScalar(size),across,face,pigment,w,curl,cup,twist)
    if(i===5&&review){
      const p=plus(end,direction,.49)
      review.push({name:'leaf',point:p.toArray(),eye:plus(p,face,size*1.13).toArray(),width:size*1.18,
        tolerance:size*.19,requires:['salal'],search:true},
        {name:'leaf-stem',point:end.toArray(),eye:plus(plus(end,face,-size*.53),across,size*.58).toArray(),
          width:size*.55,requires:['salal','cane'],tolerance:size*.097,search:true})
    }
  }
}


// Preserve each leaf's attachment, facing and curl at arm's length. A
// single flat picture of several leaves vanishes in profile. The short
// petiole merges into the first of two strips at this distance.
function foldedLeaf(m,shape,start,run,side,normal,rgb,motion,curl,turn){
  const axis=run.clone().normalize(),length=run.length()
  const u0=Math.min(...shape.map(r=>r.samples[0].u))
  const u1=Math.max(...shape.map(r=>r.samples[2].u))
  const height=shape[0].v-shape.at(-1).v
  for(const [i,t] of [0,.49,1].entries()){
    const n=normal.clone().applyAxisAngle(axis,turn*t)
    const span=side.clone().applyAxisAngle(axis,turn*t)
    const mid=plus(start,run,t).addScaledVector(normal,length*curl*t*t)
    const v=shape[0].v-t*height
    const centre=shape[i===0?0:i===1?3:6].samples[1].u
    for(const u of [u0,u1]){
      const x=(u-centre)/height
      const N=plus(n,span,-x*.39).addScaledVector(axis,-2*curl*t).normalize()
      const a=scale(rgb,.74+.285*t)
      m.vertex(plus(mid,span,x*length),N,u,v,a,[motion[0],motion[1],motion[2]+t*.19,motion[3]])
    }
    const j=m.count-1
    if(i)m.quad(j-3,j-2,j,j-1)
  }
}


// Reuse an older, spotted blade from the living shrub. A single contact
// point survives both tiers. The margins are curled up out of the humus.
export function fallenSalal(shape,level){
  const tree=new Model('litter-2-'+level)
  const blade=tree.part('verge'),stem=tree.part('blade')
  const joint=point(0,.0017,0),tip=point(-.014,.003,-.0029)
  const rows=level?shape.filter((_,k)=>[0,2,3,6].includes(k)):shape
  leaf(blade,rows,joint,point(.091,0,0),point(0,0,1),point(0,1,0),
    [.928,.82,.709],[0,0,0,0],.103,.416,.33)
  blade.wind.fill(0)
  petiole(stem,[tip,point(-.006,.0023,-.00042),joint],[.00075,.00061,.00085],[.187,.083,.024],level)
  tree.tags={growth:'shed leaves',joints:[joint.toArray()],variant:2,level,inspect:[
    {name:'vein',point:joint.toArray(),width:.073,yaw:93,pitch:59,requires:['verge','blade']},
    {name:'roll',point:[.034,.006,0],width:.158,yaw:29,pitch:-18,requires:['verge']}]}
  return tree
}
