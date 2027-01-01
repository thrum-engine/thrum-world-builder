// Retained woody fruits below a leafy shoot. Each scale starts inside its
// axis and fans away from it. All three are held by a single crooked stalk.
import {emitOvoid,axisFrame} from './organ-mesh.mjs'
import {mix,point,plus,scale,TAU,UP} from './math.mjs'

const strip=[.52,.25,.73,.43]

function bract(surf,basePt,outDir,tangentDir,len,wid,thick,uvRect,color,wind){
  const f=outDir.clone().normalize()
  const side=tangentDir.clone().addScaledVector(f,-tangentDir.dot(f)).normalize()
  const upS=point().crossVectors(f,side).normalize()
  const [u0,v0,u1,v1]=uvRect
  const uMid=mix(u0,u1,.5),vMid=mix(v1,v0,.58)

  const hw=wid*.58,ht=thick*.60
  const midCenter=plus(basePt,f,len*.72).addScaledVector(upS,thick*.05)
  const tipPt=plus(basePt,f,len*1.08).addScaledVector(upS,thick*.04)

  const rootIdx=surf.vertex(basePt,f.clone().negate(),uMid,v1,scale(color,.68),wind)
  const tipIdx=surf.vertex(tipPt,f,uMid,v0,scale(color,1.18),wind)
  const ringStart=surf.count
  const dirs=[[1,0],[0,1],[-1,0],[0,-1]]
  for(let k=0;k<=4;k++){
    const [sx,sy]=dirs[k%4]
    const q=midCenter.clone().addScaledVector(side,sx*hw).addScaledVector(upS,sy*ht)
    const n=side.clone().multiplyScalar(sx/Math.max(1e-5,hw))
      .addScaledVector(upS,sy/Math.max(1e-5,ht)).normalize()
    const sh=sy>0?1.08:sy<0?.86:.98
    surf.vertex(q,n,mix(u0,u1,k/4),vMid,scale(color,sh),wind)
  }
  for(let k=0;k<4;k++){
    surf.i.push(tipIdx,ringStart+k,ringStart+k+1)
    surf.i.push(rootIdx,ringStart+k+1,ringStart+k)
  }
}

// Sculpt one unmistakable 3D woody Red alder female strobile ("alder cone"):
//   - Dark woody ovoid core (Strip 2) penetrated deeply by its 3D pedicel
//   - Spiraling, flaring 3D woody bract scales with warm chestnut-brown lips!
function cone(wood,start,down,len,r,pin){
  const {u,v}=axisFrame(down)
  const center=plus(start,down,len*.45)
  const width=len*r(.26,.32)
  emitOvoid(wood,center,down,width*.62,len*.49,7,5,strip,[.41,.32,.24],pin)
  const phase=r(0,TAU)
  for(let i=0;i<47;i++){
    const t=(i+.5)/47
    const a=phase+i*2.39996+r(-.06,.06)
    const radial=point().addScaledVector(u,Math.cos(a)).addScaledVector(v,Math.sin(a))
    const across=point().crossVectors(down,radial)
    const rise=1-(2*t-1)**2
    const base=plus(center,down,len*.885*(t-.5)).addScaledVector(radial,width*.21*Math.sqrt(rise))
    const f=plus(radial,down,r(.19,.42)+.45*t)
    const size=width*(.39+.48*rise)*r(.89,1.08)
    bract(wood,base,f,across,size,size*1.12,len*.071,strip,scale([.94,.76,.64],r(.72,1.07)),pin)
  }
  return center
}

export function strobiles(wood,p,out,side,pin,r,{barkTube}){
  const node=plus(p,out,.008).addScaledVector(UP,-.006)
  const fork=plus(node,UP,-.010).addScaledVector(out,-.002)
  const tip=plus(fork,UP,-.010).addScaledVector(out,.004)
  const opt={cap:true,tile:.052,color:[.94,.55,.44],wind:()=>pin}
  barkTube(wood,[p,node,fork,tip],[.00142,.00119,.00114,.00096],6,1,opt)
  const center=point()
  for(let i=0;i<3;i++){
    const sign=i===0?1:i===1?-1:0
    const anchor=i===0?node:i===1?fork:tip
    const axis=point().addScaledVector(side,sign*r(.67,.85)).addScaledVector(out,i===2?.78:r(-.77,-.22)).addScaledVector(UP,-1).normalize()
    const joint=plus(anchor,axis,r(.006,.010))
    const origin=plus(joint,axis,r(.006,.009)).addScaledVector(out,-.002)
    const down=plus(axis,UP,-.82).normalize()
    const stem=[anchor,joint,origin,plus(origin,down,.006)]
    barkTube(wood,stem,[.00098,.00081,.00071,.00066],5,1,opt)
    center.add(cone(wood,origin,down,r(.017,.024),r,pin))
  }
  return center.divideScalar(3)
}
