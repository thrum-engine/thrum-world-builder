// Constrain each half-blade to the occupied pixels, then fold around a
// measured, possibly curved midrib. Palmately lobed blades may extend
// behind the petiole. The attachment is an actual section at every tier.
import sharp from 'sharp'
import {fitBlade,inkBands} from '../../leaf-fit.mjs'
import {point,plus,clamp,mix,UP} from '../../math.mjs'
import {limb} from '../../mesh.mjs'

const knots=[
  [0,.068,.20,.38,.575,.743,.89,1],
  [0,.30,.71,1],
  [0,1]
]
const nearest=(samples,t)=>{
  const p=clamp(t)*(samples.length-1)
  return mix(samples[Math.floor(p)],samples[Math.ceil(p)],p%1)
}

export async function bladeSections(file,blade,near){
  const mask=await sharp(file).extractChannel(3).raw().toBuffer({resolveWithObject:true})
  const pad=2,rows=inkBands(mask,2,2,pad)
  const [,edge]=blade.base,[,v1]=blade.tip,span=edge-v1
  // Place the physical weld just inside the cutout. At low resolution
  // a weld on the final covered pixel can vanish under alpha filtering.
  const v0=edge-Math.min(.021,span*.033),u0=nearest(blade.midrib_u,(edge-v0)/span)
  const bottom=Math.min(1,Math.max(...rows.map(p=>p[1])))
  const top=Math.max(0,Math.min(...rows.map(p=>p[0])))
  return knots.map((locations,tier)=>{
    if(near&&!tier)locations=Array.from({length:near.rows},(_,i)=>i/(near.rows-1))
    const grid=locations.map(t=>mix(v0,v1,t))
    grid[grid.length-1]=top
    if(bottom>v0+1e-5)grid.unshift(bottom)
    if(!tier&&bottom-v0>.11)grid.splice(1,0,mix(bottom,v0,.43))
    const across=fitBlade(rows,grid,{centre:u0})
    return across.map(([v,left,right])=>{
      const t=(v0-v)/span
      const centre=Math.abs(t)<1e-9?u0:nearest(blade.midrib_u,(edge-v)/span)
      // Preserve coverage even when the real vein is off-centre.
      left=Math.min(left,centre-.009)
      right=Math.max(right,centre+.009)
      const cols=tier||near?.cols===3||blade.width_m<.55*blade.length_m?[left,centre,right]:
        [left,mix(left,centre,.49),centre,mix(centre,right,.51),right]
      return {t,v,cols:cols.map(u=>({u,x:(u-u0)/span,fold:(u-centre)/span}))}
    })
  })
}

const leafSize=(bud,tier)=>bud.size*(bud.order===4?tier===2?1.56:tier===1?1.20:1:1)

export function leafMesh(part,stem,sections,bud,blade,tier){
  const {p,origin,face,motion,phase,age,tint}=bud
  const size=leafSize(bud,tier)
  const xTile=age%2,yTile=age>>1
  const diameter=blade.petiole_diameter_m||blade.length_m*.016
  const stemRadius=Math.min(Math.max(.00025,diameter*.5*size/blade.length_m),size*.025,p.y*.68,origin.y*.68)
  const stalkColor=blade.petiole_linear_rgb.map(c=>c*[1,1.22,.84,.93][age])
  // Share one literal point and all four wind channels between the
  // stalk apex and the blade. Even a small geometric overlap can pull
  // apart under a phase-changing gust on the outside of a long limb.
  const stalk=!tier&&bud.order<4?[p,p.clone().lerp(origin,.58).addScaledVector(face,size*.013),origin]:[p,origin]
  if(stalk.length===3)stalk[1].y=Math.max(stalk[1].y,stemRadius*1.1)
  const w=[motion[0],motion[1],0,phase]
  limb(stem,stalk,stalk.map((_,j)=>stemRadius*(1-j/(stalk.length-1)*.38)),tier||bud.order===4?3:4,
    {color:stalkColor,wind:()=>w,tile:.023,pointed:true})
  const width=sections[0].cols.length
  surface(sections,bud,size,(i,k,q,n,u,v,t,x)=>{
    const flutter=clamp(.83*Math.max(t,0)+.33*Math.abs(x)*blade.length_m/blade.width_m)
    const wind=[w[0],w[1],flutter,w[3]]
    const j=part.vertex(q,n,(u+xTile)*.5,(v+yTile)*.5,tint,wind)
    if(i&&k)part.quad(j-width-1,j-width,j,j-1)
  })
}

// A curled tip or a basal lobe can dip below a flat bearing even when
// the central vein looks clear. Measure the actual three tiers and turn
// the complete organ at its bud. Preserve metric blade length and all
// the shared attachment points. A crowded bud can lengthen the stalk.
export function clearLeaves(plan,sections){
  const stats={turned:0,extended:0,maxExtensionM:0}
  function lowest(leaf){
    let min=leaf.origin.y-.65*leaf.size*.008
    sections.forEach((shape,tier)=>surface(shape,leaf,leafSize(leaf,tier),(_,__,q)=>{
      min=Math.min(min,q.y)
    }))
    return min
  }
  for(const leaf of plan.leaves){
    if(leaf.p.y>3*leaf.size)continue
    const min=lowest(leaf),margin=Math.min(.001,leaf.p.y*.28)
    if(min>=margin)continue
    let best=leaf,bottom=min
    const axis=point().crossVectors(leaf.dir,UP).normalize()
    const maxAngle=leaf.dir.angleTo(UP)
    for(let i=1;i<=12;i++){
      const angle=Math.min(maxAngle,i*.085)
      const rotate=v=>v.clone().applyAxisAngle(axis,angle)
      const origin=rotate(leaf.origin.clone().sub(leaf.p)).add(leaf.p)
      const choice={...leaf,dir:rotate(leaf.dir),across:rotate(leaf.across),face:rotate(leaf.face),origin}
      const y=lowest(choice)
      if(y>bottom){best=choice;bottom=y}
      if(y>=margin||angle>=maxAngle)break
    }
    if(best!==leaf){Object.assign(leaf,best);stats.turned++}
    if(bottom<margin){
      leaf.origin.y+=margin-bottom
      stats.extended++
      stats.maxExtensionM=Math.max(stats.maxExtensionM,margin-bottom)
    }
  }
  return stats
}

function surface(sections,{across,dir,face,origin,cup,turn,curl},size,emit){
  const width=sections[0].cols.length
  for(let i=0;i<sections.length;i++){
    const {t,v,cols}=sections[i]
    const axis=across.clone().applyAxisAngle(dir,t*turn)
    const normal=face.clone().applyAxisAngle(dir,t*turn)
    const mid=plus(origin,dir,size*t).addScaledVector(face,size*curl*t*t)
    for(let k=0;k<width;k++){
      const {x,u,fold}=cols[k]
      // A convex edge around the central fold, twisting along the
      // rachis. The terminal third drops under its own weight.
      const bend=cup*Math.abs(fold)*(.79+.49*Math.abs(fold))
      const q=plus(mid,axis,x*size).addScaledVector(normal,bend*size)
      const derivative=cup*Math.sign(fold)*(.79+.98*Math.abs(fold))
      const n=plus(normal,axis,-derivative).addScaledVector(dir,-2*curl*t).normalize()
      emit(i,k,q,n,u,v,t,x)
    }
  }
}

// Adjust internode spacing, leaving each individual blade, petiole and
// bark diameter in measured units. The same spacings feed every tier.
// Cap the correction for implausible briefs and report the actual bounds.
export function fitCrown({leaves,stems},sections,{size_m,options,constrain_width}){
  if(options.form==='rosette')return [1,1,1]
  const spans=leaves.map(leaf=>{
    const lo=point(Infinity,Infinity,Infinity),hi=point(-Infinity,-Infinity,-Infinity)
    surface(sections,leaf,leaf.size,(_,__,q)=>{
      q.sub(leaf.p)
      lo.min(q);hi.max(q)
    })
    return {p:leaf.p,lo,hi}
  })
  const scale=point(1,1,1)
  for(const [i,axis] of ['x','y','z'].entries()){
    if(!constrain_width&&axis!=='y')continue
    let a=.68,b=1.42
    for(let n=0;n<16;n++){
      const m=(a+b)/2
      let low=0,high=0
      for(const {p,lo,hi} of spans){
        low=Math.min(low,p[axis]*m+lo[axis])
        high=Math.max(high,p[axis]*m+hi[axis])
      }
      if(high-low<size_m[i])a=m
      else b=m
    }
    scale[axis]=(a+b)/2
  }
  for(const leaf of leaves)leaf.origin.sub(leaf.p)
  for(const p of new Set(stems.flatMap(s=>s.path)))p.multiply(scale)
  for(const leaf of leaves){
    leaf.origin.add(leaf.p)
    leaf.motion[0]=clamp(leaf.p.y/size_m[1])**2
  }
  return scale.toArray()
}

export function formAxes({origin,dir,face,across,size,curl}){
  const centre=plus(origin,dir,.49*size).addScaledVector(face,curl*.26*size)
  return {centre:centre.toArray(),forward:dir.toArray(),normal:face.toArray(),
    side:across.toArray(),length:size}
}
