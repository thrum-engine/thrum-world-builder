// Ring axes, fluted bark and twig seats shared by conifers. The growth
// model supplies the path, bark proportions, wind weights and silhouette.
// Keep the original material strip, UV seam and branch knuckles when
// reducing a crown to a cheaper tier.
import {socket} from './shoot-junction.mjs'
import {spray} from './mesh.mjs'
import {random,clamp,mix,ramp,point,plus,UP,TAU,still} from './math.mjs'

// Smooth angle-weighted contour normals across the fluted trunk (welded across UV mirror seams)
function applyContourNormals(surf,startVert,firstIdx){
  const byPos=new Map()
  const posKey=i=>`${surf.p[3*i].toFixed(5)}/${surf.p[3*i+1].toFixed(5)}/${surf.p[3*i+2].toFixed(5)}`
  const accum=[]
  const vertGroup=new Int32Array(surf.count-startVert)
  for(let i=startVert;i<surf.count;i++){
    const k=posKey(i)
    let g=byPos.get(k)
    if(g===undefined){g=accum.length;byPos.set(k,g);accum.push(point())}
    vertGroup[i-startVert]=g
  }
  const a=point(),b=point(),c=point(),ab=point(),ac=point(),bc=point(),fn=point()
  for(let f=firstIdx;f<surf.i.length;f+=3){
    const ia=surf.i[f],ib=surf.i[f+1],ic=surf.i[f+2]
    a.fromArray(surf.p,3*ia);b.fromArray(surf.p,3*ib);c.fromArray(surf.p,3*ic)
    ab.copy(b).sub(a);ac.copy(c).sub(a);bc.copy(c).sub(b)
    fn.crossVectors(ab,ac)
    if(fn.lengthSq()<1e-16)continue
    fn.normalize()
    accum[vertGroup[ia-startVert]].addScaledVector(fn,ab.angleTo(ac))
    accum[vertGroup[ib-startVert]].addScaledVector(fn,Math.PI-ab.angleTo(bc))
    accum[vertGroup[ic-startVert]].addScaledVector(fn,ac.angleTo(bc))
  }
  for(const n of accum)if(n.lengthSq()>1e-14)n.normalize()
  for(let i=startVert;i<surf.count;i++){
    const n=accum[vertGroup[i-startVert]]
    if(n.lengthSq()>.98)n.toArray(surf.n,3*i)
  }
}

// Mirror the bark around the axis and split UVs at each return.
export function coniferTrunk(surf,path,radii,sides,strip,halfRepeats,opt={}){
  const startVert=surf.count,firstIdx=surf.i.length
  const segs=path.length-1
  const [aspect,minTile,maxTile]=opt.barkTile
  const uLo=strip*.25+.008,uHi=uLo+.234
  const colorFn=typeof opt.color==='function'?opt.color:()=>opt.color??[1,1,1]
  const windFn=opt.wind??(()=>still)
  const M=Math.max(1,halfRepeats)
  const perArc=Math.max(2,Math.round(sides/M))
  const totalSides=perArc*M

  const frames=[]
  let axis,prevTang,vRun=0
  for(let i=0;i<=segs;i++){
    const p=path[i],t=i/segs
    if(i){
      const segLen=p.distanceTo(path[i-1])
      const rGeom=Math.sqrt(Math.max(1e-6,radii[i]*radii[i-1]))
      const arcCirc=(TAU*rGeom)/M
      const vTile=clamp(arcCirc*aspect,minTile,maxTile)
      vRun+=segLen/vTile
    }
    const before=Math.max(0,i-1),after=Math.min(segs,i+1)
    const tang=path[after].clone().sub(path[before])
    const len=Math.max(1e-5,tang.length())
    const slope=(radii[before]-radii[after])/len
    tang.normalize()
    if(!axis)axis=Math.abs(tang.y)>.92?point(1,0,0):UP.clone()
    else{
      const cross=point().crossVectors(prevTang,tang)
      const sinA=cross.length()
      if(sinA>1e-6)axis.applyAxisAngle(cross.divideScalar(sinA),Math.atan2(sinA,clamp(prevTang.dot(tang),-1,1)))
    }
    axis.addScaledVector(tang,-axis.dot(tang)).normalize()
    prevTang=tang.clone()
    const other=point().crossVectors(tang,axis)
    frames.push({p,t,r:radii[i],tang,axis:axis.clone(),other,slope,v:-vRun})
  }

  // The foot of a stock tree is shared by every tier. The SDK can
  // therefore test every extremity of a buttress on the actual bank,
  // even when a distant mesh has fewer sides. A site-grown tree can
  // instead extend the buried rim to meet the ground below each rib.
  function seat(q){
    if(opt.soil)q.y=Math.min(q.y,opt.soil(q.x,q.z)-.04)
    return q
  }
  if(opt.supports){
    const fr=frames[0],angles=new Set()
    for(const n of opt.rings)for(let k=0;k<n;k++)angles.add(k/n)
    opt.supports.push(fr.p.toArray())
    for(const part of angles){
      const a=part*TAU
      const dir=fr.axis.clone().multiplyScalar(Math.cos(a)).addScaledVector(fr.other,Math.sin(a))
      const q=plus(fr.p,dir,fr.r*opt.flute(0,fr.p,a,0))
      opt.supports.push(seat(q).toArray())
    }
  }

  for(let arc=0;arc<M;arc++){
    const reverse=(arc%2)===1
    const cols=perArc+1
    const baseVert=surf.count
    for(let i=0;i<=segs;i++){
      const fr=frames[i]
      if(opt.pointed&&i===segs){
        const prevRow=baseVert+(i-1)*cols
        const col=colorFn(1,fr.p,i,0,1)
        const w=windFn(1,fr.p,i)
        const tip=surf.vertex(fr.p,fr.tang,(uLo+uHi)*.5,fr.v,col,w)
        for(let k=0;k<perArc;k++)surf.i.push(prevRow+k,prevRow+k+1,tip)
        continue
      }
      const w=windFn(fr.t,fr.p,i)
      for(let k=0;k<=perArc;k++){
        const gk=(arc*perArc+k)%totalSides
        const a=(gk/totalSides)*TAU
        const dir=fr.axis.clone().multiplyScalar(Math.cos(a)).addScaledVector(fr.other,Math.sin(a))
        const fluteVal=opt.flute?opt.flute(fr.t,fr.p,a,i):1
        const q=plus(fr.p,dir,fr.r*fluteVal)
        if(!i)seat(q)
        const n=plus(dir,fr.tang,fr.slope).normalize()
        const uFrac=k/perArc
        const u=reverse?mix(uHi,uLo,uFrac):mix(uLo,uHi,uFrac)
        const col=colorFn(fr.t,q,i,a,fluteVal)
        surf.vertex(q,n,u,fr.v,col,w)
        if(i&&k){
          const b=surf.count-1
          surf.quad(b-cols-1,b-cols,b,b-1)
        }
      }
    }
  }

  if(opt.contour)applyContourNormals(surf,startVert,firstIdx)
  return opt.support?socket(surf,firstIdx,surf.i.length):null
}

// Ease bark normals into the stem, backing off before faces invert.
function blendCollar(part,start,first,parent,radius,extraRings){
  const adjustments=[]
  const q=point(),n=point()
  let row=0,prior=part.uv[2*start+1]
  for(let i=start;i<part.count;i++){
    const v=part.uv[2*i+1]
    if(v!==prior){prior=v;if(++row>extraRings)break}
    q.fromArray(part.p,3*i)
    const plane=parent.plane(q)
    if(plane.signed>radius*2.8)continue
    n.fromArray(part.n,3*i)
    const facing=n.dot(plane.normal)
    const influence=ramp(-.94,.08,facing)*(1-ramp(-.25,2.8,plane.signed/radius))
    if(!influence)continue
    const rowFade=row===0?.96:row===1?.90:row===2?.68:row===3?.40:.18
    const weight=influence*rowFade
    const pos=q.clone(),original=n.clone()
    n.lerp(plane.normal,weight).normalize()
    if(row>0){
      const flareOffset=radius*.18*influence*(1-ramp(.45,1.8,plane.distance/radius))
      q.addScaledVector(n,flareOffset)
    }
    adjustments.push({i,original,pos,shade:n.clone(),next:q.clone()})
  }
  if(!adjustments.length)return
  const stop=adjustments.at(-1).i
  const a=point(),b=point(),c=point(),d=point()
  function continuous(){
    for(let i=first;i<part.i.length;i+=3){
      const x=part.i[i],y=part.i[i+1],z=part.i[i+2]
      if(Math.min(x,y,z)>stop)continue
      a.fromArray(part.p,x*3)
      b.fromArray(part.p,y*3).sub(a)
      c.fromArray(part.p,z*3).sub(a)
      const face=b.cross(c).normalize()
      const light=d.fromArray(part.n,x*3).add(a.fromArray(part.n,y*3)).add(c.fromArray(part.n,z*3))
      if(face.dot(light)<.32)return false
    }
    return true
  }
  for(const f of [1,.84,.65,.45,.25,0]){
    for(const {i,original,pos,shade,next} of adjustments){
      n.copy(original).lerp(shade,f).normalize().toArray(part.n,3*i)
      q.copy(pos).lerp(next,f).toArray(part.p,3*i)
    }
    if(continuous())break
  }
}

// Seat the first ring inside the measured parent. Flare the underside
// of a heavy branch more than the upper shoulder.
export function collaredBranch(barkTubeFn,part,path,radii,sides,strip,opt,join){
  const {parent=null,report=null,detail=false,support=false}=join
  const first=part.i.length,start=part.count
  if(!parent){
    barkTubeFn(part,path,radii,sides,strip,opt)
    return support?socket(part,first,part.i.length):null
  }
  const origin=path[0],distance=path[1].distanceTo(origin)
  const axis=path[1].clone().sub(origin).normalize()
  const {room,exit,inside}=parent(origin,axis)
  if(report)report.shoots++
  if(!inside||room<1e-5){
    if(report)report.unverified++
    barkTubeFn(part,path,radii,sides,strip,opt)
    return support?socket(part,first,part.i.length):null
  }
  const r0=radii[0],r1=radii[1]
  const indices=[0],radii0=[Math.min(room*.78,r0*.95)],accent=[0]
  if(report&&r0>room)report.oldOverhangs++
  const exitDist=Math.min(exit,distance*.72)
  if(detail&&distance>exitDist+r0*1.4){
    const collars=[
      [Math.max(r0*.45,exitDist-r0*.12),.28],
      [exitDist+r0*.65,.18],
      [exitDist+r0*1.65,.08],
      [exitDist+r0*2.85,.02]
    ]
    for(const [d,bulge] of collars){
      // The next ring tilts with the first elbow. Clear its whole
      // projected radius, even for an abruptly broken or pruned stub.
      if(d<indices.at(-1)*distance+r0*.32||d>distance-r1-r0*.13)continue
      const t=d/distance
      indices.push(t)
      radii0.push(mix(r0,r1,t))
      accent.push(bulge)
    }
  }
  const extra=indices.length-1
  if(report){
    if(extra)report.collars++
    report.addedRings+=extra
  }
  const points=[...indices.map(t=>origin.clone().lerp(path[1],t)),...path.slice(1)]
  const allRadii=[...radii0,...radii.slice(1)]
  const weight=k=>(k<=extra?indices[k]:k-extra)/(path.length-1)
  const curve={
    ...opt,
    wind:opt.wind&&((_,p,k)=>opt.wind(weight(k),p,Math.max(0,k-extra))),
    color:typeof opt.color==='function'?((_,p,k)=>opt.color(weight(k),p,Math.max(0,k-extra))):opt.color,
    flute:(t,dir,a,k)=>{
      const f=opt.flute?opt.flute(weight(k),dir,a,Math.max(0,k-extra)):1
      const bulge=accent[k]??0
      const dirWeight=dir.y<0?mix(1.0,1.50,-dir.y):mix(1.0,.62,dir.y)
      return k===0?1:f*(1+bulge*dirWeight)
    }
  }
  barkTubeFn(part,points,allRadii,sides,strip,curve)
  if(extra)blendCollar(part,start,first,parent,r0,extra)
  let inset=room
  for(let j=start;j<part.count&&part.uv[2*j+1]===part.uv[2*start+1];j++)
    inset=Math.min(inset,room-origin.distanceTo(point().fromArray(part.p,3*j)))
  if(report&&inset>0)report.smallestInset=Math.min(report.smallestInset??Infinity,inset)
  return support?socket(part,first,part.i.length):null
}

export function axisFrame(axis){
  const a=axis.clone().normalize()
  const u=point().crossVectors(a,Math.abs(a.y)>.92?point(1,0,0):UP).normalize()
  const v=point().crossVectors(a,u).normalize()
  return {a,u,v}
}

// A quad's implicit midpoint is on the supporting twig at rest. In wind
// its widely spaced corners can move in opposite phases. Give the
// insertion a vertex without doubling the tessellation of the whole fan.
function pinSpray(m,root,start,p,n,[u0,,u1]){
  const rgb=m.c.slice(root*4,root*4+3).map(v=>v/255)
  const wind=m.wind.slice(root*4,root*4+4).map(v=>v/255)
  const j=m.vertex(p,n,.5*(u0+u1),m.uv[2*root+1],rgb,wind)
  const [a,b,c]=m.i.slice(start,start+3)
  if(b===root+1){
    m.i[start+1]=j
    m.i.push(j,b,c)
  }else{
    m.i[start+2]=j
    m.i.push(j,b,c)
  }
}

export function samplePath(path,radii,u){
  const segs=path.length-1
  const f=clamp(u)*segs
  const i=Math.min(segs-1,Math.floor(f))
  const t=f-i
  // Keep the seat on the bark while each spray follows the changing
  // direction of the branch between nodes.
  const tang=path[i+1].clone().sub(path[i]).normalize()
  const other=t<.5?i-1:i+1
  if(other>=0&&other<segs)
    tang.lerp(path[other+1].clone().sub(path[other]).normalize(),Math.abs(t-.5)).normalize()
  return {
    p:path[i].clone().lerp(path[i+1],t),
    rad:mix(radii[i],radii[i+1],t),
    tang
  }
}


// Configured once for a crown. Angles in radians, dimensions in metres.
// The foot of a fan inherits the wind of the wood it grows from. Reserve
// independent shear and needle flutter for the free end. Random draws
// depend on the seat, so thinning one limb cannot reorient later fans.
export function crownSprays({helpers,leaf,lod,sunDir,tiles,margins,wind,height,tipLight,shade,sun,cup,soil}){
  return ({base,dir,roll=0,length,width,tile,h,weight=0,phase,light=1,arc,detail=false,pin=false})=>{
    const r=random('spray',phase,base.y,roll)
    const {along,across,normal}=helpers.sprayFrame(dir,UP)
    if(Math.abs(roll)>1e-3){
      across.applyAxisAngle(along,roll).normalize()
      normal.crossVectors(across,along).normalize()
      if(normal.y<0){normal.negate();across.negate()}
    }
    const exposure=clamp(.5+.5*normal.dot(sunDir))
    const tint=[
      light*mix(shade[0],sun[0],exposure)*r(.94,1.06),
      light*mix(shade[1],sun[1],exposure)*r(.95,1.05),
      light*mix(shade[2],sun[2],exposure)*r(.93,1.05)
    ]
    // A broad terminal fan needs a fold along the midrib. Give long
    // drooping fans a second span where the arc is visible from below.
    const broad=lod===1&&h<.83&&length>.61
    const rows=lod===0?(detail?3:2):lod===1&&(detail||h>.88||broad&&arc<-.193*length)?2:1
    const cols=lod===0&&detail||broad&&pin&&Math.abs(roll)<.25?2:1
    const root=leaf.count,start=leaf.i.length
    const turn=r(-.085,.085)
    // Keep the entire rolling fan, not just its spine, above a sloping
    // bank. Shorten it before tessellation, using the same clearance at
    // all levels. A branch growing near soil still has its original pin.
    if(base.y<length+width+Math.abs(arc)+.1||soil){
      const floor=soil?Math.max(soil(base.x,base.z),
        soil(base.x+along.x*length,base.z+along.z*length)):0
      const drop=Math.max(0,-length*along.y)+Math.max(0,-arc*normal.y-turn*width*across.y)
        +width*(.5*Math.abs(across.y)+cup*Math.abs(normal.y))
      const scale=clamp((base.y-floor-.065)/Math.max(.001,drop))
      if(scale<.09)return
      length*=scale
      width*=scale
      arc*=scale
    }
    const flex=Math.min(.94,6.8*length/height+.07)
    spray(leaf,tiles[tile],base,along.clone().multiplyScalar(length),across.clone().multiplyScalar(width),
      normal,tint,t=>helpers.windTuple(wind,h,mix(weight,flex,t),t,phase),{
        arc,cup:width*cup,turn,rows,cols,flip:r()<.5?1:-1,tipLight,
        // Keep the leader's corner positions identical at every tier.
        // The runtime derives its gust period from the highest vertex.
        edges:h<.94?margins?.(tile,tiles[tile],rows):undefined
      })
    if(cols===1&&pin)pinSpray(leaf,root,start,base,normal,tiles[tile])
  }
}
