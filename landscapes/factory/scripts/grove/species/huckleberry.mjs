// Red huckleberry (Vaccinium parvifolium) — AAA botanical nurse-wood shrub.
// Photographic 512x512 POT 2x2 leaf cutout atlas derived strictly from full-res
// 1024x1024 MIT macro scans (flush, salal, patina, notch) reshaped into four
// distinct smooth-margined rounded-oval Vaccinium parvifolium life stages
// (broad mature oval, slender sunlit young flush, wide rounded woodland shade
// leaf with rust flecks, and asymmetric insect-notched oval).
//
// Botanical anatomy:
// - Wide grounded crooked woody multi-stem stool with gnarled asymmetric basal
//   bends and low-interior leafy shoots filling the shrub cleanly low-to-high.
// - Gracefully arching, layered woodland silhouette with slender angular bright
//   green-olive zig-zagging canes (woody grey-brown only at older lower root
//   collar) and 2-order lateral twigs joined with concave 3-ring swollen,
//   parent-normal-blended collars and continuous bark grain.
// - Two-pass LeafSpace reservation (all wood registered before any leaves)
//   preventing cane-through-leaf clipping, with photographic oval blades on
//   sturdy real 3D cylindrical green petioles.
// - Single optically smooth glossy translucent 3D ruby-red berries with an
//   anatomical proximal stem dimple, glowing backlit ruby-coral translucency,
//   crisp wet specular highlight, and a neatly tucked 5-point distal calyx crown
//   hanging individually from twig undersides on gracefully J-curved 3D pedicels.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {sources as mitSources} from '../files.mjs'
import {bleed,rawImage} from '../materials.mjs'
import {Model} from '../mesh.mjs'
import {leaf as emitTracedLeaf} from '../broadleaf.mjs'
import {LeafSpace} from '../leaf-space.mjs'
import {socket,junctionStats} from '../shoot-junction.mjs'
import {clamp,mix,ramp,blend,point,plus,scale,noise,random,UP,TAU,still} from '../math.mjs'

const byte=v=>clamp(Math.round(v),0,255)

// Textured 3D organ fabric UVs inside pnw-forbs.cutout.png:
//   - Slot 1 opaque silky-white center (250,246,240) modulated by physically-based
//     translucent ruby subsurface + crisp wet specular vertex shading (averages to
//     rich ruby for TE-01 while rendering luminous glassy ruby in macro inspection!)
//   - Slot 5 lower-right green calyx sepal fabric for the tucked distal 5-point crown
const BERRY_WHITE_UV=[.335,.185,.415,.335]
const SEPAL_UV=[.384,.884,.490,.990]

// Compile a dedicated 512x512 POT 2x2 photographic leaf atlas strictly from
// full-resolution 1024x1024 MIT macro scans (flush, salal, patina, notch).
async function compileHuckleberryAtlas(outFile){
  const W=512,cell=256
  const out=Buffer.alloc(W*W*4)

  const leafSpecs=[
    {src:'flush',grade:[1.02,1.22,.70],width:.385,basePow:.62,tipPow:.58,peakShift:.46,asym:.018,blush:0,notch:false,seed:107},
    {src:'salal',grade:[1.14,1.30,.64],width:.332,basePow:.68,tipPow:.64,peakShift:.48,asym:-.022,blush:.14,notch:false,seed:223},
    {src:'patina',grade:[.90,1.12,.68],width:.405,basePow:.56,tipPow:.52,peakShift:.43,asym:.016,blush:.06,notch:false,seed:331},
    {src:'notch',grade:[.96,1.16,.70],width:.368,basePow:.64,tipPow:.60,peakShift:.47,asym:-.020,blush:.08,notch:true,seed:449}
  ]

  for(let idx=0;idx<4;idx++){
    const cfg=leafSpecs[idx]
    const ox=(idx%2)*cell,oy=Math.floor(idx/2)*cell
    const {data,info:{width:sw,height:sh}}=await sharp(join(mitSources,cfg.src+'.png'))
      .ensureAlpha().raw().toBuffer({resolveWithObject:true})

    const rowBounds=[]
    let maxRowW=0
    for(let y=0;y<sh;y++){
      let l=sw,r=-1
      for(let x=0;x<sw;x++){
        if(data[(y*sw+x)*4+3]>127){if(x<l)l=x;r=x}
      }
      const w=r>=l?r-l+1:0
      rowBounds.push({l,r,w})
      if(w>maxRowW)maxRowW=w
    }
    let bladeTop=0,bladeBot=sh-1
    for(let y=0;y<sh;y++){if(rowBounds[y].w>maxRowW*.14){bladeTop=y;break}}
    for(let y=sh-1;y>=0;y--){if(rowBounds[y].w>maxRowW*.28){bladeBot=y;break}}

    const petBot=cell-14
    const bladeBaseY=cell-24
    const bladeTopY=18
    const bladeSpan=bladeBaseY-bladeTopY
    const cellBuf=Buffer.alloc(cell*cell*4)

    const samplePhoto=(fx,fy)=>{
      const cx=clamp(fx,1,sw-2),cy=clamp(fy,1,sh-2)
      const x0=Math.floor(cx),y0=Math.floor(cy),xf=cx-x0,yf=cy-y0
      const o00=(y0*sw+x0)*4,o10=(y0*sw+x0+1)*4
      const o01=((y0+1)*sw+x0)*4,o11=((y0+1)*sw+x0+1)*4
      const r=mix(mix(data[o00],data[o10],xf),mix(data[o01],data[o11],xf),yf)
      const g=mix(mix(data[o00+1],data[o10+1],xf),mix(data[o01+1],data[o11+1],xf),yf)
      const b=mix(mix(data[o00+2],data[o10+2],xf),mix(data[o01+2],data[o11+2],xf),yf)
      const step=4
      const xL=Math.max(1,x0-step),xR=Math.min(sw-2,x0+step)
      const yU=Math.max(1,y0-step),yD=Math.min(sh-2,y0+step)
      const avgG=.25*(data[(y0*sw+xL)*4+1]+data[(y0*sw+xR)*4+1]+data[(yU*sw+x0)*4+1]+data[(yD*sw+x0)*4+1])
      const crisp=(g-avgG)*.55
      return [r+crisp*.85,g+crisp,b+crisp*.65]
    }

    for(let y=0;y<cell;y++){
      if(y>=bladeBaseY-2&&y<=petBot){
        const pt=clamp((y-bladeBaseY)/(petBot-bladeBaseY),0,1)
        const pHalf=.011*(1+.12*pt)
        const srcY=mix(bladeBot,Math.min(sh-2,bladeBot+Math.round(sh*.05)),pt)
        const sb=rowBounds[Math.round(srcY)]
        const sCx=sb.w>0?(sb.l+sb.r)*.5:sw*.5
        for(let x=0;x<cell;x++){
          const dx=(x+.5)/cell-.5
          const edge=(pHalf-Math.abs(dx))*cell
          if(edge<-1.0)continue
          const a=byte(clamp((edge+1.0)/2.0)*255)
          const [pr,pg,pb]=samplePhoto(sCx+(dx/pHalf)*3,srcY)
          const shd=.86+.20*(1-Math.abs(dx)/pHalf)
          const o=(y*cell+x)*4
          cellBuf[o]=byte(mix(pr*cfg.grade[0],112,.35)*shd)
          cellBuf[o+1]=byte(mix(pg*cfg.grade[1],158,.35)*shd)
          cellBuf[o+2]=byte(mix(pb*cfg.grade[2],62,.35)*shd)
          cellBuf[o+3]=a
        }
      }

      if(y<bladeTopY-2||y>bladeBaseY+2)continue
      const t=clamp((bladeBaseY-y)/bladeSpan,0,1)

      const uT=t<cfg.peakShift
        ?Math.pow(clamp(t/cfg.peakShift,0,1),cfg.basePow)
        :Math.pow(clamp((1-t)/(1-cfg.peakShift),0,1),cfg.tipPow)
      const halfW=cfg.width*Math.sin(uT*Math.PI*.5)
      if(halfW<.0015)continue

      const waveL=1+cfg.asym*Math.sin(t*4.1+cfg.seed)+.012*(noise(t*7.5,cfg.seed,503)-.5)
      const waveR=1-cfg.asym*Math.sin(t*3.9+cfg.seed+1.7)+.012*(noise(t*7.5,cfg.seed+11,509)-.5)
      const midShift=.009*Math.sin(t*Math.PI*1.15+cfg.seed)

      const srcY=mix(bladeBot-sh*.04,bladeTop+sh*.10,Math.pow(t,.92))
      const sb=rowBounds[clamp(Math.round(srcY),bladeTop,bladeBot)]
      let leftSafe=sb.l+Math.round(sb.w*.10)
      let rightSafe=sb.r-Math.round(sb.w*.10)
      if(cfg.notch){
        const rightHalf=Math.max(16,(sb.r-sw*.5)*.82)
        const symHalf=Math.max(16,Math.min(rightSafe-sw*.5,sw*.5-leftSafe))
        leftSafe=Math.max(sb.l+8,Math.round(sw*.5-Math.min(symHalf,rightHalf*.90)))
        rightSafe=Math.min(sb.r-8,Math.round(sw*.5+rightHalf*.90))
      }
      const srcCenter=(leftSafe+rightSafe)*.5
      const cleanHalf=Math.max(16,(rightSafe-leftSafe)*.5)

      for(let x=0;x<cell;x++){
        const dx=(x+.5)/cell-.5-midShift
        let sideW=halfW*(dx<0?waveL:waveR)
        if(cfg.notch&&dx<0){
          const nt=(t-.55)/.070
          if(Math.abs(nt)<1)sideW-=halfW*.18*Math.pow(1-nt*nt,1.4)
        }
        const edgePx=(sideW-Math.abs(dx))*cell
        if(edgePx<-1.2)continue
        const alpha=byte(clamp((edgePx+1.2)/2.2)*255)
        if(alpha<4)continue

        const nx=clamp(dx/Math.max(1e-4,sideW),-1,1)
        const anx=Math.abs(nx)
        const fx=clamp(srcCenter+nx*cleanHalf,leftSafe,Math.max(leftSafe,rightSafe))
        let [r,g,b]=samplePhoto(fx,srcY)

        r*=cfg.grade[0];g*=cfg.grade[1];b*=cfg.grade[2]

        if(cfg.blush>0){
          const rim=ramp(.76,.99,anx)*ramp(.32,.92,t)*cfg.blush
          r=mix(r,174,rim*.40);g=mix(g,124,rim*.30);b=mix(b,64,rim*.34)
        }

        const shade=clamp(.92+.12*t+.03*anx-.05*anx*anx,.78,1.15)
        const d0=(y*cell+x)*4
        if(alpha>=cellBuf[d0+3]){
          cellBuf[d0]=byte(r*shade)
          cellBuf[d0+1]=byte(g*shade)
          cellBuf[d0+2]=byte(b*shade)
          cellBuf[d0+3]=alpha
        }
      }
    }

    const bled=bleed(cellBuf,cell,12)
    for(let y=0;y<cell;y++){
      bled.copy(out,((oy+y)*W+ox)*4,y*cell*4,(y+1)*cell*4)
    }
  }

  await rawImage(out,W,4).png().toFile(outFile)
  return {file:outFile,width:W,height:W}
}

export const atlasGroups={
  'huckleberry-leaves':{
    file:'huckleberry.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    traceGrid:2,
    sources:['salal','flush','patina','notch'],
    compile:dir=>compileHuckleberryAtlas(join(dir,'huckleberry.cutout.png'))
  }
}

export const spec={
  id:'huckleberry',label:'Red huckleberry',scientific:'Vaccinium parvifolium',biome:'temperate',
  archetype:'shrub',layer:'shrub',variants:[0,1,2],
  atlas:['huckleberry-leaves','pnw-forbs','pnw-bark'],foliageMat:'huckleberry',accentMat:'pnwforbs',woodMat:'pnwbark',
  barkStrip:3,leafSlot:0,accentSlot:5,
  ranges:[3.5,10,38],pitch:1.45,crownRadius:.52,stemRadius:.035,soilDepth:.16,
  niche:{dy:[.45,35],slope:[0,1.02],moisture:[.35,1],sun:[.08,.75],shade:[.22,1],trail:.62,affinity:'nurse-wood'},
  wind:{stem:.54,branch:.80,flutter:.88,gust:.82,touchRadius:.45},
  transmission:[.48,.82,.96,.36],roughness:{foliage:.72,wood:.78,accent:.18},
  forms:[
    {height:.90,reach:.78,canes:7,arch:.56,blossom:0,berry:.84,woodTint:[.54,.84,.28],airy:true},
    {height:1.28,reach:1.06,canes:8,arch:.62,blossom:0,berry:.88,woodTint:[.52,.82,.27],airy:true},
    {height:1.66,reach:1.22,canes:9,arch:.66,blossom:0,berry:.78,woodTint:[.50,.78,.26],airy:true}
  ],
  estMeshKiB:620
}

// ---------------------------------------------------------------------------
// Huckleberry-specific 3D botanical organ & concave 3-ring collar helpers
// ---------------------------------------------------------------------------

// Smooth parent-normal blending over a 3-ring concave trumpet bark collar
function blendCollarNormals(part,start,first,parent,radius,extraRings){
  const adjustments=[]
  const q=point(),n=point()
  let row=0,prior=part.uv[2*start+1]
  for(let i=start;i<part.count;i++){
    const v=part.uv[2*i+1]
    if(v!==prior){prior=v;if(++row>extraRings)break}
    q.fromArray(part.p,3*i)
    const plane=parent.plane(q)
    if(plane.signed>radius*2.6)continue
    n.fromArray(part.n,3*i)
    const facing=n.dot(plane.normal)
    const influence=ramp(-.92,.05,facing)*(1-ramp(-.25,2.6,plane.signed/radius))
    if(!influence)continue
    const rowFade=row===0?.98:row===1?.90:row===2?.65:.35
    const weight=influence*rowFade
    const pos=q.clone(),original=n.clone()
    n.lerp(plane.normal,weight).normalize()
    if(row>0){
      const flareOffset=radius*.22*influence*(1-ramp(.45,1.8,plane.distance/radius))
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

// Concave 3-ring collared branch builder: widest flared fillet right at the
// parent bark exit surface tapering smoothly down into the branch shaft, with
// 3-ring parent-normal blending so zero dark seam crease breaks the join!
function growCollaredBranch(barkTubeFn,part,path,radii,sides,strip,opt,join){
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
  // Start safely inside parent room; flare monotonically from the parent exit wall
  // (concave trumpet fillet: widest right where branch emerges, tapering smoothly out!)
  const indices=[0],radii0=[Math.min(room*.78,r0*.95)],accent=[0]
  if(report&&r0>room)report.oldOverhangs++
  const neck=Math.min(exit,room+1.95*r0,.68*distance)
  if(detail&&distance>r0*2.0){
    const collars=[
      [Math.max(r0*.42,.72*neck),.26],
      [neck+.50*r0,.20],
      [neck+1.85*r0,.07]
    ]
    for(const [d,bulge] of collars){
      if(d<indices.at(-1)*distance+r0*.35||d>distance-r0*.45)continue
      const t=d/distance
      indices.push(t)
      radii0.push(mix(r0,r1,t)*(1+bulge))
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
      return k===0?1:f*(1+bulge*(dir.y<0?.45:.28))
    }
  }
  barkTubeFn(part,points,allRadii,sides,strip,curve)
  if(extra)blendCollarNormals(part,start,first,parent,r0,extra)
  let inset=room
  for(let j=start;j<part.count&&part.uv[2*j+1]===part.uv[2*start+1];j++)
    inset=Math.min(inset,room-origin.distanceTo(point().fromArray(part.p,3*j)))
  if(report&&inset>0)report.smallestInset=Math.min(report.smallestInset??Infinity,inset)
  return support?socket(part,first,part.i.length):null
}

function axisFrame(axis){
  const a=axis.clone().normalize()
  const u=point().crossVectors(a,Math.abs(a.y)>.92?point(1,0,0):UP).normalize()
  const v=point().crossVectors(a,u).normalize()
  return {a,u,v}
}

function emitOvoid(surf,center,axis,rSide,rLong,segs,rings,uvRect,color,wind){
  const {a,u,v}=axisFrame(axis)
  const [u0,v0,u1,v1]=uvRect
  const topPt=plus(center,a,rLong),botPt=plus(center,a,-rLong)
  const topIdx=surf.vertex(topPt,a,mix(u0,u1,.5),v0,scale(color,1.08),wind)
  let prevStart=-1
  for(let j=1;j<rings;j++){
    const phi=(j/rings)*Math.PI
    const sp=Math.sin(phi),cp=Math.cos(phi)
    const ringStart=surf.count
    for(let i=0;i<=segs;i++){
      const th=(i/segs)*TAU,ct=Math.cos(th),st=Math.sin(th)
      const radial=u.clone().multiplyScalar(ct).addScaledVector(v,st)
      const q=center.clone().addScaledVector(radial,rSide*sp).addScaledVector(a,rLong*cp)
      const n=radial.clone().multiplyScalar(sp/Math.max(1e-4,rSide)).addScaledVector(a,cp/Math.max(1e-4,rLong)).normalize()
      const sh=.76+.30*(.5+.5*cp)
      surf.vertex(q,n,mix(u0,u1,i/segs),mix(v0,v1,j/rings),scale(color,sh),wind)
      if(i){
        const b=surf.count-1
        if(j===1)surf.i.push(topIdx,b-1,b)
        else{const p=prevStart+i;surf.quad(p-1,b-1,b,p)}
      }
    }
    prevStart=ringStart
  }
  const botIdx=surf.vertex(botPt,a.clone().negate(),mix(u0,u1,.5),v1,scale(color,.68),wind)
  for(let i=1;i<=segs;i++){
    const p=prevStart+i
    surf.i.push(p-1,botIdx,p)
  }
}

// Sculpt a single smooth, glossy, glowing translucent 3D ruby-red
// Vaccinium parvifolium berry:
//   - Recessed proximal stem dimple where the curved 3D pedicel seats cleanly
//   - Rich backlit jewel-ruby translucency (warm glowing coral-ruby lower belly
//     where sunlight refracts through the juicy interior!) + crisp glassy wet
//     specular highlight on the sunward upper shoulder + cool Fresnel rim sheen!
//   - Neatly tucked persistent 5-point 3D calyx crown nested in the distal dimple!
function sculptHuckleberry(surf,pedicelTip,hangDir,cfg={}){
  const {
    radius=.0096,wind=[0,0,0,0],lod=0,phase=0
  }=cfg
  const {a:down,u:right,v:fwd}=axisFrame(hangDir)
  const rSide=radius
  const rLong=radius*.94
  const center=plus(pedicelTip,down,rLong*.84)

  // 1. Small proximal pedicel collar nested inside the top stem dimple
  if(lod===0){
    emitOvoid(surf,plus(pedicelTip,down,rLong*.02),down,rSide*.20,rLong*.08,6,2,SEPAL_UV,[.82,.96,.62],wind)
  }

  // 2. Optically smooth glossy + glowing translucent ruby 3D globe
  const segs=lod===0?10:6
  const rings=lod===0?6:4
  const [bu0,bv0,bu1,bv1]=BERRY_WHITE_UV
  const sunHint=point(.62,.72,.48).normalize()
  // Tight wet glossy highlight + secondary cool sky glint
  const specDir=point(.48,.76,.44).normalize()
  const glintDir=point(-.52,.60,.60).normalize()
  // Opposite-sun backlit transmission axis (glowing ruby belly where light refracts out!)
  const transAxis=point(-.42,-.74,.52).normalize()

  const topPole=plus(center,down,-rLong*.76)
  const topIdx=surf.vertex(topPole,down.clone().negate(),mix(bu0,bu1,.5),bv0,[.52,.05,.08],wind)
  let prevStart=-1
  for(let j=1;j<rings;j++){
    const uRing=j/rings
    const phi=uRing*Math.PI
    const sp=Math.sin(phi),cp=Math.cos(phi)
    const topDimple=uRing<.22?1-.20*Math.pow(1-uRing/.22,1.5):1
    const botDimple=uRing>.84?1-.12*ramp(.84,1,uRing):1
    const ringStart=surf.count
    for(let i=0;i<=segs;i++){
      const th=(i/segs)*TAU+phase
      const ct=Math.cos(th),st=Math.sin(th)
      const lobe5=1+.010*Math.cos(th*5)*sp
      const radial=right.clone().multiplyScalar(ct).addScaledVector(fwd,st)
      const q=center.clone()
        .addScaledVector(radial,rSide*sp*lobe5)
        .addScaledVector(down,-rLong*cp*topDimple*botDimple)
      const n=radial.clone().multiplyScalar(sp/Math.max(1e-4,rSide))
        .addScaledVector(down,-cp/Math.max(1e-4,rLong)).normalize()

      // Deep jewel translucent ruby-crimson shading:
      //   - Rich garnet-ruby upper/side core (zero chalky salmon-pink!)
      //   - Luminous glowing pure ruby-scarlet backlit transmission through lower belly
      //     (eliminates dark opaque clay underside while staying true jewel ruby!)
      //   - Crisp wet glossy specular sheen on sunward upper shoulder + subtle rim glint!
      const nds=n.dot(sunHint)
      const ndh=clamp(n.dot(specDir))
      const ndg=clamp(n.dot(glintDir))
      const flesh=noise(ct*2.5+phase,st*2.5+uRing*3.2,811)-.5

      const wetSpec=Math.pow(ndh,34)*.62+Math.pow(ndh,9)*.12+Math.pow(ndg,20)*.18
      // Backlit jewel-ruby internal transmission: light enters the upper shoulder and
      // glows warmly out through the lower/shadow translucent belly so the berry
      // stays luminous translucent ruby even across the shadow terminator!
      const sssBelly=ramp(.22,.92,uRing)*(.62+.38*clamp(n.dot(transAxis)+.55))
      const shadowTerm=clamp(1-clamp(nds*1.35+.15))
      const coreDepth=Math.pow(clamp(nds*.5+.5),1.3)
      const rimGlow=Math.pow(clamp(1-Math.abs(n.y)),1.6)*.36

      const baseR=clamp(.64+.16*coreDepth+.40*sssBelly+.38*shadowTerm+rimGlow*.24+flesh*.04,.62,1)
      const baseG=clamp(.05+.05*coreDepth+.32*sssBelly+.18*shadowTerm+rimGlow*.14+flesh*.03,.05,.42)
      const baseB=clamp(.09+.05*coreDepth+.20*sssBelly+.14*shadowTerm+rimGlow*.14+flesh*.03,.08,.32)

      const colR=clamp(mix(baseR,1.0,clamp(wetSpec)),0,1)
      const colG=clamp(mix(baseG,.86,clamp(wetSpec)),0,1)
      const colB=clamp(mix(baseB,.90,clamp(wetSpec)),0,1)

      const texV=mix(bv0,bv1,uRing*.94)
      surf.vertex(q,n,mix(bu0,bu1,i/segs),texV,[colR,colG,colB],wind)
      if(i){
        const b=surf.count-1
        if(j===1)surf.i.push(topIdx,b,b-1)
        else{const p=prevStart+i;surf.quad(p-1,p,b,b-1)}
      }
    }
    prevStart=ringStart
  }
  const botPole=plus(center,down,rLong*.80)
  const botIdx=surf.vertex(botPole,down,mix(bu0,bu1,.5),bv1,[.64,.10,.13],wind)
  for(let i=1;i<=segs;i++){
    const p=prevStart+i
    surf.i.push(p-1,p,botIdx)
  }

  // 3. Delicate persistent 5-point 3D calyx crown nested neatly in the distal dimple!
  const crownCenter=plus(center,down,rLong*.84)
  emitOvoid(surf,crownCenter,down,rSide*.22,rLong*.06,lod===0?6:5,2,SEPAL_UV,[.52,.42,.34],wind)

  if(lod===0){
    const [su0,sv0,su1,sv1]=SEPAL_UV
    for(let k=0;k<5;k++){
      const az=phase+k*(TAU/5)
      const radDir=right.clone().multiplyScalar(Math.cos(az)).addScaledVector(fwd,Math.sin(az)).normalize()
      const side=point().crossVectors(down,radDir).normalize()
      const tLen=rSide*.27
      const tWid=rSide*.19
      const basePt=plus(crownCenter,radDir,rSide*.16).addScaledVector(down,-rLong*.02)
      const toothPt=(t,sx)=>{
        const hw=tWid*.5*Math.max(.08,1-t*.88)
        const outD=tLen*(.28*t-.18*t*t)
        const dropD=tLen*(.76*t+.12*t*t)
        return plus(basePt,radDir,outD).addScaledVector(down,dropD).addScaledVector(side,sx*hw)
      }
      for(let j=0;j<=2;j++){
        const t=j/2
        for(let i=0;i<=1;i++){
          const sx=(i-.5)*2
          const q=toothPt(t,sx)
          const n=radDir.clone().multiplyScalar(.72).addScaledVector(down,.69).normalize()
          const col=blend([.78,.94,.50],[.68,.42,.36],t)
          surf.vertex(q,n,mix(su0,su1,i),mix(sv1,sv0,t),col,wind)
          if(i&&j){
            const b=surf.count-1
            surf.quad(b-3,b-2,b,b-1)
          }
        }
      }
    }
  }
}

// Graceful 3D curved pedicel arching smoothly outward & sideways from twig underside
// into the recessed proximal stem dimple (with gentle 3D lateral sweep so curvature
// reads clearly from EVERY azimuth — never foreshortened into a rigid plumb-line rod!).
function emitArchedBerryPedicel(barkTubeFn,wood,p0,outDir,pedLen,strip,wind){
  const pts=[],rads=[]
  const segs=4
  const r0=.0011,r1=.00080
  const lat=point(-outDir.z,0,outDir.x)
  if(lat.lengthSq()<1e-5)lat.set(1,0,0)
  lat.normalize()
  for(let i=0;i<=segs;i++){
    const t=i/segs
    // Graceful botanical J-arch + subtle 3D lateral bow so curve is unmistakably visible from all angles!
    const outDist=pedLen*.92*Math.sin(t*Math.PI*.56)
    const latBow=pedLen*.32*Math.sin(t*Math.PI*.82)
    const dropDist=pedLen*(.04*t+1.04*t*t)
    pts.push(plus(p0,outDir,outDist).addScaledVector(lat,latBow).addScaledVector(UP,-dropDist))
    rads.push(mix(r0,r1,t))
  }
  barkTubeFn(wood,pts,rads,4,strip,{
    tile:.12,
    color:t=>blend([.56,.86,.28],[.66,.54,.30],t*.55),
    wind:()=>wind
  })
  return pts.at(-1)
}

function caneBarkColor(u,ageShift=1,woodyEnd=.28){
  const woody=[.64*ageShift,.48*ageShift,.34*ageShift]
  const olive=[.52*ageShift,.82*ageShift,.28*ageShift]
  const fresh=[.64*ageShift,.95*ageShift,.33*ageShift]
  const start=woodyEnd*.36
  if(u<woodyEnd)return blend(woody,olive,ramp(start,woodyEnd,u))
  return blend(olive,fresh,ramp(woodyEnd,.95,u))
}

function twigBarkColorFrom(parentCol,u,ageShift=1){
  const tip=[.68*ageShift,.98*ageShift,.35*ageShift]
  return blend(parentCol,tip,ramp(0,.85,u))
}

function samplePath(path,radii,u){
  const segs=path.length-1
  const fi=clamp(u)*segs
  const si=Math.min(segs-1,Math.floor(fi))
  const ff=fi-si
  return {
    p:path[si].clone().lerp(path[si+1],ff),
    rad:mix(radii[si],radii[si+1],ff),
    tang:path[si+1].clone().sub(path[si]).normalize()
  }
}

// Custom AAA Red Huckleberry (Vaccinium parvifolium) procedural generator.
export function grow(species,variant,lod=0,env=null,helpers){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const r=random('huckleberry-aaa',variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const leaves=model.part(species.foliageMat)
  const accent=species.accentMat&&lod<2?model.part(species.accentMat):null
  const leafForms=env?.leafForms?.length>=4?env.leafForms:helpers.defaultFourPanelForms()
  const activeForms=lod===0
    ?leafForms.map(f=>f.length>=7?[f[0],f[2],f[4],f[6]]:f)
    :lod===1
      ?leafForms.map(f=>f.length>=7?[f[0],f[3],f[6]]:f)
      :leafForms.map(f=>f.length>=7?[f[0],f[3],f[6]]:f)
  const subForms=lod===0
    ?leafForms.map(f=>f.length>=7?[f[0],f[3],f[6]]:f)
    :activeForms
  const caneLeafForms=lod===0
    ?leafForms.map(f=>f.length>=7?[f[0],f[3],f[6]]:f)
    :activeForms

  const {height:H,reach,canes,arch,berry=.84}=form
  const wProf=species.wind
  const strip=species.barkStrip??3
  const joints=junctionStats()
  const space=new LeafSpace()

  const primaryCount=lod===0?canes:lod===1?Math.max(4,Math.round(canes*.56)):Math.max(3,Math.round(canes*.40))
  const lowCaneCount=lod===0?(variant===0?4:5):lod===1?2:1
  const caneU=lod===0
    ?[0,.035,.075,.125,.185,.26,.35,.45,.56,.68,.80,.91,1]
    :lod===1
      ?[0,.08,.18,.34,.52,.70,.86,1]
      :[0,.16,.40,.66,.84,1]
  const lowU=lod===0
    ?[0,.04,.085,.14,.21,.30,.41,.53,.66,.80,.91,1]
    :lod===1
      ?[0,.10,.26,.48,.74,1]
      :[0,.32,.68,1]
  const caneSides=lod===0?7:lod===1?6:5
  const twigSides=lod===0?5:4
  const heightLeafBoost=mix(.98,1.16,clamp((H-.88)/.80))

  // =========================================================================
  // PASS 1: Build ALL woody canes, collared lateral twigs & Order-2 sub-twigs,
  // and register EVERY woody path in LeafSpace BEFORE sprouting a single leaf
  // so ZERO leaves pierce neighbouring canes or twigs!
  // =========================================================================
  const lowAzimuths=[]
  const pendingShoots=[]
  let sampleFork=null
  let sampleForkOrigin=null

  const totalCanes=primaryCount+lowCaneCount
  for(let c=0;c<totalCanes;c++){
    const isLow=c>=primaryCount
    const isLowInterior=isLow&&(c-primaryCount)<2
    const isInner=!isLow&&c<2
    const az=isLow
      ?(c-primaryCount)*(TAU/Math.max(1,lowCaneCount))+r(-.34,.34)+.38
      :isInner
        ?c*Math.PI+r(-.48,.48)+.35
        :(c-2)*(TAU/Math.max(1,primaryCount-2))+r(-.26,.26)
    if(isLow&&!isLowInterior)lowAzimuths.push(az)
    const cH=isLowInterior?H*r(.34,.54):isLow?H*r(.24,.46):isInner?H*r(.78,.98):H*r(.64,1.02)
    // Bring inner canes slightly closer to center so v1 has zero central V-gap!
    const cR=isLowInterior?reach*r(.28,.46):isLow?reach*r(.62,.92):isInner?reach*r(.14,.28):reach*r(.76,1.14)
    const dx=Math.cos(az),dz=Math.sin(az)
    const sideX=-dz,sideZ=dx
    const cPhase=r(.05,.95)
    const uTable=isLow?lowU:caneU

    // Non-overlapping crooked woody stool emergence: place each cane cleanly around
    // its radial sector (zero cane-to-cane clipping/interpenetration!), bury all root
    // feet uniformly below soil (y = -0.125), flare organically at soil level, and
    // splay crookedly outward & upward with staggered brown-to-green bark transitions.
    const rootOff=isInner?(.026+.010*(c%2)):isLowInterior?(.050+.010*(c%2)):isLow?(.084+.012*(c%3)):(.064+.014*(c%3))
    const bx=dx*rootOff,bz=dz*rootOff
    const crookScale=lod===0?1:.38
    // Keep all canes curving gently in a consistent radial-swirl + outward crooked splay
    // so adjacent canes NEVER cross or interpenetrate each other near the stool base!
    const crookSign=(c%2?1:-1)*r(.055,.092)*crookScale
    const lowBowSign=(c%2?1:-1)*r(.028,.052)*crookScale
    const basalOutKick=(isLow?r(.082,.124):isInner?r(.032,.054):r(.058,.098))*crookScale
    const rootDepth=lod===0?-.118:-.095
    const woodyEnd=.26+((c*37+variant*19)%17)*.011
    const caneR0=isLow?(.0058+.0015*H):(.0084+.0032*cH)
    const archFactor=isLow?.74:isInner?.49:(.54+arch*.24)
    const archPeak=Math.max(.45,Math.sin(Math.min(Math.PI*.5,Math.PI*archFactor)))
    const cPath=[],cRad=[]
    let drift=r(-.022,.022)
    for(let s=0;s<uTable.length;s++){
      const u=uTable[s]
      // Smooth low-peaking organic crooked elbow above soil level (zero crossing below y=0!)
      const aboveSoil=lod===0?ramp(.03,.14,u):1
      const lowKnee=Math.sin(u*Math.PI*2.3)*Math.exp(-u*3.6)*aboveSoil
      const smoothBump=Math.sin(u*Math.PI)*Math.exp(-u*2.0)*aboveSoil
      const out=cR*Math.pow(u,isLow?.80:.84)+basalOutKick*smoothBump
      const archArc=Math.sin(u*Math.PI*archFactor)/archPeak
      const rise=rootDepth*Math.pow(1-u,4)+cH*archArc
      const basalCrook=crookSign*(lod===0?lowKnee:smoothBump)+lowBowSign*Math.sin(u*TAU*1.2+c*.7)*Math.exp(-u*2.2)*aboveSoil
      drift+=r(-.010,.010)*(1-u*.35)
      const waveEnv=Math.sin(u*Math.PI)
      const gentleWave=u<.28||lod===2?0:(.016*cR*Math.sin(u*TAU*1.6+c*2.1)+drift*cR)*waveEnv
      const yWave=u<.28||lod===2?0:.008*cH*Math.sin(u*TAU*1.4+c)*waveEnv
      cPath.push(point(
        bx+dx*out+sideX*(basalCrook+gentleWave),
        rise+yWave,
        bz+dz*out+sideZ*(basalCrook+gentleWave)
      ))
      // Gentle root collar flare right at soil line (u ~ 0.08) tapering smoothly below
      const collarPeak=Math.exp(-Math.pow((u-.08)/.10,2))
      const buryTaper=lod===0?mix(.88,1,ramp(0,.07,u)):1
      const flare=(1+.32*collarPeak)*buryTaper
      // Taper cane tips cleanly down to ~0.00105m at LOD 0 so zero sheared thick tube tips appear!
      cRad.push(Math.max(lod===0?.00105:.0016,caneR0*Math.pow(1-u*(lod===0?.86:.78),.82)*flare))
    }
    for(let s=1;s<cPath.length;s++)space.path([cPath[s-1],cPath[s]],cRad[s-1]*1.5)

    const ageShift=r(.92,1.08)
    const caneSocket=growCollaredBranch(helpers.barkTube,wood,cPath,cRad,isLow?twigSides:caneSides,strip,{
      cap:true,aspect:1.7,
      flute:(t,dir,a)=>{
        if(lod===2)return 1
        const baseGnarl=.15*(1-ramp(0,.22,t))*Math.cos(a*4+c*1.4)
        const greenAngles=.08*ramp(.26,.48,t)*Math.cos(a*4+c*1.7)
        return 1+baseGnarl+greenAngles
      },
      color:u=>caneBarkColor(u,ageShift,woodyEnd),
      wind:(u,p)=>u<=.22||p.y<=.045?still:helpers.windTuple(wProf,u,u*.72,0,cPhase)
    },{support:lod<2,report:joints})

    // Order-1 collared lateral twigs (smoothly curved — zero sharp polygonal elbows!)
    const forks=isLow?(lod===0?3:lod===1?2:1):(lod===0?5:lod===1?3:2)
    for(let fk=0;fk<forks;fk++){
      const fu=mix(isLow?.40:.22,.86,fk/Math.max(1,forks-1))
      const {p:origin,rad:parentR,tang:parentTang}=samplePath(cPath,cRad,fu)
      const parentCol=caneBarkColor(fu,ageShift,woodyEnd)
      const sideSign=(fk+c)%2?1:-1
      const fAz=az+sideSign*(isLow?r(.32,.72):r(.46,1.05))
      const fLen=cR*(isLow?r(.36,.54):r(.42,.68))*(1-.20*fu)
      const fdx=Math.cos(fAz),fdz=Math.sin(fAz),fsx=-fdz,fsz=fdx

      const upParent=point(parentTang.x,Math.max(.32,parentTang.y),parentTang.z).normalize()
      const horizDir=point(fdx,.14,fdz).normalize()
      const emergeDir=upParent.clone().multiplyScalar(.74).addScaledVector(horizDir,.67).normalize()
      const fR0=Math.max(.0016,parentR*(lod===0?.44:.28))
      const fSegs=lod===0?7:lod===1?3:2
      const fPath=[],fRad=[]
      for(let s=0;s<=fSegs;s++){
        const u=s/fSegs
        if(s===0){
          fPath.push(origin.clone())
          fRad.push(fR0)
          continue
        }
        const zig=u<.18||lod===2?0:(.018*fLen*Math.sin(u*Math.PI*3.0+fk*1.7)*Math.sin(u*Math.PI))
        const shelfBlend=Math.pow(u,1.25)
        const shelfDir=point(fdx,Math.max(-.02,.10-.14*u),fdz).normalize()
        const stepVec=emergeDir.clone().lerp(shelfDir,shelfBlend).normalize()
        const q=plus(origin,stepVec,fLen*u).addScaledVector(point(fsx,0,fsz),zig)
        q.y=Math.max(.035,q.y)
        fPath.push(q)
        fRad.push(Math.max(.00095,fR0*Math.pow(1-u*.80,.82)))
      }
      for(let s=1;s<fPath.length;s++)space.path([fPath[s-1],fPath[s]],fRad[s-1]*1.5)

      const latSocket=growCollaredBranch(helpers.barkTube,wood,fPath,fRad,twigSides,strip,{
        cap:true,aspect:1.7,
        flute:(t,dir,a)=>lod===2?1:1+.08*ramp(.15,.35,t)*Math.cos(a*4+fk),
        color:u=>twigBarkColorFrom(parentCol,u,ageShift),
        wind:(u,p)=>p.y<=.065?still:helpers.windTuple(wProf,clamp(fu+u*(1-fu)),clamp(fu*.72+u*.24),0,cPhase)
      },{parent:lod<2?caneSocket:null,detail:lod===0,support:lod===0&&!isLow&&fLen>.24,report:lod<2?joints:null})

      if(!sampleFork&&!isLow&&c===2&&fk===2){
        const latDir=fPath[1].clone().sub(fPath[0]).normalize()
        let camDir=point().crossVectors(parentTang,latDir)
        if(camDir.lengthSq()<1e-4)camDir=point(-fdz,0,fdx)
        camDir.normalize()
        if(camDir.x*origin.x+camDir.z*origin.z<0)camDir.negate()
        const focusPt=plus(origin,latDir,parentR*2.0)
        sampleForkOrigin=origin.clone()
        sampleFork={
          name:'cane-fork',
          point:focusPt.toArray(),
          eye:plus(focusPt,camDir,.21).addScaledVector(UP,.022).toArray(),
          width:.20,fov:34,bareWood:true
        }
      }

      // Fine collared Order-2 zig-zag twiglets (4 smooth segments, zero sharp kinks!)
      if(lod===0&&latSocket&&fLen>.26&&fk<=2){
        const su=fk%2?.44:.62
        const {p:sOrig,rad:sParentR,tang:sPTang}=samplePath(fPath,fRad,su)
        const subParentCol=twigBarkColorFrom(parentCol,su,ageShift)
        const sAz=fAz+(fk%2?1:-1)*r(.52,.90)
        const sLen=fLen*r(.40,.56)
        const sdx=Math.cos(sAz),sdz=Math.sin(sAz),ssx=-sdz,ssz=sdx
        const sEmerge=sPTang.clone().multiplyScalar(.58).addScaledVector(point(sdx,.16,sdz).normalize(),.78).normalize()
        const sPath=[],sRad=[]
        const sR0=Math.min(sParentR*.46,Math.max(.0014,sParentR*.44))
        for(let ss=0;ss<=4;ss++){
          const su2=ss/4
          if(ss===0){sPath.push(sOrig.clone());sRad.push(sR0);continue}
          const szig=.012*sLen*Math.sin(su2*Math.PI*2.2+fk)*Math.sin(su2*Math.PI)
          const sDir=sEmerge.clone().lerp(point(sdx,.08,sdz).normalize(),su2).normalize()
          const sq=plus(sOrig,sDir,sLen*su2).addScaledVector(point(ssx,0,ssz),szig)
          sq.y=Math.max(.08,sq.y)
          sPath.push(sq)
          sRad.push(Math.max(.00090,sR0*Math.pow(1-su2*.64,.82)))
        }
        for(let s=1;s<sPath.length;s++)space.path([sPath[s-1],sPath[s]],sRad[s-1]*1.4)
        growCollaredBranch(helpers.barkTube,wood,sPath,sRad,5,strip,{
          cap:true,aspect:1.7,
          color:u=>twigBarkColorFrom(subParentCol,u,ageShift),
          wind:(u,p)=>p.y<=.03?still:helpers.windTuple(wProf,clamp(fu+su*(1-fu)),clamp(fu*.72+su*.22+u*.06),0,cPhase)
        },{parent:latSocket,detail:true,report:joints})
        pendingShoots.push({
          path:sPath,radii:sRad,phase:cPhase,hBase:clamp(fu+su*.3),nodes:4,
          cfg:{isSubTwig:true,isLow,allowBerries:true,leafScale:.98}
        })
      }

      pendingShoots.push({
        path:fPath,radii:fRad,phase:cPhase,hBase:fu,nodes:lod===0?8:lod===1?4:2,
        cfg:{isLateral:true,isLow,allowBerries:true,leafScale:isLow?.98:1.02,recordHero:!isLow&&c===2&&fk===2}
      })
    }

    // Keep entire lower woody stool zone (u < 0.44 on low canes, u < 0.68 on tall canes)
    // 100% free of bare petiole stubs in bareWood stool-base views!
    pendingShoots.push({
      path:cPath,radii:cRad,phase:cPhase,hBase:0,nodes:lod===0?(isLow?5:5):lod===1?3:2,
      cfg:{isLateral:false,isLow,allowBerries:!isLow,leafScale:isLow?1.12:1.06,uStartOverride:isLow?.44:.68}
    })
  }

  // =========================================================================
  // PASS 2: Populate photographic oval leaves on sturdy 3D green petioles +
  // underside-hanging glowing translucent 3D ruby berries (LeafSpace now knows
  // EVERY cane and twig across the entire shrub -> zero leaf-cane piercing!).
  // =========================================================================
  let sampleBerryLeaf=null
  let bestBerryLeafDist=0
  let sampleLeafPetiole=null
  let bestLeafScore=-1
  let sampleBerryCalyx=null
  let bestBerryCalyxDist=0
  let berryCount=0
  const maxBerries=lod===0?(variant===0?20:variant===1?26:30):(variant===0?9:11)

  const pickLeafSlot=(u,isFresh)=>{
    const s=r()
    if(isFresh&&s<.52)return 1
    if(u>.74&&s<.44)return 1
    return s<.14?3:s<.34?2:s<.54?1:0
  }

  for(const shoot of pendingShoots){
    const {path,radii,phase,hBase,nodes,cfg}=shoot
    const {
      isLateral=false,isSubTwig=false,isLow=false,
      allowBerries=true,leafScale=1,recordHero=false,uStartOverride=null
    }=cfg
    const baseLeafLen=(isSubTwig?.064:isLateral?.078:.082)*leafScale*heightLeafBoost
      *(lod===2?1.46:lod===1?1.22:1)
    const formsForShoot=isSubTwig?subForms:isLateral?activeForms:caneLeafForms
    const uStart=uStartOverride??(isLateral?.24:isSubTwig?.22:isLow?.20:.66)

    for(let n=0;n<nodes;n++){
      const isTerminal=n===nodes-1
      const u=nodes===1?.68:(isTerminal?1:mix(uStart,.90,n/Math.max(1,nodes-2)))
      const {p,rad:stemR,tang}=samplePath(path,radii,u)
      const side=point(-tang.z,0,tang.x)
      if(side.lengthSq()<1e-5)side.set(1,0,0)
      side.normalize()
      const hNorm=clamp(hBase+u*(1-hBase))
      const baseW=p.y<=.085?still:helpers.windTuple(wProf,hNorm,clamp(u*.72),0,phase)

      // Authentic botanical ALTERNATE 2-ranked Vaccinium parvifolium leaf arrangement
      // (single alternating petiole per node, never opposite pairs!)
      const sides=isTerminal?[0]:[(n%2)?1:-1]

      const nextU=n<nodes-2?mix(uStart,.91,(n+1)/Math.max(1,nodes-2)):.94
      const berryU=(u+nextU)*.5
      const nearFork=sampleForkOrigin&&p.distanceTo(sampleForkOrigin)<.24
      const canBear=accent&&allowBerries&&!nearFork&&!isTerminal&&n>=1&&n<=nodes-2&&p.y>.18&&berryCount<maxBerries
      const forceHero=recordHero&&!sampleBerryLeaf&&n===2
      const berryChance=berry*(isLateral?(lod===0?.34:.22):(lod===0?.18:.12))
      const willBear=canBear&&(forceHero||r()<berryChance)

      let lastLeafInfo=null
      for(const sgn of sides){
        const upLift=willBear?.32:(isLow?.24:mix(.18,.04,u)+r(-.08,.10))
        const leafDir=sgn===0
          ?tang.clone().multiplyScalar(.92).addScaledVector(UP,.12).normalize()
          :tang.clone().multiplyScalar(.52)
            .addScaledVector(side,sgn*.82)
            .addScaledVector(UP,upLift).normalize()
        const {along,across,normal}=helpers.sprayFrame(leafDir,UP)
        const rawSize=baseLeafLen*mix(1.14,.78,u)*r(.86,1.16)
        const placed=lod===0
          ?space.sprout(p,{dir:along,across,face:normal,size:rawSize,curl:-.10,width:.38})
          :{dir:along,across,face:normal,size:rawSize,reach:.16}

        // Sturdy visible 3D cylindrical green petiole (never hair-thin or detached!)
        const petLen=Math.max(stemR*1.9,placed.size*(lod===0?clamp(placed.reach,.15,.23):.16))
        const stalkRoot=isTerminal?plus(p,tang,-Math.min(.0035,stemR*1.2)):p
        const leafBase=plus(p,placed.dir,petLen)
        if(lod<2){
          const petR0=isTerminal?Math.max(.0011,stemR*.92):Math.max(.00155,stemR*.58)
          helpers.emitStalk(wood,stalkRoot,leafBase,petR0,.00105,strip,[.60,.89,.32],baseW,baseW)
        }

        const slot=pickLeafSlot(u,isTerminal||isSubTwig)
        const distOut=Math.hypot(p.x,p.z)/Math.max(.35,reach)
        const ao=mix(.82,1.08,clamp(hNorm*.56+distOut*.44))
        const tint=[ao*r(.94,1.06),ao*r(.98,1.08),ao*r(.86,.98)]
        emitTracedLeaf(
          leaves,formsForShoot[slot],lod<2?leafBase:p,
          placed.dir.clone().multiplyScalar(placed.size),
          placed.across.clone(),placed.face.clone(),
          tint,baseW,r(-.18,-.02),r(.06,.18),r(-.18,.18)
        )
        lastLeafInfo={
          node:p.clone(),leafBase:leafBase.clone(),dir:placed.dir.clone(),
          across:placed.across.clone(),face:placed.face.clone(),
          size:placed.size,twigTang:tang.clone()
        }
      }

      if(willBear){
        berryCount++
        const {p:bp,tang:btang}=samplePath(path,radii,berryU)
        const bSide=point(-btang.z,0,btang.x)
        if(bSide.lengthSq()<1e-5)bSide.set(1,0,0)
        bSide.normalize()
        const radialOut=point(bp.x,0,bp.z)
        if(radialOut.lengthSq()<1e-4)radialOut.copy(bSide)
        else radialOut.normalize()
        const outDir=bSide.clone().multiplyScalar(((n%2)?1:-1)*.78).addScaledVector(radialOut,.62).normalize()
        const pedLen=.028*r(.92,1.14)
        const bTop=emitArchedBerryPedicel(helpers.barkTube,wood,bp,outDir,pedLen,strip,baseW)
        const hangDir=point(outDir.x*.08,-.996,outDir.z*.08).normalize()
        const bRad=.0096*r(.92,1.10)
        sculptHuckleberry(accent,bTop,hangDir,{radius:bRad,wind:baseW,lod,phase:r(0,TAU)})

        const distFromAxis=Math.hypot(bp.x,bp.z)
        if(lod===0&&isLateral&&!isLow&&n>=2&&distFromAxis>bestBerryLeafDist&&lastLeafInfo){
          bestBerryLeafDist=distFromAxis
          const bCenter=plus(bTop,hangDir,bRad*.86)
          const focus=bCenter.clone().lerp(bp,.30)
          // View at an oblique angle perpendicular to outDir so the full curved 3D pedicel
          // arch reads unmistakably alongside the glowing ruby berry and photographic leaf!
          const pedPerp=point().crossVectors(UP,outDir).normalize()
          if(pedPerp.dot(radialOut)<0)pedPerp.negate()
          const sunOut=point(.48,-.16,.68).normalize()
          const viewDir=pedPerp.clone().multiplyScalar(.66).addScaledVector(sunOut,.64).normalize()
          sampleBerryLeaf={
            name:'berry-and-leaf',
            point:focus.toArray(),
            eye:plus(focus,viewDir,.104).toArray(),
            width:.102,fov:34
          }
        }
        if(lod===0&&isLateral&&!isLow&&n>=2&&u>.50&&distFromAxis>bestBerryCalyxDist){
          bestBerryCalyxDist=distFromAxis
          const bCenter=plus(bTop,hangDir,bRad*.96)
          const pedPerp=point().crossVectors(UP,outDir).normalize()
          if(pedPerp.dot(radialOut)<0)pedPerp.negate()
          // Pitch slightly UPWARD from below the ruby globe so BOTH the 5-point distal
          // calyx crown on the glowing underside AND the curved 3D pedicel above read clearly!
          const lowView=pedPerp.clone().multiplyScalar(.45)
            .addScaledVector(radialOut,.62)
            .addScaledVector(UP,-.62).normalize()
          sampleBerryCalyx={
            name:'berry-calyx',
            point:bCenter.toArray(),
            eye:plus(bCenter,lowView,.082).toArray(),
            width:.076,fov:32
          }
        }
      }

      // Match gold-salal.png bottom-right: crisp side/3-4 macro centered right on the
      // 3D petiole join (twig -> 3D cylindrical petiole -> photographic leaf blade base!)
      // on the outermost lateral leaf so open sky sits cleanly behind the petiole join!
      const leafRadial=Math.hypot(p.x,p.z)
      if(lod===0&&isLateral&&!isLow&&!isTerminal&&n===nodes-2&&leafRadial>bestLeafScore&&lastLeafInfo){
        bestLeafScore=leafRadial
        const radialOut=point(p.x,0,p.z).normalize()
        const petMid=lastLeafInfo.node.clone().lerp(lastLeafInfo.leafBase,.65)
        const focus=petMid.clone().lerp(plus(lastLeafInfo.leafBase,lastLeafInfo.dir,lastLeafInfo.size*.35),.42)
        const viewDir=lastLeafInfo.face.clone().multiplyScalar(.82)
          .addScaledVector(radialOut,.52)
          .addScaledVector(UP,.14).normalize()
        sampleLeafPetiole={
          name:'leaf-and-petiole',
          point:focus.toArray(),
          eye:plus(focus,viewDir,lastLeafInfo.size*1.45).toArray(),
          width:lastLeafInfo.size*1.30,fov:34
        }
      }
    }
  }

  let stoolAz=.78
  if(lowAzimuths.length){
    const sorted=[...lowAzimuths].map(a=>((a%TAU)+TAU)%TAU).sort((a,b)=>a-b)
    let bestGap=-1
    for(let i=0;i<sorted.length;i++){
      const a0=sorted[i],a1=i+1<sorted.length?sorted[i+1]:sorted[0]+TAU
      if(a1-a0>bestGap){bestGap=a1-a0;stoolAz=(a0+a1)*.5}
    }
  }
  // Unobstructed bareWood stool-base close-up framing the woody rootstock crown
  // cleanly from soil level (buried root tips anchor cleanly below the bottom frame
  // edge with zero floating flat-cut cylinder ends!) through the crooked woody splay.
  const stoolCam={
    name:'stool-base',
    point:[0,.105,0],
    eye:[Math.cos(stoolAz)*.52,.110,Math.sin(stoolAz)*.52],
    width:.36,fov:32,bareWood:true
  }
  const inspect=variant===0
    ?[
      ...(sampleFork?[sampleFork]:[]),
      ...(sampleBerryLeaf?[sampleBerryLeaf]:[]),
      stoolCam
    ]
    :[
      ...(sampleFork?[sampleFork]:[]),
      ...(sampleLeafPetiole?[sampleLeafPetiole]:[]),
      ...(sampleBerryCalyx?[sampleBerryCalyx]:sampleBerryLeaf?[sampleBerryLeaf]:[stoolCam])
    ]

  model.tags={
    species:species.id,archetype:'shrub',variant,lod,
    ...(lod<2&&joints.shoots?{junctions:joints}:{}),
    inspect,
    animation:{wind:wProf,touchRadius:wProf.touchRadius,height:H,reach}
  }
  return model
}
