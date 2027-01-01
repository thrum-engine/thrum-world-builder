// Three-leaf foamflower (Tiarella trifoliata) — AAA damp-shade woodland forb module.
// Photographic 2x2 deeply 3-lobed serrated leaf atlas derived strictly from MIT
// macro scans (maple, salal, flush, patina, notch) with natural bronze-purple
// central vein mottling; low grounded basal rhizome crown; smoothly arched 3D
// herbaceous petioles; slender upright 3D flower scapes with tiny cauline leaves;
// and airy frothy panicles/racemes of real 3D starry cream-white florets with
// exserted feathery stamens on branched 3D pedicels (zero flat X-cards).
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {Model} from '../mesh.mjs'
import {bladeReach,filament} from '../leaf-axis.mjs'
import {bleed,rawImage} from '../materials.mjs'
import {sources as mitSources} from '../files.mjs'
import {clamp,mix,ramp,point,plus,scale,blend,noise,random,UP,TAU,still} from '../math.mjs'

const byte=v=>clamp(Math.round(v),0,255)

// Opaque textured organ patches inside pnw-forbs.cutout.png (zero extra texture memory):
// - Slot 1 (trillium petal center): silky ivory-white petal fabric with fine veins
// - Slot 5 bottom-right upper: golden-amber pollen/anther fabric
// - Slot 5 bottom-right lower: pale-green calyx sepal fabric
const CREAM_PETAL_UV=[.340,.170,.410,.360]
const STAMEN_UV=[.388,.764,.486,.862]
const SEPAL_UV=[.388,.888,.486,.986]

// Compose a genuine 512x512 (2x2 of 256x256) photographic 3-lobed Tiarella trifoliata
// leaf atlas directly from MIT macro leaf scans (maple.png for real palmate venation
// & doubly-serrated lobed margins + salal/flush/patina/notch for 4 natural age/health
// cuticle stages) with characteristic dark bronze-purple central vein blotching.
// Zero painted petiole stub (real 3D petioles connect directly into the cordate hub).
async function compileFoamflowerAtlas(outFile){
  const cell=256,W=cell*2
  const out=Buffer.alloc(W*W*4)

  const mapleRaw=await sharp(join(mitSources,'maple.png'))
    .resize(512,512,{fit:'contain',background:{r:0,g:0,b:0,alpha:0}})
    .ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const mData=mapleRaw.data,mW=512

  const stageNames=['salal','flush','patina','notch']
  const stageData=await Promise.all(stageNames.map(async name=>{
    const r=await sharp(join(mitSources,name+'.png'))
      .resize(256,256,{fit:'contain',background:{r:0,g:0,b:0,alpha:0}})
      .ensureAlpha().raw().toBuffer({resolveWithObject:true})
    return r.data
  }))

  const sampleMaple=(u,v)=>{
    const fx=clamp(u,0,.999)*(mW-1),fy=clamp(v,0,.999)*(mW-1)
    const x0=Math.floor(fx),y0=Math.floor(fy)
    const x1=Math.min(mW-1,x0+1),y1=Math.min(mW-1,y0+1)
    const tx=fx-x0,ty=fy-y0
    const res=[0,0,0,0]
    for(let c=0;c<4;c++){
      const a=mData[(y0*mW+x0)*4+c],b=mData[(y0*mW+x1)*4+c]
      const d=mData[(y1*mW+x0)*4+c],e=mData[(y1*mW+x1)*4+c]
      res[c]=mix(mix(a,b,tx),mix(d,e,tx),ty)
    }
    return res
  }

  // Sample strictly inside the opaque central lamina of salal/flush/patina/notch
  // (u in [0.30, 0.70], v in [0.28, 0.72]) so zero oval boundary seam can appear!
  const sampleStageInterior=(buf,u,v)=>{
    const su=.30+clamp(u,0,1)*.40
    const sv=.28+clamp(v,0,1)*.44
    const fx=su*255,fy=sv*255
    const x0=Math.floor(fx),y0=Math.floor(fy)
    const x1=Math.min(255,x0+1),y1=Math.min(255,y0+1)
    const tx=fx-x0,ty=fy-y0
    const res=[0,0,0]
    for(let c=0;c<3;c++){
      const a=buf[(y0*256+x0)*4+c],b=buf[(y0*256+x1)*4+c]
      const d=buf[(y1*256+x0)*4+c],e=buf[(y1*256+x1)*4+c]
      res[c]=mix(mix(a,b,tx),mix(d,e,tx),ty)
    }
    return res
  }

  // Per-quadrant natural botanical grading & anthocyanin blotch intensity:
  // 0: mature deep forest-emerald with rich dark bronze-purple vein blotch
  // 1: fresh young spring flush (brighter moss-green, softer russet center)
  // 2: aged woodland patina (deeper olive-bronze, bold mahogany vein blotch + patina flecks)
  // 3: slightly asymmetric varied mature leaf with subtle organic edge nibble
  const stages=[
    {grade:[.86,1.14,.76],blotch:.68,blotchRgb:[68,28,38],scaleX:.92,scaleY:.88,skew:0.00,cuticle:.32,nibble:false},
    {grade:[.98,1.24,.66],blotch:.34,blotchRgb:[96,52,38],scaleX:.86,scaleY:.92,skew:0.02,cuticle:.28,nibble:false},
    {grade:[.94,1.02,.68],blotch:.78,blotchRgb:[62,24,34],scaleX:.94,scaleY:.86,skew:-.03,cuticle:.38,nibble:false},
    {grade:[.88,1.10,.74],blotch:.62,blotchRgb:[72,30,40],scaleX:.90,scaleY:.89,skew:0.03,cuticle:.34,nibble:true}
  ]

  // Maple palmate hub sits at (0.50, 0.658) in maple.png.
  // Its real top lobe is at theta=0, deep cleft sinuses at +-26 deg,
  // and large upper-lateral serrated lobes at +-48 deg.
  const srcHubX=.50,srcHubY=.658
  const dstHubX=.50,dstHubY=.745

  for(let idx=0;idx<4;idx++){
    const ox=(idx%2)*cell,oy=Math.floor(idx/2)*cell
    const st=stages[idx],sBuf=stageData[idx]
    const cellBuf=Buffer.alloc(cell*cell*4)

    for(let py=0;py<cell;py++){
      const v=(py+.5)/cell
      for(let px=0;px<cell;px++){
        const u=(px+.5)/cell
        const d0=(py*cell+px)*4

        // Leave clean 6px margin inside cell borders so tips never clip
        if(u<.025||u>.975||v<.025||v>.975)continue

        // Polar coordinates around cordate palmate hub (theta=0 straight up toward central lobe apex)
        const dx=(u-dstHubX)/st.scaleX+st.skew*(dstHubY-v)
        const dy=(dstHubY-v)/st.scaleY
        const rad=Math.hypot(dx,dy)
        const theta=Math.atan2(dx,dy) // 0=central lobe, +-PI/2=lateral lobes, +-PI=basal notch
        const absTh=Math.abs(theta)

        if(rad>.64)continue

        // Sculpt a crisp, rounded heart-shaped (cordate) basal sinus at the bottom of the lateral lobes:
        // Below |theta| ~ 1.98 rad (~113 deg), the basal auricle rounds smoothly inward toward the hub
        // with natural micro-serration (crisp 1.5px anti-aliased edge, ZERO fuzzy straight fade!).
        const toothWob=.012*noise(u*48+idx*7,v*48+idx*11,313)
        let auricleMask=1
        if(absTh>1.76){
          const maxBaseR=.44*Math.pow(clamp(1-(absTh-1.76)/(Math.PI-1.76)),.56)+toothWob
          const edgePx=(maxBaseR-rad)*cell
          if(edgePx<-1.2)continue
          auricleMask=clamp((edgePx+1.2)/2.2)
        }

        // Map deeply 3-lobed Tiarella polar angle directly into maple.png's real 3 upper palmate lobes!
        // Deepen the two primary sinuses at |theta| ~ 0.80 rad (46 deg) so the 3-lobed silhouette
        // reads unmistakably as Tiarella trifoliata (central lobe + two broad spreading lateral lobes).
        const thetaSrc=theta*.56
        const cleftPinch=1-.34*Math.exp(-(((absTh-.80)/.17)**2))
        const lateralBoost=1+.06*Math.exp(-(((absTh-1.46)/.38)**2))
        const rSrc=rad*1.04/(cleftPinch*lateralBoost)

        const su=srcHubX+Math.sin(thetaSrc)*rSrc
        const sv=srcHubY-Math.cos(thetaSrc)*rSrc
        if(su<.01||su>.99||sv<.01||sv>.99)continue

        const [mr,mg,mb,ma]=sampleMaple(su,sv)
        if(ma<24)continue

        let alpha=ma*auricleMask
        // On stage 3, add a subtle, crisp organic insect nibble right into the outer serrated margin
        if(st.nibble){
          const nd=Math.hypot((u-.07)/.058,(v-.54)/.036)+.16*(noise(u*60,v*60,617)-.5)
          if(nd<1.0){
            const edgePx=(nd-.92)*14
            if(edgePx<0)continue
            alpha*=clamp(edgePx)
          }
        }
        if(alpha<24)continue

        // Blend photographic cuticle detail from salal/flush/patina/notch interior (seamless, zero border)
        const [sr,sg,sb]=sampleStageInterior(sBuf,u,v)
        let cr=mix(mr,sr,st.cuticle)*st.grade[0]
        let cg=mix(mg,sg,st.cuticle)*st.grade[1]
        let cb=mix(mb,sb,st.cuticle)*st.grade[2]

        // Signature Tiarella trifoliata dark bronze-purple / maroon central vein blotch!
        // Radiates cleanly along the 3 palmate primary veins (0 deg and +-78 deg) with
        // organic feathered venation edges and preserved bright primary vein lines.
        const v0=Math.exp(-((absTh/.28)**2))
        const vL=Math.exp(-(((absTh-1.38)/.32)**2))
        const veinGuide=Math.max(v0,vL*.94)
        const blotchNoise=noise(u*13+idx*5.1,v*13+idx*3.7,419)*.32+noise(u*30,v*30,811)*.18
        const rNorm=rad/.46
        const reach=.26+.34*veinGuide+.16*blotchNoise
        const blotchMask=clamp((1-ramp(reach*.42,reach*1.06,rNorm))*ramp(.01,.09,rNorm+.03))
        const lum=(mr*.3+mg*.58+mb*.12)/255
        const veinKeep=ramp(.48,.68,lum)*.46
        const bAmt=clamp(blotchMask*st.blotch*(1-veinKeep))
        cr=mix(cr,st.blotchRgb[0],bAmt)
        cg=mix(cg,st.blotchRgb[1],bAmt)
        cb=mix(cb,st.blotchRgb[2],bAmt)

        // Subtle natural bronze-aged patina blush near margins on stage 2
        if(idx===2){
          const rim=ramp(.32,.48,rad)*(.45+.55*noise(u*15,v*15,523))
          cr=mix(cr,118,rim*.24);cg=mix(cg,82,rim*.20);cb=mix(cb,44,rim*.24)
        }

        // Keep tiny solid green-bronze palmate hub right at (dstHubX, dstHubY) so zero pinhole exists
        cellBuf[d0]=byte(cr);cellBuf[d0+1]=byte(cg);cellBuf[d0+2]=byte(cb);cellBuf[d0+3]=byte(clamp(alpha,0,255))
      }
    }

    // Fill exact 4px hub center cleanly so petiole insertion has solid photographic tissue
    const hx=Math.round(dstHubX*cell),hy=Math.round(dstHubY*cell)
    for(let dy=-4;dy<=4;dy++)for(let dx=-4;dx<=4;dx++){
      if(dx*dx+dy*dy>18)continue
      const o=((hy+dy)*cell+(hx+dx))*4
      if(cellBuf[o+3]<220){
        cellBuf[o]=byte(78);cellBuf[o+1]=byte(88);cellBuf[o+2]=byte(46);cellBuf[o+3]=255
      }
    }

    const bled=bleed(cellBuf,cell,10)
    for(let y=0;y<cell;y++){
      bled.copy(out,((oy+y)*W+ox)*4,y*cell*4,(y+1)*cell*4)
    }
  }

  await rawImage(out,W,4).png().toFile(outFile)
  return {file:outFile,width:W,height:W}
}

export const atlasGroups={
  'foamflower-leaves':{
    file:'foamflower.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    traceGrid:2,
    sources:['maple','salal','flush','patina','notch'],
    compile:dir=>compileFoamflowerAtlas(join(dir,'foamflower.cutout.png'))
  }
}

export const spec={
  id:'foamflower',label:'Three-leaf foamflower',scientific:'Tiarella trifoliata',biome:'temperate',
  archetype:'forb',layer:'ground',generators:['leaf-axis'],variants:[0,1],
  atlas:['foamflower-leaves','pnw-forbs','pnw-bark'],
  foliageMat:'foamflower',accentMat:'pnwforbs',woodMat:'pnwbark',
  barkStrip:3,leafSlot:0,flowerSlot:4,
  ranges:[2.1,5.6,13.5],pitch:.58,crownRadius:.19,stemRadius:.008,soilDepth:.12,
  niche:{dy:[.22,18],slope:[0,.92],moisture:[.52,1],sun:[.04,.60],shade:[.30,1],trail:.20,affinity:'damp-shade'},
  wind:{stem:.42,branch:.62,flutter:.82,gust:.70,touchRadius:.20},
  transmission:[.40,.76,.92,.40],roughness:{foliage:.76,accent:.68,wood:.84},
  forms:[
    {style:'foamflower',height:.31,spread:.25,leaves:13,spikes:3},
    {style:'foamflower',height:.40,spread:.31,leaves:17,spikes:4}
  ],
  estMeshKiB:620,libraryMeshKiB:900
}

// ---------------------------------------------------------------------------
// Foamflower-specific 3D organ & blade builders (isolated inside foamflower.mjs)
// ---------------------------------------------------------------------------

function axisFrame(axis){
  const a=axis.clone().normalize()
  const u=point().crossVectors(a,Math.abs(a.y)>.92?point(1,0,0):UP).normalize()
  const v=point().crossVectors(a,u).normalize()
  return {a,u,v}
}

// Compact closed 3D solid ovoid for calyx cups, unopened buds, and anther tips.
function emitSmallOvoid(surf,center,axis,rSide,rLong,segs,rings,uvRect,color,wind){
  const {a,u,v}=axisFrame(axis)
  const [u0,v0,u1,v1]=uvRect
  const topPt=plus(center,a,rLong),botPt=plus(center,a,-rLong)
  const topIdx=surf.vertex(topPt,a,mix(u0,u1,.5),v0,scale(color,1.12),wind)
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

// Slender tapered 3D stamen filament connecting floral receptacle to anther tip.
function emitStamenFilament(surf,from,to,r0,r1,uvRect,color,wind){
  const axis=to.clone().sub(from)
  if(axis.lengthSq()<1e-10)return
  const {u,v}=axisFrame(axis)
  const [u0,v0,u1,v1]=uvRect
  const sides=3
  const base=surf.count
  for(let j=0;j<=1;j++){
    const pt=j?to:from,r=j?r1:r0
    for(let i=0;i<=sides;i++){
      const th=(i/sides)*TAU
      const dir=u.clone().multiplyScalar(Math.cos(th)).addScaledVector(v,Math.sin(th))
      surf.vertex(plus(pt,dir,r),dir,mix(u0,u1,i/sides),mix(v1,v0,j),scale(color,j?1.08:.82),wind)
    }
  }
  const stride=sides+1
  for(let i=0;i<sides;i++)surf.quad(base+i,base+i+1,base+stride+i+1,base+stride+i)
}

// Sculpt a genuine 3D starry cream-white Tiarella trifoliata floret:
//   - Small 3D bell-shaped pale-green calyx tube & 5 calyx lobes
//   - 5 narrow, delicate, luminous starry 3D cream-white petals
//   - 6 slender exserted 3D filaments + golden-amber anthers (feathery "foam" sparkle!)
//   - Clean monotonic LOD 0 -> LOD 1 -> LOD 2 simplification (zero X-cards at any LOD!)
function sculptStarryFloret(surf,origin,axisDir,cfg={}){
  const {
    radius=.0105,wind=still,lod=0,detail=false,phase=0,
    petalTint=[1.08,1.06,1.00],clawTint=[.96,.95,.86],
    calyxTint=[.88,1.06,.78],stamenTint=[1.08,.96,.68]
  }=cfg
  const {a:up,u:right,v:fwd}=axisFrame(axisDir)
  // Embed calyx base slightly into pedicel tip so zero floating gap can appear
  const cupBase=plus(origin,up,-radius*.10)
  const throat=plus(origin,up,radius*.20)

  if(lod){
    // Retain every star at its own node. With subpixel stamens a single
    // folded ray carries each petal and its warm central colour.
    const [u0,v0,u1,v1]=CREAM_PETAL_UV
    const base=surf.vertex(origin,up,mix(u0,u1,.5),v1,clawTint,wind)
    for(let i=0;i<5;i++){
      const a=phase+i*TAU/5
      const dir=plus(right.clone().multiplyScalar(Math.cos(a)),fwd,Math.sin(a))
      const side=point().crossVectors(up,dir)
      const edge=plus(throat,dir,radius*.98).addScaledVector(up,radius*.13)
      const n=plus(up,dir,-.22).normalize()
      const j=surf.vertex(plus(edge,side,-.17*radius),n,u0,v0,petalTint,wind)
      surf.vertex(plus(edge,side,.17*radius),n,u1,v0,petalTint,wind)
      surf.i.push(base,j,j+1)
    }
    return
  }

  // 1. Small 3D bell-shaped calyx receptacle cup
  emitSmallOvoid(surf,plus(cupBase,up,radius*.14),up,radius*.19,radius*.18,lod===0?4:3,2,SEPAL_UV,calyxTint,wind)

  // 2. Five delicate pale-green calyx lobes cradling behind the starry petals (LOD 0)
  if(lod===0){
    for(let s=0;s<5;s++){
      const az=phase+(s+.5)*(TAU/5)
      const radDir=right.clone().multiplyScalar(Math.cos(az)).addScaledVector(fwd,Math.sin(az)).normalize()
      const side=point().crossVectors(up,radDir).normalize()
      const sLen=radius*.42,sWid=radius*.16
      const anchor=plus(throat,radDir,radius*.09).addScaledVector(up,-radius*.05)
      const tip=plus(anchor,radDir,sLen).addScaledVector(up,sLen*.14)
      const n=up.clone().multiplyScalar(.82).addScaledVector(radDir,.57).normalize()
      const i0=surf.vertex(plus(anchor,side,-sWid*.5),n,SEPAL_UV[0],SEPAL_UV[3],scale(calyxTint,.88),wind)
      const i1=surf.vertex(plus(anchor,side,sWid*.5),n,SEPAL_UV[2],SEPAL_UV[3],scale(calyxTint,.88),wind)
      const i2=surf.vertex(tip,n,mix(SEPAL_UV[0],SEPAL_UV[2],.5),SEPAL_UV[1],scale(calyxTint,1.08),wind)
      surf.i.push(i0,i2,i1)
    }
  }

  // 3. Five luminous, slender, gracefully arching starry 3D cream-white petals!
  const pLen=radius*1.08
  const pWid=radius*.29
  for(let p=0;p<5;p++){
    const az=phase+p*(TAU/5)
    const radDir=right.clone().multiplyScalar(Math.cos(az)).addScaledVector(fwd,Math.sin(az)).normalize()
    const side=point().crossVectors(up,radDir).normalize()
    const anchor=plus(throat,radDir,radius*.06).addScaledVector(up,p*.00006)

    const rows=detail?3:2
    const cols=1
    const posAt=(t,sx)=>{
      const env=t>=.999?0:Math.max(.20,Math.sin(Math.pow(t,.70)*Math.PI))
      const hw=pWid*.5*env
      const out=pLen*t
      const arch=pLen*(.26*Math.sin(t*Math.PI*.82)-.12*t*t)
      const cup=pWid*.12*sx*sx*Math.sin(t*Math.PI)
      return plus(anchor,radDir,out).addScaledVector(side,sx*hw).addScaledVector(up,arch+cup)
    }

    const ringStarts=[]
    for(let j=0;j<rows;j++){
      const t=j/rows
      const col=blend(clawTint,petalTint,ramp(.04,.58,t))
      ringStarts.push(surf.count)
      for(let i=0;i<=cols;i++){
        const u=i/cols,sx=(u-.5)*2
        const q=posAt(t,sx)
        const dt=posAt(Math.min(.98,t+.02),sx).sub(posAt(Math.max(0,t-.02),sx))
        const ds=posAt(t,Math.min(1,sx+.05)).sub(posAt(t,Math.max(-1,sx-.05)))
        const n=point().crossVectors(dt,ds).normalize()
        if(n.dot(up)<.2)n.addScaledVector(up,.5).normalize()
        surf.vertex(q,n,mix(CREAM_PETAL_UV[0],CREAM_PETAL_UV[2],u),mix(CREAM_PETAL_UV[3],CREAM_PETAL_UV[1],t),
          scale(col,.92+.14*t-.03*sx*sx),wind)
        if(i&&j){
          const b=surf.count-1
          const stride=cols+1
          surf.quad(b-stride-1,b-1,b,b-stride)
        }
      }
    }
    const tipPt=posAt(1,0)
    const tipN=up.clone().multiplyScalar(.88).addScaledVector(radDir,.48).normalize()
    const tipIdx=surf.vertex(tipPt,tipN,mix(CREAM_PETAL_UV[0],CREAM_PETAL_UV[2],.5),CREAM_PETAL_UV[1],scale(petalTint,1.06),wind)
    const lastRing=ringStarts[rows-1]
    for(let i=0;i<cols;i++){
      surf.i.push(lastRing+i,tipIdx,lastRing+i+1)
    }
  }

  // 4. Exserted delicate 3D stamens + tiny golden-cream anthers (feathery foamflower sparkle!)
  const corePos=plus(throat,up,radius*.07)
  emitSmallOvoid(surf,corePos,up,radius*.12,radius*.10,lod===0?4:3,2,STAMEN_UV,scale(stamenTint,.94),wind)
  if(detail){
    const stamenCount=10
    for(let k=0;k<stamenCount;k++){
      const a=phase+k*(TAU/stamenCount)+.31
      const spread=k%2?.56:.34
      const fBase=plus(corePos,right,Math.cos(a)*radius*.07).addScaledVector(fwd,Math.sin(a)*radius*.07)
      const fDir=right.clone().multiplyScalar(Math.cos(a)*spread)
        .addScaledVector(fwd,Math.sin(a)*spread)
        .addScaledVector(up,.94).normalize()
      const fLen=radius*(k%2?.88:.72)
      const tip=plus(fBase,fDir,fLen)
      emitStamenFilament(surf,fBase,tip,radius*.032,radius*.022,CREAM_PETAL_UV,scale(petalTint,1.02),wind)
      emitSmallOvoid(surf,tip,fDir,radius*.060,radius*.070,3,2,STAMEN_UV,scale(stamenTint,1.14),wind)
    }
  }
}

// Emit a sculpted, smoothly curved 3D 3-lobed Tiarella leaf blade mapped cleanly
// to one quadrant of the 2x2 photographic foamflower.cutout.png atlas.
// origin sits AT the exact cordate palmate hub (dstHubY = 0.745 in cell coords!)
// so the 3D petiole visibly flows straight into the radiating palmate veins with ZERO gap!
function emitFoamflowerBlade(surf,cellIdx,origin,dir,across,face,length,width,tint,windFn,cfg={}){
  const {curl=-.18,cup=.10,lobeDroop=.10,twist=0,lod=0,flip=1}=cfg
  const rows=lod===0?4:lod===1?3:2
  const cols=lod===0?4:lod===1?2:1
  const ox=(cellIdx%2)*.5,oy=Math.floor(cellIdx/2)*.5
  const uMin=ox+.01,uMax=ox+.49
  const vBase=oy+.49,vTip=oy+.01
  // In compileFoamflowerAtlas, dstHubY = 0.745 in cell-local [0..1] -> oy + 0.745*0.5 = oy + 0.3725
  const hubT=(.49-.3725)/(.49-.01) // ~0.2448

  const posAt=(t,sx)=>{
    const alongT=t-hubT
    const cRoll=twist*alongT
    const ac=across.clone().applyAxisAngle(dir,cRoll)
    const nm=face.clone().applyAxisAngle(dir,cRoll)
    const mid=plus(origin,dir,alongT*length).addScaledVector(nm,length*curl*alongT*Math.abs(alongT))
    const absX=Math.abs(sx)
    const cupLift=width*cup*absX*(1-.45*absX)*Math.sin(clamp(t)*Math.PI)
    const outerDroop=-width*lobeDroop*Math.pow(absX,2.2)*Math.sin(clamp(t)*Math.PI)
    return plus(mid,ac,sx*width*.5*flip).addScaledVector(nm,cupLift+outerDroop)
  }

  for(let j=0;j<=rows;j++){
    const t=j/rows
    for(let i=0;i<=cols;i++){
      const uFrac=i/cols,sx=(uFrac-.5)*2
      const q=posAt(t,sx)
      const dt=posAt(Math.min(1,t+.02),sx).sub(posAt(Math.max(0,t-.02),sx))
      const ds=posAt(t,Math.min(1,sx+.04)).sub(posAt(t,Math.max(-1,sx-.04)))
      const n=point().crossVectors(ds,dt).normalize()
      if(flip<0)n.negate()
      if(n.dot(face)<.15)n.addScaledVector(face,.5).normalize()
      const sh=(.84+.22*t)*(1-.05*sx*sx)
      const uCoord=mix(uMin,uMax,uFrac)
      const vCoord=mix(vBase,vTip,t)
      surf.vertex(q,n,uCoord,vCoord,scale(tint,sh),q.y<=.001?still:windFn(clamp((t-hubT)/(1-hubT)),sx))
      if(i&&j){
        const b=surf.count-1
        const stride=cols+1
        if(flip>0)surf.quad(b-stride-1,b-stride,b,b-1)
        else surf.quad(b-stride-1,b-1,b,b-stride)
      }
    }
  }
}

function emitCurvedStalk(wood,pts,r0,r1,sides,strip,colorFn,windFn,barkTube){
  const n=pts.length-1
  const rads=pts.map((_,i)=>mix(r0,r1,i/n))
  barkTube(wood,pts,rads,sides,strip,{
    tile:.12,color:colorFn,wind:windFn
  })
}

// ---------------------------------------------------------------------------
// Custom AAA Three-leaf foamflower generator
// ---------------------------------------------------------------------------
export function grow(species,variant,lod=0,env=null,helpers){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const {barkTube,sprayFrame,windTuple}=helpers
  const r=random('foamflower-aaa',variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const foliage=model.part(species.foliageMat)
  const accent=model.part(species.accentMat)
  const strip=species.barkStrip??3
  const wProf=species.wind
  const H=form.height,S=form.spread

  const petioleGreen=[.44,.58,.26]
  const petioleBase=[.48,.42,.24]
  const scapeBase=[.44,.58,.26]
  const scapeUpper=[.58,.70,.38]
  const crownBark=[.26,.22,.14]

  // 1. Low, compact, grounded horizontal-creeping rhizome crown nestled into the duff!
  //    Smooth organic rootstock (y: -0.010 .. +0.006) with 4 low spreading root knuckles.
  barkTube(wood,
    [point(0,-.010,0),point(.002,-.005,.001),point(.001,0,.001),point(0,.006,0)],
    [.0095,.0115,.0105,.0065],lod===0?9:5,strip,{
      cap:true,tile:.09,
      flute:(_,__,a)=>1+.08*Math.cos(a*3+.7)+.04*Math.sin(a*5),
      color:t=>scale(crownBark,.82+.30*t),
      wind:()=>still
    })
  if(lod<2){
    for(let k=0;k<4;k++){
      const ka=k*(TAU/4)+r(-.35,.35)
      const kx=Math.cos(ka)*.020,kz=Math.sin(ka)*.020
      barkTube(wood,
        [point(0,-.006,0),point(kx*.52,-.003,kz*.52),point(kx,.0005,kz)],
        [.0058,.0044,.0026],5,strip,{
          cap:true,tile:.08,color:crownBark,wind:()=>still
        })
    }
  }

  // 2. Lush, overlapping layered basal rosette of photographic 3-lobed leaves on smoothly
  //    curved 3D herbaceous petioles (hugging low to the duff with zero floating leaf gaps!).
  const totalLeaves=form.leaves
  const outerCount=Math.ceil(totalLeaves*.45)
  const midCount=Math.ceil(totalLeaves*.35)
  const innerCount=Math.max(2,totalLeaves-outerCount-midCount)
  let leafIdx=0
  let bestLeafCam=null,bestLeafScore=-Infinity

  const tiers=[
    {name:'outer',count:outerCount,petMin:S*.20,petMax:S*.30,yMin:.022,yMax:.044,lenMin:S*.42,lenMax:S*.52,pitch:-.02,curl:-.25,stages:[0,2,3,0]},
    {name:'mid',count:midCount,petMin:S*.12,petMax:S*.21,yMin:.042,yMax:.072,lenMin:S*.38,lenMax:S*.48,pitch:.20,curl:-.19,stages:[0,3,0,2]},
    {name:'inner',count:innerCount,petMin:S*.06,petMax:S*.13,yMin:.054,yMax:.082,lenMin:S*.28,lenMax:S*.36,pitch:.44,curl:-.13,stages:[1,1,0]}
  ]

  for(const tier of tiers){
    const azOff=random(species.id,variant,tier.name)(0,TAU)
    for(let k=0;k<tier.count;k++){
      const r=random(species.id,variant,tier.name,k)
      const az=azOff+k*(TAU/tier.count)+r(-.22,.22)
      const phase=r(.05,.95)
      const petReach=r(tier.petMin,tier.petMax)
      const bladeY=r(tier.yMin,tier.yMax)
      const bladeLen=bladeReach(env,az,r(tier.lenMin,tier.lenMax))
      const bladeWid=bladeLen*r(.96,1.08)

      // Smoothly arched 3D petiole rising from inside the grounded rhizome crown (y <= 0 -> still)
      // straight into the cordate palmate hub & continuing 6 mm into the underside midrib!
      const rootPt=point(Math.cos(az)*.005,-.005,Math.sin(az)*.005)
      const petEnd=point(Math.cos(az)*petReach,bladeY,Math.sin(az)*petReach)
      const bladeDir=point(Math.cos(az),tier.pitch+r(-.10,.12),Math.sin(az)).normalize()
      const {along,across,normal}=sprayFrame(bladeDir,UP)
      const rollAngle=r(-.24,.24)
      const ac=across.clone().applyAxisAngle(along,rollAngle)
      const fc=normal.clone().applyAxisAngle(along,rollAngle)

      // Petiole terminates gently under the leaf midrib so there is zero gap and zero poke-through!
      const midribSeat=plus(petEnd,along,.006).addScaledVector(fc,-.0014)
      const ctrl=point(
        Math.cos(az)*petReach*.46+Math.sin(az)*r(-.006,.006),
        bladeY*.76+.008,
        Math.sin(az)*petReach*.46-Math.cos(az)*r(-.006,.006)
      )
      const petSegs=lod===0?4:lod===1?3:2
      const petPts=[]
      for(let i=0;i<=petSegs;i++){
        const t=i/petSegs,mt=1-t
        petPts.push(point(
          mt*mt*rootPt.x+2*mt*t*ctrl.x+t*t*midribSeat.x,
          mt*mt*rootPt.y+2*mt*t*ctrl.y+t*t*midribSeat.y,
          mt*mt*rootPt.z+2*mt*t*ctrl.z+t*t*midribSeat.z
        ))
      }
      const petSides=lod===0?4:3
      const petW=(t,p)=>!t||p.y<=.001?still:windTuple(wProf,clamp(bladeY/H*t),.24*t,0,phase)
      emitCurvedStalk(wood,petPts,.0021,.0013,petSides,strip,
        t=>blend(petioleBase,petioleGreen,ramp(.15,.72,t)),petW,barkTube)

      const cellIdx=tier.stages[(leafIdx+k)%tier.stages.length]
      const ao=tier.name==='outer'?r(.88,.98):tier.name==='mid'?r(.95,1.05):r(1.02,1.09)
      const leafTint=[ao*r(.96,1.04),ao*r(.98,1.05),ao*r(.94,1.02)]

      emitFoamflowerBlade(foliage,cellIdx,petEnd,along,ac,fc,bladeLen,bladeWid,leafTint,
        (t)=>windTuple(wProf,clamp((bladeY+t*bladeLen*.3)/H),.24+.35*t,.45*t,phase),
        {curl:tier.curl*r(.85,1.15),cup:r(.07,.12),lobeDroop:r(.06,.11),twist:r(-.16,.16),lod,flip:k%2?1:-1})

      // Select the cleanest outward-facing sunlit mature mid/outer leaf (stage 0 or 2) for Panel 4!
      // Camera looks down from ABOVE (+fc) onto the crisp 3-lobed serrated mottled upper surface!
      if(lod===0&&tier.name==='mid'&&(cellIdx===0||cellIdx===2)){
        const score=bladeY+petReach
        if(score>bestLeafScore){
          bestLeafScore=score
          const leafCenter=plus(petEnd,along,bladeLen*.24)
          const eye=plus(leafCenter,fc,bladeLen*1.25).addScaledVector(along,bladeLen*.18).addScaledVector(ac,bladeLen*.14)
          bestLeafCam={name:'basal-rosette-leaf',point:leafCenter.toArray(),eye:eye.toArray(),width:bladeLen*1.35}
        }
      }
      leafIdx++
    }
  }

  // 3. Slender upright fresh-green 3D flower stalks (scapes) + tiny cauline leaves +
  //    airy frothy panicles/racemes of real 3D starry cream-white florets!
  const spikeCount=form.spikes
  const scapeSegs=lod===0?8:lod===1?6:4
  const scapeSides=lod===0?5:lod===1?4:3
  let sampleFloretCam=null

  for(let s=0;s<spikeCount;s++){
    const r=random(species.id,variant,'spire',s)
    const az=s*(TAU/spikeCount)+r(-.35,.35)+.42
    const phase=r(.05,.95)
    const hScale=s===0?1.04:mix(.94,.66,s/Math.max(1,spikeCount-1))*r(.92,1.06)
    const sH=H*hScale
    const lean=S*r(.08,.22)*(s===0?.55:1)
    const baseOff=s===0?.003:r(.006,.014)
    const ox=Math.cos(az)*baseOff,oz=Math.sin(az)*baseOff
    const sideX=-Math.sin(az),sideZ=Math.cos(az)
    const sCurve=r(-.012,.012)

    const scPath=[],scRad=[]
    for(let i=0;i<=scapeSegs;i++){
      const t=i/scapeSegs
      const y=i===0?-.008:sH*t
      const bend=Math.pow(t,1.45)*lean
      const sw=Math.sin(t*Math.PI)*sCurve
      scPath.push(point(ox+Math.cos(az)*bend+sideX*sw,y,oz+Math.sin(az)*bend+sideZ*sw))
      scRad.push(mix(.0022,.0012,Math.pow(t,.8)))
    }
    barkTube(wood,scPath,scRad,scapeSides,strip,{
      cap:true,tile:.16,
      color:t=>blend(scapeBase,scapeUpper,t),
      wind:t=>t===0?still:windTuple(wProf,clamp(t*hScale),t*.72,0,phase)
    })

    const stalkAt=u=>{
      const f=clamp(u)*scapeSegs,i=Math.min(scapeSegs-1,Math.floor(f)),t=f-i
      const p=scPath[i].clone().lerp(scPath[i+1],t)
      const tang=scPath[i+1].clone().sub(scPath[i]).normalize()
      const rad=mix(scRad[i],scRad[i+1],t)
      return {p,tang,rad}
    }

    // 1-2 tiny reduced cauline stem leaves on lower third of each flower stalk
    {
      const caulineCount=s<2?2:1
      for(let cl=0;cl<caulineCount;cl++){
        const u=cl===0?r(.22,.29):r(.31,.38)
        const {p:cNode,rad:cRad}=stalkAt(u)
        const cAz=az+cl*2.5+r(.8,2.2)
        const cDir=point(Math.cos(cAz),.34+r(-.1,.15),Math.sin(cAz)).normalize()
        const cPetLen=r(.009,.014)
        const cLeafBase=plus(cNode,cDir,cPetLen)
        const cW=windTuple(wProf,clamp(u*hScale),u*.72,0,phase)
        emitCurvedStalk(wood,[cNode,plus(cLeafBase,cDir,.003)],Math.min(cRad*.85,.0013),.0009,3,strip,
          ()=>petioleGreen,()=>cW,barkTube)
        const {along,across,normal}=sprayFrame(cDir,UP)
        const cLen=r(.028,.040)*(cl===0?1:.78)
        emitFoamflowerBlade(foliage,cl===0?0:1,cLeafBase,along,across,normal,cLen,cLen*1.02,[.96,1.04,.92],
          t=>windTuple(wProf,clamp(u*hScale),u*.72+.1*t,.35*t,phase),
          {curl:-.14,cup:.08,lobeDroop:.06,lod:Math.min(2,lod+1),flip:cl%2?1:-1})
      }
    }

    // Airy, frothy panicle/raceme of luminous 3D starry cream-white florets!
    const nodes=15
    const azStart=r(0,TAU)
    for(let n=0;n<nodes;n++){
      const r=random(species.id,variant,'floret',s,n)
      const nt=n/Math.max(1,nodes-1)
      const u=mix(.40,.96,nt)
      const {p:nodePt,rad:stalkR}=stalkAt(u)
      const fAz=azStart+n*2.39996+r(-.22,.22)
      const outDir=point(Math.cos(fAz),.30+.24*nt+r(-.12,.12),Math.sin(fAz)).normalize()
      const sideDir=point(-Math.sin(fAz),0,Math.cos(fAz))
      const nodeW=windTuple(wProf,clamp(u*hScale),u*.72,0,phase)
      const petalW=windTuple(wProf,clamp(u*hScale),u*.72,.35+.45*nt,phase)

      // Lower/mid raceme nodes branch into airy 2-floret panicles so the spike reads frothy & starry!
      const isPanicle=!lod&&nt<.62&&(n%3===0)
      const pedLen=mix(.014,.0065,nt)*r(.85,1.16)
      const pMid=plus(nodePt,outDir,pedLen*.52).addScaledVector(UP,pedLen*.14)
      const pTip=plus(nodePt,outDir,pedLen).addScaledVector(UP,pedLen*.08)

      // Slender pale-green 3D pedicel (r >= 0.0011 m guarantees zero continuity breaks at 96px!)
      const pedR0=Math.min(stalkR*.90,.0014),pedR1=.0011
      const pedPts=lod===0?[nodePt,pMid,pTip]:[nodePt,pTip]
      if(lod)filament(accent,nodePt,pTip,pedR0,sideDir,SEPAL_UV,scapeUpper,nodeW,petalW)
      else emitCurvedStalk(wood,pedPts,pedR0,pedR1,3,strip,
        t=>blend(scapeUpper,[.64,.74,.46],t),t=>t?petalW:nodeW,barkTube)

      // Luminous starry 3D cream-white floret facing gracefully outward & slightly upward
      const faceDir=outDir.clone().multiplyScalar(.80).addScaledVector(UP,.40+r(-.12,.16)).normalize()
      const fRad=mix(.0122,.0072,nt)*r(.90,1.14)
      const blush=nt>.74?.05:0
      sculptStarryFloret(accent,pTip,faceDir,{
        radius:fRad,wind:petalW,lod,detail:!s&&n>=5&&n<=10,phase:r(0,TAU),
        petalTint:[1.08,1.06-blush,1.00-blush*.4],
        clawTint:[.96,.95-blush*.4,.86],
        calyxTint:[.86,1.06,.78],
        stamenTint:[1.08,.96,.66]
      })

      // Unobstructed macro close-up of the frothy mid-raceme starry 3D florets & branched pedicels!
      if(!sampleFloretCam&&lod===0&&s===0&&n===8){
        const camDir=outDir.clone().multiplyScalar(.80).addScaledVector(sideDir,.48).addScaledVector(UP,.24).normalize()
        const focusPt=plus(nodePt,outDir,pedLen*.55).addScaledVector(UP,.010)
        sampleFloretCam={
          name:'raceme-florets',
          point:focusPt.toArray(),
          eye:plus(focusPt,camDir,.098).toArray(),
          width:.090
        }
      }

      if(isPanicle){
        const sgn=n%4===0?1:-1
        const subDir=outDir.clone().multiplyScalar(.52)
          .addScaledVector(sideDir,sgn*.80)
          .addScaledVector(UP,.36+r(-.10,.14)).normalize()
        const subLen=pedLen*r(.58,.78)
        const subTip=plus(pMid,subDir,subLen)
        emitCurvedStalk(wood,[pMid,subTip],.00115,.0010,3,strip,
          t=>blend(scapeUpper,[.66,.76,.48],t),()=>petalW,barkTube)
        const subFace=subDir.clone().multiplyScalar(.82).addScaledVector(UP,.42).normalize()
        sculptStarryFloret(accent,subTip,subFace,{
          radius:fRad*r(.80,.94),wind:petalW,lod,phase:r(0,TAU),
          petalTint:[1.08,1.05,.99],clawTint:[.96,.94,.86],
          calyxTint:[.86,1.06,.78],stamenTint:[1.08,.96,.66]
        })
      }
    }

    // Delicate tapering cluster of unopened 3D cream-blush buds right at the spike apex
    for(let b=0;b<5;b+=lod===2?4:lod===1?2:1){
      const bu=mix(.955,1,b/4)
      const {p:bPt}=stalkAt(bu)
      const tang=point(Math.cos(az)*1.45*lean-sideX*sCurve*Math.PI,sH,
        Math.sin(az)*1.45*lean-sideZ*sCurve*Math.PI).normalize()
      const ba=azStart+b*2.1
      const bDir=tang.clone().multiplyScalar(.70).add(point(Math.cos(ba)*.48,.42,Math.sin(ba)*.48)).normalize()
      const bPos=plus(bPt,bDir,.0031)
      const bW=windTuple(wProf,clamp(bu*hScale),bu*.72,0,phase)
      emitSmallOvoid(accent,bPos,bDir,.0025,.0036,lod===0?5:4,2,CREAM_PETAL_UV,[1.04,.99,.92],bW)
    }
  }

  // Record 3 targeted close-up inspection cameras covering every anatomical seam:
  // 1. basal-rosette-leaf: sunlit upper surface of photographic 3-lobed serrated leaf with bronze mottling
  // 2. raceme-florets: genuine 3D starry cream-white florets & branched 3D pedicels
  // 3. crown-petioles: unobstructed bare-wood/crown close-up proving grounded rhizome & 3D petioles
  const inspect=[
    ...(bestLeafCam?[bestLeafCam]:[{name:'basal-rosette-leaf',point:[S*.24,.05,0],eye:[S*.28,.16,S*.10],width:S*.50}]),
    ...(sampleFloretCam?[sampleFloretCam]:[{name:'raceme-florets',point:[0,H*.68,0],eye:[.08,H*.72,.08],width:.09}]),
    {name:'crown-petioles',point:[0,.032,0],eye:[.13,.075,.11],width:.15,bareWood:true}
  ]

  model.tags={
    species:species.id,archetype:'forb',variant,lod,inspect,growth:{spikes:spikeCount,leaves:totalLeaves},supports:[[0,-.01,0]],
    animation:{wind:wProf,touchRadius:wProf.touchRadius,height:H,reach:S}
  }
  return model
}
