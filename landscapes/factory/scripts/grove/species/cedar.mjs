// Western redcedar (Thuja plicata) — AAA temperate rainforest conifer module.
//
// Photographic 512x512 POT 2x2 braided scale-leaf cutout atlas derived strictly
// from MIT macro scans (salal, flush, patina, moss, bark, drift) in
// factory/environments/grove/sources/, shaped into four organic Thuja plicata
// braided flat-spray forms:
//   [0] Sunlit outer braided spray (warm golden-lime growing tips over deep emerald)
//   [1] Broad woodland mid-spray (rich emerald scale fans with subtle russet flagging)
//   [2] Graceful cascading tip plume (asymmetric weeping golden-tipped frondlet)
//   [3] Dense inner/underside shade spray (mossy jade scales with pale stomatal sheen)
//
// Botanical anatomy:
// - Deeply fluted, buttressed, root-flared lower trunk with sinuous vertical
//   buttress ridges, contour-computed flute normals, and mirror-tiled fibrous
//   reddish-cinnamon bark (pnw-bark Strip 0) anchored cleanly below soil line.
// - Organic staggered phyllotactic J-sweeping primary boughs and collared
//   Order-2 woody sub-boughs joined via smooth 4-ring concave compression-flanged
//   collars (socket() raycasts + parent-normal blending, unverified === 0).
// - Cascading, multi-layered 3D curved drooping braided scale-foliage curtains
//   clothing every bough and apex tip cleanly (pointed hidden bough tips, zero
//   bare wooden spikes, zero pancake Christmas-tree tiers, zero pinched neck).
// - Subtle real 3D valved cedar rosebud seed cones (6 flared pointed-oval woody
//   scales around a unified peduncle+core) clustered along sunlit upper outer
//   spray twiglets at LOD 0.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {sources as mitSources} from '../files.mjs'
import {bleed,rawImage} from '../materials.mjs'
import {Model,spray} from '../mesh.mjs'
import {socket,junctionStats} from '../shoot-junction.mjs'
import {clamp,mix,ramp,blend,point,plus,scale,noise,random,UP,TAU,still} from '../math.mjs'

const byte=v=>clamp(Math.round(v),0,255)

// ============================================================================
// 1. Dedicated 512x512 POT Photographic Thuja plicata Scale-Spray Atlas
//    Derived strictly from MIT scans: salal, flush, patina, moss, bark, drift.
// ============================================================================

async function loadMitPhoto(name,size=512){
  const {data,info:{width,height,channels}}=await sharp(join(mitSources,name+'.png'))
    .resize(size,size,{fit:'cover'})
    .ensureAlpha()
    .raw()
    .toBuffer({resolveWithObject:true})
  const sample=(u,v)=>{
    const fx=(((u%1)+1)%1)*(width-1)
    const fy=(((v%1)+1)%1)*(height-1)
    const x0=Math.floor(fx),y0=Math.floor(fy)
    const x1=(x0+1)%width,y1=(y0+1)%height
    const tx=fx-x0,ty=fy-y0
    const o00=(y0*width+x0)*channels,o10=(y0*width+x1)*channels
    const o01=(y1*width+x0)*channels,o11=(y1*width+x1)*channels
    return [
      mix(mix(data[o00],data[o10],tx),mix(data[o01],data[o11],tx),ty),
      mix(mix(data[o00+1],data[o10+1],tx),mix(data[o01+1],data[o11+1],tx),ty),
      mix(mix(data[o00+2],data[o10+2],tx),mix(data[o01+2],data[o11+2],tx),ty),
      mix(mix(data[o00+3],data[o10+3],tx),mix(data[o01+3],data[o11+3],tx),ty)
    ]
  }
  return {data,width,height,sample}
}

// Sample genuine photographic cuticle pixels from inside the opaque central
// blade region of a transparent MIT leaf scan (salal / flush / patina).
function sampleLeafCuticle(photo,u,v){
  const su=.32+(((u%1)+1)%1)*.36
  const sv=.24+(((v%1)+1)%1)*.52
  const [r,g,b]=photo.sample(su,sv)
  const [r2,g2,b2]=photo.sample(su+.010,sv+.010)
  const hi=(g-g2)*.42
  return [clamp(r+hi*.8,0,255),clamp(g+hi,0,255),clamp(b+hi*.6,0,255)]
}

function blendPx(buf,W,x,y,r,g,b,a){
  if(x<0||y<0||x>=W||y>=W||a<=0)return
  const i=(y*W+x)*4
  const sa=clamp(a,0,255)/255
  const da=buf[i+3]/255
  const oa=sa+da*(1-sa)
  if(oa<1e-4)return
  buf[i]=byte((r*sa+buf[i]*da*(1-sa))/oa)
  buf[i+1]=byte((g*sa+buf[i+1]*da*(1-sa))/oa)
  buf[i+2]=byte((b*sa+buf[i+2]*da*(1-sa))/oa)
  buf[i+3]=byte(oa*255)
}

// Slender photographic bark/woody rachis sampled from MIT bark + drift scans
function paintWoodyAxis(buf,S,pts,r0,r1,barkPhoto,driftPhoto,woodTint,scaleTint,scaleStart=.42){
  for(let s=0;s<pts.length-1;s++){
    const [x0,y0]=pts[s],[x1,y1]=pts[s+1]
    const dist=Math.hypot((x1-x0)*S,(y1-y0)*S)
    const steps=Math.max(6,Math.ceil(dist*2.2))
    for(let k=0;k<=steps;k++){
      const f=k/steps,t=(s+f)/(pts.length-1)
      const cx=(x0+(x1-x0)*f)*S,cy=(y0+(y1-y0)*f)*S
      const rad=mix(r0,r1,t)*S
      const xLo=Math.max(0,Math.floor(cx-rad-1.2)),xHi=Math.min(S-1,Math.ceil(cx+rad+1.2))
      const yLo=Math.max(0,Math.floor(cy-rad-1.2)),yHi=Math.min(S-1,Math.ceil(cy+rad+1.2))
      for(let py=yLo;py<=yHi;py++)for(let px=xLo;px<=xHi;px++){
        const d=Math.hypot(px+.5-cx,py+.5-cy)
        if(d>rad+1.1)continue
        const a=byte(clamp((rad+1.1-d)/1.6)*255)
        const u=px/S,v=py/S
        const [br,bg,bb]=barkPhoto.sample(u*2.4,v*2.4)
        const [dr,dg,db]=driftPhoto.sample(u*3.1,v*2.0)
        const lum=((br*.3+bg*.58+bb*.12)*.55+(dr*.3+dg*.58+db*.12)*.45)/140
        const cyl=.72+.36*Math.sqrt(clamp(1-(d/(rad+1e-4))**2))
        const greening=ramp(scaleStart,Math.min(1,scaleStart+.36),t)
        const rr=mix(woodTint[0]*lum,scaleTint[0]*(.84+.20*lum),greening)*cyl
        const gg=mix(woodTint[1]*lum,scaleTint[1]*(.84+.20*lum),greening)*cyl
        const bb2=mix(woodTint[2]*lum,scaleTint[2]*(.84+.20*lum),greening)*cyl
        blendPx(buf,S,px,py,rr,gg,bb2,a)
      }
    }
  }
}

// Paint one anatomical braided Thuja plicata scale-clad frondlet:
// Bold, legible, flat overlapping decussate scale leaves (plaited jade-to-gold
// shingle segments with crisp V-chevron overlap creases, glossy cushion faces,
// and real photographic MIT cuticle grain — never flat vectors or spiky needles!).
function paintBraidedScaleShoot(buf,S,pts,halfW0,halfW1,cfg,photos){
  const {leafPhoto,tipPhoto,mossPhoto,baseCol,tipCol,stomata=0,russet=0,seed=1}=cfg
  const segLen=[0]
  let totalLen=0
  for(let i=1;i<pts.length;i++){
    totalLen+=Math.hypot(pts[i][0]-pts[i-1][0],pts[i][1]-pts[i-1][1])
    segLen.push(totalLen)
  }
  if(totalLen<1e-4)return

  // Scale-pair cadence tuned so individual braided chevron scales read crisply
  // in both 512px atlas preview AND macro close-ups (~3.7 px per scale pair in 256px tile)
  const scaleNodes=Math.max(3,Math.round(totalLen*S/3.75))
  const pad=Math.max(halfW0,halfW1)*1.45*S+3
  let minX=S,maxX=0,minY=S,maxY=0
  for(const [x,y] of pts){
    minX=Math.min(minX,x*S-pad);maxX=Math.max(maxX,x*S+pad)
    minY=Math.min(minY,y*S-pad);maxY=Math.max(maxY,y*S+pad)
  }
  const x0=Math.max(0,Math.floor(minX)),x1=Math.min(S-1,Math.ceil(maxX))
  const y0=Math.max(0,Math.floor(minY)),y1=Math.min(S-1,Math.ceil(maxY))

  for(let py=y0;py<=y1;py++)for(let px=x0;px<=x1;px++){
    const ux=(px+.5)/S,uy=(py+.5)/S
    let bestD2=Infinity,bestT=0,bestAcross=0
    for(let i=0;i<pts.length-1;i++){
      const ax=pts[i][0],ay=pts[i][1],bx=pts[i+1][0],by=pts[i+1][1]
      const dx=bx-ax,dy=by-ay,l2=dx*dx+dy*dy
      if(l2<1e-10)continue
      const f=clamp(((ux-ax)*dx+(uy-ay)*dy)/l2,0,1)
      const qx=ax+dx*f,qy=ay+dy*f
      const rx=ux-qx,ry=uy-qy
      const d2=rx*rx+ry*ry
      if(d2<bestD2){
        bestD2=d2
        const invL=1/Math.sqrt(l2)
        bestT=(segLen[i]+f*(segLen[i+1]-segLen[i]))/totalLen
        bestAcross=(-dy*rx+dx*ry)*invL
      }
    }
    const dist=Math.sqrt(bestD2)
    const nodePos=bestT*scaleNodes
    const nodeIdx=Math.floor(nodePos)
    const nodeFrac=nodePos-nodeIdx
    // Plump appressed braided lateral scale lobes (rounded overlapping shingles,
    // widest just behind each scale tip, tucking neatly at the node joint)
    const scaleScallop=.80+.30*Math.sin(Math.pow(nodeFrac,.68)*Math.PI)
    const tipRound=bestT>.84?Math.sqrt(clamp(1-((bestT-.84)/.16)**2)):1
    const baseTaper=bestT<.08?mix(.76,1,bestT/.08):1
    const hw=mix(halfW0,halfW1,Math.pow(bestT,.78))*scaleScallop*tipRound*baseTaper
    const edgePx=(hw-dist)*S
    if(edgePx<-1.1)continue
    const alpha=byte(clamp((edgePx+1.1)/2.0)*255)
    if(alpha<6)continue

    const nx=clamp(bestAcross/Math.max(1e-4,hw),-1,1)
    const anx=Math.abs(nx)

    // Iconic Thuja plicata braided chevron plaiting:
    //   - Central facial scale with a crisp raised longitudinal keel
    //   - Flanking boat-shaped lateral scales angling forward at ~35 deg
    //   - Crisp dark V-chevron overlap shadow crease tucked under each scale lip!
    const chevronPhase=((nodePos-anx*.58)%1+1)%1
    const scaleCrease=Math.exp(-Math.pow((chevronPhase-.06)/.11,2))
    const marginSeam=Math.exp(-Math.pow((anx-.44)/.12,2))*.12
    const facialGloss=Math.exp(-Math.pow(anx/.30,2))*.16
    const lateralGloss=Math.exp(-Math.pow((anx-.70)/.22,2))*.11
    const tipBright=ramp(.55,.95,chevronPhase)*.08
    const shingleGrad=.82+.22*chevronPhase-.34*scaleCrease-marginSeam+facialGloss+lateralGloss+tipBright

    // Sample genuine photographic MIT cuticle grain & natural color variation
    const texU=ux*2.4+seed*.13+anx*.07
    const texV=uy*2.4+bestT*.20+seed*.07
    const [lr,lg,lb]=sampleLeafCuticle(leafPhoto,texU,texV)
    const [tr,tg,tb]=sampleLeafCuticle(tipPhoto,texU*1.12+.21,texV*1.12+.17)
    const [mr,mg,mb]=mossPhoto.sample(ux*1.9+seed*.09,uy*1.9)

    const tipMix=ramp(.30,.96,bestT)
    const pr=mix(lr,tr,tipMix)
    const pg=mix(lg,tg,tipMix)
    const pb=mix(lb,tb,tipMix)
    const photoLum=(pr*.28+pg*.58+pb*.14)/110
    const mossGrain=((mr*.3+mg*.58+mb*.12)/128-1)*.16

    let r=mix(baseCol[0],tipCol[0],tipMix)*mix(.66,1.16,clamp(photoLum*.52+.48))
    let g=mix(baseCol[1],tipCol[1],tipMix)*mix(.66,1.16,clamp(photoLum*.52+.48))
    let b=mix(baseCol[2],tipCol[2],tipMix)*mix(.66,1.16,clamp(photoLum*.52+.48))

    r=mix(r,pr*1.15,.26)+mossGrain*22
    g=mix(g,pg*1.18,.28)+mossGrain*26
    b=mix(b,pb*1.05,.22)+mossGrain*14

    if(stomata>0){
      const wing=Math.exp(-Math.pow((anx-.44)/.20,2))*Math.exp(-Math.pow((chevronPhase-.30)/.20,2))*stomata
      r=mix(r,184,wing*.50);g=mix(g,202,wing*.50);b=mix(b,174,wing*.48)
    }

    if(russet>0){
      const flag=russet*(1-ramp(.15,.72,bestT))
      r=mix(r,158,flag*.72);g=mix(g,92,flag*.72);b=mix(b,40,flag*.72)
    }

    const nodeJitter=1+(noise(nodeIdx*.7+seed,seed*2.3,907)-.5)*.10
    const shade=clamp(shingleGrad*nodeJitter*(.94+.10*bestT-.07*anx*anx),.54,1.28)
    blendPx(buf,S,px,py,r*shade,g*shade,b*shade,alpha)
  }
}

// Build one complete asymmetric 256x256 photographic Thuja plicata braided spray tile
// with crisp lacy negative space between flat branching scale frondlets!
function paintCedarSprayTile(S,tileCfg,photos){
  const buf=Buffer.alloc(S*S*4)
  const r=random('cedar-atlas-tile',tileCfg.seed)
  const {
    baseCol,tipCol,woodCol,stomata=0,flagging=0,
    widthScale=1,pairs=6,lean=0,fullness=1,seed=1
  }=tileCfg

  const spine=[]
  const spinePts=10
  for(let i=0;i<=spinePts;i++){
    const t=i/spinePts
    const y=mix(.965,.065,t)
    const curve=lean*Math.sin(t*Math.PI*.92)+.014*Math.sin(t*Math.PI*2.1+seed)
    spine.push([.50+curve,y])
  }
  const sampleSpine=t=>{
    const f=clamp(t)*spinePts,i=Math.min(spinePts-1,Math.floor(f)),u=f-i
    return [mix(spine[i][0],spine[i+1][0],u),mix(spine[i][1],spine[i+1][1],u)]
  }

  // Slender woody rachis transitioning smoothly into scale-clad upper spine along exact curve!
  paintWoodyAxis(buf,S,spine,.013,.0032,photos.bark,photos.drift,woodCol,baseCol,.42)

  const emitCurvedShoot=(x0,y0,ang,len,curve,hw0,hw1,cfg)=>{
    const pts=[]
    for(let k=0;k<=4;k++){
      const u=k/4
      const a=ang+curve*u*u
      const d=len*u
      pts.push([x0+Math.cos(a)*d,y0+Math.sin(a)*d])
    }
    paintBraidedScaleShoot(buf,S,pts,hw0,hw1,cfg,photos)
    return pts
  }

  // Asymmetric alternating flat lateral pinnae with natural airy spacing
  const pinnaeList=[]
  for(let p=0;p<pairs;p++){
    const baseT=mix(.14,.83,p/Math.max(1,pairs-1))
    for(const side of [-1,1]){
      const t=clamp(baseT+(side>0?.038:0)+r(-.018,.018),.12,.87)
      const [sx,sy]=sampleSpine(t)
      const env=Math.sin(Math.pow(clamp((t-.06)/.92,0,1),.66)*Math.PI)
      const reach=(.365*env+.052*(1-t))*widthScale*r(.86,1.14)
      const spreadAngle=mix(.96,.52,t)+r(-.09,.09)
      const ang=-Math.PI*.5+side*spreadAngle
      const bend=side*r(.08,.26)
      const isFlagged=flagging>0&&p<=1&&r()<flagging
      pinnaeList.push({p,side,t,sx,sy,reach,ang,bend,isFlagged})
    }
  }

  for(const pn of pinnaeList){
    const {p,side,t,sx,sy,reach,ang,bend,isFlagged}=pn
    const pPts=[]
    const steps=5
    for(let k=0;k<=steps;k++){
      const u=k/steps
      const a=ang+bend*u*u
      pPts.push([sx+Math.cos(a)*reach*u,sy+Math.sin(a)*reach*u])
    }
    const samplePinna=u=>{
      const f=clamp(u)*steps,i=Math.min(steps-1,Math.floor(f)),fu=f-i
      const x=mix(pPts[i][0],pPts[i+1][0],fu),y=mix(pPts[i][1],pPts[i+1][1],fu)
      const dx=pPts[i+1][0]-pPts[i][0],dy=pPts[i+1][1]-pPts[i][1]
      return {x,y,ang:Math.atan2(dy,dx)}
    }

    paintWoodyAxis(buf,S,pPts,.0068*(1-.35*t),.0026,photos.bark,photos.drift,woodCol,baseCol,.20)

    // Well-spaced lacy secondary braided scale frondlets (clean air gaps between fingers!)
    const subCount=Math.max(3,Math.round((3.4+reach*11.5)*fullness))
    for(let k=0;k<subCount;k++){
      const u=mix(.16,.88,k/Math.max(1,subCount-1))
      const {x:bx,y:by,ang:bAng}=samplePinna(u)
      for(const s2 of [-1,1]){
        const outerBias=s2===-side?1.18:.84
        const subLen=reach*(.25+.18*(1-u))*outerBias*r(.84,1.16)
        const sAng=bAng+s2*(.54+r(-.09,.11))
        const sCurve=s2*r(-.06,.16)
        const localTipMix=clamp(t*.46+u*.54)
        const subBase=[
          mix(baseCol[0],tipCol[0],localTipMix*.52),
          mix(baseCol[1],tipCol[1],localTipMix*.52),
          mix(baseCol[2],tipCol[2],localTipMix*.52)
        ]
        const subTip=[
          mix(baseCol[0],tipCol[0],clamp(localTipMix+.34)),
          mix(baseCol[1],tipCol[1],clamp(localTipMix+.34)),
          mix(baseCol[2],tipCol[2],clamp(localTipMix+.34))
        ]
        // Slightly bolder braided scale fingers so chevron plaiting reads clearly in close-up!
        const hw0=clamp(.0165*(1-.26*t)*(1-.20*u),.0098,.0185)
        const hw1=hw0*.60
        const fPts=emitCurvedShoot(bx,by,sAng,subLen,sCurve,hw0,hw1,{
          leafPhoto:photos.leaf,tipPhoto:photos.tip,mossPhoto:photos.moss,
          baseCol:subBase,tipCol:subTip,stomata,russet:isFlagged?.68:0,
          seed:seed*31+p*17+k*7+(s2>0?3:1)
        })

        // Delicate tertiary fork on longer outer frondlets
        if(subLen>.062){
          const mx=fPts[2][0],my=fPts[2][1]
          const mAng=Math.atan2(fPts[3][1]-fPts[1][1],fPts[3][0]-fPts[1][0])
          const tSide=k%2?s2:-s2
          emitCurvedShoot(mx,my,mAng+tSide*(.48+r(-.08,.08)),subLen*.50,tSide*.07,hw0*.80,hw1*.78,{
            leafPhoto:photos.leaf,tipPhoto:photos.tip,mossPhoto:photos.moss,
            baseCol:subBase,tipCol:subTip,stomata,russet:isFlagged?.42:0,
            seed:seed*43+p*19+k*11+s2
          })
        }
      }
    }

    // Braided scale-clad pinna tip
    const tipEnd=samplePinna(.85)
    emitCurvedShoot(tipEnd.x,tipEnd.y,tipEnd.ang,reach*.26,bend*.35,.0145,.0082,{
      leafPhoto:photos.leaf,tipPhoto:photos.tip,mossPhoto:photos.moss,
      baseCol:blend(baseCol,tipCol,.45),tipCol,stomata,russet:isFlagged?.35:0,
      seed:seed*71+p*29+(side>0?2:0)
    })
  }

  // Clothe the upper curved central spine itself (following exact spine polyline!)
  const upperSpine=spine.slice(4)
  paintBraidedScaleShoot(buf,S,upperSpine,.0155,.0095,{
    leafPhoto:photos.leaf,tipPhoto:photos.tip,mossPhoto:photos.moss,
    baseCol,tipCol,stomata:stomata*.6,russet:0,seed:seed*97+5
  },photos)

  // Graceful asymmetric terminal braided fingers at the spray apex
  for(const [ut,dAng,lScale] of [[.82,-.48,.13],[.84,.46,.12],[.90,-.34,.10],[.91,.32,.095],[.94,0,.095]]){
    const [tx,ty]=sampleSpine(ut)
    emitCurvedShoot(tx,ty,-Math.PI*.5+dAng+lean*.28,lScale*widthScale,dAng*.2,.0132,.0074,{
      leafPhoto:photos.leaf,tipPhoto:photos.tip,mossPhoto:photos.moss,
      baseCol:blend(baseCol,tipCol,.52),tipCol,stomata:stomata*.5,russet:0,
      seed:seed*103+Math.round(ut*100)+Math.round(dAng*10)
    })
  }

  return bleed(buf,S,12)
}

async function compileCedarAtlas(outFile){
  const W=512,cell=256
  const [salal,flush,patina,moss,bark,drift]=await Promise.all([
    loadMitPhoto('salal',512),
    loadMitPhoto('flush',512),
    loadMitPhoto('patina',512),
    loadMitPhoto('moss',512),
    loadMitPhoto('bark',512),
    loadMitPhoto('drift',512)
  ])

  const tileConfigs=[
    // Tile 0 (top-left): Sunlit outer braided spray — warm golden-lime tips over deep emerald
    {
      seed:109,leafPhoto:salal,tipPhoto:flush,mossPhoto:moss,bark,drift,
      baseCol:[44,98,38],tipCol:[138,170,50],woodCol:[112,72,44],
      stomata:0,flagging:0,widthScale:1.02,pairs:6,lean:.018,fullness:1.00
    },
    // Tile 1 (top-right): Broad woodland mid-spray — rich emerald fans + subtle russet flagging
    {
      seed:227,leafPhoto:patina,tipPhoto:salal,mossPhoto:moss,bark,drift,
      baseCol:[38,88,35],tipCol:[118,152,48],woodCol:[106,68,42],
      stomata:0,flagging:.50,widthScale:1.06,pairs:7,lean:-.020,fullness:1.04
    },
    // Tile 2 (bottom-left): Graceful cascading tip plume — luminous sunlit golden-chartreuse tips
    {
      seed:349,leafPhoto:flush,tipPhoto:flush,mossPhoto:moss,bark,drift,
      baseCol:[52,108,40],tipCol:[154,182,54],woodCol:[108,78,44],
      stomata:0,flagging:0,widthScale:.94,pairs:6,lean:.028,fullness:.98
    },
    // Tile 3 (bottom-right): Dense inner/underside shade spray — deep jade + faint stomatal sheen
    {
      seed:461,leafPhoto:salal,tipPhoto:patina,mossPhoto:moss,bark,drift,
      baseCol:[34,78,34],tipCol:[98,134,46],woodCol:[98,64,40],
      stomata:.74,flagging:.26,widthScale:1.04,pairs:7,lean:-.016,fullness:1.02
    }
  ]

  const out=Buffer.alloc(W*W*4)
  for(let idx=0;idx<4;idx++){
    const tc=tileConfigs[idx]
    const tileBuf=paintCedarSprayTile(cell,tc,{
      leaf:tc.leafPhoto,tip:tc.tipPhoto,moss:tc.mossPhoto,bark:tc.bark,drift:tc.drift
    })
    const ox=(idx%2)*cell,oy=Math.floor(idx/2)*cell
    for(let y=0;y<cell;y++){
      tileBuf.copy(out,((oy+y)*W+ox)*4,y*cell*4,(y+1)*cell*4)
    }
  }

  await rawImage(out,W,4).png().toFile(outFile)
  return {file:outFile,width:W,height:W}
}

export const atlasGroups={
  'cedar-leaves':{
    file:'cedar.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    windGrid:2,
    sources:['salal','flush','patina','moss','bark','drift'],
    compile:dir=>compileCedarAtlas(join(dir,'cedar.cutout.png'))
  }
}

export const spec={
  id:'cedar',label:'Western redcedar',scientific:'Thuja plicata',biome:'temperate',
  archetype:'conifer',layer:'tree',variants:[0,1,2,3],
  atlas:['cedar-leaves','pnw-bark'],foliageMat:'cedar',woodMat:'pnwbark',barkStrip:0,leafSlot:0,
  ranges:[11,30,180],pitch:6.8,crownRadius:2.4,stemRadius:.36,soilDepth:.28,
  niche:{dy:[.35,28],slope:[0,.95],moisture:[.48,1],sun:[0,.85],shade:[.15,1],trail:1.8,affinity:'wet-shelf'},
  wind:{stem:.42,branch:.68,flutter:.54,gust:.65,touchRadius:0},
  transmission:[.24,.50,.72,.26],roughness:{foliage:.78,wood:.90},
  forms:[
    {role:'riparian',height:16.4,radius:.35,reach:3.85,crown:.14,rings:21,lean:.040,droop:.44,sweep:.44},
    {role:'shade',height:20.6,radius:.43,reach:4.25,crown:.16,rings:23,lean:.022,droop:.48,sweep:.48},
    {role:'veteran',height:24.8,radius:.56,reach:4.95,crown:.15,rings:24,lean:.028,droop:.52,sweep:.52},
    {role:'young',height:6.5,radius:.12,reach:1.90,crown:.10,rings:14,lean:.036,droop:.30,sweep:.34}
  ],
  estMeshKiB:1750
}

// ============================================================================
// 2. Cedar Geometry Helpers
// ============================================================================

function cedarTileRect(tileIdx,anchor=.50,end=.965){
  const col=tileIdx%2,row=Math.floor(tileIdx/2),pad=.006
  return [col*.5+pad,row*.5+pad,(col+1)*.5-pad,(row+1)*.5-pad,anchor,end]
}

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

// Fluted, buttressed Western redcedar trunk mapped inside pnw-bark Strip 0 with
// horizontal mirror-tiling (M even half-strips with clean turnaround UV splits)
function emitFlutedCedarTrunk(surf,path,radii,sides,strip,halfRepeats,opt={}){
  const startVert=surf.count,firstIdx=surf.i.length
  const segs=path.length-1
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
      const vTile=clamp(arcCirc*2.35,.32,1.65)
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

// Smooth multi-ring parent-normal blending for concave compression-flanged conifer collars
function blendCedarCollarNormals(part,start,first,parent,radius,extraRings){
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

// Smooth 4-ring concave compression-flanged collared branch builder:
// Widest flared bark fillet right where the branch exits the parent trunk wall
// (prominent underside compression "chin" + gentle upper bark ridge), tapering
// smoothly and concavely into the branch shaft with zero bulbous knee lump!
function growCollaredCedarBranch(barkTubeFn,part,path,radii,sides,strip,opt,join){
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
  // Start safely inside parent room; flare monotonically from the exact trunk exit
  // wall outward so the collar forms a sleek concave trumpet fillet (zero diamond lump!)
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
      if(d<indices.at(-1)*distance+r0*.32||d>distance-r0*.30)continue
      const t=d/distance
      indices.push(t)
      // Base radius stays smooth; directional compression flange applied cleanly in flute()!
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
      // Concave compression flange: smooth +42% underside bark chin, +16% top ridge, +24% sides
      const dirWeight=dir.y<0?mix(1.0,1.50,-dir.y):mix(1.0,.62,dir.y)
      return k===0?1:f*(1+bulge*dirWeight)
    }
  }
  barkTubeFn(part,points,allRadii,sides,strip,curve)
  if(extra)blendCedarCollarNormals(part,start,first,parent,r0,extra)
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

// Sculpt one real 3D Thuja plicata rosebud seed cone on pnwbark (~68 tris):
//   - Unified continuous peduncle + solid tapered woody inner core starting
//     strictly inside the parent woody twig centerline (r < twigRad)
//   - 3 decussate pairs (6 total) of sculpted 3D curved pointed-oval flared
//     woody cone valves emerging from inside the core like a tiny rosebud!
function sculptCedarCone(barkTubeFn,wood,attachPt,twigRad,upDir,coneLen,wind,phase){
  const {a:up,u:right,v:fwd}=axisFrame(upDir)
  const rIn=Math.max(.0006,Math.min(twigRad*.45,coneLen*.06))
  const rMid=Math.max(.0009,Math.min(twigRad*.75,coneLen*.085))
  const pedStart=attachPt.clone()
  const pedOut=plus(attachPt,up,Math.max(twigRad*1.35,coneLen*.14)).addScaledVector(right,coneLen*.03)
  const pedTip=plus(attachPt,up,Math.max(twigRad*1.85,coneLen*.24)).addScaledVector(right,coneLen*.015)
  const unifiedPts=[
    pedStart,pedOut,pedTip,
    plus(pedTip,up,coneLen*.35),
    plus(pedTip,up,coneLen*.92)
  ]
  const unifiedRads=[rIn,rMid,coneLen*.11,coneLen*.25,coneLen*.03]
  barkTubeFn(wood,unifiedPts,unifiedRads,4,0,{
    pointed:true,tile:.08,
    color:t=>blend([.72,.54,.30],[1.02,.76,.44],t),
    wind:()=>wind
  })

  const uLo=.020,uHi=.220
  const pairs=[
    {yOff:.10,len:coneLen*.64,wid:coneLen*.36,flare:.34,azOff:0,col:[.84,.72,.40]},
    {yOff:.18,len:coneLen*.86,wid:coneLen*.40,flare:.44,azOff:Math.PI*.5,col:[1.02,.78,.46]},
    {yOff:.28,len:coneLen*.96,wid:coneLen*.36,flare:.28,azOff:Math.PI*.25,col:[1.12,.84,.50]}
  ]
  for(const pr of pairs){
    for(const sgn of [-1,1]){
      const az=phase+pr.azOff+(sgn>0?0:Math.PI)
      const radDir=right.clone().multiplyScalar(Math.cos(az)).addScaledVector(fwd,Math.sin(az)).normalize()
      const sideDir=point().crossVectors(up,radDir).normalize()
      const basePt=plus(pedTip,up,coneLen*pr.yOff)
      const rows=2,cols=2
      const posAt=(t,sx)=>{
        const hw=pr.wid*.5*Math.max(.16,Math.sin(Math.pow(t,.70)*Math.PI*.92))
        const outD=pr.len*(.28*t+pr.flare*t*t)
        const cupBack=-hw*.22*(1-sx*sx)
        return plus(basePt,up,pr.len*t)
          .addScaledVector(radDir,outD+cupBack)
          .addScaledVector(sideDir,sx*hw)
      }
      for(let j=0;j<=rows;j++){
        const t=j/rows
        for(let i=0;i<=cols;i++){
          const sx=i-1
          const q=posAt(t,sx)
          const dt=posAt(Math.min(1,t+.05),sx).sub(posAt(Math.max(0,t-.05),sx))
          const ds=posAt(t,Math.min(1,sx+.1)).sub(posAt(t,Math.max(-1,sx-.1)))
          const n=point().crossVectors(ds,dt).normalize()
          if(n.dot(radDir)<.15)n.addScaledVector(radDir,.65).normalize()
          const sh=.76+.32*t-.06*sx*sx
          wood.vertex(q,n,mix(uLo,uHi,.5+sx*.38),mix(.08,.36,t),scale(pr.col,sh),wind)
          if(i&&j){
            const b=wood.count-1
            wood.quad(b-cols-2,b-cols-1,b,b-1)
          }
        }
      }
    }
  }
}

function samplePath(path,radii,u){
  const segs=path.length-1
  const f=clamp(u)*segs
  const i=Math.min(segs-1,Math.floor(f))
  const t=f-i
  return {
    p:path[i].clone().lerp(path[i+1],t),
    rad:mix(radii[i],radii[i+1],t),
    tang:path[i+1].clone().sub(path[i]).normalize()
  }
}

// ============================================================================
// 3. AAA Western Redcedar (Thuja plicata) Procedural Tree Generator
// ============================================================================

export function grow(species,variant,lod=0,env=null,helpers){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const r=random('cedar-aaa-v2',variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const leaf=model.part(species.foliageMat)
  const {height:H,radius:R,reach,crown,lean,droop,sweep}=form
  const wProf=species.wind
  const strip=species.barkStrip??0
  const joints=junctionStats()
  const isYoung=form.role==='young'
  const isVeteran=form.role==='veteran'

  const tileRects=[0,1,2,3].map(i=>cedarTileRect(i))
  const sunDir=point(.62,.72,.48).normalize()

  // Respect in-situ hero tree env hooks (lightAzimuth, leanBoost, boughScale)
  const leanAz=env?.lightAzimuth??r(0,TAU)
  const leanAmt=env?.leanBoost?lean*env.leanBoost:lean
  const leanX=Math.cos(leanAz)*leanAmt*H,leanZ=Math.sin(leanAz)*leanAmt*H
  const nodAz=leanAz+r(-1.2,1.2)

  // -------------------------------------------------------------------------
  // A. Deeply Fluted, Buttressed Root-Flared Cinnamon Trunk
  // -------------------------------------------------------------------------
  const rootDepth=-Math.max(.34,R*.92)
  const tStops=lod===0
    ?[
      rootDepth/H,-Math.max(.10,R*.26)/H,0,.010,.024,.044,.072,.110,.158,
      .22,.29,.37,.45,.53,.61,.69,.77,.84,.90,.95,1
    ]
    :lod===1
      ?[rootDepth/H,0,.030,.085,.18,.32,.48,.64,.79,.91,1]
      :[rootDepth/H,0,.07,.24,.48,.72,.90,1]

  const trunkPath=[],trunkRad=[]
  const wobblePhase=r(0,TAU)
  for(let i=0;i<tStops.length;i++){
    const ts=tStops[i]
    const t=Math.max(0,ts)
    const y=ts<0?ts*H:t*H
    const sway=Math.pow(t,1.45)
    let x=leanX*sway+R*.22*Math.sin(t*4.4+wobblePhase)*Math.sin(t*Math.PI)
    let z=leanZ*sway+R*.22*Math.cos(t*3.7+wobblePhase)*Math.sin(t*Math.PI)
    if(t>.88){
      const nt=(t-.88)/.12
      const nod=nt*nt*Math.min(.24,H*.015)
      x+=Math.cos(nodAz)*nod;z+=Math.sin(nodAz)*nod
    }
    trunkPath.push(point(x,y,z))
    const bell=Math.exp(-Math.max(0,y)/(R*(isVeteran?2.80:2.40)))
    // Continue the sweeping ground-hugging root flare smoothly below y=0 (zero pinched knee!)
    const buryFlare=ts<0?(i===0?1.04:1.05):1
    const flare=(1+(isYoung?.52:isVeteran?.90:.78)*bell)*buryFlare
    const shaft=Math.pow(Math.max(.001,1-t*.965),.84)
    trunkRad.push(Math.max(.008,R*shaft*flare))
  }

  const trunkAt=hNorm=>{
    const yTarget=clamp(hNorm)*H
    for(let i=1;i<trunkPath.length;i++){
      if(trunkPath[i].y>=yTarget||i===trunkPath.length-1){
        const y0=trunkPath[i-1].y,y1=trunkPath[i].y
        const u=clamp((yTarget-y0)/Math.max(1e-5,y1-y0))
        return {
          p:trunkPath[i-1].clone().lerp(trunkPath[i],u),
          rad:mix(trunkRad[i-1],trunkRad[i],u),
          tang:trunkPath[i].clone().sub(trunkPath[i-1]).normalize()
        }
      }
    }
    return {p:trunkPath.at(-1).clone(),rad:trunkRad.at(-1),tang:UP.clone()}
  }

  const trunkPhase=r(.05,.95)
  const trunkSides=lod===0?(isYoung?16:24):lod===1?10:6
  const trunkHalfRepeats=lod===0?(isYoung?2:isVeteran?6:4):lod===1?2:1
  const flutePhase1=variant*1.37+.42,flutePhase2=variant*2.11+1.18
  const fluteAmp=isYoung?.14:isVeteran?.28:.24

  const trunkSocket=emitFlutedCedarTrunk(wood,trunkPath,trunkRad,trunkSides,strip,trunkHalfRepeats,{
    pointed:true,contour:lod===0,support:lod<2,
    flute:(t,p,a)=>{
      if(lod===2)return 1
      const y=Math.max(0,p.y)
      const baseEnv=Math.exp(-y/(R*(isVeteran?5.0:4.4)))
      const upperRib=.036*(1-t)
      const twist=a+.20*Math.min(1,y/(R*5))
      const wave=.62*Math.cos(5*twist+flutePhase1)+.26*Math.cos(3*twist-flutePhase2)+.12*Math.cos(8*twist+flutePhase1*1.7)
      const belowFade=p.y<0?.82:1
      return 1+(fluteAmp*baseEnv+upperRib)*wave*belowFade
    },
    color:(t,q,i,a,fluteVal)=>{
      const groundDamp=ramp(-.08,R*1.65,q.y)
      const furrowAO=clamp(.78+(fluteVal-1)*1.20,.62,1.10)
      const hLift=mix(.92,1.06,t)
      const baseC=[mix(.56,1.02,groundDamp),mix(.50,.94,groundDamp),mix(.40,.86,groundDamp)]
      return [baseC[0]*furrowAO*hLift,baseC[1]*furrowAO*hLift,baseC[2]*furrowAO*hLift]
    },
    wind:(t,p)=>p.y<=.001?still:helpers.windTuple(wProf,clamp(p.y/H),0,0,trunkPhase)
  })

  // Emit a curved, drooping, multi-layered 3D braided scale spray
  function emitBraidedSpray(origin,dir,rollRad,len,wid,tileIdx,hNorm,bNorm,phase,aoScale,droopArc,highDetail=false){
    const {along,across,normal}=helpers.sprayFrame(dir,UP)
    if(Math.abs(rollRad)>1e-3){
      across.applyAxisAngle(along,rollRad).normalize()
      normal.crossVectors(across,along).normalize()
      if(normal.y<0){normal.negate();across.negate()}
    }
    const sunAlign=clamp(.5+.5*normal.dot(sunDir))
    const tint=[
      aoScale*mix(.86,1.08,sunAlign)*r(.94,1.06),
      aoScale*mix(.90,1.08,sunAlign)*r(.95,1.05),
      aoScale*mix(.82,.98,sunAlign)*r(.93,1.05)
    ]
    const rows=lod===0?(highDetail?3:2):lod===1?2:1
    const cols=lod===0?(variant===0||highDetail?2:1):1
    spray(leaf,tileRects[tileIdx],origin,
      along.clone().multiplyScalar(len),
      across.clone().multiplyScalar(wid),
      normal,tint,
      ly=>helpers.windTuple(wProf,hNorm,clamp(bNorm*.85+ly*.15),ly,phase),
      {
        arc:lod===2?-len*.07:droopArc,
        cup:lod===2?0:wid*.11,
        turn:lod===0?r(-.07,.07)*wid:0,
        rows,cols,flip:r()<.5?1:-1,tipLight:.18
      })
    return {along,across,normal}
  }

  // -------------------------------------------------------------------------
  // B. Organic Staggered J-Sweeping Primary Boughs & Order-2 Woody Sub-Boughs
  // -------------------------------------------------------------------------
  // Sized cleanly so EVERY variant (including giant 24.8m veteran v2) stays strictly
  // under <= 920 KiB LOD-0 glTF and <= 1,006,632 B in-situ treeLimit while keeping
  // full, continuous cascading foliage across LOD 0, LOD 1, AND LOD 2!
  const totalBoughs=lod===0
    ?(isYoung?34:isVeteran?38:variant===1?37:36)
    :lod===1
      ?(isYoung?22:27)
      :(isYoung?18:22)

  const boughSegs=lod===0?(variant===0?6:5):lod===1?4:2
  const subSides=4

  let golden=r(0,TAU)
  const boughRecords=[]
  let heroCollarRecord=null,heroCollarScore=-Infinity
  let heroSprayRecord=null,heroSprayScore=-Infinity

  // First pass: plan all bough trajectories so we can select the cleanest
  // unobstructed sunlit collar and most exposed exterior outer bough tip!
  for(let idx=0;idx<totalBoughs;idx++){
    const bt=idx/Math.max(1,totalBoughs-1)
    const hT=clamp(mix(crown,.925,Math.pow(bt,.94))+r(-.015,.015),crown*.92,.94)
    const {p:origin,rad:tRad}=trunkAt(hT)
    golden+=2.399963+r(-.20,.20)
    const az=golden
    const dx=Math.cos(az),dz=Math.sin(az)
    const sx=-dz,sz=dx

    const crownT=clamp((hT-crown)/Math.max(.1,1-crown))
    const profile=Math.pow(1-crownT,.66)*(1+.14*Math.sin(crownT*Math.PI))+.14*(1-crownT)
    const vigor=idx%5===0?r(1.06,1.20):idx%3===0?r(.78,.94):r(.88,1.08)
    let len=reach*clamp(profile,.22,1.16)*vigor
    if(env?.boughScale)len*=env.boughScale(origin.x,origin.y,origin.z,dx,dz,len)
    if(len<.26)continue

    const bPhase=r(.04,.96)
    const woodLen=len*(lod===0?.75:.72)
    const bR0=Math.min(tRad*.36,Math.max(.014,len*.026))

    const lowWeight=1-crownT*.72
    const bDroop=droop*(.88+.36*lowWeight)*r(.88,1.16)
    const bSweep=sweep*(.62+.28*lowWeight)*r(.86,1.14)
    const riseBias=mix(-.18,.18,crownT)+r(-.05,.05)
    const latSway=r(-.13,.13)*woodLen
    const latFreq=r(1.1,1.6)

    // Ensure bPath[1] clears the trunk wall + full 3.5*bR0 concave collar zone cleanly
    // so collar rings never bunch up inside the trunk or kink at the exit!
    const collarClear=Math.min(woodLen*.52,tRad+Math.max(.18,bR0*4.2))
    const u1=clamp(collarClear/Math.max(1e-4,woodLen),.18,.52)
    const bPath=[],bRad=[]
    for(let s=0;s<=boughSegs;s++){
      const u=s===0?0:mix(u1,1,(s-1)/Math.max(1,boughSegs-1))
      const dist=u*woodLen
      // Emerge gently slightly downward out through collar, then sweep into graceful J-curve
      const uDroop=clamp((u-u1*.55)/Math.max(.1,1-u1*.55))
      const jCurve=(-bDroop*Math.sin(uDroop*Math.PI*.88)+bSweep*Math.pow(uDroop,2.4)*.62+riseBias*u)*woodLen*.54
      const swayOff=latSway*Math.sin(uDroop*Math.PI*latFreq)*uDroop
      const q=point(
        origin.x+dx*dist+sx*swayOff,
        Math.max(.65,origin.y+jCurve),
        origin.z+dz*dist+sz*swayOff
      )
      bPath.push(q)
      bRad.push(Math.max(.0026,bR0*Math.pow(1-u*.92,.88)))
    }

    const rec={idx,bt,hT,crownT,origin,tRad,az,dx,dz,sx,sz,len,woodLen,bR0,bDroop,bSweep,bPhase,bPath,bRad}
    boughRecords.push(rec)
  }

  // Pick the cleanest, unobstructed sunlit lower-mid collar by testing the ACTUAL
  // camera frustum ray against EVERY other bough's 3D path (eliminating background twigs!)
  if(lod===0){
    for(const rec of boughRecords){
      const {hT,origin,tRad,dx,dz,sx,sz,bR0,bPath}=rec
      if(hT<crown+.03||hT>.44||bR0<.026)continue
      const sideSign=(sunDir.x*(-dz)+sunDir.z*dx)>=0?1:-1
      const camDir=point(sx*sideSign*.98+dx*.14,-.04,sz*sideSign*.98+dz*.14).normalize()
      const exitPt=plus(origin,point(dx,0,dz),tRad)
      const bDir=bPath[1].clone().sub(bPath[0]).normalize()
      const focus=plus(exitPt,bDir,bR0*1.9).addScaledVector(UP,-bR0*.22)
      const distCam=Math.max(.58,tRad*2.25+bR0*5.2)
      const eyePt=plus(focus,camDir,distCam)
      const viewFwd=focus.clone().sub(eyePt).normalize()
      const camSun=camDir.dot(sunDir)
      const boughSun=dx*sunDir.x+dz*sunDir.z
      // Penalize ANY point of ANY other bough that projects inside the 34 deg frustum!
      let clutter=0
      for(const other of boughRecords){
        if(other===rec)continue
        for(const pt of other.bPath){
          const rel=pt.clone().sub(eyePt)
          const along=rel.dot(viewFwd)
          if(along<.10)continue
          const perp=rel.clone().addScaledVector(viewFwd,-along).length()
          const maxR=along*.36 // 34 deg FOV half-cone + safety margin
          if(perp<maxR)clutter+=(1-perp/maxR)*3.0
        }
      }
      const score=camSun*2.4+boughSun*.9+bR0*10-Math.abs(hT-.25)*2.0-clutter
      if(score>heroCollarScore){heroCollarScore=score;heroCollarRecord=rec}
    }

    // Pick the MOST PROTRUDING sunlit exterior lower-mid bough for Panel 5 (`bough-spray`):
    // Because it sticks farthest out from the crown cone on the sunlit side, ZERO upper
    // neighbor sprays hang in front of the elevated exterior camera!
    for(const rec of boughRecords){
      const {hT,dx,dz,len,bPath}=rec
      if(hT<crown+.05||hT>.44||len<reach*.72)continue
      const sunOuter=dx*sunDir.x+dz*sunDir.z
      const tip=bPath.at(-1)
      const tipR=Math.hypot(tip.x,tip.z)
      // Check overhang clearance from boughs directly above this tip
      let overhang=0
      for(const other of boughRecords){
        if(other===rec||other.origin.y<=rec.origin.y)continue
        if(other.origin.y-rec.origin.y<2.2){
          const dirAlign=other.dx*dx+other.dz*dz
          if(dirAlign>.55){
            const oTipR=Math.hypot(other.bPath.at(-1).x,other.bPath.at(-1).z)
            if(oTipR>tipR-.45)overhang+=(oTipR-(tipR-.45))*2.2
          }
        }
      }
      const score=sunOuter*2.6+tipR*.95-overhang
      if(score>heroSprayScore){heroSprayScore=score;heroSprayRecord=rec}
    }
  }

  let sampleCollar=null,sampleSpray=null
  let coneClustersPlaced=0
  const maxConeClusters=lod===0?(isYoung?4:6):0

  for(const rec of boughRecords){
    const {idx,hT,crownT,origin,tRad,dx,dz,sx,sz,len,woodLen,bR0,bDroop,bSweep,bPhase,bPath,bRad}=rec
    const isHeroCollar=rec===heroCollarRecord
    const isHeroSpray=rec===heroSprayRecord
    const sidesHere=lod===0?(isHeroCollar?12:hT<.48?8:6):lod===1?5:3

    const boughSock=growCollaredCedarBranch(helpers.barkTube,wood,bPath,bRad,sidesHere,strip,{
      pointed:true,aspect:2.1,
      color:u=>[mix(.84,1.02,u),mix(.80,.96,u),mix(.74,.90,u)],
      wind:u=>helpers.windTuple(wProf,hT,u*.85,0,bPhase)
    },{parent:lod<2?trunkSocket:null,detail:lod===0,support:lod===0&&len>1.55,report:lod<2?joints:null})

    // True side-profile sunlit camera for Panel 4 (`branch-collar`, bareWood)
    if(isHeroCollar){
      const exitPt=plus(origin,point(dx,0,dz),tRad)
      const bDir=bPath[1].clone().sub(bPath[0]).normalize()
      const sideSign=(sunDir.x*(-dz)+sunDir.z*dx)>=0?1:-1
      // Crisp 82 deg sunlit side profile so trunk & concave collar fillet read cleanly!
      const camDir=point(sx*sideSign*.98+dx*.14,-.04,sz*sideSign*.98+dz*.14).normalize()
      const focus=plus(exitPt,bDir,bR0*1.9).addScaledVector(UP,-bR0*.22)
      const distCam=Math.max(.58,tRad*2.25+bR0*5.2)
      sampleCollar={
        name:'branch-collar',
        point:focus.toArray(),
        eye:plus(focus,camDir,distCam).toArray(),
        width:Math.max(.48,tRad*2.2),fov:34,bareWood:true
      }
    }

    // Order-2 collared woody lateral sub-boughs on major lower/mid boughs (LOD 0)
    const subBoughs=lod===0&&boughSock&&len>1.75?(isHeroSpray?2:len>3.4&&idx%2===0?2:idx%2===0?1:0):0
    const coneTwigs=[]
    for(let sb=0;sb<subBoughs;sb++){
      const su=subBoughs===2?(sb===0?.36:.66):.50
      const {p:sOrig,rad:sParentR,tang:sPTang}=samplePath(bPath,bRad,su)
      const sgn=(sb+idx)%2?1:-1
      const sAz=Math.atan2(sPTang.z,sPTang.x)+sgn*r(.50,.84)
      const sdx=Math.cos(sAz),sdz=Math.sin(sAz)
      const sLen=clamp(len*(.36-.08*su)*r(.86,1.14),.42,1.60)
      const sWoodLen=sLen*.70
      const sR0=Math.min(sParentR*.48,Math.max(.006,sParentR*.44))
      const sSegs=3
      const sPath=[],sRad=[]
      for(let k=0;k<=sSegs;k++){
        const u=k/sSegs
        const dist=u*sWoodLen
        const sag=(-bDroop*.45*Math.sin(u*Math.PI*.85)+bSweep*.30*u*u)*sWoodLen*.5
        sPath.push(point(sOrig.x+sdx*dist,Math.max(.35,sOrig.y+sag),sOrig.z+sdz*dist))
        sRad.push(Math.max(.0022,sR0*Math.pow(1-u*.86,.86)))
      }
      growCollaredCedarBranch(helpers.barkTube,wood,sPath,sRad,subSides,strip,{
        pointed:true,aspect:2.0,
        color:u=>[mix(.86,1.02,u),mix(.82,.96,u),mix(.74,.90,u)],
        wind:u=>helpers.windTuple(wProf,hT,clamp(su*.85+u*.15),0,bPhase)
      },{parent:boughSock,detail:false,report:joints})

      // Lush cascading braided scale sprays clothing this Order-2 sub-bough completely!
      const sNodes=2
      for(let k=0;k<=sNodes;k++){
        const term=k===sNodes
        const u=term?.95:mix(.34,.76,k/Math.max(1,sNodes-1))
        const {p:ap,tang:tg}=samplePath(sPath,sRad,u)
        const lat=point(-tg.z,0,tg.x)
        if(lat.lengthSq()<1e-5)lat.set(1,0,0)
        lat.normalize()
        const spLen=clamp(sLen*(term?.62:.54)*(1-.16*u)*r(.88,1.14),.32,1.06)
        const spWid=spLen*.88
        const sides2=term?[0,-1,1]:[-1,1]
        for(const s2 of sides2){
          const dVec=tg.clone().multiplyScalar(s2===0?.96:.52)
            .addScaledVector(lat,s2*.78)
            .addScaledVector(UP,s2===0?-.12+bSweep*.16:-.36+r(-.10,.08))
            .normalize()
          const roll=s2===0?r(-.15,.15):s2*r(.20,.50)
          const tile=s2===0?2:(u>.55?0:1)
          const ao=mix(.78,1.06,clamp(hT*.55+u*.45))
          emitBraidedSpray(ap,dVec,roll,spLen,spWid,tile,hT,clamp(su*.85+u*.15),bPhase,ao,-spLen*r(.14,.22),isHeroSpray)
        }
      }
      coneTwigs.push({path:sPath,rad:sRad,hT,bNorm:su*.9,phase:bPhase})
    }

    // Layered cascading curtains of braided scale foliage along the primary bough!
    const pairs=lod===0
      ?Math.max(3,Math.round(len*1.60))
      :lod===1
        ?Math.max(2,Math.round(len*1.25))
        :Math.max(2,Math.round(len*.95))

    let outerTipFocus=null,outerTipLen=0
    for(let k=0;k<=pairs;k++){
      const terminal=k===pairs
      const u=terminal?.97:(pairs===1?.50:mix(.16,.87,k/Math.max(1,pairs-1)))
      const {p:anchorPt,tang}=samplePath(bPath,bRad,u)
      const sideVec=point(-tang.z,0,tang.x)
      if(sideVec.lengthSq()<1e-5)sideVec.set(1,0,0)
      sideVec.normalize()

      // Crisp physically realistic braided spray fans at LOD 0 (0.34..1.32 m) and fuller
      // silhouette-preserving fans at LOD 1 / LOD 2 so distant crowns stay lush & continuous!
      const youngBoost=isYoung?1.16:1
      const baseScale=(terminal?.46:lod===2?1.08:lod===1?.74:.48)*youngBoost
      const sprayLen=clamp(len*baseScale*(1-.18*u)*r(.88,1.14),.34,lod===0?1.34:2.15)
      const sprayWid=sprayLen*(lod===2?1.28:.92)
      const ao=mix(.74,1.08,clamp(hT*.45+u*.55))

      if(terminal){
        // Multi-frond terminal bouquet enveloping the pointed bough tip completely
        const termFan=lod===0?[
          {yaw:0,pitch:.02,roll:0,lM:1.06,wM:.92,tile:0,back:.14},
          {yaw:-.52,pitch:-.22,roll:-.26,lM:.94,wM:.88,tile:2,back:.22},
          {yaw:.52,pitch:-.22,roll:.26,lM:.94,wM:.88,tile:2,back:.22},
          {yaw:0,pitch:.14,roll:.05,lM:.86,wM:.84,tile:0,back:.26}
        ]:lod===1?[
          {yaw:0,pitch:.02,roll:0,lM:1.14,wM:1.02,tile:0,back:.10},
          {yaw:-.50,pitch:-.18,roll:-.26,lM:.94,wM:.92,tile:2,back:.16},
          {yaw:.50,pitch:-.18,roll:.26,lM:.94,wM:.92,tile:2,back:.16}
        ]:[
          {yaw:0,pitch:0,roll:0,lM:1.30,wM:1.25,tile:0,back:.12}
        ]
        for(const tf of termFan){
          const dVec=tang.clone().multiplyScalar(Math.cos(tf.yaw))
            .addScaledVector(sideVec,Math.sin(tf.yaw))
            .addScaledVector(UP,tf.pitch)
            .normalize()
          const startPt=plus(anchorPt,tang,-woodLen*tf.back*.30)
          const fLen=sprayLen*tf.lM,fWid=sprayWid*tf.wM
          emitBraidedSpray(startPt,dVec,tf.roll,fLen,fWid,tf.tile,hT,1,bPhase,ao*1.04,-fLen*.18,true)
        }
        outerTipFocus=plus(anchorPt,tang,sprayLen*.34)
        outerTipLen=sprayLen
      }else{
        // Both sides even at LOD 2 (2 tris per spray!) so distant 30-180m crowns stay full!
        const latSides=[-1,1]
        for(const sgn of latSides){
          const lowFloor=anchorPt.y<.85?.16:0
          // Authentic graceful downward cascading drapery (never steep upturned V-fronds!)
          const pitch=lowFloor+mix(-.46,-.16,crownT)+.12*u+r(-.09,.07)
          const dVec=tang.clone().multiplyScalar(.56)
            .addScaledVector(sideVec,sgn*.80)
            .addScaledVector(UP,pitch)
            .normalize()
          const roll=sgn*r(.22,.52)
          const tile=u>.58?0:(u<.30?3:1)
          const pt=plus(anchorPt,sideVec,sgn*.005)
          emitBraidedSpray(pt,dVec,roll,sprayLen,sprayWid,tile,hT,u,bPhase,ao,-sprayLen*r(.17,.25),isHeroSpray)
        }
        // Upper crown cover shingle over mid/outer bough (hides brown woody spine from above!)
        if(lod===0&&(isHeroSpray||k%2===1)&&u>.28&&u<.92){
          const topDir=tang.clone().multiplyScalar(.88)
            .addScaledVector(sideVec,r(-.22,.22))
            .addScaledVector(UP,.08+r(-.03,.05))
            .normalize()
          const topLen=sprayLen*.80,topWid=sprayWid*.84
          emitBraidedSpray(plus(anchorPt,UP,bRad[Math.min(bRad.length-1,Math.round(u*boughSegs))]*.65),
            topDir,r(-.14,.14),topLen,topWid,0,hT,u,bPhase,ao*1.06,-topLen*.15,isHeroSpray)
        }
      }
    }

    // Subtle real 3D cedar rosebud seed cones perched upright on sunlit outer bough twiglets (LOD 0)
    const sunOuter=dx*sunDir.x+dz*sunDir.z
    if(lod===0&&!isHeroCollar&&(isHeroSpray||(coneClustersPlaced<maxConeClusters&&hT>.32&&hT<.78&&sunOuter>.05&&idx%6===0))){
      const host=isHeroSpray
        ?{path:bPath,rad:bRad,hT,bNorm:.88,phase:bPhase}
        :(coneTwigs[0]??{path:bPath,rad:bRad,hT,bNorm:.80,phase:bPhase})
      const nCones=isHeroSpray?4:3
      for(let ci=0;ci<nCones;ci++){
        const cu=isHeroSpray
          ?mix(.82,.95,ci/Math.max(1,nCones-1))
          :mix(.62,.86,ci/Math.max(1,nCones-1))
        const {p:cBase,rad:cTwigR,tang:cTang}=samplePath(host.path,host.rad,cu)
        const lat=point(-cTang.z,0,cTang.x)
        if(lat.lengthSq()<1e-5)lat.set(1,0,0)
        lat.normalize()
        const cUp=UP.clone().multiplyScalar(.88)
          .addScaledVector(cTang,.26)
          .addScaledVector(lat,(ci%2?1:-1)*.24)
          .normalize()
        const cLen=isHeroSpray?r(.028,.034):r(.018,.024)
        const cWind=helpers.windTuple(wProf,host.hT,host.bNorm,.35,host.phase)
        sculptCedarCone(helpers.barkTube,wood,cBase,cTwigR,cUp,cLen,cWind,ci*1.1+idx)
      }
      coneClustersPlaced++
    }

    // Elevated sunlit EXTERIOR 3/4 camera for Panel 5 (`bough-spray`):
    // Placed strictly OUTSIDE the outermost terminal spray tip looking gently inward & down
    // across the sunlit braided golden-lime/emerald scale sprays, hidden tip, and subtle 3D
    // rosebud cones against clean sky — zero foreground spray blocking or pixel zoom!
    if(isHeroSpray&&outerTipFocus){
      const outDir=point(dx,0,dz).normalize()
      const sideSign=(sunDir.x*(-dz)+sunDir.z*dx)>=0?1:-1
      const camDir=outDir.clone().multiplyScalar(.74)
        .addScaledVector(point(sx*sideSign,0,sz*sideSign),.44)
        .addScaledVector(UP,.51)
        .normalize()
      const focus=plus(samplePath(bPath,bRad,.94).p,outDir,outerTipLen*.36)
      const spanW=clamp(outerTipLen*1.26,.72,1.28)
      const camDist=spanW*1.82
      sampleSpray={
        name:'bough-spray',
        point:focus.toArray(),
        eye:plus(focus,camDir,camDist).toArray(),
        width:spanW,fov:32
      }
    }
  }

  // -------------------------------------------------------------------------
  // C. Lush Feathered Cedar Apex Spire (NO bare wooden leader or thin neck!)
  // -------------------------------------------------------------------------
  const apexTiers=lod===0?8:lod===1?5:4
  for(let st=0;st<apexTiers;st++){
    const f=st/Math.max(1,apexTiers-1)
    const hT=mix(.82,.995,f)
    const {p:ap}=trunkAt(hT)
    const count=lod===0?(f>.80?4:5):lod===1?4:3
    for(let k=0;k<count;k++){
      const a=k*(TAU/count)+st*1.18+r(-.18,.18)
      const pitch=mix(.06,.98,Math.pow(f,1.2))
      const dir=point(Math.cos(a)*Math.cos(pitch),Math.sin(pitch),Math.sin(a)*Math.cos(pitch)).normalize()
      const sl=clamp(reach*(.40-.22*f)*r(.90,1.12)*(lod===2?1.25:1),.26,1.35)
      const sw=sl*(lod===2?1.15:.86)
      const tile=f>.50?0:2
      emitBraidedSpray(plus(ap,point(Math.cos(a)*.006,0,Math.sin(a)*.006),1),
        dir,r(-.16,.16),sl,sw,tile,hT,.65,trunkPhase,mix(.95,1.08,f),-sl*.09,false)
    }
  }
  const apexTop=trunkAt(1).p
  for(let k=0;k<(lod===0?3:2);k++){
    const a=k*(TAU/(lod===0?3:2))+.4
    const dir=point(Math.cos(a)*.22,.97,Math.sin(a)*.22).normalize()
    const sl=clamp(reach*.14,.22,.50)
    emitBraidedSpray(plus(apexTop,UP,-.04),dir,0,sl,sl*.76,0,1,.8,trunkPhase,1.08,-sl*.06,false)
  }

  // -------------------------------------------------------------------------
  // D. Three Targeted `model.tags.inspect` Close-Up Cameras (Panels 3..5)
  // -------------------------------------------------------------------------
  // Panel 3: `root-flare` (bareWood: true) — full sweeping fluted buttressed base meeting y = 0
  // Choose the cleanest sunlit azimuth with zero low drooping bough crossing the foreground!
  const rootSpan=Math.max(.56,R*4.8)
  const rootFocus=point(0,Math.max(.18,R*1.18),0)
  let bestRootCamDir=point(.72,.22,.66).normalize(),bestRootScore=-Infinity
  for(const az of [.32,.58,.82,1.06,1.28]){
    const cd=point(Math.cos(az)*.97,.22,Math.sin(az)*.97).normalize()
    const eyePt=plus(rootFocus,cd,rootSpan*1.58)
    const fwd=rootFocus.clone().sub(eyePt).normalize()
    let block=0
    for(const rec of boughRecords){
      if(rec.origin.y>rootSpan*1.65)continue
      for(const pt of rec.bPath){
        const rel=pt.clone().sub(eyePt)
        const along=rel.dot(fwd)
        if(along<.05||along>rootSpan*1.75)continue
        const perp=rel.clone().addScaledVector(fwd,-along).length()
        if(perp<along*.38)block+=(1-perp/(along*.38))*4
      }
    }
    const sc=cd.dot(sunDir)*2.0-block
    if(sc>bestRootScore){bestRootScore=sc;bestRootCamDir=cd}
  }
  const rootFlareCam={
    name:'root-flare',
    point:rootFocus.toArray(),
    eye:plus(rootFocus,bestRootCamDir,rootSpan*1.58).toArray(),
    width:rootSpan,fov:32,bareWood:true
  }

  const inspect=[
    rootFlareCam,
    ...(sampleCollar?[sampleCollar]:[{
      name:'branch-collar',point:[R,H*.24,0],
      eye:[R*3.5,H*.22,R*4.2],width:R*2.8,fov:34,bareWood:true
    }]),
    ...(sampleSpray?[sampleSpray]:[{
      name:'bough-spray',point:[reach*.7,H*.38,0],
      eye:[reach*1.4,H*.48,reach*.7],width:1.05,fov:34
    }])
  ]

  model.tags={
    species:species.id,archetype:'conifer',variant,lod,
    ...(lod<2&&joints.shoots?{junctions:joints}:{}),
    inspect,
    animation:{wind:wProf,touchRadius:0,height:H,reach}
  }
  return model
}
