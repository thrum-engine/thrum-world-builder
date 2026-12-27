// Red-osier dogwood (Cornus sericea) — AAA crimson-stemmed riparian shrub module.
// Photographic 512x512 POT 2x2 leaf atlas derived strictly from MIT macro leaf
// scans (salal, flush, patina, notch) reshaped into smooth-margined ovate-acuminate
// dogwood blades with deeply impressed curving arcuate venation and subtle crimson
// tip/margin blush. True 3D anatomy: grounded sprawling stoloniferous stool with
// low arching leafy suckers, glossy crimson-red canes with pale transverse lenticels,
// collared strictly-opposite lateral woody forks, opposite pairs of 7-row traced
// photographic leaves on 3D crimson-olive petioles staged via LeafSpace, and real
// 3D flat-topped creamy-white flower cymes (branched 3D pedicels + clustered 4-petal
// 3D florets + exserted golden stamens, zero X-crossed billboards).
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {sources as mitSources} from '../files.mjs'
import {bleed,rawImage} from '../materials.mjs'
import {Model} from '../mesh.mjs'
import {junctionStats} from '../shoot-junction.mjs'
import {LeafSpace} from '../leaf-space.mjs'
import {leaf} from '../broadleaf.mjs'
import {clamp,mix,ramp,point,plus,scale,blend,noise,random,UP,TAU,still} from '../math.mjs'

const byte=v=>clamp(Math.round(v),0,255)

// Opaque textured 3D floral organ fabrics inside shared pnw-forbs.cutout.png
// (zero extra atlas memory beyond the dedicated 512x512 dogwood.cutout.png):
// - Slot 1 center: silky creamy-ivory veined petal tissue
// - Slot 5 bottom-right upper: golden-amber pollen/anther surface
// - Slot 5 bottom-right lower: pale-green calyx/ovary surface
const CREAM_PETAL_UV=[.340,.170,.410,.360]
const STAMEN_UV=[.388,.764,.486,.862]
const SEPAL_UV=[.388,.888,.486,.986]

// Compose a genuine 512x512 (2x2 of 256x256) photographic Red-osier dogwood
// (Cornus sericea) leaf atlas strictly from MIT macro leaf scans (salal, flush,
// patina, notch). Strips the source painted petiole cleanly, sculpts smooth
// entire-margined ovate-acuminate silhouettes, and impresses signature 6-pair
// curving arcuate Cornus venation + subtle autumn-crimson tip/rim blush while
// preserving real photographic cuticle grain and reticulate micro-venation.
async function compileDogwoodAtlas(outFile){
  const cell=256,W=cell*2
  const out=Buffer.alloc(W*W*4)

  const stages=[
    // 0: Mature deep riparian woodland green with deeply impressed arcuate veins
    {src:'salal',grade:[.86,1.08,.76],blush:.14,blushRgb:[166,34,38],widthScale:.348,pleat:.132,asym:.015,seed:107,nibble:false},
    // 1: Fresh bright spring-green young flush at outer shoot tips
    {src:'flush',grade:[.96,1.16,.72],blush:.05,blushRgb:[170,54,48],widthScale:.324,pleat:.112,asym:-.014,seed:223,nibble:false},
    // 2: Sun-drenched mature leaf with authentic Cornus sericea crimson tip & margin blush
    {src:'patina',grade:[.89,1.04,.74],blush:.56,blushRgb:[168,28,34],widthScale:.354,pleat:.138,asym:.018,seed:331,nibble:false},
    // 3: Weathered mature leaf from notch.png with clean interior sampling + subtle organic edge nibble
    {src:'notch',grade:[.86,1.04,.75],blush:.32,blushRgb:[158,32,36],widthScale:.338,pleat:.132,asym:-.016,seed:419,nibble:true}
  ]

  for(let idx=0;idx<4;idx++){
    const cfg=stages[idx]
    const ox=(idx%2)*cell,oy=Math.floor(idx/2)*cell
    const {data}=await sharp(join(mitSources,cfg.src+'.png'))
      .resize(cell,cell,{fit:'contain',background:{r:0,g:0,b:0,alpha:0}})
      .ensureAlpha().raw().toBuffer({resolveWithObject:true})

    // Measure photographed lamina bounds cleanly
    const rowBounds=[]
    let maxRowW=0
    for(let y=0;y<cell;y++){
      let l=cell,r=-1
      for(let x=0;x<cell;x++){
        if(data[(y*cell+x)*4+3]>127){if(x<l)l=x;r=x}
      }
      const w=r>=l?r-l+1:0
      rowBounds.push({l,r,w})
      if(w>maxRowW)maxRowW=w
    }
    let bladeTop=0,bladeBot=cell-1
    for(let y=0;y<cell;y++){if(rowBounds[y].w>maxRowW*.14){bladeTop=y;break}}
    for(let y=cell-1;y>=0;y--){if(rowBounds[y].w>maxRowW*.26){bladeBot=y;break}}

    // Use a strictly smooth, notch-free interior horizontal envelope per row so
    // notch.png's left-edge insect bite NEVER introduces a horizontal sampling seam!
    const smoothBounds=rowBounds.map((rb,y)=>{
      let lSafe=rb.l,rSafe=rb.r
      if(cfg.src==='notch'){
        // Mirror right-side safe half-width smoothly around leaf center, inset clear of left notch
        const center=cell*.50
        const safeHalf=Math.max(8,(rb.r-center)*.78)
        lSafe=Math.max(rb.l+2,Math.round(center-safeHalf))
        rSafe=Math.min(rb.r-2,Math.round(center+safeHalf))
        // Ensure zero opaque holes inside [lSafe..rSafe]
        while(lSafe<center&&data[(y*cell+lSafe)*4+3]<200)lSafe++
        while(rSafe>center&&data[(y*cell+rSafe)*4+3]<200)rSafe--
      }
      if(rSafe-lSafe<12){lSafe=rb.l;rSafe=rb.r}
      return {l:lSafe,r:rSafe,w:Math.max(4,rSafe-lSafe)}
    })

    const marginTop=10,marginBot=cell-10,destSpan=marginBot-marginTop
    const cellBuf=Buffer.alloc(cell*cell*4)

    for(let y=0;y<cell;y++){
      if(y<marginTop-2||y>marginBot+2)continue
      const t=clamp((marginBot-y)/destSpan,0,1) // 0=rounded-cuneate base, 1=acuminate tip
      // Full, smoothly rounded ovate-elliptic Cornus sericea contour with graceful acuminate apex
      const baseJoin=ramp(0,.05,t)
      const body=Math.sin(Math.pow(clamp(t,.001,.999),.73)*Math.PI)
      const roundness=1+.11*Math.exp(-(((t-.42)/.28)**2))
      const acuminate=1-.22*Math.pow(t,3.1)
      const halfW=mix(.026,cfg.widthScale*body*roundness*acuminate,baseJoin)

      // Subtle natural bilateral asymmetry (entire smooth margin — zero serrations!)
      const waveL=1+cfg.asym*Math.sin(t*4.9+cfg.seed)+.009*(noise(t*7.5,cfg.seed,503)-.5)
      const waveR=1-cfg.asym*Math.sin(t*4.5+cfg.seed+1.1)+.009*(noise(t*7.5,cfg.seed+9,509)-.5)
      const midShift=.006*Math.sin(t*Math.PI*1.35+cfg.seed)

      const srcY=clamp(Math.round(mix(bladeBot-4,bladeTop+5,Math.pow(t,.93))),bladeTop,bladeBot)
      const sb=smoothBounds[srcY]
      const srcCenter=(sb.l+sb.r)*.5
      const srcHalf=Math.max(4,(sb.w*.5)*.82)

      for(let x=0;x<cell;x++){
        const dx=(x+.5)/cell-.5-midShift
        const sideW=halfW*(dx<0?waveL:waveR)
        let edgePx=(sideW-Math.abs(dx))*cell
        if(edgePx<-1.2)continue

        // Stage 3: tiny authentic organic edge nibble along upper-left margin
        if(cfg.nibble&&dx<0){
          const nu=(x+.5)/cell,nv=(y+.5)/cell
          const nd=Math.hypot((nu-.20)/.036,(nv-.42)/.024)+.18*(noise(nu*54,nv*54,677)-.5)
          if(nd<1.0){
            edgePx=Math.min(edgePx,(nd-.93)*18)
            if(edgePx<-1.2)continue
          }
        }

        const alpha=byte(clamp((edgePx+1.2)/2.2)*255)
        if(alpha<4)continue

        const nx=clamp(dx/Math.max(1e-4,sideW),-1,1)
        const anx=Math.abs(nx)
        // Bilinear sample from interior of real MIT leaf scan (reticulate micro-venation + cuticle!)
        const fx=clamp(srcCenter+nx*srcHalf,sb.l+1,Math.max(sb.l+1,sb.r-1))
        const x0=Math.floor(fx),x1=Math.min(cell-1,x0+1),xf=fx-x0
        const o0=(srcY*cell+x0)*4,o1=(srcY*cell+x1)*4
        let cr=mix(data[o0],data[o1],xf)*cfg.grade[0]
        let cg=mix(data[o0+1],data[o1+1],xf)*cfg.grade[1]
        let cb=mix(data[o0+2],data[o1+2],xf)*cfg.grade[2]

        // Signature Cornus sericea deeply impressed ARCUATE venation!
        // 6 pairs of lateral veins leave the midrib at ~38 deg and bow strongly upward,
        // curving smoothly parallel to the leaf margin toward the acuminate apex.
        const midWidth=.026*(1-.62*t)+.007
        const midVein=Math.exp(-((anx/midWidth)**2))
        const veinCount=6.0
        const arcCoord=t-.54*Math.pow(anx,1.16)*(1-.48*t)
        const arcPhase=arcCoord*veinCount*Math.PI
        const veinBand=Math.exp(-Math.pow(Math.sin(arcPhase)/(.105+.042*anx),2))
        const arcMask=ramp(.03,.13,anx)*(1-ramp(.88,1.0,anx))*ramp(.04,.16,t)*(1-ramp(.86,.99,t))
        const arcVein=veinBand*arcMask

        // Subtle impressed furrow along each arcuate vein + sunlit pillowed inter-vein dome
        const furrow=-(midVein*.068+arcVein*.078)
        const dome=cfg.pleat*Math.sin(arcPhase+.38)*Math.sin(arcPhase+.38)*arcMask*(1-.28*anx)
        const veinWeight=clamp(midVein*.64+arcVein*.50)
        const veinR=152,veinG=180,veinB=94
        cr=mix(cr,veinR,veinWeight*.48)
        cg=mix(cg,veinG,veinWeight*.48)
        cb=mix(cb,veinB,veinWeight*.48)

        // Subtle crimson petiole-base flush right where the red 3D petiole enters the midrib
        const baseFlush=(1-ramp(0,.13,t))*Math.exp(-((anx/.24)**2))
        cr=mix(cr,158,baseFlush*.44);cg=mix(cg,44,baseFlush*.34);cb=mix(cb,42,baseFlush*.36)

        // Authentic Red-osier dogwood crimson-burgundy tip & margin blush
        if(cfg.blush>0){
          const rimW=ramp(.60,.98,anx)
          const tipW=ramp(.56,.96,t)
          const blotch=noise(x*.05+cfg.seed,y*.05+cfg.seed,821)
          const bMask=clamp((rimW*.62+tipW*.60-.14+.26*(blotch-.5))*cfg.blush*(1-veinWeight*.35),0,.76)
          cr=mix(cr,cfg.blushRgb[0],bMask)
          cg=mix(cg,cfg.blushRgb[1],bMask)
          cb=mix(cb,cfg.blushRgb[2],bMask)
        }

        const shade=clamp(.89+.15*t-.08*anx*anx+dome+furrow,.72,1.18)
        const d0=(y*cell+x)*4
        cellBuf[d0]=byte(cr*shade)
        cellBuf[d0+1]=byte(cg*shade)
        cellBuf[d0+2]=byte(cb*shade)
        cellBuf[d0+3]=alpha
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
  'dogwood-leaves':{
    file:'dogwood.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    traceGrid:2,
    sources:['salal','flush','patina','notch'],
    compile:dir=>compileDogwoodAtlas(join(dir,'dogwood.cutout.png'))
  }
}

export const spec={
  id:'dogwood',label:'Red-osier dogwood',scientific:'Cornus sericea',biome:'temperate',
  archetype:'shrub',layer:'shrub',variants:[0,1,2],
  atlas:['dogwood-leaves','pnw-forbs','pnw-bark'],
  foliageMat:'dogwood',accentMat:'pnwforbs',woodMat:'pnwbark',
  barkStrip:3,leafSlot:0,accentSlot:5,
  ranges:[4.0,12,48],pitch:1.38,crownRadius:.58,stemRadius:.045,soilDepth:.22,
  niche:{dy:[.06,2.1],slope:[0,.76],moisture:[.62,1],sun:[.30,1],shade:[0,.58],trail:.68,affinity:'waterline'},
  wind:{stem:.52,branch:.76,flutter:.80,gust:.78,touchRadius:.55},
  transmission:[.30,.64,.82,.28],roughness:{foliage:.75,accent:.64,wood:.50},
  forms:[
    {height:1.06,reach:.84,canes:6,suckers:4,arch:.48,blossom:.78,woodTint:[1.0,.30,.24],opposite:true},
    {height:1.54,reach:1.12,canes:7,suckers:5,arch:.54,blossom:.82,woodTint:[1.0,.29,.23],opposite:true},
    {height:1.98,reach:1.32,canes:8,suckers:5,arch:.58,blossom:.68,woodTint:[.98,.28,.22],opposite:true}
  ],
  estMeshKiB:640
}

// ---------------------------------------------------------------------------
// Dogwood-specific 3D floral organ & cyme helpers (isolated in dogwood.mjs)
// ---------------------------------------------------------------------------

function axisFrame(axis){
  const a=axis.clone().normalize()
  const u=point().crossVectors(a,Math.abs(a.y)>.92?point(1,0,0):UP).normalize()
  const v=point().crossVectors(a,u).normalize()
  return {a,u,v}
}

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

// Sculpt one compact, luminous true 3D 4-petal Cornus sericea floret:
//   - Solid 3D green inferior ovary/calyx cup embedded into the pedicel apex
//   - 4 fuller spreading creamy-white 3D petals in a crisp 4-fold cross (compact mesh!)
//   - Central warm yellow-green nectar disc + 4 exserted 3D filaments & golden anthers
function sculptDogwoodFloret(surf,origin,axisDir,cfg={}){
  const {radius=.0104,wind=still,lod=0,phase=0}=cfg
  const {a:up,u:right,v:fwd}=axisFrame(axisDir)
  const petalCol=[1.10,1.08,.99]
  const clawCol=[.99,.98,.86]
  const calyxCol=[.86,1.02,.76]
  const stamenCol=[1.08,.96,.52]

  // 1. Solid 3D green inferior ovary/calyx cup overlapping pedicel tip (zero gap!)
  const cupBase=plus(origin,up,-radius*.12)
  emitSmallOvoid(surf,plus(cupBase,up,radius*.14),up,radius*.20,radius*.22,3,2,SEPAL_UV,calyxCol,wind)
  const throat=plus(origin,up,radius*.24)

  // 2. Four crisp spreading creamy-white 3D petals (iconic 4-merous Cornus cross!)
  const pLen=radius*(lod===1?1.24:1.12)
  const pWid=radius*(lod===1?.66:.62)
  for(let p=0;p<4;p++){
    const az=phase+p*(TAU/4)
    const radDir=right.clone().multiplyScalar(Math.cos(az)).addScaledVector(fwd,Math.sin(az)).normalize()
    const side=point().crossVectors(up,radDir).normalize()
    const anchor=plus(throat,radDir,radius*.08).addScaledVector(up,p*.00005)
    const rows=1
    const cols=1

    const posAt=(t,sx)=>{
      const env=t>=.999?0:Math.max(.28,Math.sin(Math.pow(t,.68)*Math.PI))
      const hw=pWid*.5*env
      const out=pLen*t
      const arch=pLen*(.22*Math.sin(t*Math.PI*.84)-.14*t*t)
      const cup=pWid*.12*sx*sx*Math.sin(t*Math.PI)
      return plus(anchor,radDir,out).addScaledVector(side,sx*hw).addScaledVector(up,arch+cup)
    }

    const ringStarts=[]
    for(let j=0;j<rows;j++){
      const t=j/rows
      const col=blend(clawCol,petalCol,ramp(.04,.52,t))
      ringStarts.push(surf.count)
      for(let i=0;i<=cols;i++){
        const u=i/cols,sx=(u-.5)*2
        const q=posAt(t,sx)
        const dt=posAt(Math.min(.98,t+.02),sx).sub(posAt(Math.max(0,t-.02),sx))
        const ds=posAt(t,Math.min(1,sx+.05)).sub(posAt(t,Math.max(-1,sx-.05)))
        const n=point().crossVectors(dt,ds).normalize()
        if(n.dot(up)<.24)n.addScaledVector(up,.55).normalize()
        surf.vertex(q,n,mix(CREAM_PETAL_UV[0],CREAM_PETAL_UV[2],u),mix(CREAM_PETAL_UV[3],CREAM_PETAL_UV[1],t),
          scale(col,.94+.12*t),wind)
        if(i&&j){
          const b=surf.count-1
          const stride=cols+1
          surf.quad(b-stride-1,b-1,b,b-stride)
        }
      }
    }
    const tipPt=posAt(1,0)
    const tipN=up.clone().multiplyScalar(.90).addScaledVector(radDir,.42).normalize()
    const tipIdx=surf.vertex(tipPt,tipN,mix(CREAM_PETAL_UV[0],CREAM_PETAL_UV[2],.5),CREAM_PETAL_UV[1],scale(petalCol,1.06),wind)
    const lastRing=ringStarts[rows-1]
    for(let i=0;i<cols;i++){
      surf.i.push(lastRing+i,tipIdx,lastRing+i+1)
    }
  }

  // 3. Central nectar disc + 4 exserted 3D filaments topped with golden anthers
  const discPos=plus(throat,up,radius*.07)
  emitSmallOvoid(surf,discPos,up,radius*.18,radius*.11,4,2,STAMEN_UV,[.98,.99,.56],wind)
  if(lod===0){
    for(let k=0;k<4;k++){
      const a=phase+(k+.5)*(TAU/4)
      const fBase=plus(discPos,right,Math.cos(a)*radius*.09).addScaledVector(fwd,Math.sin(a)*radius*.09)
      const fDir=right.clone().multiplyScalar(Math.cos(a)*.46)
        .addScaledVector(fwd,Math.sin(a)*.46)
        .addScaledVector(up,.93).normalize()
      const tip=plus(fBase,fDir,radius*.74)
      emitStamenFilament(surf,fBase,tip,radius*.036,radius*.024,CREAM_PETAL_UV,petalCol,wind)
      emitSmallOvoid(surf,tip,fDir,radius*.085,radius*.098,3,2,STAMEN_UV,scale(stamenCol,1.12),wind)
    }
  }
}

// Sculpt a genuine 3D flat-topped creamy-white Cornus sericea flower cyme!
// Compact, dense corymbose dome: 1 central + 5 inner ring + 5 outer branched rays x 2
// = 16 lush 4-petal 3D florets on branched 3D pedicels (reads clearly at play scale
// AND close up, with zero X-crossed billboards!).
function sculptDogwoodCyme(wood,accent,origin,upDir,cfg,helpers){
  const {radius=.044,pedLen=.036,floretScale=1,wind=still,lod=0,r,strip=3,woodTint=[.98,.28,.23]}=cfg
  const {barkTube}=helpers
  const {a:up,u:right,v:fwd}=axisFrame(upDir)
  const pedBaseCol=blend(woodTint,[.52,.64,.30],.40)
  const pedTipCol=[.56,.72,.34]
  const pedSides=3

  // 1. Sturdy 3D peduncle rising proudly above the terminal opposite leaves into the cyme hub
  const startPt=plus(origin,up,-.004)
  const hub=plus(origin,up,pedLen)
  const midPed=plus(origin,up,pedLen*.52).addScaledVector(right,r(-.002,.002))
  barkTube(wood,[startPt,midPed,hub],[.0026,.0021,.0019],lod===0?4:3,strip,{
    tile:.12,color:t=>blend(pedBaseCol,pedTipCol,t),wind:()=>wind
  })

  // 2. Dense central cushion (1 center floret + 4 tight inner ring florets at LOD 0)
  const domeTop=plus(hub,up,radius*.46)
  const centerSub=plus(hub,up,radius*.20)
  barkTube(wood,[plus(hub,up,-.002),centerSub,domeTop],[.0016,.00145,.0013],pedSides,strip,{
    tile:.10,color:()=>pedTipCol,wind:()=>wind
  })
  sculptDogwoodFloret(accent,domeTop,up,{radius:.0120*floretScale*r(.94,1.08),wind,lod,phase:r(0,TAU)})

  const innerCount=lod===0?3:0
  const baseAz=r(0,TAU)
  for(let k=0;k<innerCount;k++){
    const a=baseAz+k*(TAU/innerCount)+r(-.14,.14)
    const radial=right.clone().multiplyScalar(Math.cos(a)).addScaledVector(fwd,Math.sin(a))
    const tip=plus(hub,up,radius*.43).addScaledVector(radial,radius*.43*r(.90,1.08))
    barkTube(wood,[centerSub,tip],[.0014,.00125],pedSides,strip,{tile:.10,color:()=>pedTipCol,wind:()=>wind})
    const fAxis=up.clone().multiplyScalar(.94).addScaledVector(radial,.26).normalize()
    sculptDogwoodFloret(accent,tip,fAxis,{radius:.0122*floretScale*r(.92,1.08),wind,lod,phase:r(0,TAU)})
  }

  // 3. Branched outer corymbose rays (4 primary rays -> 2 secondary 3D pedicels each -> lush flat dome!)
  const rayCount=lod===0?4:3
  for(let m=0;m<rayCount;m++){
    const az=baseAz+(m+.5)*(TAU/rayCount)+r(-.12,.12)
    const radial=right.clone().multiplyScalar(Math.cos(az)).addScaledVector(fwd,Math.sin(az)).normalize()
    const tang=point().crossVectors(up,radial).normalize()
    const rayFork=plus(hub,up,radius*.20).addScaledVector(radial,radius*.52*r(.92,1.08))
    barkTube(wood,[plus(hub,up,-.002),rayFork],[.00165,.0014],pedSides,strip,{
      tile:.10,color:t=>blend(pedBaseCol,pedTipCol,.5+.5*t),wind:()=>wind
    })

    const subCount=lod===0?2:1
    for(let s=0;s<subCount;s++){
      const spreadFrac=subCount===1?0:(s===0?-1:1)
      const subOut=radial.clone().multiplyScalar(.82)
        .addScaledVector(tang,spreadFrac*.56).normalize()
      const reachOut=radius*.86*r(.92,1.06)
      const flatH=radius*.35*r(.92,1.08)
      const tip=plus(hub,up,flatH).addScaledVector(subOut,reachOut)
      barkTube(wood,[rayFork,tip],[.0014,.00125],pedSides,strip,{
        tile:.10,color:()=>pedTipCol,wind:()=>wind
      })
      const fAxis=up.clone().multiplyScalar(.90).addScaledVector(subOut,.36).normalize()
      sculptDogwoodFloret(accent,tip,fAxis,{
        radius:.0108*floretScale*(lod===1?1.24:1)*r(.92,1.10),wind,lod,phase:r(0,TAU)
      })
    }
  }

  return {hub,domeCenter:plus(hub,up,radius*.32)}
}

// ---------------------------------------------------------------------------
// Custom AAA Red-osier dogwood (Cornus sericea) procedural generator
// ---------------------------------------------------------------------------
export function grow(species,variant,lod=0,env=null,helpers){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const {barkTube,growWoodStem,emitStalk,sprayFrame,windTuple,defaultFourPanelForms}=helpers
  const r=random('dogwood-aaa',variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const foliage=model.part(species.foliageMat)
  const accent=species.accentMat&&lod<2?model.part(species.accentMat):null
  const leafForms=env?.leafForms?.length>=4?env.leafForms:defaultFourPanelForms()
  const activeForms=lod===0
    ?leafForms.map(f=>f.length>=7?[f[0],f[2],f[4],f[6]]:f)
    :leafForms.map(f=>f.length>=7?[f[0],f[3],f[6]]:f)

  const {height:H,reach,canes,suckers=5,arch,blossom=.78,woodTint}=form
  const strip=species.barkStrip??3
  const wProf=species.wind
  const joints=junctionStats()
  const space=new LeafSpace()

  const caneCount=lod===0?canes:lod===1?Math.max(4,Math.round(canes*.62)):Math.max(3,Math.round(canes*.45))
  const suckerCount=lod===0?suckers:lod===1?Math.max(2,Math.round(suckers*.5)):1
  const caneSegs=lod===0?8:lod===1?6:5
  const caneSides=lod===0?6:lod===1?5:4
  const twigSides=lod===0?5:4
  const shrubScale=mix(1.02,1.30,clamp((H-1.0)/1.0))

  // Glossy crimson bark ramp: weathered burgundy at basal stool -> vibrant glossy crimson-red canes -> scarlet shoots
  const stoolBark=[.62,.21,.17]
  const crimsonBark=woodTint
  const youngShootBark=[Math.min(1,woodTint[0]*1.02),Math.min(1,woodTint[1]*1.10),Math.min(1,woodTint[2]*1.08)]
  const petioleCol=[.84,.26,.21]
  const caneColor=(ageScale,u)=>u<.14
    ?scale(blend(stoolBark,crimsonBark,u/.14),ageScale)
    :scale(blend(crimsonBark,youngShootBark,(u-.14)/.86),ageScale)

  // 1. Grounded, sprawling stoloniferous woody rootstock stool!
  //    Organic gnarled horizontal-creeping rootstock crowns & arched basal stolons
  //    curving smoothly back into the soil at y = -0.05 (zero flat cut bottoms or
  //    boxy central cylinders!).
  const stolonTips=[]
  const stolonCount=lod===0?Math.max(5,suckerCount):lod===1?3:2
  for(let k=0;k<stolonCount;k++){
    const sa=k*(TAU/stolonCount)+r(-.24,.24)+.20
    const sLen=reach*r(.26,.38)
    const sx=Math.cos(sa),sz=Math.sin(sa)
    const swX=-sz,swZ=sx
    const bend=r(-.04,.04)
    // Arch organically out of the buried central rootstock (-0.045) -> low creeping knuckle (+0.028) -> rooted tip (-0.048)
    const sPath=[
      point(-sx*.035,-.048,-sz*.035),
      point(sx*.045+swX*bend*.3,.014+r(-.004,.006),sz*.045+swZ*bend*.3),
      point(sx*sLen*.38+swX*bend*.7,.028+r(-.004,.008),sz*sLen*.38+swZ*bend*.7),
      point(sx*sLen*.72+swX*bend*1.0,.012+r(-.004,.006),sz*sLen*.72+swZ*bend*1.0),
      point(sx*sLen+swX*bend*.9,-.048,sz*sLen+swZ*bend*.9)
    ]
    const sR0=.018+.003*variant
    const sRads=[sR0*1.18,sR0*1.12,sR0*.92,sR0*.70,sR0*.44]
    barkTube(wood,sPath,sRads,lod===0?7:5,strip,{
      cap:true,aspect:1.10,
      flute:(_,__,a)=>1+.10*Math.cos(a*3+k),
      color:t=>blend(stoolBark,crimsonBark,clamp(t*.70)),
      wind:()=>still
    })
    stolonTips.push({pt:sPath[2].clone(),az:sa,rad:sRads[2]})
  }

  // Secondary interlocking root buttress ribs bridging between stolons at soil level
  if(lod<2){
    for(let k=0;k<3;k++){
      const ka=k*(TAU/3)+.75+r(-.2,.2)
      const bx=Math.cos(ka),bz=Math.sin(ka)
      const rPath=[
        point(-bx*.07,-.045,-bz*.07),
        point(0,.022+k*.003,0),
        point(bx*.12,-.045,bz*.12)
      ]
      barkTube(wood,rPath,[.016,.024+.004*variant,.013],6,strip,{
        cap:true,aspect:1.10,color:stoolBark,wind:()=>still
      })
    }
  }

  let sampleFork=null,sampleCyme=null,sampleLeafPair=null
  let bestLeafScore=-Infinity,bestCymeScore=-Infinity
  let cymeCount=0
  const sunDir=point(.62,.72,.48).normalize()
  const maxCymes=lod===0?6:4

  // Emit strictly OPPOSITE pairs of 7-row traced photographic dogwood leaves on slender
  // curved 3D petioles along a cane, lateral shoot, or low arching sucker, staged via LeafSpace!
  function emitOppositeLeaves(path,radii,phase,hBase,nodes,{isLateral=false,isSucker=false,hasCyme=false,shootScale=1,skipU=[]}={}){
    const segs=path.length-1
    const uStart=isSucker?.12:(isLateral?.16:.20)
    const uEnd=hasCyme?.88:.98
    for(let n=0;n<nodes;n++){
      const u=nodes===1?uEnd:mix(uStart,uEnd,n/(nodes-1))
      // Avoid planting leaf petioles directly on top of a woody lateral branch collar
      if(skipU.some(su=>Math.abs(u-su)<.085))continue
      const fi=u*segs,si=Math.min(segs-1,Math.floor(fi)),fu=fi-si
      const p=path[si].clone().lerp(path[si+1],fu)
      const stemR=mix(radii[si],radii[si+1],fu)
      const tang=path[si+1].clone().sub(path[si]).normalize()
      const side=point(-tang.z,0,tang.x)
      if(side.lengthSq()<1e-5)side.set(1,0,0)
      side.normalize()
      const upShoot=point().crossVectors(side,tang).normalize()
      if(upShoot.y<0){upShoot.negate();side.negate()}

      const hNorm=clamp(hBase+u*(1-hBase))
      const baseW=windTuple(wProf,hNorm,clamp(u*.72),0,phase)

      const decussateTwist=isLateral?(n%2?.22:-.22):(n%2?.40:-.40)
      const pairAxis=side.clone().multiplyScalar(Math.cos(decussateTwist))
        .addScaledVector(upShoot,Math.sin(decussateTwist)*.45).normalize()
      const isTerminalPair=n===nodes-1&&!hasCyme

      const sides=lod===2&&n%2===1?[1]:[-1,1]
      const leafPairOrigins=[]

      for(const sgn of sides){
        const fwdWeight=isTerminalPair?.54:(isLateral?.34:.28)
        const liftWeight=isSucker?.24:mix(.18,-.10,u)+r(-.08,.10)
        const rawDir=tang.clone().multiplyScalar(fwdWeight)
          .addScaledVector(pairAxis,sgn*.90)
          .addScaledVector(UP,liftWeight).normalize()
        const {along,across,normal}=sprayFrame(rawDir,UP)

        const baseSize=(isSucker?.154:isLateral?.150:.172)*shrubScale*shootScale
        const sizeScale=mix(1.12,.84,u)*r(.90,1.12)*(lod===2?1.36:lod===1?1.14:1)
        const targetSize=baseSize*sizeScale

        const placed=lod===0
          ?space.sprout(p,{dir:along,across,face:normal,size:targetSize,curl:-.16,width:.35})
          :{dir:along,across,face:normal,size:targetSize,reach:.14}

        // Slender 3D crimson-olive petiole connecting opposite node -> rounded blade base!
        const petLen=clamp(placed.size*clamp(placed.reach??.14,.12,.20),.014,.028)
        const bladeBase=plus(p,placed.dir,petLen)
        if(lod<2){
          const petTip=plus(bladeBase,placed.dir,.006)
          emitStalk(wood,p,petTip,Math.max(.0018,Math.min(.0024,stemR*.42)),.0013,strip,petioleCol,baseW,baseW)
        }

        const rDist=Math.hypot(p.x,p.z)/Math.max(.45,reach)
        const sunlit=clamp(hNorm*.58+rDist*.52)
        const stRoll=r()
        const slot=u>.84&&stRoll<.54?1
          :sunlit>.58&&stRoll<.50?2
            :stRoll<.16?3:0

        const ao=mix(.78,1.06,sunlit)
        const tint=[ao*r(.94,1.04),ao*r(.96,1.06),ao*r(.92,1.02)]
        const bladeStart=lod<2?bladeBase:p
        const curl=lod===2?r(-.16,-.04):r(-.24,-.08)
        const cup=lod===2?r(.06,.12):r(.11,.20)
        const turn=lod===2?r(-.08,.08):r(-.16,.16)

        leaf(foliage,activeForms[slot],bladeStart,placed.dir.clone().multiplyScalar(placed.size),
          placed.across,placed.face,tint,baseW,curl,cup,turn)

        leafPairOrigins.push({node:p.clone(),base:bladeStart.clone(),dir:placed.dir.clone(),face:placed.face.clone(),across:placed.across.clone(),size:placed.size,slot})
      }

      if(lod===0&&leafPairOrigins.length===2&&n>=nodes-2){
        const rOut=Math.hypot(p.x,p.z)
        const sunFacing=p.x*sunDir.x+p.z*sunDir.z
        const score=rOut*1.6+sunFacing*1.2+(p.y/H)*.6+(isLateral?.35:0)
        if(score>bestLeafScore&&rOut>reach*.55){
          bestLeafScore=score
          const a=leafPairOrigins[0],b=leafPairOrigins[1]
          const outRad=point(p.x,0,p.z).normalize()
          const focus=p.clone().addScaledVector(a.dir,a.size*.22).addScaledVector(b.dir,b.size*.22)
          const camDir=outRad.clone().multiplyScalar(.74).addScaledVector(UP,.58).addScaledVector(sunDir,.28).normalize()
          sampleLeafPair={
            name:'opposite-leaves',
            point:focus.toArray(),
            eye:plus(focus,camDir,.28).toArray(),
            width:.26,fov:38
          }
        }
      }
    }
  }

  // 2. Grow arching glossy crimson primary canes + sprawling low leafy riparian suckers!
  const totalCanes=caneCount+suckerCount
  for(let c=0;c<totalCanes;c++){
    const isSucker=c>=caneCount
    const isCenter=!isSucker&&c===0
    const stolon=isSucker?stolonTips[(c-caneCount)%stolonTips.length]:null
    const az=isSucker
      ?(stolon?stolon.az+r(-.22,.22):(c-caneCount)*(TAU/Math.max(1,suckerCount))+r(-.32,.32))
      :c*(TAU/caneCount)+r(-.24,.24)+.28
    const cH=isSucker?H*r(.36,.58):isCenter?H*r(.84,.98):H*r(.76,1.08)
    const cR=isSucker?reach*r(.56,.86):isCenter?reach*r(.38,.56):reach*r(.80,1.16)
    const stoolR=isCenter?r(.022,.050):r(.055,.125)
    const bx=isSucker&&stolon?stolon.pt.x:Math.cos(az)*stoolR
    const bz=isSucker&&stolon?stolon.pt.z:Math.sin(az)*stoolR
    const dx=Math.cos(az),dz=Math.sin(az)
    const sideX=-dz,sideZ=dx
    const cPhase=r(.05,.95)
    const segs=isSucker?Math.max(5,caneSegs-3):caneSegs
    const caneR0=isSucker?(.0060+.0016*H):(.0096+.0032*cH)

    const cPath=[],cRad=[]
    let bend=r(-.07,.07)
    for(let s=0;s<=segs;s++){
      const u=s/segs
      const out=cR*Math.pow(u,isSucker?.74:.88)
      const riseAngle=Math.PI*(.52+arch*.28)
      const rise=s===0?(isSucker?-.015:-.045):cH*Math.sin(u*riseAngle)/Math.max(.35,Math.sin(riseAngle))
      bend+=r(-.035,.035)*(1-u*.35)
      const wobble=s===0||lod===2?0:bend*cR*Math.sin(u*Math.PI)
      const yKink=s===0||lod===2?0:r(-.018,.018)*cH*Math.sin(u*Math.PI)
      const yVal=s===0?(isSucker?stolon?.pt.y-.012:-.045):Math.max(.025,rise+yKink)
      cPath.push(point(bx+dx*out+sideX*wobble,yVal,bz+dz*out+sideZ*wobble))
      const flare=s===0?1.46:s===1?1.16:1
      const nodeSwell=lod<2&&s>1&&s<segs&&s%2===0?1.07:1
      cRad.push(Math.max(.0026,caneR0*Math.pow(1-u*.74,.84)*flare*nodeSwell))
    }

    for(let s=1;s<cPath.length;s++)space.path([cPath[s-1],cPath[s]],cRad[s-1]*1.35)
    const ageScale=isSucker?1.04:r(.94,1.08)
    const caneSocket=growWoodStem(wood,cPath,cRad,isSucker?twigSides:caneSides,strip,{
      cap:true,tile:.26,
      color:u=>caneColor(ageScale,u),
      wind:u=>u<=.05||cPath[Math.min(segs,Math.round(u*segs))].y<=.002?still:windTuple(wProf,u,u*.68,0,cPhase)
    },{support:lod<2,report:joints})

    if(isSucker&&lod<2){
      const fu=.44
      const fi=fu*segs,si=Math.min(segs-1,Math.floor(fi)),ff=fi-si
      const origin=cPath[si].clone().lerp(cPath[si+1],ff)
      const parentR=mix(cRad[si],cRad[si+1],ff)
      const caneTang=cPath[si+1].clone().sub(cPath[si]).normalize()
      const caneAz=Math.atan2(caneTang.z,caneTang.x)
      for(const sgn of [-1,1]){
        const fAz=caneAz+sgn*r(.55,.92)
        const fLen=cR*r(.34,.48)
        const fRise=cH*r(.18,.32)
        const fPath=[
          origin.clone(),
          plus(origin,point(Math.cos(fAz)*fLen*.5,fRise*.58,Math.sin(fAz)*fLen*.5),1),
          plus(origin,point(Math.cos(fAz)*fLen,fRise*.92,Math.sin(fAz)*fLen),1)
        ]
        const fR0=Math.max(.0022,parentR*.56)
        const fRad=[fR0,fR0*.72,Math.max(.0016,fR0*.44)]
        growWoodStem(wood,fPath,fRad,twigSides,strip,{
          cap:true,aspect:1.08,
          color:u=>scale(blend(crimsonBark,youngShootBark,.4+.6*u),ageScale),
          wind:u=>windTuple(wProf,clamp(fu*.5+u*.3),clamp(fu*.5+u*.2),0,cPhase)
        },{parent:caneSocket,detail:lod===0,report:joints})
        emitOppositeLeaves(fPath,fRad,cPhase,fu*.5,lod===0?3:2,{isLateral:true,isSucker:true,shootScale:.94})
      }
    }

    const forkUs=[]
    if(!isSucker){
      const nodeTiers=lod===0?3:lod===1?2:1
      for(let tier=0;tier<nodeTiers;tier++){
        const fu=nodeTiers===1?.48:mix(.20,.68,tier/(nodeTiers-1))
        forkUs.push(fu)
        const fi=fu*segs,si=Math.min(segs-1,Math.floor(fi)),ff=fi-si
        const origin=cPath[si].clone().lerp(cPath[si+1],ff)
        const parentR=mix(cRad[si],cRad[si+1],ff)
        const caneTang=cPath[si+1].clone().sub(cPath[si]).normalize()
        const caneAz=Math.atan2(caneTang.z,caneTang.x)

        const tierSkew=tier%2===0?0:.22
        const forkSides=lod===2?[tier%2?1:-1]:[-1,1]
        for(const sgn of forkSides){
          const fAz=caneAz+sgn*r(.56,.96)+tierSkew*sgn
          const fLen=cR*r(.38,.58)*(1-.18*fu)
          const fRise=cH*r(.14,.28)*(1-.24*fu)
          const fOutX=Math.cos(fAz),fOutZ=Math.sin(fAz)
          const midWob=r(-.05,.05)*fLen
          const fPath=[
            origin.clone(),
            plus(origin,point(fOutX*fLen*.34-fOutZ*midWob,fRise*.44,fOutZ*fLen*.34+fOutX*midWob),1),
            plus(origin,point(fOutX*fLen*.68-fOutZ*midWob*.5,fRise*.78,fOutZ*fLen*.68+fOutX*midWob*.5),1),
            plus(origin,point(fOutX*fLen,fRise*(.96-arch*.18),fOutZ*fLen),1)
          ]
          const fR0=Math.max(.0024,parentR*.56)
          const fRad=[fR0,fR0*.76,fR0*.54,Math.max(.0016,fR0*.38)]

          const latSocket=growWoodStem(wood,fPath,fRad,twigSides,strip,{
            cap:true,tile:.22,
            color:u=>scale(blend(crimsonBark,youngShootBark,.35+.65*u),ageScale),
            wind:u=>windTuple(wProf,clamp(fu+u*(1-fu)),clamp(fu*.68+u*.24),0,cPhase)
          },{parent:lod<2?caneSocket:null,detail:lod===0,support:lod===0&&tier===0&&c%2===0,report:lod<2?joints:null})

          for(let k=1;k<fPath.length;k++)space.path([fPath[k-1],fPath[k]],fRad[k-1]*1.2)

          // Sunlit bare-wood opposite collared cane fork for Panel 3 (aligned cleanly
          // perpendicular to the opposite branch pair so BOTH swollen collars frame cleanly!)
          if(lod===0&&!sampleFork&&tier===1&&sgn===1&&origin.x*sunDir.x+origin.z*sunDir.z>-.02){
            const caneOut=point(Math.cos(caneAz),0,Math.sin(caneAz)).normalize()
            const forkViewDir=caneOut.clone().multiplyScalar(.72)
              .addScaledVector(sunDir,.44)
              .addScaledVector(UP,.10).normalize()
            sampleFork={
              name:'cane-fork',
              point:plus(origin,caneTang,.018).toArray(),
              eye:plus(origin,forkViewDir,.155).toArray(),
              width:.15,fov:34,bareWood:true
            }
          }

          if(latSocket&&lod===0){
            const subOrigin=fPath[1].clone().lerp(fPath[2],.45)
            const subR0=Math.max(.0020,fRad[1]*.58)
            for(const ss of [-1,1]){
              const sAz=fAz+ss*r(.52,.82)
              const sLen=fLen*r(.40,.54)
              const sPath=[
                subOrigin.clone(),
                plus(subOrigin,point(Math.cos(sAz)*sLen*.52,fRise*.26,Math.sin(sAz)*sLen*.52),1),
                plus(subOrigin,point(Math.cos(sAz)*sLen,fRise*.40,Math.sin(sAz)*sLen),1)
              ]
              const sRad=[subR0,subR0*.70,Math.max(.0015,subR0*.45)]
              growWoodStem(wood,sPath,sRad,4,strip,{
                cap:true,aspect:1.08,
                color:()=>scale(youngShootBark,ageScale),
                wind:u=>windTuple(wProf,clamp(fu+.2+u*.2),clamp(fu*.7+.2+u*.1),0,cPhase)
              },{parent:latSocket,detail:true,report:joints})
              emitOppositeLeaves(sPath,sRad,cPhase,clamp(fu+.15),2,{isLateral:true,shootScale:.92})
            }
          }

          // Upper outer flowering lateral shoots carry dense flat-topped 3D creamy-white cymes!
          const wantCyme=!!accent&&cymeCount<maxCymes&&tier===nodeTiers-1&&(r()<blossom*(lod===0?.65:.42))
          emitOppositeLeaves(fPath,fRad,cPhase,fu,lod===0?4:lod===1?2:2,{
            isLateral:true,hasCyme:wantCyme,shootScale:mix(1.08,.92,fu)
          })

          if(wantCyme){
            const tipPt=fPath.at(-1)
            const tipTang=tipPt.clone().sub(fPath.at(-2)).normalize()
            const cymeUp=tipTang.clone().multiplyScalar(.30).addScaledVector(UP,.95).normalize()
            const tipW=windTuple(wProf,clamp(fu+.35),clamp(fu*.7+.28),.22,cPhase)
            const cRad=.044*shrubScale*r(.94,1.10)
            const {domeCenter}=sculptDogwoodCyme(wood,accent,tipPt,cymeUp,{
              radius:cRad,pedLen:.034*shrubScale*r(.92,1.10),floretScale:shrubScale,wind:tipW,lod,r,strip,woodTint
            },helpers)
            cymeCount++

            const score=Math.hypot(tipPt.x,tipPt.z)*1.5+(tipPt.y/H)*1.2+(tipPt.x*sunDir.x+tipPt.z*sunDir.z)
            if(lod===0&&score>bestCymeScore){
              bestCymeScore=score
              const outRad=point(tipPt.x,0,tipPt.z)
              if(outRad.lengthSq()<1e-4)outRad.set(1,0,0)
              else outRad.normalize()
              const camDir=outRad.clone().multiplyScalar(.68).addScaledVector(UP,.66).addScaledVector(sunDir,.26).normalize()
              sampleCyme={
                name:'dogwood-cyme',
                point:domeCenter.toArray(),
                eye:plus(domeCenter,camDir,.150).toArray(),
                width:.13,fov:38
              }
            }
          }
        }
      }
    }

    // Almost every primary cane tip bears a lush terminal creamy-white flat-topped cyme!
    const caneHasCyme=!!accent&&!isSucker&&cymeCount<maxCymes&&(cymeCount===0||r()<blossom*(lod===0?.92:.65))
    const caneNodes=lod===0?(isSucker?4:(variant===0?6:7)):lod===1?(isSucker?3:4):3
    emitOppositeLeaves(cPath,cRad,cPhase,0,caneNodes,{
      isSucker,hasCyme:caneHasCyme,shootScale:isSucker?.98:1.08,skipU:forkUs
    })

    if(caneHasCyme){
      const tipPt=cPath.at(-1)
      const tipTang=tipPt.clone().sub(cPath.at(-2)).normalize()
      const cymeUp=tipTang.clone().multiplyScalar(.24).addScaledVector(UP,.97).normalize()
      const tipW=windTuple(wProf,1,.78,.25,cPhase)
      const cRad=.048*shrubScale*r(.94,1.12)
      const {domeCenter}=sculptDogwoodCyme(wood,accent,tipPt,cymeUp,{
        radius:cRad,pedLen:.038*shrubScale*r(.92,1.10),floretScale:shrubScale,wind:tipW,lod,r,strip,woodTint
      },helpers)
      cymeCount++

      const score=Math.hypot(tipPt.x,tipPt.z)*1.6+(tipPt.y/H)*1.4+(tipPt.x*sunDir.x+tipPt.z*sunDir.z)
      if(lod===0&&score>bestCymeScore){
        bestCymeScore=score
        const outRad=point(tipPt.x,0,tipPt.z)
        if(outRad.lengthSq()<1e-4)outRad.set(1,0,0)
        else outRad.normalize()
        const camDir=outRad.clone().multiplyScalar(.66).addScaledVector(UP,.68).addScaledVector(sunDir,.26).normalize()
        sampleCyme={
          name:'dogwood-cyme',
          point:domeCenter.toArray(),
          eye:plus(domeCenter,camDir,.158).toArray(),
          width:.14,fov:38
        }
      }
    }
  }

  if(!sampleFork){
    sampleFork={name:'cane-fork',point:[0,H*.42,0],eye:[.22,H*.48,.22],width:.22,fov:34,bareWood:true}
  }
  if(!sampleCyme){
    sampleCyme={name:'dogwood-cyme',point:[0,H*.88,0],eye:[.15,H*.98,.15],width:.14,fov:38}
  }
  // Elevated 3/4 view down onto the sprawling stoloniferous woody stool & flared cane bases!
  const stoolCam={
    name:'stool-base',
    point:[0,.09,0],
    eye:[.50,.44,.50],
    width:.66,fov:40,bareWood:true
  }

  // Complementary 3-camera inspection suite across variants:
  //   v0: [cane-fork (bareWood), dogwood-cyme (3D florets), opposite-leaves (arcuate cuticle + 3D petioles)]
  //   v1+: [cane-fork (bareWood), dogwood-cyme (3D florets), stool-base (bareWood sprawling stool)]
  const inspect=variant===0&&sampleLeafPair
    ?[sampleFork,sampleCyme,sampleLeafPair,stoolCam]
    :[sampleFork,sampleCyme,stoolCam,...(sampleLeafPair?[sampleLeafPair]:[])]

  model.tags={
    species:species.id,archetype:'shrub',variant,lod,
    ...(lod<2&&joints.shoots?{junctions:joints}:{}),
    inspect,
    animation:{wind:wProf,touchRadius:wProf.touchRadius,height:H,reach}
  }
  return model
}
