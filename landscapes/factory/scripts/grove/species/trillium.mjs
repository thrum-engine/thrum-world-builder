// Western trillium (Trillium ovatum) — AAA botanical old-growth duff wildflower.
// Photographic 512x512 POT cutout atlas (3 smooth-margined rhombic-ovate bracts
// reshaped from MIT salal/flush/patina scans with pleated arcuate venation, plus
// photographic silky white petal, green sepal, golden pollen & pale pistil fabrics
// derived from MIT lupine/salal/wax scans).
// True 3D sculpted anatomy: grounded basal cataphyll sheath collar, fleshy
// burgundy-to-green striated stem with swollen node, 3-fold whorl of 5-col curved
// pleated bracts, graceful 3D pedicel, 3 alternating pointed 3D green calyx sepals,
// 3 silky undulating 3D petals (snow-white v0 / rose-pink aging blush v1),
// 6 connected 3D golden-yellow stamens, and central 3-parted pale pistil.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {sources as mitSources} from '../files.mjs'
import {bleed,rawImage} from '../materials.mjs'
import {Model} from '../mesh.mjs'
import {bladeReach} from '../leaf-axis.mjs'
import {clamp,mix,ramp,blend,point,plus,scale,noise,random,UP,TAU,still} from '../math.mjs'

const byte=v=>clamp(Math.round(v),0,255)

// UV rects inside Cell 3 (bottom-right 256x256 quadrant of 512x512 trillium.cutout.png)
const PETAL_UV=[.512,.512,.738,.738]
const SEPAL_UV=[.762,.512,.988,.738]
const STAMEN_UV=[.512,.762,.738,.988]
const PISTIL_UV=[.762,.762,.988,.988]

// Compile a dedicated 512x512 POT photographic atlas strictly from MIT sources:
//   - Cells 0,1,2 (256x256 each): 3 distinct smooth-margined broadly ovate-rhombic
//     Western trillium bracts carrying real photographic cuticle grain & reticulate
//     micro-venation from salal.png, flush.png, and patina.png with pleated arcuate ribs.
//   - Cell 3 (256x256): 4 opaque photographic 3D flower organ fabrics (silky veined
//     white petal from lupine.png, green sepal from flush.png, golden stamen pollen
//     & pale chartreuse pistil from wax.png).
async function compileTrilliumAtlas(outFile){
  const W=512,cell=256
  const out=Buffer.alloc(W*W*4)

  const bractSpecs=[
    {src:'salal',grade:[.86,1.06,.74],pleat:.13,asymmetry:.018,seed:103},
    {src:'flush',grade:[.93,1.11,.74],pleat:.12,asymmetry:-.016,seed:211},
    {src:'patina',grade:[.80,.98,.70],pleat:.14,asymmetry:.022,seed:307}
  ]

  for(let idx=0;idx<3;idx++){
    const cfg=bractSpecs[idx]
    const ox=(idx%2)*cell,oy=Math.floor(idx/2)*cell
    const {data}=await sharp(join(mitSources,cfg.src+'.png'))
      .resize(cell,cell,{fit:'contain',background:{r:0,g:0,b:0,alpha:0}})
      .ensureAlpha().raw().toBuffer({resolveWithObject:true})

    // Measure actual photographed leaf blade bounds (crop out salal's woody petiole)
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

    // Smooth-margined broadly ovate-rhombic Trillium ovatum bract:
    // graceful cuneate sessile base -> full rounded shoulder around t~0.38 -> pointed acuminate tip,
    // zero step notches at base and zero flat clipping at top/sides!
    const marginTop=14,marginBot=cell-12,destSpan=marginBot-marginTop
    const cellBuf=Buffer.alloc(cell*cell*4)

    for(let y=0;y<cell;y++){
      if(y<marginTop-2||y>marginBot+2)continue
      const t=clamp((marginBot-y)/destSpan,0,1)
      // Continuous C1 curve: slender sessile clasp at t=0..0.04 smoothly flaring to broad ovate-rhombic shoulder (~0.375 halfW)
      const baseTaper=ramp(0,.075,t)
      const body=Math.sin(Math.pow(t,.76)*Math.PI)
      const shoulder=1+.18*Math.exp(-Math.pow((t-.38)/.24,2))
      const acuminate=1-.28*Math.pow(t,2.9)
      const halfW=mix(.032,.345*body*shoulder*acuminate,baseTaper)

      // Subtle organic leaf asymmetry (smooth entire margin, zero serrations)
      const waveL=1+cfg.asymmetry*Math.sin(t*5.1+cfg.seed)+.012*(noise(t*8.5,cfg.seed,401)-.5)
      const waveR=1-cfg.asymmetry*Math.sin(t*4.7+cfg.seed+1.3)+.012*(noise(t*8.5,cfg.seed+7,409)-.5)
      const midShift=.006*Math.sin(t*Math.PI*1.25+cfg.seed)

      const srcY=clamp(Math.round(mix(bladeBot-3,bladeTop+4,Math.pow(t,.92))),bladeTop,bladeBot)
      const sb=rowBounds[srcY]
      const srcCenter=(sb.l+sb.r)*.5
      const srcHalf=Math.max(4,(sb.w*.5)*.85)

      for(let x=0;x<cell;x++){
        const dx=(x+.5)/cell-.5-midShift
        const sideW=halfW*(dx<0?waveL:waveR)
        const edgePx=(sideW-Math.abs(dx))*cell
        if(edgePx<-1.2)continue
        const alpha=byte(clamp((edgePx+1.2)/2.2)*255)
        if(alpha<4)continue

        const nx=clamp(dx/Math.max(1e-4,sideW),-1,1)
        const anx=Math.abs(nx)
        // Bilinear sample from interior of real MIT leaf scan (preserves reticulate micro-venation & cuticle!)
        const fx=clamp(srcCenter+nx*srcHalf,sb.l+1,Math.max(sb.l+1,sb.r-1))
        const x0=Math.floor(fx),x1=Math.min(cell-1,x0+1),xf=fx-x0
        const o0=(srcY*cell+x0)*4,o1=(srcY*cell+x1)*4
        let r=mix(data[o0],data[o1],xf)
        let g=mix(data[o0+1],data[o1+1],xf)
        let b=mix(data[o0+2],data[o1+2],xf)

        // Signature Trillium ovatum 5-nerved pleated arcuate venation sweeping from base to tip
        const arcEnv=Math.sin(Math.pow(t,.80)*Math.PI)
        const rib1=.37*arcEnv
        const rib2=.69*arcEnv
        const midVein=Math.exp(-Math.pow(anx/(.032*(1-.58*t)+.009),2))
        const arcVein1=Math.exp(-Math.pow(Math.abs(anx-rib1)/(.030*(1-.45*t)+.009),2))*ramp(.03,.15,t)*(1-ramp(.86,.99,t))
        const arcVein2=Math.exp(-Math.pow(Math.abs(anx-rib2)/(.034*(1-.40*t)+.011),2))*ramp(.09,.24,t)*(1-ramp(.78,.95,t))
        const veinWeight=clamp(midVein*.52+arcVein1*.44+arcVein2*.30)

        // Gentle pleated relief (bright sunlit dome between arcuate ribs, soft furrow along ribs)
        const furrow=-(midVein*.06+arcVein1*.055+arcVein2*.04)
        const pillow=cfg.pleat*(.5+.5*Math.cos((anx-.185)*Math.PI*5.2))*ramp(.06,.22,t)*(1-ramp(.84,1,t))*(1-anx*.35)

        const veinR=144,veinG=174,veinB=86
        r=mix(r*cfg.grade[0],veinR,veinWeight*.46)
        g=mix(g*cfg.grade[1],veinG,veinWeight*.46)
        b=mix(b*cfg.grade[2],veinB,veinWeight*.46)

        // Warm fleshy green basal clasp right at stem attachment
        const clasp=1-ramp(.0,.10,t)
        r=mix(r,98,clasp*.36);g=mix(g,128,clasp*.30);b=mix(b,56,clasp*.36)

        const shade=clamp(.90+.13*t-.07*anx*anx+pillow+furrow,.74,1.18)
        const d0=(y*cell+x)*4
        cellBuf[d0]=byte(r*shade)
        cellBuf[d0+1]=byte(g*shade)
        cellBuf[d0+2]=byte(b*shade)
        cellBuf[d0+3]=alpha
      }
    }

    const bled=bleed(cellBuf,cell,12)
    for(let y=0;y<cell;y++){
      bled.copy(out,((oy+y)*W+ox)*4,y*cell*4,(y+1)*cell*4)
    }
  }

  // Cell 3 (bottom-right 256x256): 4 photographic 3D blossom organ fabrics (128x128 each)
  const [lupineMeta,flushMeta,waxMeta]=await Promise.all([
    sharp(join(mitSources,'lupine.png')).metadata(),
    sharp(join(mitSources,'flush.png')).metadata(),
    sharp(join(mitSources,'wax.png')).metadata()
  ])
  // Extract evenly veined interior silky petal patch from MIT lupine.png (100% solid interior petal tissue)
  const lw=lupineMeta.width,lh=lupineMeta.height
  const petalSrc=await sharp(join(mitSources,'lupine.png'))
    .extract({
      left:Math.round(lw*.12),top:Math.round(lh*.34),
      width:Math.round(lw*.15),height:Math.round(lh*.22)
    })
    .resize(128,128,{fit:'cover'}).removeAlpha().raw().toBuffer()

  const fw=flushMeta.width,fh=flushMeta.height
  const sepalSrc=await sharp(join(mitSources,'flush.png'))
    .extract({
      left:Math.round(fw*.34),top:Math.round(fh*.28),
      width:Math.round(fw*.32),height:Math.round(fh*.44)
    })
    .resize(128,128,{fit:'cover'}).removeAlpha().raw().toBuffer()

  const ww=waxMeta.width,wh=waxMeta.height
  const waxSrc=await sharp(join(mitSources,'wax.png'))
    .extract({left:0,top:0,width:Math.min(ww,512),height:Math.min(wh,512)})
    .resize(128,128,{fit:'cover'}).removeAlpha().raw().toBuffer()

  let pLumSum=0
  for(let i=0;i<128*128;i++){
    pLumSum+=(petalSrc[i*3]*.30+petalSrc[i*3+1]*.58+petalSrc[i*3+2]*.12)
  }
  const pLumMean=pLumSum/(128*128)

  for(let ly=0;ly<128;ly++){
    const v=ly/127 // 0=tip, 1=claw/base
    for(let lx=0;lx<128;lx++){
      const u=lx/127
      const si=(ly*128+lx)*3

      // 3A (top-left of Cell 3): Silky white veined trillium petal fabric (symmetrically mirrored for even veins!)
      {
        const su=Math.abs(u-.5)*2 // mirror smoothly across petal midrib for symmetrical fanning veins
        const sx=Math.min(127,Math.floor(su*127))
        const msi=(ly*128+sx)*3
        const lum=petalSrc[msi]*.30+petalSrc[msi+1]*.58+petalSrc[msi+2]*.12
        const veinDelta=(lum-pLumMean)/255
        // The pale tissue is translucent, with folds and slender veins
        // opening out from the claw. Keep headroom for direct sun.
        const t=1-v,axis=su+.017*Math.sin(10*t+4*u)*su
        const run=axis*(1.12-.29*t)+.028*Math.sin(5.4*t+u*5)
        const channel=Math.abs(Math.sin(3.35*Math.PI*run))
        const fibres=Math.cos(37*run+1.4*t)*Math.sin(79*run+.9*t)
        const groove=(1-ramp(.035,.36,channel))*(1-ramp(.76,1,su))
        const flute=.033*Math.sin(17*run-2.8*t)+.014*fibres-.067*groove
        const throat=ramp(.74,1.0,v)
        const detail=clamp(1+veinDelta*.52+flute*ramp(0,.14,t)-.04*(1-ramp(.015,.06,su)),.73,1.075)
        const pr=mix(232,189,throat)*detail
        const pg=mix(233,202,throat)*detail
        const pb=mix(230,151,throat)*detail
        const o=((256+ly)*W+(256+lx))*4
        out[o]=byte(pr);out[o+1]=byte(pg);out[o+2]=byte(pb);out[o+3]=255
      }

      // 3B (top-right of Cell 3): Photographic green calyx sepal fabric
      {
        const r=sepalSrc[si],g=sepalSrc[si+1],b=sepalSrc[si+2]
        const edgeTint=ramp(.78,1.0,Math.abs(u-.5)*2)
        const rib=.08*Math.cos((u-.5)*Math.PI*6)
        const sh=clamp(.88+.16*(1-v)+rib,.72,1.16)
        const sr=mix(r*.86,104,edgeTint*.24)*sh
        const sg=mix(g*1.04,96,edgeTint*.18)*sh
        const sb=mix(b*.76,58,edgeTint*.20)*sh
        const o=((256+ly)*W+(384+lx))*4
        out[o]=byte(sr);out[o+1]=byte(sg);out[o+2]=byte(sb);out[o+3]=255
      }

      // 3C (bottom-left of Cell 3): Golden-yellow stamen & anther pollen
      {
        const wLum=(waxSrc[si]*.30+waxSrc[si+1]*.58+waxSrc[si+2]*.12)/255-.58
        const grain=1+wLum*.38+.04*(noise(u*32,v*32,719)-.5)
        const sr=mix(248,226,v)*grain
        const sg=mix(204,212,v)*grain
        const sb=mix(40,116,v)*grain
        const o=((384+ly)*W+(256+lx))*4
        out[o]=byte(sr);out[o+1]=byte(sg);out[o+2]=byte(sb);out[o+3]=255
      }

      // 3D (bottom-right of Cell 3): Pale cream-chartreuse pistil & ovary
      {
        const wLum=(waxSrc[si]*.30+waxSrc[si+1]*.58+waxSrc[si+2]*.12)/255-.58
        const rib=.05*Math.cos(u*TAU*3)
        const grain=1+wLum*.28+rib
        const pr=mix(244,202,v)*grain
        const pg=mix(242,218,v)*grain
        const pb=mix(212,148,v)*grain
        const o=((384+ly)*W+(384+lx))*4
        out[o]=byte(pr);out[o+1]=byte(pg);out[o+2]=byte(pb);out[o+3]=255
      }
    }
  }

  await rawImage(out,W,4).png().toFile(outFile)
  return {file:outFile,width:W,height:W}
}

export const atlasGroups={
  'trillium-sheet':{
    file:'trillium.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    traceGrid:2,
    sources:['salal','flush','patina','lupine','wax'],
    compile:dir=>compileTrilliumAtlas(join(dir,'trillium.cutout.png'))
  }
}

// Note: barkStrip 0 has fine vertical fibrous grain (no alder horizontal lenticels!),
// reading as smooth fleshy herbaceous vascular striations when tinted burgundy->green.
export const spec={
  id:'trillium',label:'Western trillium',scientific:'Trillium ovatum',biome:'temperate',
  archetype:'forb',layer:'ground',generators:['leaf-axis'],variants:[0,1],
  atlas:['trillium-sheet','pnw-bark'],foliageMat:'trillium',woodMat:'pnwbark',barkStrip:0,leafSlot:0,
  ranges:[2.2,5.8,14.0],pitch:.96,crownRadius:.16,stemRadius:.008,soilDepth:.18,
  niche:{dy:[.38,22],slope:[0,.78],moisture:[.44,1],sun:[.04,.55],shade:[.36,1],trail:.32,affinity:'old-growth-duff'},
  wind:{stem:.34,branch:.46,flutter:.64,gust:.52,touchRadius:.18},
  transmission:[.46,.94,.92,.84],roughness:{foliage:.64,wood:.82},
  forms:[
    {style:'trillium',height:.27,spread:.152,stems:1,blush:0},
    {style:'trillium',height:.32,spread:.168,stems:2,blush:.72}
  ],
  estMeshKiB:142,libraryMeshKiB:244
}

// ---------------------------------------------------------------------------
// Trillium-specific 3D botanical organ helpers (kept inside species/trillium.mjs).
// ---------------------------------------------------------------------------

function axisFrame(axis){
  const a=axis.clone().normalize()
  const u=point().crossVectors(a,Math.abs(a.y)>.92?point(1,0,0):UP).normalize()
  const v=point().crossVectors(a,u).normalize()
  return {a,u,v}
}

function emitOvoid(surf,center,axis,rSide,rLong,segs,rings,uvRect,color,wind,{lobe3=0}={}){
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
      const fl=lobe3?1+lobe3*Math.cos(th*3)*sp:1
      const radial=u.clone().multiplyScalar(ct).addScaledVector(v,st)
      const q=center.clone().addScaledVector(radial,rSide*sp*fl).addScaledVector(a,rLong*cp)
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

function emitTaperedOrgan(surf,pts,rads,sides,uvRect,colorFn,wind){
  const windFn=typeof wind==='function'?wind:()=>wind
  const [u0,v0,u1,v1]=uvRect
  const segs=pts.length-1
  let axis,prevTang
  for(let j=0;j<=segs;j++){
    const t=j/segs,p=pts[j]
    const prev=pts[Math.max(0,j-1)],next=pts[Math.min(segs,j+1)]
    const tang=next.clone().sub(prev)
    const len=Math.max(1e-6,tang.length())
    const slope=(rads[Math.max(0,j-1)]-rads[Math.min(segs,j+1)])/len
    tang.normalize()
    if(!axis)axis=Math.abs(tang.y)>.92?point(1,0,0):UP.clone()
    else{
      const c=point().crossVectors(prevTang,tang)
      const sA=c.length()
      if(sA>1e-6)axis.applyAxisAngle(c.divideScalar(sA),Math.atan2(sA,clamp(prevTang.dot(tang),-1,1)))
    }
    axis.addScaledVector(tang,-axis.dot(tang)).normalize()
    prevTang=tang.clone()
    const other=point().crossVectors(tang,axis)
    const col=typeof colorFn==='function'?colorFn(t):colorFn
    const w=windFn(t)
    if(j===segs&&rads[j]<=1e-5){
      const prevRing=surf.count-sides-1
      const tip=surf.vertex(p,tang,mix(u0,u1,.5),v0,col,w)
      for(let i=0;i<sides;i++)surf.i.push(prevRing+i,prevRing+i+1,tip)
      continue
    }
    for(let i=0;i<=sides;i++){
      const a=(i/sides)*TAU
      const dir=axis.clone().multiplyScalar(Math.cos(a)).addScaledVector(other,Math.sin(a))
      const q=plus(p,dir,rads[j])
      const n=plus(dir,tang,slope).normalize()
      surf.vertex(q,n,mix(u0,u1,i/sides),mix(v1,v0,t),col,w)
      if(j&&i){
        const b=surf.count-1
        surf.quad(b-sides-2,b-sides-1,b,b-1)
      }
    }
  }
}

function emitHerbaceousStem(surf,pts,rads,sides,uvRect,colorFn,windFn){
  emitTaperedOrgan(surf,pts,rads,sides,uvRect,colorFn,windFn)
}

// Sculpt one photographic broadly ovate-rhombic Trillium bract with 5-column
// pleated arcuate curvature and clean non-overlapping sessile node clasp.
function sculptTrilliumBract(surf,shape,origin,dir,across,face,len,color,windFn,{curl=-.23,cup=.11,turn=0,pleat=.022,lod=0}){
  const along=dir.clone().normalize()
  const rows=lod===0?shape:lod===1?[shape[0],shape[2],shape[4],shape[6]]:[shape[0],shape[3],shape[6]]
  const colFracs=lod===0?[-1,-.5,0,.5,1]:[-1,0,1]
  const cols=colFracs.length

  const posAt=(ri,cf)=>{
    const {t,samples}=rows[ri]
    const xL=samples[0].x,xC=samples[1].x,xR=samples[2].x
    const x=cf<0?mix(xC,xL,-cf):mix(xC,xR,cf)
    const axis=across.clone().applyAxisAngle(along,turn*t)
    const n=face.clone().applyAxisAngle(along,turn*t)
    const arch=len*(.070*Math.sin(t*Math.PI)+curl*t*t)
    const mid=plus(origin,along,len*t).addScaledVector(n,arch)
    const absCf=Math.abs(cf)
    const midribV=cup*Math.abs(x)*len*(.26+.74*ramp(0,.30,t))
    const pillow=pleat*len*Math.sin(absCf*Math.PI)*Math.sin(t*Math.PI)
    return plus(mid,axis,x*len).addScaledVector(n,midribV+pillow)
  }

  const grid=[]
  for(let j=0;j<rows.length;j++){
    const rowPts=[]
    for(let i=0;i<cols;i++)rowPts.push(posAt(j,colFracs[i]))
    grid.push(rowPts)
  }

  for(let j=0;j<rows.length;j++){
    const {t,v,samples}=rows[j]
    const uL=samples[0].u,uC=samples[1].u,uR=samples[2].u
    const w=windFn(t)
    for(let i=0;i<cols;i++){
      const cf=colFracs[i]
      const u=cf<0?mix(uC,uL,-cf):mix(uC,uR,cf)
      const q=grid[j][i]
      const dT=grid[Math.min(rows.length-1,j+1)][i].clone().sub(grid[Math.max(0,j-1)][i])
      const dS=grid[j][Math.min(cols-1,i+1)].clone().sub(grid[j][Math.max(0,i-1)])
      const n=point().crossVectors(dS,dT)
      if(n.lengthSq()<1e-12)n.copy(face)
      else n.normalize()
      if(n.dot(face)<0)n.negate()
      const sh=(.78+.26*ramp(-.04,.92,t))*(cf===0?.95:Math.abs(cf)===.5?1.03:.94)
      surf.vertex(q,n,u,v,scale(color,sh),w)
      if(j&&i){
        const b=surf.count-1
        surf.quad(b-cols-1,b-cols,b,b-1)
      }
    }
  }
}

// Sculpt a complete 3-merous Western Trillium (Trillium ovatum) 3D blossom:
//   - Solid 3D green calyx receptacle overlapping the pedicel apex
//   - 3 alternating pointed 3D green calyx sepals peeking crisply in petal clefts
//   - 3 silky undulating pointed-ovate 3D petals (snow-white v0 / rose-pink aging v1)
//   - Central 3-parted pale chartreuse ovary + 3 gracefully recurved stigma arms
//   - 6 connected 3D golden-yellow stamens (filament + plump elongated anther)
function sculptTrilliumBlossom(surf,origin,axisDir,petalBaseAz,cfg){
  const {
    petalLen=.062,petalWid=.035,blush=0,wind=[0,0,0,0],lod=0,r
  }=cfg
  const {a:up,u:right,v:fwd}=axisFrame(axisDir)

  // 1. Solid 3D green calyx receptacle cup overlapping 2.5mm into pedicel apex
  const recepCenter=plus(origin,up,.0022)
  emitOvoid(surf,recepCenter,up,.0060,.0054,lod===0?8:5,3,SEPAL_UV,[.90,1.02,.84],wind)

  // 2. Three pointed, gently keeled 3D green calyx sepals alternating with the 3 petals
  const sRows=lod===0?6:lod===1?3:2
  const sCols=lod===0?4:2
  for(let s=0;s<3;s++){
    const az=petalBaseAz+Math.PI/3+s*(TAU/3)+r(-.05,.05)
    const radDir=right.clone().multiplyScalar(Math.cos(az)).addScaledVector(fwd,Math.sin(az)).normalize()
    const side=point().crossVectors(radDir,up).normalize()
    const sLen=petalLen*.78*r(.95,1.05)
    const sWid=petalWid*.40*r(.94,1.06)
    const sBase=plus(recepCenter,radDir,.0030).addScaledVector(up,-.0012)
    const posAt=(t,sx)=>{
      // Smoothly tapered lanceolate sepal coming to a crisp sub-acute point with gentle downward arch & keel
      const wEnv=Math.max(.016,Math.sin(Math.pow(clamp(t,.02,.998),.72)*Math.PI)*(1-.22*t))
      const hw=sWid*.5*wEnv
      const outD=sLen*t
      const lift=sLen*(.08*t-.28*t*t)
      const cup=sWid*.13*sx*sx*Math.sin(t*Math.PI)
      const keel=.0018*(1-Math.abs(sx))*Math.sin(t*Math.PI)
      return plus(sBase,radDir,outD).addScaledVector(side,sx*hw).addScaledVector(up,lift+cup-keel)
    }
    const sepalGrid=[]
    for(let j=0;j<=sRows;j++){
      const rowPts=[]
      for(let i=0;i<=sCols;i++)rowPts.push(posAt(j/sRows,(i/sCols-.5)*2))
      sepalGrid.push(rowPts)
    }
    const stride=sCols+1
    for(let j=0;j<=sRows;j++){
      const t=j/sRows
      for(let i=0;i<=sCols;i++){
        const u=i/sCols
        const q=sepalGrid[j][i]
        const dT=sepalGrid[Math.min(sRows,j+1)][i].clone().sub(sepalGrid[Math.max(0,j-1)][i])
        const dS=sepalGrid[j][Math.min(sCols,i+1)].clone().sub(sepalGrid[j][Math.max(0,i-1)])
        const n=point().crossVectors(dS,dT)
        if(n.lengthSq()<1e-12)n.copy(up)
        else n.normalize()
        if(n.dot(up)<0)n.negate()
        const sh=.80+.26*t
        surf.vertex(q,n,mix(SEPAL_UV[0],SEPAL_UV[2],u),mix(SEPAL_UV[3],SEPAL_UV[1],t),scale([.92,1.04,.86],sh),wind)
        if(j&&i){
          const b=surf.count-1
          surf.quad(b-stride-1,b-stride,b,b-1)
        }
      }
    }
  }

  // Three undulating petals taper from the shoulder to an acute point.
  // More stations along the curved shoulder, fewer across each petal.
  // Four columns keep the central crease with the same triangle count.
  const pRows=14
  const pCols=lod===0?4:2
  const petalOrigin=plus(recepCenter,up,.0026)

  const throatCol=blush>0
    ?[mix(.92,.97,blush),mix(.96,.82,blush),mix(.84,.86,blush)]
    :[.92,.96,.86]
  const midCol=blush>0
    ?[mix(1.0,.97,blush),mix(1.0,.68,blush),mix(.99,.80,blush)]
    :[1.0,1.0,.99]
  const edgeTipCol=blush>0
    ?[mix(1.0,.86,blush),mix(1.0,.42,blush),mix(.99,.62,blush)]
    :[1.0,.995,.985]

  for(let p=0;p<3;p++){
    const az=petalBaseAz+p*(TAU/3)+r(-.045,.045)
    const radDir=right.clone().multiplyScalar(Math.cos(az)).addScaledVector(fwd,Math.sin(az)).normalize()
    const side=point().crossVectors(radDir,up).normalize()
    const pLen=petalLen*r(.96,1.05)
    const pWid=petalWid*r(.95,1.05)
    const rufflePhase=r(0,TAU)
    const tipTurn=r(-.07,.07)
    const pBase=plus(petalOrigin,radDir,.0020).addScaledVector(up,p*.0003)

    const posAt=(t,sx)=>{
      // Broadly ovate-acute Trillium ovatum petal: narrow cupped base -> full shoulder at t~0.38 -> graceful pointed apex!
      const baseClaw=mix(.18,1,ramp(0,.22,t))
      const body=Math.sin(Math.pow(clamp(t,.015,.998),.70)*Math.PI)
      const apexTaper=1-.5*ramp(.45,1,t)
      const wEnv=t>=.999?.014:Math.max(.014,baseClaw*body**.79*apexTaper)
      const hw=pWid*.54*wEnv*(1+.043*sx*Math.sin(6.7*t+rufflePhase))
      // Chalice funnel lift at throat, then graceful outward arch & gentle tip recurvature
      const outD=pLen*(.04+.96*Math.pow(t,.88))
      const rise=pLen*(.45*Math.sin(Math.pow(t,.76)*Math.PI*.66)-.26*Math.pow(t,2.28))
      const cup=pWid*.126*sx*sx*Math.sin(t*Math.PI)
      const midCrease=-pWid*.032*(1-Math.min(1,Math.abs(sx)*2.5))*Math.sin(t*Math.PI)
      const marginW=ramp(.32,1,Math.abs(sx))*ramp(.16,.44,t)*(1-ramp(.74,1,t))
      const ruffle=pWid*marginW*(.065*Math.sin(t*12.3+rufflePhase+(sx>0?0:1.85))+.022*Math.sin(t*23+sx))
      const twist=tipTurn*sx*hw*t
      return plus(pBase,radDir,outD).addScaledVector(side,sx*hw).addScaledVector(up,rise+cup+midCrease+ruffle+twist)
    }

    const petalGrid=[]
    for(let j=0;j<=pRows;j++){
      const rowPts=[]
      for(let i=0;i<=pCols;i++)rowPts.push(posAt(j/pRows,(i/pCols-.5)*2))
      petalGrid.push(rowPts)
    }
    const stride=pCols+1
    for(let j=0;j<=pRows;j++){
      const t=j/pRows
      for(let i=0;i<=pCols;i++){
        const u=i/pCols,sx=(u-.5)*2
        const q=petalGrid[j][i]
        const dT=petalGrid[Math.min(pRows,j+1)][i].clone().sub(petalGrid[Math.max(0,j-1)][i])
        const dS=petalGrid[j][Math.min(pCols,i+1)].clone().sub(petalGrid[j][Math.max(0,i-1)])
        const n=point().crossVectors(dS,dT)
        if(n.lengthSq()<1e-12)n.copy(up)
        else n.normalize()
        if(n.dot(up)<.15)n.addScaledVector(up,.55).normalize()

        const coreCol=t<.24?blend(throatCol,midCol,t/.24):blend(midCol,edgeTipCol,(t-.24)/.76)
        const marginFlush=blush>0?ramp(.40,1,Math.abs(sx))*ramp(.15,.50,t)*.55:0
        const col=marginFlush>0?blend(coreCol,edgeTipCol,marginFlush):coreCol
        const sh=.81+.18*ramp(.02,.81,t)+.025*Math.cos(5.6*sx+t*2)-.075*(1-ramp(.25,.62,t))*sx*sx
        surf.vertex(q,n,mix(PETAL_UV[0],PETAL_UV[2],u),mix(PETAL_UV[3],PETAL_UV[1],t),scale(col,sh),wind)
        if(j&&i){
          const b=surf.count-1
          surf.quad(b-stride-1,b-stride,b,b-1)
        }
      }
    }
  }

  // 4. Central 3-parted pale chartreuse-ivory pistil (6-angled ovoid ovary + 3 recurved stigma arms)
  const ovaryCenter=plus(petalOrigin,up,.0062)
  emitOvoid(surf,ovaryCenter,up,.0042,.0056,lod===0?8:5,lod===0?4:2,PISTIL_UV,[.98,1.02,.92],wind,{lobe3:.12})
  if(lod===0){
    const stigBase=plus(ovaryCenter,up,.0040)
    for(let k=0;k<3;k++){
      const az=petalBaseAz+Math.PI/3+k*(TAU/3)
      const radDir=right.clone().multiplyScalar(Math.cos(az)).addScaledVector(fwd,Math.sin(az)).normalize()
      const sPts=[
        plus(stigBase,radDir,.0008),
        plus(stigBase,up,.0042).addScaledVector(radDir,.0022),
        plus(stigBase,up,.0064).addScaledVector(radDir,.0052),
        plus(stigBase,up,.0056).addScaledVector(radDir,.0076)
      ]
      emitTaperedOrgan(surf,sPts,[.00115,.00095,.00072,0],5,PISTIL_UV,t=>scale([1.02,1.02,.92],.90+.16*t),wind)
    }
  }

  // 5. Six connected 3D golden-yellow stamens (continuous tapered filament -> plump golden anther)
  if(lod<2){
    const stSides=lod===0?5:3
    for(let k=0;k<6;k++){
      const az=petalBaseAz+k*(TAU/6)+r(-.04,.04)
      const radDir=right.clone().multiplyScalar(Math.cos(az)).addScaledVector(fwd,Math.sin(az)).normalize()
      const outer=k%2===1
      const fBase=plus(petalOrigin,radDir,.0044).addScaledVector(up,.0006)
      const spreadTilt=outer?.42:.30
      const fDir=up.clone().multiplyScalar(1).addScaledVector(radDir,spreadTilt).normalize()
      const filLen=outer?.0058:.0048
      const anthLen=outer?.0122:.0106
      const midFil=plus(fBase,fDir,filLen*.52)
      const filTip=plus(fBase,fDir,filLen)
      const anthMid=plus(filTip,fDir,anthLen*.52).addScaledVector(radDir,.0012)
      const anthTip=plus(filTip,fDir,anthLen).addScaledVector(radDir,.0022)

      const stPts=lod===0
        ?[fBase,midFil,filTip,plus(filTip,fDir,anthLen*.18),anthMid,plus(filTip,fDir,anthLen*.86).addScaledVector(radDir,.0020),anthTip]
        :[fBase,filTip,anthMid,anthTip]
      const stRads=lod===0
        ?[.00105,.00090,.00088,.00172,.00182,.00142,0]
        :[.00105,.00095,.00174,0]
      emitTaperedOrgan(surf,stPts,stRads,stSides,STAMEN_UV,
        t=>t<.32?[1.02,1.02,.88]:[1.06,1.0,.82],wind)
    }
  }else{
    emitOvoid(surf,plus(ovaryCenter,up,.0055),up,.0085,.0065,5,2,STAMEN_UV,[1.04,.98,.80],wind)
  }
}

// Custom AAA Western Trillium (Trillium ovatum) procedural generator.
export function grow(species,variant,lod=0,env=null,helpers){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const foliage=model.part(species.foliageMat)
  const forms=(env?.leafForms?.length>=3?env.leafForms:helpers.defaultFourPanelForms()).slice(0,3)
  const strip=species.barkStrip??0
  const wProf=species.wind
  const stemSides=lod===0?8:lod===1?6:4
  const stems=form.stems

  // Low, subtle grounded soil/duff collar cushion (tapered crown skirt, never a bulbous radish!)
  const collarSides=lod===0?8:lod===1?6:4
  helpers.barkTube(wood,
    [point(0,-.016,0),point(0,-.004,0),point(0,.006,0),point(0,.014,0)],
    [stems>1?.015:.0095,stems>1?.016:.0102,stems>1?.0125:.0082,stems>1?.0080:.0055],
    collarSides,strip,{
      cap:true,tile:.16,
      flute:(t,dir,a)=>1+.10*Math.sin(a*3+variant*1.7),
      color:t=>[mix(.28,.38,t),mix(.16,.22,t),mix(.14,.17,t)],
      wind:()=>still
    })

  const inspect=[]

  for(let s=0;s<stems;s++){
    const isPrimary=s===0
    const r=random(species.id,variant,'scape',s)
    const phase=r(.06,.94)
    const h=form.height*(isPrimary?r(.95,1.05):r(.72,.80))
    const spread=form.spread*(isPrimary?r(.96,1.04):r(.82,.90))
    const stemBlush=form.blush>0?(isPrimary?form.blush:form.blush*.44):0

    // In v1 (2 stems), emerge from the shared low basal collar and fan out cleanly
    // along an open diagonal axis so both rose-blushed blooms read clearly in side & 3/4 views!
    const spreadAz=stems>1?(s===0?.55:3.55+r(-.18,.18)):(r(.4,1.2))
    const baseOff=stems>1?.0065:0
    const ox=Math.cos(spreadAz)*baseOff,oz=Math.sin(spreadAz)*baseOff
    const diverge=stems>1?(isPrimary?.048:.082):r(.018,.028)
    const leanX=Math.cos(spreadAz)*diverge+r(-.008,.008)
    const leanZ=Math.sin(spreadAz)*diverge+r(-.008,.008)

    // Sleek, tight papery-burgundy basal cataphyll sheath hugging the lower emerging scape
    const sheathHeight=.042*r(.90,1.12)
    if(lod<2){
      const shMid=point(ox+leanX*.07,.016,oz+leanZ*.07)
      const shTop=point(ox+leanX*.16,sheathHeight,oz+leanZ*.16)
      helpers.barkTube(wood,
        [point(ox,-.014,oz),shMid,shTop],
        [.0072,.0068,.0050],lod===0?7:5,strip,{
          cap:false,tile:.18,
          flute:(t,dir,a)=>1+.08*Math.cos(a*2+s),
          color:t=>[mix(.38,.52,t),mix(.20,.26,t),mix(.17,.22,t)],
          wind:t=>t===0?still:helpers.windTuple(wProf,t*.10,0,0,phase)
        })
    }

    // Fleshy upright burgundy-to-green herbaceous stem mapped to photographic green cuticle (SEPAL_UV)
    // so it reads as smooth, luminous living plant tissue (zero dark bark or horizontal tree lenticels!)
    const stemSegs=lod===0?7:lod===1?5:3
    // A round stalk becomes a narrow lozenge at the last tier. Recover
    // some of its apparent width without moving the base or the whorl.
    const gauge=(stems===1?[1,1.50,1.72]:[1,1.24,1.43])[lod]
    const stemPath=[],stemRad=[]
    for(let i=0;i<=stemSegs;i++){
      const t=i/stemSegs
      const y=i===0?-.016:mix(.0,h,t)
      const bow=Math.sin(t*Math.PI)*.011
      const sx=ox+leanX*Math.pow(t,1.15)-Math.sin(spreadAz)*bow
      const sz=oz+leanZ*Math.pow(t,1.15)+Math.cos(spreadAz)*bow
      stemPath.push(point(sx,y,sz))
      const nodeSwell=t>.84?1+.26*ramp(.84,1,t):1
      const baseSwell=t<.14?1+.18*(1-t/.14):1
      stemRad.push(.0046*gauge*mix(1.06,.86,t)*baseSwell*nodeSwell)
    }
    const nodePt=stemPath.at(-1)
    emitHerbaceousStem(foliage,stemPath,stemRad,stemSides,SEPAL_UV,
      t=>{
        // Authentic Trillium ovatum stem coloration: deep wine-burgundy near soil duff,
        // smoothly transitioning into lush fresh fleshy herbaceous green up to the bract node!
        const gMix=ramp(.10,.62,t)
        return [mix(.72,.92,gMix),mix(.28,1.04,gMix),mix(.42,.82,gMix)]
      },
      t=>t<=.05?still:helpers.windTuple(wProf,t,t*.45,0,phase))

    // Smooth curved Bezier 3D flower pedicel lifting the blossom cleanly above the bract whorl
    // with a graceful sunward arch (~16-22 deg) and zero sharp elbow/knee!
    const pedTiltAz=spreadAz+r(-.25,.25)
    const pedTilt=r(.24,.34)
    const pedLen=.054*r(.94,1.08)*(isPrimary?1:.92)
    const pedDir=point(Math.cos(pedTiltAz)*Math.sin(pedTilt),Math.cos(pedTilt),Math.sin(pedTiltAz)*Math.sin(pedTilt)).normalize()
    const pedCtrl=plus(nodePt,UP,pedLen*.56).addScaledVector(point(Math.cos(pedTiltAz),0,Math.sin(pedTiltAz)),pedLen*Math.sin(pedTilt)*.22)
    const flowerBase=plus(nodePt,pedDir,pedLen)
    const pedSegs=lod===0?6:lod===1?4:2
    const pedPath=[plus(nodePt,UP,-.004)]
    const pedRad=[.0044*gauge]
    for(let i=0;i<=pedSegs;i++){
      const u=i/pedSegs,mu=1-u
      const q=point(
        mu*mu*nodePt.x+2*mu*u*pedCtrl.x+u*u*flowerBase.x,
        mu*mu*nodePt.y+2*mu*u*pedCtrl.y+u*u*flowerBase.y,
        mu*mu*nodePt.z+2*mu*u*pedCtrl.z+u*u*flowerBase.z
      )
      pedPath.push(q)
      pedRad.push(gauge*mix(.0038,.0027,u))
    }
    const topWind=helpers.windTuple(wProf,1,.65,0,phase)
    emitHerbaceousStem(foliage,pedPath,pedRad,lod===0?7:4,SEPAL_UV,
      t=>[mix(.92,.98,t),mix(1.04,1.08,t),mix(.82,.86,t)],
      t=>helpers.windTuple(wProf,1,mix(.45,.65,clamp((t*(pedSegs+1)-1)/pedSegs)),0,phase))

    // 3-fold whorl of broad ovate-rhombic photographic bracts radiating cleanly at ~120 deg
    const bractBaseAz=spreadAz+Math.PI/6+r(-.18,.18)
    let heroBractInfo=null
    for(let k=0;k<3;k++){
      const az=bractBaseAz+k*(TAU/3)+r(-.09,.09)
      const pitch=r(.12,.22)
      const dir=point(Math.cos(az)*Math.cos(pitch),Math.sin(pitch),Math.sin(az)*Math.cos(pitch)).normalize()
      const {along,across,normal}=helpers.sprayFrame(dir,UP)
      const bLen=bladeReach(env,az,spread*r(.94,1.07))
      // Tiny vertical spiral offset prevents coplanar basal z-fighting while keeping seamless node clasp
      const bOrigin=plus(nodePt,along,-.0015).addScaledVector(UP,-.0010+k*.0012)
      const bractForm=forms[(k+variant+s)%forms.length]
      const bTint=[r(.92,1.04),r(.95,1.06),r(.88,1.00)]
      sculptTrilliumBract(foliage,bractForm,bOrigin,along,across,normal,bLen,bTint,
        ly=>helpers.windTuple(wProf,1,.45+ly*.25,ly,phase),{
          curl:r(-.27,-.18),cup:r(.09,.14),turn:r(-.12,.12),pleat:.022,lod
        })
      if(isPrimary&&k===0){
        heroBractInfo={origin:bOrigin.clone(),along:along.clone(),across:across.clone(),normal:normal.clone(),len:bLen}
      }
    }

    // Real 3D sculpted 3-merous blossom seated directly on flowerBase along blossomAxis!
    const blossomAxis=flowerBase.clone().sub(pedCtrl).normalize()
    const petalBaseAz=bractBaseAz+Math.PI/3
    const petalLen=.064*r(.96,1.05)*(isPrimary?1:.88)
    const petalWid=petalLen*.56
    sculptTrilliumBlossom(foliage,flowerBase,blossomAxis,petalBaseAz,{
      petalLen,petalWid,blush:stemBlush,wind:topWind,lod,r
    })

    // Record 3 unobstructed macro inspection cameras on the primary flowering stem:
    //   1. trillium-blossom: elevated 3/4 close-up showing 3D petals, 3 alternating green sepals, 6 stamens & pistil
    //   2. pedicel-and-node: unobstructed view right through a bract cleft showing stem node -> bract clasp -> pedicel -> calyx base!
    //   3. bract-venation: crisp macro view onto one full photographic rhombic-ovate bract & sessile node join
    if(isPrimary){
      const camFwd=point(Math.cos(pedTiltAz),0,Math.sin(pedTiltAz)).normalize()
      const camSide=point(-camFwd.z,0,camFwd.x)
      const blossomFocus=plus(flowerBase,blossomAxis,.012)
      const blossomEye=plus(blossomFocus,blossomAxis,.128)
        .addScaledVector(camFwd,.074).addScaledVector(camSide,.040)
      inspect.push({
        name:'trillium-blossom',
        point:blossomFocus.toArray(),
        eye:blossomEye.toArray(),
        width:.13,fov:38
      })

      // Aim cleanly through the open 120-deg cleft between bracts 0 and 1, slightly ABOVE bract plane,
      // so the green pedicel connecting bract node -> flower calyx base is 100% unobstructed!
      const cleftAz=bractBaseAz+Math.PI/3
      const cleftDir=point(Math.cos(cleftAz),0,Math.sin(cleftAz)).normalize()
      const nodeFocus=plus(nodePt,pedDir,pedLen*.48)
      const nodeEye=plus(nodeFocus,cleftDir,.155).addScaledVector(UP,.026)
      inspect.push({
        name:'pedicel-and-node',
        point:nodeFocus.toArray(),
        eye:nodeEye.toArray(),
        width:.15,fov:34
      })

      if(heroBractInfo){
        const bractMid=plus(heroBractInfo.origin,heroBractInfo.along,heroBractInfo.len*.48)
        const bractEye=plus(bractMid,heroBractInfo.normal,.175)
          .addScaledVector(heroBractInfo.along,.055)
          .addScaledVector(heroBractInfo.across,.025)
        inspect.push({
          name:'bract-venation',
          point:bractMid.toArray(),
          eye:bractEye.toArray(),
          width:.18,fov:38
        })
      }
    }
  }

  model.tags={
    species:species.id,archetype:'forb',variant,lod,inspect,growth:{stems},supports:[[0,-.016,0]],
    animation:{wind:wProf,touchRadius:wProf.touchRadius,height:form.height,reach:form.spread}
  }
  return model
}
