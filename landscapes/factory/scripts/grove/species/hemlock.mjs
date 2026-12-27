// Western hemlock (Tsuga heterophylla) — AAA temperate rainforest conifer module.
//
// Dedicated 512x512 POT 2x2 photographic cutout foliage atlas (hemlock.cutout.png)
// derived strictly from MIT studio conifer scans (bough.png, fan.png) in
// factory/environments/grove/sources/:
//   [0] Sunlit broad feathery hemlock spray (bright chartreuse spring tips over deep forest green)
//   [1] Asymmetric mid-bough feathery spray (flipped/layered bough + fan shoot variation)
//   [2] Fine flat-ranked heterophyllous shoot plume (irregular short/long needles + spring flush,
//       used on outer bough tips, hero close-up sprays, and the nodding leader whip)
//   [3] Deep shade / underside spray (rich shade-tolerant green with subtle glaucous stomatal sheen)
//
// Botanical anatomy:
// - Grounded, gently buttressed root-flared dark purplish-brown scaly trunk
//   (pnw-bark Strip 2) with contour normals, mirror-tiled grain, and rooted
//   vertices at y <= 0.0001 strictly pinned to zero _WIND.
// - Signature flexible nodding J-curved apex leader (dy <= 0 near tip) clothed
//   with delicate asymmetric trailing tip sprays so the drooping shepherd's-crook
//   silhouette reads unmistakably across side and elevated 3/4 views.
// - Fine feathery horizontal-to-drooping staggered primary boughs and collared
//   Order-2 woody sub-boughs joined via smooth 4-ring concave compression-flanged
//   collars (socket() raycasts + parent-normal blending, unverified === 0).
// - Flat-ranked layered lateral, drooping under-skirt, and terminal needle sprays
//   clothing every bough cleanly past its pointed hidden wood tip (zero bare spikes,
//   zero rigid Christmas-tree pancake tiers).
// - Botanically scaled (1.8-2.5 cm) sculpted 3D ovoid pendant hemlock seed cones
//   with overlapping imbricate rounded papery scales hanging from fine curved 3D
//   outer woody twiglets/pedicels at LOD 0 on cone-bearing variants (v1 pole, v2 mature).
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
// 1. Dedicated 512x512 POT Photographic Tsuga heterophylla Foliage Atlas
//    Derived strictly from MIT photographic conifer scans: bough.png, fan.png.
// ============================================================================

async function loadMitRgba(name,size){
  const {data,info:{width,height,channels}}=await sharp(join(mitSources,name+'.png'))
    .resize(size,size,{fit:'contain',background:{r:0,g:0,b:0,alpha:0}})
    .ensureAlpha()
    .raw()
    .toBuffer({resolveWithObject:true})
  const sample=(u,v)=>{
    if(u<0||u>1||v<0||v>1)return [0,0,0,0]
    const fx=u*(width-1),fy=v*(height-1)
    const x0=Math.floor(fx),y0=Math.floor(fy)
    const x1=Math.min(width-1,x0+1),y1=Math.min(height-1,y0+1)
    const tx=fx-x0,ty=fy-y0
    const o00=(y0*width+x0)*channels,o10=(y0*width+x1)*channels
    const o01=(y1*width+x0)*channels,o11=(y1*width+x1)*channels
    const a00=data[o00+3],a10=data[o10+3],a01=data[o01+3],a11=data[o11+3]
    const a=mix(mix(a00,a10,tx),mix(a01,a11,tx),ty)
    if(a<1)return [0,0,0,0]
    const w00=(1-tx)*(1-ty)*a00,w10=tx*(1-ty)*a10,w01=(1-tx)*ty*a01,w11=tx*ty*a11
    const wSum=w00+w10+w01+w11
    if(wSum<1e-3)return [0,0,0,0]
    return [
      (data[o00]*w00+data[o10]*w10+data[o01]*w01+data[o11]*w11)/wSum,
      (data[o00+1]*w00+data[o10+1]*w10+data[o01+1]*w01+data[o11+1]*w11)/wSum,
      (data[o00+2]*w00+data[o10+2]*w10+data[o01+2]*w01+data[o11+2]*w11)/wSum,
      a
    ]
  }
  return {data,width,height,sample}
}

function blendOver(buf,S,px,py,r,g,b,a){
  if(px<0||py<0||px>=S||py>=S||a<=0)return
  const i=(py*S+px)*4
  const sa=clamp(a,0,255)/255
  const da=buf[i+3]/255
  const oa=sa+da*(1-sa)
  if(oa<1e-4)return
  buf[i]=byte((r*sa+buf[i]*da*(1-sa))/oa)
  buf[i+1]=byte((g*sa+buf[i+1]*da*(1-sa))/oa)
  buf[i+2]=byte((b*sa+buf[i+2]*da*(1-sa))/oa)
  buf[i+3]=byte(oa*255)
}

// Stamp a real photographic MIT conifer scan into a working buffer with affine
// transform, optional soft elliptical feather (so sub-crops NEVER leave straight
// edge cuts!), and subtle heterophyllous needle-tip modulation.
function stampPhotoLayer(buf,S,photo,opt){
  const {
    dstX=.5,dstY=.5,scaleX=1,scaleY=1,rot=0,flipX=false,
    srcCx=.5,srcCy=.5,srcBox=[0,0,1,1],
    tint=[1,1,1],alphaMul=1,heteroTrim=0,softBot=null,seed=1
  }=opt
  const cr=Math.cos(-rot),sr=Math.sin(-rot)
  const [uLo,vLo,uHi,vHi]=srcBox
  for(let py=0;py<S;py++){
    const ny=(py+.5)/S-dstY
    for(let px=0;px<S;px++){
      const nx=(px+.5)/S-dstX
      let lx=(nx*cr-ny*sr)/scaleX
      const ly=(nx*sr+ny*cr)/scaleY
      if(flipX)lx=-lx
      const su=srcCx+lx,sv=srcCy+ly
      if(su<uLo||su>uHi||sv<vLo||sv>vHi)continue
      const [r,g,b,a0]=photo.sample(su,sv)
      if(a0<6)continue
      let a=a0*alphaMul
      if(softBot&&sv>softBot[0]){
        // Smoothly fade out lower sub-crop boundary without straight hard lines
        a*=1-ramp(softBot[0],softBot[1],sv)
      }
      if(heteroTrim>0&&a>24){
        const isWood=r>g*.90&&r>b*1.12
        if(!isWood){
          const ang=Math.atan2(ly,lx),rad=Math.hypot(lx,ly)
          const wave=noise(Math.cos(ang)*16+seed*3.1,Math.sin(ang)*16+rad*24,733)
          if(wave<heteroTrim*.44&&rad>.14){
            const edgeA=photo.sample(su+lx*.055,sv+ly*.055)[3]
            if(edgeA<120)a*=ramp(heteroTrim*.10,heteroTrim*.44,wave)
          }
        }
      }
      if(a<4)continue
      blendOver(buf,S,px,py,r*tint[0],g*tint[1],b*tint[2],a)
    }
  }
}

function blurField(src,S,rad){
  const tmp=new Float32Array(S*S),out=new Float32Array(S*S)
  const inv=1/(2*rad+1)
  for(let y=0;y<S;y++){
    const row=y*S
    let sum=0
    for(let x=-rad;x<=rad;x++)sum+=src[row+clamp(x,0,S-1)]
    for(let x=0;x<S;x++){
      tmp[row+x]=sum*inv
      sum+=src[row+clamp(x+rad+1,0,S-1)]-src[row+clamp(x-rad,0,S-1)]
    }
  }
  for(let x=0;x<S;x++){
    let sum=0
    for(let y=-rad;y<=rad;y++)sum+=tmp[clamp(y,0,S-1)*S+x]
    for(let y=0;y<S;y++){
      out[y*S+x]=sum*inv
      sum+=tmp[clamp(y+rad+1,0,S-1)*S+x]-tmp[clamp(y-rad,0,S-1)*S+x]
    }
  }
  return out
}

// Grade a photographic conifer tile into authentic Western hemlock (Tsuga heterophylla):
// deep shade-tolerant forest-green older needles transitioning smoothly to bright
// luminous chartreuse-lime spring growth tips at every outer shoot tip, while
// keeping woody twigs natural dark reddish-brown and removing orphan alpha specks.
function gradeAndCleanTile(hiBuf,hiS,outS,cfg){
  const {
    deepGrade=[.76,1.02,.84],
    tipGrade=[1.64,1.50,.58],
    tipAdd=[30,24,-6],
    woodGrade=[1.04,.94,.86],
    flushStrength=1.10,
    stomatalSheen=0,
    alphaFloor=44,alphaCeil=180
  }=cfg

  const alphaField=new Float32Array(hiS*hiS)
  const woodField=new Float32Array(hiS*hiS)
  for(let i=0;i<hiS*hiS;i++){
    const o=i*4,a=hiBuf[o+3]/255
    alphaField[i]=a
    if(a>.5){
      const r=hiBuf[o],g=hiBuf[o+1],b=hiBuf[o+2]
      woodField[i]=r>g*.92&&r>b*1.12?1:0
    }
  }
  const dens=blurField(alphaField,hiS,Math.round(hiS*.042))
  const nearWood=blurField(woodField,hiS,Math.round(hiS*.024))

  for(let y=0;y<hiS;y++){
    const v=(y+.5)/hiS
    for(let x=0;x<hiS;x++){
      const u=(x+.5)/hiS
      const idx=y*hiS+x,o=idx*4
      const a=hiBuf[o+3]
      if(a<4)continue
      const r=hiBuf[o],g=hiBuf[o+1],b=hiBuf[o+2]
      const greenExcess=(g-Math.max(r*.94,b))/Math.max(18,g)
      const isNeedle=ramp(-.04,.16,greenExcess)
      const baseDist=Math.hypot((u-.50)*1.06,(.96-v))
      // Growing tips lie on the airy outer perimeter of branchlets, away from thick woody stems
      const airyTip=1-ramp(.14,.58,dens[idx])
      const awayStem=1-ramp(.06,.34,nearWood[idx])
      const radialTip=ramp(.30,.86,baseDist)
      const springMask=clamp((airyTip*.76+radialTip*.42)*(.42+.58*awayStem)*isNeedle*flushStrength,0,1)
      const lum=(r*.299+g*.587+b*.114)
      const contrast=1+clamp((lum-82)/190,-.18,.22)*.26

      let nr=r*mix(deepGrade[0],tipGrade[0],springMask)+tipAdd[0]*springMask
      let ng=g*mix(deepGrade[1],tipGrade[1],springMask)+tipAdd[1]*springMask
      let nb=b*mix(deepGrade[2],tipGrade[2],springMask)+tipAdd[2]*springMask
      nr=mix(r*woodGrade[0],nr*contrast,isNeedle)
      ng=mix(g*woodGrade[1],ng*contrast,isNeedle)
      nb=mix(b*woodGrade[2],nb*contrast,isNeedle)

      if(stomatalSheen>0&&isNeedle>.2){
        const sheen=stomatalSheen*isNeedle*(1-springMask*.7)*.22
        nr=mix(nr,152,sheen);ng=mix(ng,184,sheen);nb=mix(nb,164,sheen)
      }

      hiBuf[o]=byte(nr);hiBuf[o+1]=byte(ng);hiBuf[o+2]=byte(nb)
    }
  }

  const out=Buffer.alloc(outS*outS*4)
  const scaleStep=hiS/outS
  for(let y=0;y<outS;y++){
    for(let x=0;x<outS;x++){
      let sr=0,sg=0,sb=0,sa=0,wSum=0
      for(let dy=0;dy<scaleStep;dy++)for(let dx=0;dx<scaleStep;dx++){
        const o=((y*scaleStep+dy)*hiS+(x*scaleStep+dx))*4
        const a=hiBuf[o+3]
        sa+=a
        if(a>0){sr+=hiBuf[o]*a;sg+=hiBuf[o+1]*a;sb+=hiBuf[o+2]*a;wSum+=a}
      }
      const dst=(y*outS+x)*4
      const avgA=sa/(scaleStep*scaleStep)
      if(wSum>0&&avgA>6){
        const crispA=byte(clamp((avgA-alphaFloor)/(alphaCeil-alphaFloor))*255)
        out[dst]=byte(sr/wSum)
        out[dst+1]=byte(sg/wSum)
        out[dst+2]=byte(sb/wSum)
        out[dst+3]=crispA
      }
    }
  }

  // Remove stray detached micro-specks while keeping the full connected hemlock spray
  const seen=new Uint8Array(outS*outS)
  const q=new Int32Array(outS*outS)
  const compPixels=[]
  for(let i=0;i<outS*outS;i++){
    if(seen[i]||out[i*4+3]<128)continue
    let qh=0,qt=0
    q[qt++]=i;seen[i]=1
    const members=[]
    while(qh<qt){
      const k=q[qh++],cx=k%outS,cy=(k-cx)/outS
      members.push(k)
      for(let dy=-2;dy<=2;dy++)for(let dx=-2;dx<=2;dx++){
        const nx=cx+dx,ny=cy+dy
        if(nx<0||ny<0||nx>=outS||ny>=outS)continue
        const nk=ny*outS+nx
        if(!seen[nk]&&out[nk*4+3]>=128){seen[nk]=1;q[qt++]=nk}
      }
    }
    compPixels.push(members)
  }
  compPixels.sort((a,b)=>b.length-a.length)
  for(let ci=1;ci<compPixels.length;ci++){
    if(compPixels[ci].length<24){
      for(const k of compPixels[ci])out[k*4+3]=0
    }
  }

  return bleed(out,outS,12)
}

async function compileHemlockAtlas(outFile){
  const W=512,cell=256,hiS=512
  const [bough,fan]=await Promise.all([
    loadMitRgba('bough',1024),
    loadMitRgba('fan',768)
  ])

  const out=Buffer.alloc(W*W*4)

  // Tile 0 (top-left): Sunlit broad feathery hemlock spray from bough.png,
  // shifted so the stem base exits cleanly at (0.50, 0.96), clothed cleanly along
  // the lower-mid spine with a crisp photographic fan.png sprig.
  {
    const hi=Buffer.alloc(hiS*hiS*4)
    stampPhotoLayer(hi,hiS,bough,{
      dstX:.54,dstY:.51,scaleX:.96,scaleY:.98,rot:.08,flipX:false,
      srcCx:.50,srcCy:.52,srcBox:[.04,.04,.96,.96],tint:[1,1,1]
    })
    stampPhotoLayer(hi,hiS,fan,{
      dstX:.51,dstY:.64,scaleX:.38,scaleY:.38,rot:-.08,flipX:false,
      srcCx:.50,srcCy:.52,srcBox:[.10,.06,.90,.94],tint:[.94,.98,.92]
    })
    const tile=gradeAndCleanTile(hi,hiS,cell,{
      deepGrade:[.75,1.02,.83],
      tipGrade:[1.66,1.52,.56],
      tipAdd:[32,24,-6],
      flushStrength:1.18,
      alphaFloor:44,alphaCeil:178
    })
    for(let y=0;y<cell;y++)tile.copy(out,(y*W)*4,y*cell*4,(y+1)*cell*4)
  }

  // Tile 1 (top-right): Distinct asymmetric sweeping lateral hemlock fan composed from
  // layered photographic fan.png lateral plumes + angled bough.png outer sweep (NOT a
  // mirror of Tile 0!), stem anchored cleanly at (0.50, 0.95).
  {
    const hi=Buffer.alloc(hiS*hiS*4)
    // Lower-left sweeping lateral plume from fan.png
    stampPhotoLayer(hi,hiS,fan,{
      dstX:.34,dstY:.62,scaleX:.68,scaleY:.66,rot:-.58,flipX:false,
      srcCx:.48,srcCy:.52,srcBox:[.06,.04,.94,.95],tint:[.92,.98,.92],
      heteroTrim:.78,seed:13
    })
    // Longer graceful sweeping right-upper lateral branch from fan.png
    stampPhotoLayer(hi,hiS,fan,{
      dstX:.64,dstY:.48,scaleX:.80,scaleY:.78,rot:.42,flipX:true,
      srcCx:.48,srcCy:.52,srcBox:[.06,.04,.94,.95],tint:[1.00,1.03,.95],
      heteroTrim:.82,seed:29
    })
    // Central ascending feathery plume from bough.png + fan.png anchoring the stem at x=0.50
    stampPhotoLayer(hi,hiS,bough,{
      dstX:.48,dstY:.45,scaleX:.72,scaleY:.82,rot:-.22,flipX:true,
      srcCx:.50,srcCy:.50,srcBox:[.04,.04,.96,.96],tint:[.95,1.00,.95]
    })
    stampPhotoLayer(hi,hiS,fan,{
      dstX:.50,dstY:.66,scaleX:.56,scaleY:.60,rot:.04,flipX:false,
      srcCx:.46,srcCy:.54,srcBox:[.08,.06,.92,.96],tint:[.96,1.00,.94],
      heteroTrim:.74,seed:41
    })
    const tile=gradeAndCleanTile(hi,hiS,cell,{
      deepGrade:[.72,.98,.82],
      tipGrade:[1.60,1.48,.58],
      tipAdd:[28,22,-4],
      flushStrength:1.14,
      alphaFloor:44,alphaCeil:180
    })
    for(let y=0;y<cell;y++)tile.copy(out,(y*W+cell)*4,y*cell*4,(y+1)*cell*4)
  }

  // Tile 2 (bottom-left): Close-up fine flat-ranked heterophyllous hemlock shoot plume
  // composed seamlessly from crisp photographic fan.png + overlapping scale-shifted
  // short-needle ranks + upper feathery bough plume (ZERO hard crop lines or misty smears!)
  {
    const hi=Buffer.alloc(hiS*hiS*4)
    // Crisp flat-ranked long lateral needles from photographic fan.png (base at x=0.50, y=0.95)
    stampPhotoLayer(hi,hiS,fan,{
      dstX:.52,dstY:.52,scaleX:.98,scaleY:.98,rot:-.04,flipX:false,
      srcCx:.46,srcCy:.52,srcBox:[.06,.04,.94,.96],tint:[1.02,1.04,.96],
      heteroTrim:.86,seed:19
    })
    // Secondary angled photographic fan.png sub-sprig filling the left/lower symmetry organically
    stampPhotoLayer(hi,hiS,fan,{
      dstX:.45,dstY:.58,scaleX:.72,scaleY:.72,rot:-.32,flipX:true,
      srcCx:.48,srcCy:.52,srcBox:[.08,.05,.92,.95],tint:[.94,1.00,.92],
      heteroTrim:.88,seed:31
    })
    // Shorter upper-rank overlapping photographic needles for authentic Tsuga heterophylly
    stampPhotoLayer(hi,hiS,fan,{
      dstX:.52,dstY:.48,scaleX:.68,scaleY:.70,rot:.16,flipX:true,
      srcCx:.48,srcCy:.50,srcBox:[.08,.05,.92,.95],tint:[1.08,1.08,.90],
      heteroTrim:.92,seed:47
    })
    // Delicate feathery outer hemlock tip cluster from upper bough (naturally tapered, zero bottom crop)
    stampPhotoLayer(hi,hiS,bough,{
      dstX:.50,dstY:.50,scaleX:.88,scaleY:.88,rot:.08,flipX:false,
      srcCx:.50,srcCy:.52,srcBox:[.04,.04,.96,.96],tint:[.94,.98,.94]
    })
    const tile=gradeAndCleanTile(hi,hiS,cell,{
      deepGrade:[.76,1.04,.84],
      tipGrade:[1.70,1.54,.54],
      tipAdd:[34,28,-6],
      flushStrength:1.24,
      alphaFloor:44,alphaCeil:178
    })
    for(let y=0;y<cell;y++)tile.copy(out,((cell+y)*W)*4,y*cell*4,(y+1)*cell*4)
  }

  // Tile 3 (bottom-right): Distinct compact bushy shade / underside hemlock sprig
  // composed from staggered photographic fan.png clusters (distinct narrower silhouette
  // from Tile 0/1) with cool deep shade-tolerant green & glaucous stomatal sheen.
  {
    const hi=Buffer.alloc(hiS*hiS*4)
    stampPhotoLayer(hi,hiS,fan,{
      dstX:.38,dstY:.56,scaleX:.72,scaleY:.74,rot:-.36,flipX:false,
      srcCx:.48,srcCy:.52,srcBox:[.06,.04,.94,.95],tint:[.86,.94,.92],
      heteroTrim:.80,seed:61
    })
    stampPhotoLayer(hi,hiS,fan,{
      dstX:.62,dstY:.52,scaleX:.74,scaleY:.76,rot:.34,flipX:true,
      srcCx:.48,srcCy:.52,srcBox:[.06,.04,.94,.95],tint:[.88,.95,.93],
      heteroTrim:.84,seed:73
    })
    stampPhotoLayer(hi,hiS,fan,{
      dstX:.50,dstY:.44,scaleX:.76,scaleY:.78,rot:.03,flipX:false,
      srcCx:.46,srcCy:.52,srcBox:[.06,.04,.94,.95],tint:[.84,.92,.90],
      heteroTrim:.86,seed:89
    })
    stampPhotoLayer(hi,hiS,bough,{
      dstX:.51,dstY:.62,scaleX:.68,scaleY:.66,rot:.16,flipX:false,
      srcCx:.50,srcCy:.52,srcBox:[.04,.04,.96,.96],tint:[.84,.92,.90]
    })
    const tile=gradeAndCleanTile(hi,hiS,cell,{
      deepGrade:[.68,.96,.78],
      tipGrade:[1.42,1.38,.66],
      tipAdd:[18,16,-2],
      flushStrength:.88,
      stomatalSheen:.26,
      alphaFloor:44,alphaCeil:180
    })
    for(let y=0;y<cell;y++)tile.copy(out,((cell+y)*W+cell)*4,y*cell*4,(y+1)*cell*4)
  }

  await rawImage(out,W,4).png().toFile(outFile)
  return {file:outFile,width:W,height:W}
}

export const atlasGroups={
  'hemlock-leaves':{
    file:'hemlock.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    windGrid:2,
    sources:['bough','fan'],
    compile:dir=>compileHemlockAtlas(join(dir,'hemlock.cutout.png'))
  }
}

export const spec={
  id:'hemlock',label:'Western hemlock',scientific:'Tsuga heterophylla',biome:'temperate',
  archetype:'conifer',layer:'tree',variants:[0,1,2,3],
  atlas:['hemlock-leaves','pnw-bark'],foliageMat:'hemlock',woodMat:'pnwbark',barkStrip:2,leafSlot:0,
  ranges:[10,27,160],pitch:6.2,crownRadius:2.0,stemRadius:.26,soilDepth:.22,
  niche:{dy:[.65,42],slope:[0,1.05],moisture:[.38,1],sun:[0,.75],shade:[.28,1],trail:1.6,affinity:'deep-shade'},
  wind:{stem:.52,branch:.74,flutter:.66,gust:.74,touchRadius:0},
  transmission:[.26,.54,.76,.28],roughness:{foliage:.80,wood:.89},
  forms:[
    {role:'understory',height:5.4,radius:.086,reach:1.64,crown:.20,rings:15,lean:.035,droop:.32,nodding:.94},
    {role:'pole',height:13.2,radius:.205,reach:3.05,crown:.20,rings:21,lean:.028,droop:.40,nodding:.96},
    {role:'mature',height:19.6,radius:.32,reach:3.85,crown:.22,rings:24,lean:.024,droop:.44,nodding:.92},
    {role:'nurse',height:3.2,radius:.052,reach:1.08,crown:.18,rings:11,lean:.065,droop:.28,nodding:.96}
  ],
  estMeshKiB:1520
}

// ============================================================================
// 2. Hemlock Wood, Collared Fork & Sculpted 3D Pendant Cone Helpers
// ============================================================================

function hemlockTileRect(tileIdx,anchor=.50,end=.955){
  const col=tileIdx%2,row=Math.floor(tileIdx/2),pad=.006
  return [col*.5+pad,row*.5+pad,(col+1)*.5-pad,(row+1)*.5-pad,anchor,end]
}

// Smooth angle-weighted contour normals welded across mirror-tiled UV seams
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

// Grounded, root-flared scaly purplish-brown Western hemlock trunk mapped
// cleanly inside pnw-bark Strip 2 with mirror-tiling (zero seam stretch).
function emitScalyHemlockTrunk(surf,path,radii,sides,strip,halfRepeats,opt={}){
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
      // Match pnw-bark.jpg 1:4 vertical strip aspect (256x1024 px per strip)
      const vTile=clamp(arcCirc*3.4,.22,1.85)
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

// Smooth multi-ring parent-normal blending for concave compression-flanged collars
function blendHemlockCollarNormals(part,start,first,parent,radius,extraRings){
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
    const influence=ramp(-.96,.42,facing)*(1-ramp(-.25,2.8,plane.signed/radius))
    if(!influence)continue
    const rowFade=row===0?.98:row===1?.95:row===2?.78:row===3?.52:.24
    const weight=influence*rowFade
    const pos=q.clone(),original=n.clone()
    n.lerp(plane.normal,weight).normalize()
    if(row>0){
      const flareOffset=radius*.17*influence*(1-ramp(.45,1.8,plane.distance/radius))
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

// Smooth 4-ring concave compression-flanged collared fork builder (zero pipe-stab seams)
function growCollaredHemlockBranch(barkTubeFn,part,path,radii,sides,strip,opt,join){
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
      [Math.max(r0*.38,exitDist-r0*.16),.34],
      [exitDist+r0*.55,.20],
      [exitDist+r0*1.55,.08],
      [exitDist+r0*2.80,.02]
    ]
    for(const [d,bulge] of collars){
      if(d<indices.at(-1)*distance+r0*.30||d>distance-r0*.28)continue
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
      const dirWeight=dir.y<0?mix(1.0,1.48,-dir.y):mix(1.0,.66,dir.y)
      return k===0?1:f*(1+bulge*dirWeight)
    }
  }
  barkTubeFn(part,points,allRadii,sides,strip,curve)
  if(extra)blendHemlockCollarNormals(part,start,first,parent,r0,extra)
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

// Sculpt one botanically scaled (1.5-2.0 cm) 3D ovoid pendant Western hemlock
// seed cone (Tsuga heterophylla) on pnwbark:
//   - Slender curved 3D woody pedicel rooted strictly INSIDE parent twiglet
//     centerline (r < twigRad) curving gracefully downward into a sleek ovoid
//     solid cone core (100% continuous solid mesh -> passes bearing()!)
//   - 5 Fibonacci spiral tiers of sleek, crisp, broadly-rounded obovate papery
//     scales hugging a smooth ovoid envelope (zero caterpillar lumpiness!) with
//     rich warm golden-cinnamon-russet scale faces over deep chestnut crevices.
function sculptHemlockPendantCone(barkTubeFn,wood,attachPt,twigRad,twigDir,hangDir,coneLen,wind,phase,hero=false){
  const down=hangDir.clone().normalize()
  const {a:axis,u:right,v:fwd}=axisFrame(down)
  const pedLen=coneLen*.26
  const rIn=Math.max(.00038,Math.min(twigRad*.52,coneLen*.030))
  const rPed=Math.max(.00050,Math.min(twigRad*.58,coneLen*.035))

  // Fine slender curved 3D woody pedicel entering cleanly into sleek ovoid cone core
  const p0=attachPt.clone()
  const p1=plus(p0,twigDir,pedLen*.32).addScaledVector(down,pedLen*.46)
  const coneTop=plus(p0,twigDir,pedLen*.42).addScaledVector(down,pedLen)
  const corePts=[
    p0,
    p1,
    coneTop,
    plus(coneTop,down,coneLen*.18),
    plus(coneTop,down,coneLen*.46),
    plus(coneTop,down,coneLen*.76),
    plus(coneTop,down,coneLen*.94)
  ]
  const coreRads=[
    rIn,
    rPed,
    rPed*1.25,
    coneLen*.17,
    coneLen*.20,
    coneLen*.13,
    coneLen*.02
  ]
  barkTubeFn(wood,corePts,coreRads,hero?6:5,2,{
    pointed:true,tile:.04,
    color:t=>t<.38?blend([1.02,.76,.50],[.84,.54,.30],t/.38):blend([.44,.24,.12],[.58,.36,.18],(t-.38)/.62),
    wind:()=>wind
  })

  // Smooth ovoid outer envelope R(yNorm) so all 5 overlapping scale tiers form ONE
  // cohesive, sleek, crisp ovoid Western hemlock cone (zero pinched rings or lumps!)
  const envR=yN=>coneLen*.315*Math.sin(Math.pow(clamp(yN,.03,.98),.72)*Math.PI)

  const uLo=3*.25+.024,uHi=3*.25+.226
  const tiers=hero
    ?[
      {y:.02,n:5,ySpan:.24,wid:coneLen*.22,lip:.048,col:[1.12,.74,.38]},
      {y:.16,n:6,ySpan:.30,wid:coneLen*.30,lip:.058,col:[1.28,.86,.46]},
      {y:.34,n:6,ySpan:.32,wid:coneLen*.34,lip:.062,col:[1.36,.94,.52]},
      {y:.54,n:5,ySpan:.30,wid:coneLen*.30,lip:.055,col:[1.34,.92,.50]},
      {y:.72,n:4,ySpan:.24,wid:coneLen*.22,lip:.042,col:[1.22,.82,.44]}
    ]
    :[
      {y:.04,n:4,ySpan:.28,wid:coneLen*.26,lip:.050,col:[1.16,.78,.42]},
      {y:.28,n:5,ySpan:.32,wid:coneLen*.32,lip:.058,col:[1.32,.90,.48]},
      {y:.54,n:4,ySpan:.30,wid:coneLen*.28,lip:.052,col:[1.32,.90,.48]},
      {y:.74,n:3,ySpan:.22,wid:coneLen*.20,lip:.040,col:[1.20,.80,.42]}
    ]

  const rows=hero?4:2,cols=hero?4:2
  for(let ti=0;ti<tiers.length;ti++){
    const tr=tiers[ti]
    const azOff=phase+ti*1.16
    for(let k=0;k<tr.n;k++){
      const az=azOff+k*(TAU/tr.n)
      const radDir=right.clone().multiplyScalar(Math.cos(az)).addScaledVector(fwd,Math.sin(az)).normalize()
      const sideDir=point().crossVectors(axis,radDir).normalize()
      const posAt=(t,sx)=>{
        // Broad smooth rounded-obovate papery hemlock scale contour
        const wEnv=t<.66
          ?mix(.36,1.0,Math.sin((t/.66)*Math.PI*.5))
          :Math.sqrt(Math.max(.08,1-Math.pow((t-.66)/.34,2)*.92))
        const hw=tr.wid*.5*wEnv
        const yN=tr.y+tr.ySpan*t
        // Anchor t=0 strictly inside the solid ovoid core centerline -> 100% bearing() pass!
        // Then hug the smooth ovoid envelope envR(yN) with a crisp slight shingle lip at t->1!
        const surfR=t===0?coneLen*.018:mix(coneLen*.04,envR(yN)+coneLen*tr.lip*Math.pow(t,1.35),Math.pow(t,.45))
        const cup=-hw*.14*sx*sx // Subtle convex shingle curvature across scale width
        return plus(coneTop,axis,coneLen*yN)
          .addScaledVector(radDir,surfR+cup)
          .addScaledVector(sideDir,sx*hw)
      }
      for(let j=0;j<=rows;j++){
        const t=j/rows
        for(let i=0;i<=cols;i++){
          const sx=(i/cols)*2-1
          const q=posAt(t,sx)
          const dt=posAt(Math.min(1,t+.04),sx).sub(posAt(Math.max(0,t-.04),sx))
          const ds=posAt(t,Math.min(1,sx+.08)).sub(posAt(t,Math.max(-1,sx-.08)))
          const n=point().crossVectors(dt,ds).normalize()
          if(n.dot(radDir)<.24)n.addScaledVector(radDir,.76).normalize()
          // Crisp papery shingle contrast: deep warm chestnut overlap crevice -> luminous golden-tan rim!
          const rimHighlight=ramp(.68,1.0,t)*.16
          const shade=(mix(.36,1.12,Math.pow(t,.74))+rimHighlight)*(.90+.12*(1-sx*sx))
          wood.vertex(q,n,mix(uLo,uHi,.5+sx*.40),mix(.10,.44,t),scale(tr.col,shade),wind)
          if(i&&j){
            const b=wood.count-1
            wood.quad(b-cols-2,b-1,b,b-cols-1)
          }
        }
      }
    }
  }
  return plus(coneTop,down,coneLen*.46)
}

// ============================================================================
// 3. AAA Western Hemlock (Tsuga heterophylla) Procedural Tree Generator
// ============================================================================

export function grow(species,variant,lod=0,env=null,helpers){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const r=random('hemlock-aaa-v2',variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const leaf=model.part(species.foliageMat)
  const {height:H,radius:R,reach,crown,lean,droop,nodding=.94}=form
  const wProf=species.wind
  const strip=species.barkStrip??2
  const joints=junctionStats()
  const isSmall=form.role==='understory'||form.role==='nurse'
  const isMature=form.role==='mature'
  const isConeBearing=variant===1||variant===2
  const tileRects=[0,1,2,3].map(i=>hemlockTileRect(i))
  const sunDir=point(.62,.72,.48).normalize()

  // Honour in-situ hero-tree env hooks: lightAzimuth, leanBoost, boughScale
  const leanAz=env?.lightAzimuth??r(0,TAU)
  const leanAmt=env?.leanBoost?lean*env.leanBoost:lean
  const leanX=Math.cos(leanAz)*leanAmt*H,leanZ=Math.sin(leanAz)*leanAmt*H

  // Orient the iconic nodding J-curved leader so it silhouettes crisply across ALL THREE
  // whole-tree views (side +Z, elevated 3/4, and low/underside — >= 68% profile in every view!)
  const nodAz=(variant%2===0?-.35:2.96)+r(-.06,.06)
  const nodDx=Math.cos(nodAz),nodDz=Math.sin(nodAz)

  // -------------------------------------------------------------------------
  // A. Grounded Root-Flared Dark Scaly Trunk + Signature Nodding J-Leader
  // -------------------------------------------------------------------------
  const rootDepth=-Math.max(.26,R*.92)
  const trunkBaseStops=lod===0
    ?[
      rootDepth/H,-Math.max(.08,R*.28)/H,0,.012,.028,.052,.088,.135,.20,
      .28,.37,.46,.55,.64,.72,.80,.86
    ]
    :lod===1
      ?[rootDepth/H,0,.035,.10,.22,.38,.55,.72,.86]
      :[rootDepth/H,0,.08,.28,.54,.78,.86]

  const leaderSteps=lod===0?8:lod===1?5:3
  const trunkPath=[],trunkRad=[],trunkT=[]
  const wobblePhase=r(0,TAU)

  const shaftPosAt=t=>{
    const y=t*H
    const sway=Math.pow(t,1.42)
    const x=leanX*sway+R*.24*Math.sin(t*4.6+wobblePhase)*Math.sin(t*Math.PI)
    const z=leanZ*sway+R*.24*Math.cos(t*3.8+wobblePhase)*Math.sin(t*Math.PI)
    return point(x,y,z)
  }

  for(let i=0;i<trunkBaseStops.length;i++){
    const ts=trunkBaseStops[i]
    const t=Math.max(0,ts)
    const p=ts<0?point(0,ts*H,0):shaftPosAt(t)
    trunkPath.push(p)
    trunkT.push(t)
    // Continuous concave trumpet root flare that keeps splaying outward smoothly
    // all the way into the soil (y <= 0) — ZERO bottle-like inward pinch at the base!
    const bell=Math.min(1.48,Math.exp(-p.y/(R*2.25)))
    const flare=1+(isSmall?.72:isMature?.92:.84)*bell
    const shaft=Math.pow(Math.max(.004,1-t*.945),.80)
    // Taper upper bole above t=0.66 smoothly down to a slender flexible leader whip
    // (~12-16 mm radius at t=0.86 instead of a thick 6-8 cm stovepipe!)
    const whipTaper=mix(1.0,isSmall?.42:.22,Math.pow(ramp(.64,.86,t),1.35))
    trunkRad.push(Math.max(.0045,R*shaft*flare*whipTaper))
  }

  // Construct the graceful drooping J-curved flexible leader whip from t=0.86..1.0:
  // Arches up and smoothly over through ~143 deg with gentle 3D helical curl (~28 deg
  // azimuth drift) so NO single camera azimuth flattens the hook, tapering rapidly to
  // a whip-thin (~4-6 mm) flexible shoot tip!
  const whipBase=trunkPath.at(-1).clone()
  const whipR0=trunkRad.at(-1)
  const whipLen=H*(isSmall?.182:.168)*clamp(nodding,.80,1.15)
  const maxBend=2.50*clamp(nodding,.88,1.06)
  const curlSign=variant%2===0?1:-1
  const whipTangents=[]
  let curP=whipBase.clone()
  const segArc=whipLen/leaderSteps
  for(let k=1;k<=leaderSteps;k++){
    const u=k/leaderSteps
    const theta=maxBend*Math.pow(u,1.42)
    const prevTheta=maxBend*Math.pow((k-1)/leaderSteps,1.42)
    const midTheta=.5*(theta+prevTheta)
    const midU=(k-.5)/leaderSteps
    const azHere=nodAz+curlSign*.48*midU*midU
    const stepDir=point(Math.cos(azHere)*Math.sin(midTheta),Math.cos(midTheta),Math.sin(azHere)*Math.sin(midTheta)).normalize()
    curP=plus(curP,stepDir,segArc)
    trunkPath.push(curP.clone())
    trunkT.push(mix(.86,1,u))
    trunkRad.push(Math.max(.0016,whipR0*Math.pow(1-u*.88,1.35)))
    whipTangents.push(stepDir)
  }

  const trunkAt=hNorm=>{
    const target=clamp(hNorm)
    for(let i=1;i<trunkT.length;i++){
      if(trunkT[i]>=target||i===trunkT.length-1){
        const t0=trunkT[i-1],t1=trunkT[i]
        const u=clamp((target-t0)/Math.max(1e-5,t1-t0))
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
  const trunkSides=lod===0?24:lod===1?10:6
  const trunkHalfRepeats=lod===0?(isSmall?4:isMature?6:4):lod===1?2:1
  const flutePhase1=variant*1.63+.55,flutePhase2=variant*2.31+1.12
  const fluteAmp=isSmall?.24:isMature?.28:.25

  const trunkSocket=emitScalyHemlockTrunk(wood,trunkPath,trunkRad,trunkSides,strip,trunkHalfRepeats,{
    pointed:true,contour:lod===0,support:lod<2,
    flute:(t,p,a)=>{
      if(lod===2)return 1
      // Keep organic root buttress flutes growing smoothly all the way down into soil!
      const baseEnv=Math.min(1.38,Math.exp(-p.y/(R*3.8)))
      const upperRib=.026*(1-t)
      const wave=.58*Math.cos(5*a+flutePhase1)+.30*Math.cos(3*a-flutePhase2)+.12*Math.cos(7*a+flutePhase1*1.4)
      return 1+(fluteAmp*baseEnv+upperRib)*wave
    },
    color:(t,q,i,a,fluteVal)=>{
      const groundDamp=ramp(-.08,R*2.2,q.y)
      const furrowAO=clamp(.74+(fluteVal-1)*1.45,.56,1.18)
      const hLift=mix(.98,1.16,t)
      // Crisp dark purplish-brown scaly hemlock bark with clear ridge/furrow contrast
      const baseC=[mix(.82,1.22,groundDamp),mix(.76,1.15,groundDamp),mix(.72,1.12,groundDamp)]
      return [baseC[0]*furrowAO*hLift,baseC[1]*furrowAO*hLift,baseC[2]*furrowAO*hLift]
    },
    wind:(t,p)=>p.y<=.001?still:helpers.windTuple(wProf,clamp(t),0,0,trunkPhase)
  })

  // Emit one feathery flat-ranked photographic hemlock needle spray
  function emitHemlockSpray(origin,dir,rollRad,len,wid,tileIdx,hNorm,bNorm,phase,aoScale,droopArc,highDetail=false){
    const {along,across,normal}=helpers.sprayFrame(dir,UP)
    if(Math.abs(rollRad)>1e-3){
      across.applyAxisAngle(along,rollRad).normalize()
      normal.crossVectors(across,along).normalize()
      if(normal.y<0){normal.negate();across.negate()}
    }
    const sunAlign=clamp(.5+.5*normal.dot(sunDir))
    const tint=[
      aoScale*mix(.86,1.06,sunAlign)*r(.95,1.05),
      aoScale*mix(.90,1.08,sunAlign)*r(.95,1.05),
      aoScale*mix(.86,1.02,sunAlign)*r(.94,1.05)
    ]
    const rows=lod===0?(highDetail?3:2):lod===1?2:1
    const cols=lod===0?(highDetail?2:1):1
    spray(leaf,tileRects[tileIdx],origin,
      along.clone().multiplyScalar(len),
      across.clone().multiplyScalar(wid),
      normal,tint,
      ly=>helpers.windTuple(wProf,hNorm,clamp(bNorm*.85+ly*.15),ly,phase),
      {
        arc:lod===2?-len*.16:droopArc,
        cup:lod===2?0:wid*.08,
        turn:lod===0?r(-.06,.06)*wid:0,
        rows,cols,flip:r()<.5?1:-1,tipLight:.14
      })
    return {along,across,normal}
  }

  // -------------------------------------------------------------------------
  // B. Fine Feathery Horizontal-to-Drooping Primary Boughs & Sub-Boughs
  // -------------------------------------------------------------------------
  // Staggered organically along the bole with extra upper-crown fullness so
  // feathery cascading skirts overlap softly — ZERO pancake shelves or bare trunk gaps!
  const totalBoughs=lod===0
    ?(isSmall?32:isMature?38:39)
    :lod===1
      ?(isSmall?21:27)
      :(isSmall?16:22)
  const boughSegs=lod===0?5:lod===1?4:2
  const subSides=4

  let golden=r(0,TAU)
  const boughRecords=[]
  let heroCollarRecord=null,heroCollarScore=-Infinity
  let heroSprayRecord=null,heroSprayScore=-Infinity
  let heroConeRecord=null,heroConeScore=-Infinity

  for(let idx=0;idx<totalBoughs;idx++){
    const bt=idx/Math.max(1,totalBoughs-1)
    // Gentle bias packing slightly more staggered boughs into mid/upper crown (no upper gaps!)
    const hT=clamp(mix(crown,.885,Math.pow(bt,.90))+r(-.018,.018),crown*.92,.895)
    const {p:origin,rad:tRad}=trunkAt(hT)
    golden+=2.399963+r(-.24,.24)
    const az=golden
    const dx=Math.cos(az),dz=Math.sin(az)
    const sx=-dz,sz=dx

    const crownT=clamp((hT-crown)/Math.max(.1,.895-crown))
    // Soft organic conical Western hemlock profile tapering smoothly into the nodding whip,
    // with asymmetric vigor jitter in the upper crown so spacing never looks tidy or mechanical!
    const profile=Math.pow(1-crownT,.66)*(1+.18*Math.sin(crownT*Math.PI))+.17*(1-crownT)
    const vigor=crownT>.55
      ?(idx%3===0?r(1.10,1.26):idx%2===0?r(.70,.88):r(.86,1.14))
      :(idx%5===0?r(1.06,1.18):idx%3===0?r(.76,.92):r(.88,1.10))
    let len=reach*clamp(profile,.22,1.18)*vigor
    if(env?.boughScale)len*=env.boughScale(origin.x,origin.y,origin.z,dx,dz,len)
    if(len<.22)continue

    const bPhase=r(.04,.96)
    const woodLen=len*(lod===0?.74:.70)
    const bR0=Math.min(tRad*.34,Math.max(.010,len*.022))

    const lowWeight=1-crownT*.72
    const bDroop=droop*(.84+.34*lowWeight)*r(.84,1.22)
    // Natural organic emergence angle (~16-22 deg gentle downward sweep on lower-mid boughs,
    // gently ascending then drooping in upper crown — never a rigid 90-deg T-pipe!)
    const startLift=mix(-.44,.28,crownT)+r(-.08,.08)
    const latSway=r(-.15,.15)*woodLen
    const latFreq=r(1.0,1.5)

    const collarClear=Math.min(woodLen*.50,tRad+Math.max(.14,bR0*4.0))
    const u1=clamp(collarClear/Math.max(1e-4,woodLen),.18,.50)
    const minBoughY=Math.max(.72,H*.13)
    const bPath=[],bRad=[]
    for(let s=0;s<=boughSegs;s++){
      const u=s===0?0:mix(u1,1,(s-1)/Math.max(1,boughSegs-1))
      const dist=u*woodLen
      const uArc=clamp((u-u1*.50)/Math.max(.1,1-u1*.50))
      const archY=(startLift*u-bDroop*Math.pow(uArc,1.55)*.54)*woodLen*.60
      const swayOff=latSway*Math.sin(uArc*Math.PI*latFreq)*uArc
      const q=point(
        origin.x+dx*dist+sx*swayOff,
        Math.max(minBoughY,origin.y+archY),
        origin.z+dz*dist+sz*swayOff
      )
      bPath.push(q)
      bRad.push(Math.max(.0022,bR0*Math.pow(1-u*.92,.88)))
    }

    boughRecords.push({idx,bt,hT,crownT,origin,tRad,az,dx,dz,sx,sz,len,woodLen,bR0,bDroop,bPhase,bPath,bRad})
  }

  // Select unobstructed sunlit hero cameras for branch-collar, bough-spray, and pendant-cone
  if(lod===0){
    for(const rec of boughRecords){
      const {hT,origin,tRad,dx,dz,sx,sz,bR0,bPath}=rec
      if(hT<crown+.03||hT>.46||bR0<.014)continue
      const sideSign=(sunDir.x*(-dz)+sunDir.z*dx)>=0?1:-1
      const camDir=point(sx*sideSign*.98+dx*.14,-.04,sz*sideSign*.98+dz*.14).normalize()
      const exitPt=plus(origin,point(dx,0,dz),tRad)
      const bDir=bPath[1].clone().sub(bPath[0]).normalize()
      const focus=plus(exitPt,bDir,bR0*1.9).addScaledVector(UP,-bR0*.20)
      const distCam=Math.max(.32,tRad*2.35+bR0*5.2)
      const eyePt=plus(focus,camDir,distCam)
      const viewFwd=focus.clone().sub(eyePt).normalize()
      let clutter=0
      for(const other of boughRecords){
        if(other===rec)continue
        for(const pt of other.bPath){
          const rel=pt.clone().sub(eyePt)
          const along=rel.dot(viewFwd)
          if(along<.04)continue
          const perp=rel.clone().addScaledVector(viewFwd,-along).length()
          const maxR=along*.46 // Generous clearance so zero lower twigs poke into corners!
          if(perp<maxR)clutter+=(1-perp/maxR)*4.0
        }
      }
      const score=camDir.dot(sunDir)*2.4+(dx*sunDir.x+dz*sunDir.z)*.9+bR0*12-Math.abs(hT-.26)*2.0-clutter
      if(score>heroCollarScore){heroCollarScore=score;heroCollarRecord=rec}
    }

    for(const rec of boughRecords){
      const {hT,dx,dz,len,bPath}=rec
      if(hT<crown+.04||hT>.48||len<reach*.68)continue
      const sunOuter=dx*sunDir.x+dz*sunDir.z
      const tip=bPath.at(-1)
      const tipR=Math.hypot(tip.x,tip.z)
      let overhang=0
      for(const other of boughRecords){
        if(other===rec||other.origin.y<=rec.origin.y)continue
        if(other.origin.y-rec.origin.y<1.8){
          if(other.dx*dx+other.dz*dz>.55){
            const oTipR=Math.hypot(other.bPath.at(-1).x,other.bPath.at(-1).z)
            if(oTipR>tipR-.40)overhang+=(oTipR-(tipR-.40))*2.2
          }
        }
      }
      const score=sunOuter*2.6+tipR*1.05-overhang
      if(score>heroSprayScore){heroSprayScore=score;heroSprayRecord=rec}
    }

    // Pick the widest protruding sunlit lower-outer bough for `pendant-cone` on v1/v2
    // separated cleanly in azimuth from `heroSprayRecord` so the two close-up cameras
    // NEVER photobomb each other, with pure open sky behind the hanging cones!
    if(isConeBearing){
      for(const rec of boughRecords){
        if(rec===heroSprayRecord||rec===heroCollarRecord)continue
        if(heroSprayRecord&&(rec.dx*heroSprayRecord.dx+rec.dz*heroSprayRecord.dz)>.35)continue
        const {hT,dx,dz,len,bPath}=rec
        if(hT<crown||hT>crown+.24||len<reach*.68)continue
        const sunOuter=dx*sunDir.x+dz*sunDir.z
        if(sunOuter<.05)continue
        const tip=bPath.at(-1)
        const tipR=Math.hypot(tip.x,tip.z)
        let neighborBlock=0
        for(const other of boughRecords){
          if(other===rec)continue
          const oTip=other.bPath.at(-1)
          const d=oTip.distanceTo(tip)
          if(d<1.65)neighborBlock+=(1.65-d)*2.6
          if(other.origin.y<rec.origin.y&&(other.dx*dx+other.dz*dz)>.45){
            const oR=Math.hypot(oTip.x,oTip.z)
            if(oR>tipR-.45)neighborBlock+=(oR-(tipR-.45))*4.0
          }
        }
        const score=sunOuter*3.0+tipR*1.45-hT*2.2-neighborBlock
        if(score>heroConeScore){heroConeScore=score;heroConeRecord=rec}
      }
    }
  }

  let sampleCollar=null,sampleSpray=null,sampleCone=null
  let coneBoughsPlaced=0
  const maxConeBoughs=lod===0&&isConeBearing?6:0

  for(const rec of boughRecords){
    const {idx,hT,crownT,origin,tRad,dx,dz,sx,sz,len,woodLen,bR0,bDroop,bPhase,bPath,bRad}=rec
    const isHeroCollar=rec===heroCollarRecord
    const isHeroSpray=rec===heroSprayRecord
    const isHeroCone=rec===heroConeRecord
    const sidesHere=lod===0?(isHeroCollar?12:hT<.48?8:6):lod===1?5:3

    // Decide up front whether this bough bears cones at LOD 0 so EVERY cone-bearing
    // bough uses ONE continuous seamless woody bough->outer-shootlet tube (ZERO splice
    // seam, ZERO bare bPath tip spike, 100% lush normal bough foliage + outer 3D forks!)
    const sunOuter=dx*sunDir.x+dz*sunDir.z
    const isConeBough=lod===0&&isConeBearing&&!isHeroCollar&&(
      isHeroCone||(coneBoughsPlaced<maxConeBoughs&&hT>.28&&hT<.78&&sunOuter>-.10&&idx%5===0)
    )

    let shootPath=null,shootRad=null,shootBackLat=null,shootOutHoriz=null,shootSideHoriz=null,shootLen=0
    let woodPath=bPath,woodRad=bRad
    if(isConeBough){
      const bTipTang=bPath.at(-1).clone().sub(bPath.at(-2)).normalize()
      const bEndPt=bPath.at(-1).clone()
      const sideSign=(sunDir.x*(-dz)+sunDir.z*dx)>=0?1:-1
      shootOutHoriz=point(dx,0,dz).normalize()
      shootSideHoriz=point(sx*sideSign,0,sz*sideSign).normalize()
      const shootDir=bTipTang.clone().multiplyScalar(.68)
        .addScaledVector(shootOutHoriz,.34)
        .addScaledVector(UP,.04)
        .normalize()
      const twigLat=point(-shootDir.z,0,shootDir.x).normalize()
      const awayCamSign=twigLat.dot(shootSideHoriz)>0?-1:1
      shootBackLat=twigLat.clone().multiplyScalar(awayCamSign)
      shootLen=clamp(len*.25,.44,.58)
      const shootSegs=6
      const sPts=[],sRads=[]
      const endR=Math.min(bRad.at(-1),.0028)
      for(let s=1;s<=shootSegs;s++){
        const u=s/shootSegs
        sPts.push(plus(bEndPt,shootDir,shootLen*u)
          .addScaledVector(UP,.018*Math.sin(u*Math.PI*.72)-.078*u*u)
          .addScaledVector(shootBackLat,.014*Math.sin(u*Math.PI*1.35)))
        sRads.push(Math.max(.00075,mix(endR,.00075,Math.pow(u,.85))))
      }
      woodPath=[...bPath,...sPts]
      woodRad=[...bRad.slice(0,-1),endR,...sRads]
      shootPath=[bEndPt,...sPts]
      shootRad=[endR,...sRads]
    }

    const boughSock=growCollaredHemlockBranch(helpers.barkTube,wood,woodPath,woodRad,sidesHere,strip,{
      pointed:true,aspect:3.4,
      // Match trunk vertex tone seamlessly right at the collar (zero tonal seam line!)
      color:u=>{
        const hLift=mix(.98,1.16,hT)
        return [mix(1.22*hLift,1.16,u),mix(1.15*hLift,1.10,u),mix(1.12*hLift,1.06,u)]
      },
      wind:u=>helpers.windTuple(wProf,hT,clamp(u*.92),0,bPhase)
    },{parent:lod<2?trunkSocket:null,detail:lod===0,support:lod===0&&len>1.25,report:lod<2?joints:null})

    if(isHeroCollar){
      const exitPt=plus(origin,point(dx,0,dz),tRad)
      const bDir=bPath[1].clone().sub(bPath[0]).normalize()
      const sideSign=(sunDir.x*(-dz)+sunDir.z*dx)>=0?1:-1
      const camDir=point(sx*sideSign*.98+dx*.14,-.04,sz*sideSign*.98+dz*.14).normalize()
      const focus=plus(exitPt,bDir,bR0*1.9).addScaledVector(UP,-bR0*.20)
      const distCam=Math.max(.32,tRad*2.35+bR0*5.2)
      sampleCollar={
        name:'branch-collar',
        point:focus.toArray(),
        eye:plus(focus,camDir,distCam).toArray(),
        width:Math.max(.26,tRad*2.2),fov:34,bareWood:true
      }
    }

    // Order-2 collared woody lateral sub-boughs on ALL major lower/mid boughs (including cone boughs!)
    const subBoughs=lod===0&&boughSock&&len>1.35?(isHeroSpray?2:len>2.5&&idx%2===0?2:idx%2===0?1:0):0
    for(let sb=0;sb<subBoughs;sb++){
      const su=subBoughs===2?(sb===0?.34:.64):.48
      const {p:sOrig,rad:sParentR,tang:sPTang}=samplePath(bPath,bRad,su)
      const sgn=(sb+idx)%2?1:-1
      const sAz=Math.atan2(sPTang.z,sPTang.x)+sgn*r(.52,.86)
      const sdx=Math.cos(sAz),sdz=Math.sin(sAz)
      const sLen=clamp(len*(.38-.08*su)*r(.86,1.14),.34,1.38)
      const sWoodLen=sLen*.70
      const sR0=Math.min(sParentR*.48,Math.max(.0045,sParentR*.44))
      const sSegs=3
      const sPath=[],sRad=[]
      for(let k=0;k<=sSegs;k++){
        const u=k/sSegs,dist=u*sWoodLen
        const sag=(-bDroop*.48*Math.pow(u,1.5))*sWoodLen*.5
        sPath.push(point(sOrig.x+sdx*dist,Math.max(.25,sOrig.y+sag),sOrig.z+sdz*dist))
        sRad.push(Math.max(.0018,sR0*Math.pow(1-u*.86,.86)))
      }
      growCollaredHemlockBranch(helpers.barkTube,wood,sPath,sRad,subSides,strip,{
        pointed:true,aspect:3.4,
        color:u=>[mix(.96,1.14,u),mix(.92,1.08,u),mix(.88,1.04,u)],
        wind:u=>helpers.windTuple(wProf,hT,clamp(su*.85+u*.15),0,bPhase)
      },{parent:boughSock,detail:false,report:joints})

      const sNodes=2
      for(let k=0;k<=sNodes;k++){
        const term=k===sNodes
        const u=term?.95:mix(.34,.76,k/Math.max(1,sNodes-1))
        const {p:ap,tang:tg}=samplePath(sPath,sRad,u)
        const lat=point(-tg.z,0,tg.x)
        if(lat.lengthSq()<1e-5)lat.set(1,0,0)
        lat.normalize()
        const spLen=clamp(sLen*(term?.62:.54)*(1-.14*u)*r(.88,1.14),.26,.94)
        const spWid=spLen*.86
        const sides2=term?[0,-1,1]:[-1,1]
        for(const s2 of sides2){
          const dVec=tg.clone().multiplyScalar(s2===0?.94:.54)
            .addScaledVector(lat,s2*.78)
            .addScaledVector(UP,s2===0?-.22:-.34+r(-.10,.08))
            .normalize()
          const roll=s2===0?r(-.14,.14):s2*r(.22,.48)
          const tile=s2===0?2:(u>.55?0:1)
          const ao=mix(.78,1.06,clamp(hT*.52+u*.48))
          emitHemlockSpray(ap,dVec,roll,spLen,spWid,tile,hT,clamp(su*.85+u*.15),bPhase,ao,-spLen*r(.18,.26),isHeroSpray)
        }
      }
    }

    // Layered flat-ranked feathery foliage along EVERY primary bough identically
    // (full lateral sprays, full upper cover shingles, full terminal fan — zero stripped limbs!)
    const pairs=lod===0
      ?Math.max(3,Math.round(len*(isMature?1.45:1.80)))
      :lod===1
        ?Math.max(2,Math.round(len*(isMature?1.15:1.35)))
        :Math.max(2,Math.round(len*1.00))

    let outerTipFocus=null,outerTipLen=0
    for(let k=0;k<=pairs;k++){
      const terminal=k===pairs
      const u=terminal?.97:(pairs===1?.50:mix(.14,.86,k/Math.max(1,pairs-1)))
      const {p:anchorPt,tang}=samplePath(bPath,bRad,u)
      const sideVec=point(-tang.z,0,tang.x)
      if(sideVec.lengthSq()<1e-5)sideVec.set(1,0,0)
      sideVec.normalize()

      const smallBoost=isSmall?1.20:1
      const upperBoost=mix(1.0,isMature?1.36:1.28,crownT)
      const baseScale=(terminal?.48:lod===2?1.22:lod===1?.78:.50)*smallBoost*upperBoost
      // Naturally taper outer bough lateral sprays on cone-bearing boughs toward the
      // delicate weeping outer cone shootlet (broad mid-bough -> fine outer branchlets)
      const tipTaper=lod===0&&isConeBough?mix(1.0,.52,ramp(.58,.90,u)):1.0
      const sprayLen=clamp(len*baseScale*(1-.16*u)*tipTaper*r(.88,1.14),.30,lod===0?1.24:2.15)
      const sprayWid=sprayLen*(lod===2?1.34:.90)
      const ao=mix(.74,1.08,clamp(hT*.45+u*.55))

      if(terminal){
        // On cone-bearing boughs, fan medium-fine flanking & dorsal terminal sprays cleanly
        // around the base of the collinear weeping outer cone shootlet so the bough tapers
        // naturally with full lush cover and zero oversized cards intruding on the outer cones!
        const termFan=lod===0?(isConeBough?[
          {yaw:-.78,pitch:-.18,roll:-.20,lM:.76,wM:.76,tile:0,back:.32},
          {yaw:.78,pitch:-.18,roll:.20,lM:.76,wM:.76,tile:1,back:.32},
          {yaw:0,pitch:.10,roll:.04,lM:.68,wM:.72,tile:2,back:.36}
        ]:[
          {yaw:0,pitch:-.18,roll:0,lM:1.06,wM:.88,tile:2,back:.14},
          {yaw:-.50,pitch:-.28,roll:-.24,lM:.94,wM:.86,tile:0,back:.22},
          {yaw:.50,pitch:-.28,roll:.24,lM:.94,wM:.86,tile:1,back:.22},
          {yaw:0,pitch:.04,roll:.04,lM:.82,wM:.80,tile:2,back:.26}
        ]):lod===1?[
          {yaw:0,pitch:-.14,roll:0,lM:1.14,wM:.98,tile:2,back:.10},
          {yaw:-.48,pitch:-.22,roll:-.22,lM:.94,wM:.88,tile:0,back:.16},
          {yaw:.48,pitch:-.22,roll:.22,lM:.94,wM:.88,tile:1,back:.16}
        ]:[
          {yaw:0,pitch:-.18,roll:0,lM:1.34,wM:1.26,tile:0,back:.12}
        ]
        for(const tf of termFan){
          const dVec=tang.clone().multiplyScalar(Math.cos(tf.yaw))
            .addScaledVector(sideVec,Math.sin(tf.yaw))
            .addScaledVector(UP,anchorPt.y<Math.max(.95,H*.16)?Math.max(-.04,tf.pitch):tf.pitch)
            .normalize()
          const startPt=plus(anchorPt,tang,-woodLen*tf.back*.28)
          const fLen=sprayLen*tf.lM*(isHeroSpray?.82:1),fWid=sprayWid*tf.wM*(isHeroSpray?.84:1)
          const fRoll=isHeroSpray?tf.roll*.45:tf.roll
          emitHemlockSpray(startPt,dVec,fRoll,fLen,fWid,tf.tile,hT,1,bPhase,ao*1.04,-fLen*(anchorPt.y<Math.max(.95,H*.16)?.10:.20),true)
        }
        outerTipFocus=plus(anchorPt,tang,sprayLen*.34)
        outerTipLen=sprayLen
      }else{
        const floorY=Math.max(.34,H*.075)
        for(const sgn of [-1,1]){
          let pitch=mix(-.40,-.22,crownT)-.08*u+r(-.10,.08)
          let sLenHere=isHeroSpray&&u>.56?sprayLen*.76:sprayLen
          let sWidHere=isHeroSpray&&u>.56?sLenHere*.88:sprayWid
          let arcHere=-sLenHere*r(.16,.24)
          if(anchorPt.y+pitch*sLenHere+arcHere<floorY){
            pitch=Math.max(pitch,(floorY-anchorPt.y-arcHere*.45)/Math.max(.2,sLenHere))
            arcHere=-sLenHere*.10
          }
          const dVec=tang.clone().multiplyScalar(.54)
            .addScaledVector(sideVec,sgn*.78)
            .addScaledVector(UP,pitch)
            .normalize()
          const roll=isHeroSpray?sgn*r(.08,.22):sgn*r(.22,.46)
          const tile=isHeroSpray&&u>.56?2:(u>.62?2:u<.28?3:(k%2?1:0))
          const pt=plus(anchorPt,sideVec,sgn*.004)
          emitHemlockSpray(pt,dVec,roll,sLenHere,sWidHere,tile,hT,u,bPhase,ao,arcHere,isHeroSpray)
        }
        // Soft feathery upper cover shingle along EVERY bough (zero bare wood from above!)
        if(lod===0&&(isHeroSpray||crownT>.38||k%2===1)&&u>.18&&u<.90){
          const topDir=tang.clone().multiplyScalar(.88)
            .addScaledVector(sideVec,r(-.22,.22))
            .addScaledVector(UP,.08-crownT*.06+r(-.04,.06))
            .normalize()
          const topLen=sprayLen*.84,topWid=sprayWid*.86
          emitHemlockSpray(plus(anchorPt,UP,bRad[Math.min(bRad.length-1,Math.round(u*boughSegs))]*.62),
            topDir,r(-.16,.16),topLen,topWid,u>.56?2:0,hT,u,bPhase,ao*1.06,-topLen*.18,isHeroSpray)
        }
      }
    }

    // Hero bough-spray close-up camera (Panel 5 on v0, Panel 4 on v1)
    if(isHeroSpray&&outerTipFocus){
      const outDir=point(dx,0,dz).normalize()
      const sideSign=(sunDir.x*(-dz)+sunDir.z*dx)>=0?1:-1
      const camDir=outDir.clone().multiplyScalar(.70)
        .addScaledVector(point(sx*sideSign,0,sz*sideSign),.42)
        .addScaledVector(UP,.58)
        .normalize()
      const focus=plus(samplePath(bPath,bRad,.94).p,outDir,outerTipLen*.42)
      const spanW=clamp(outerTipLen*1.26,.64,1.04)
      const camDist=spanW*1.82
      sampleSpray={
        name:'bough-spray',
        point:focus.toArray(),
        eye:plus(focus,camDir,camDist).toArray(),
        width:spanW,fov:32
      }
    }

    // -----------------------------------------------------------------------
    // Unified 3D Outer Cone-Bearing Shootlets on ALL Cone-Bearing Boughs (v1, v2)
    // -----------------------------------------------------------------------
    // Because the outer shootlet (tPath, tRad) is already built as ONE seamless
    // continuous extension of the collared primary bough tube above (ZERO splice,
    // ZERO bare bPath tip spike!), every cone-bearing bough clothes its outer shoot
    // naturally and forks delicate 3D outer sub-twiglets carrying 1.5-2.0 cm ovoid cones!
    if(isConeBough){
      const backLat=shootBackLat,outHoriz=shootOutHoriz,sideHoriz=shootSideHoriz

      // Clothe the inner half of the outer shootlet (u=0.14..0.46) with layered feathery
      // lateral sprays so the bough tapers smoothly and stays 100% lush at walk-up distance
      // while leaving the outer weeping cone tip (u=0.64..0.98) crisp and unobstructed!
      for(const [uMid,sScale] of [[.14,1.0],[.28,.84],[.42,.68]]){
        const {p:mOrig,tang:mTang}=samplePath(shootPath,shootRad,uMid)
        const mLat=point(-mTang.z,0,mTang.x).normalize()
        for(const sgn of [-1,1]){
          const mDir=mTang.clone().multiplyScalar(.46)
            .addScaledVector(mLat,sgn*.86)
            .addScaledVector(UP,-.10+r(-.05,.05))
            .normalize()
          const mLen=clamp(shootLen*.50*sScale,.16,.28)
          emitHemlockSpray(mOrig,mDir,sgn*.20,mLen,mLen*.84,sgn>0?2:0,hT,.92,bPhase,1.02,-mLen*.12,isHeroCone)
        }
      }

      // Fork delicate 3D outer sub-twiglets near the exterior weeping shoot tip (u=0.66..0.78)
      // on EVERY cone-bearing bough (rooted strictly inside the non-pointed shootlet tube!)
      const mkFork=(uStart,lenF,yawBack,dropY)=>{
        const {p:f0,rad:rF0,tang:fT}=samplePath(shootPath,shootRad,uStart)
        const fDir=fT.clone().multiplyScalar(.78)
          .addScaledVector(backLat,yawBack)
          .addScaledVector(UP,dropY)
          .normalize()
        const fp=[],fr=[]
        for(let k=0;k<=3;k++){
          const u=k/3
          fp.push(plus(f0,fDir,lenF*u).addScaledVector(UP,-.007*u*u))
          fr.push(Math.max(.00062,mix(rF0*.56,.00062,u)))
        }
        helpers.barkTube(wood,fp,fr,4,strip,{
          pointed:true,tile:.04,aspect:3.4,
          color:u=>blend([1.08,.86,.66],[1.20,.96,.74],u),
          wind:()=>helpers.windTuple(wProf,hT,.95,.34,bPhase)
        })
        return {path:fp,rad:fr,dir:fDir}
      }
      const forkA=mkFork(.68,.032,-.20,-.34)
      const forkB=isHeroCone?mkFork(.78,.030,.22,-.26):null

      // Frame the pendant-cone macro camera gently from below-sideways looking slightly
      // upward across the hanging cones so all 3 cones and their forked 3D twiglets
      // silhouette cleanly against crisp outer-shoot needles and open sky (never blocked
      // by large inner-bough background cards).
      const camDirVec=sideHoriz.clone().multiplyScalar(.92)
        .addScaledVector(outHoriz,.22)
        .addScaledVector(UP,-.04)
        .normalize()
      const emitOuterSprig=(orig,dir,sLen,sWid,aoMul=1.14)=>{
        const upHint=camDirVec.clone().multiplyScalar(.62).addScaledVector(UP,.78).normalize()
        const {along,across,normal}=helpers.sprayFrame(dir,upHint)
        if(normal.dot(camDirVec)<0){normal.negate();across.negate()}
        const sunAlign=clamp(.55+.45*Math.abs(normal.dot(sunDir)))
        const tint=[aoMul*mix(.92,1.10,sunAlign),aoMul*mix(.98,1.14,sunAlign),aoMul*mix(.88,1.04,sunAlign)]
        spray(leaf,tileRects[2],orig,along.multiplyScalar(sLen),across.multiplyScalar(sWid),normal,tint,
          ly=>helpers.windTuple(wProf,hT,.95,clamp(.35+ly*.65),bPhase),
          {arc:-sLen*.08,cup:sWid*.05,rows:isHeroCone?3:2,cols:2,flip:1,tipLight:.12})
      }

      const outerSprigs=isHeroCone
        ?[
          [.58,.185,.148,.28,.64],[.70,.174,.140,.22,.66],
          [.80,.162,.130,.16,.52],[.88,.148,.118,.10,.36],[.95,.128,.102,.04,.16]
        ]
        :[
          [.62,.192,.154,.24,.60],[.80,.168,.134,.14,.42],[.93,.138,.112,.04,.16]
        ]
      for(const [uSpr,sLen,sWid,upLift,backW] of outerSprigs){
        const {p:spOrig,tang:spT}=samplePath(shootPath,shootRad,uSpr)
        const spDir=spT.clone().multiplyScalar(.64)
          .addScaledVector(backLat,backW)
          .addScaledVector(UP,upLift)
          .normalize()
        emitOuterSprig(plus(spOrig,backLat,.005).addScaledVector(UP,.002),spDir,sLen,sWid,1.14)
      }
      if(forkB){
        const {p:fbMid}=samplePath(forkB.path,forkB.rad,.45)
        emitOuterSprig(plus(fbMid,backLat,.006),
          forkB.dir.clone().multiplyScalar(.55).addScaledVector(backLat,.78).addScaledVector(UP,.28).normalize(),
          .148,.118,1.10)
      }

      // Hang botanically scaled (1.6-2.0 cm) sleek ovoid 3D pendant hemlock cones from
      // clearly-visible non-pointed 3D outer twiglet tips on EVERY cone-bearing bough!
      // (Attach terminal cone at u=0.86..0.88 of shootPath / u=0.66 of forks so pedicel
      // starts strictly inside the non-pointed solid cylinder -> 100% bearing() pass!)
      const cWind=helpers.windTuple(wProf,hT,.94,.34,bPhase)
      const conePlacements=isHeroCone
        ?[
          {host:forkA,u:.66,len:.018,tiltBack:.14,tiltAlong:.16,phase:.9},
          {host:forkB,u:.66,len:.020,tiltBack:-.12,tiltAlong:-.08,phase:2.7},
          {host:{path:shootPath,rad:shootRad},u:.88,len:.016,tiltBack:.08,tiltAlong:.20,phase:4.6}
        ]
        :[
          {host:forkA,u:.66,len:r(.016,.020),tiltBack:.14,tiltAlong:.14,phase:idx*1.3+.7},
          {host:{path:shootPath,rad:shootRad},u:.86,len:r(.016,.020),tiltBack:-.10,tiltAlong:.18,phase:idx*1.9+2.1}
        ]
      const coneCenters=[]
      for(const cp of conePlacements){
        const {p:cAttach,rad:cTR,tang:cTang}=samplePath(cp.host.path,cp.host.rad,cp.u)
        const hang=point(
          cTang.x*cp.tiltAlong+backLat.x*cp.tiltBack,
          -1,
          cTang.z*cp.tiltAlong+backLat.z*cp.tiltBack
        ).normalize()
        const mid=sculptHemlockPendantCone(helpers.barkTube,wood,cAttach,cTR,cTang,hang,cp.len,cWind,cp.phase,isHeroCone)
        coneCenters.push(mid)
      }

      if(isHeroCone){
        const focus=coneCenters[0].clone().add(coneCenters[1]).add(coneCenters[2]).multiplyScalar(1/3)
          .addScaledVector(UP,.014)
        const spanW=.148
        const camDist=spanW*1.68
        sampleCone={
          name:'pendant-cone',
          point:focus.toArray(),
          eye:plus(focus,camDirVec,camDist).toArray(),
          width:spanW,fov:32
        }
      }
      coneBoughsPlaced++
    }
  }

  // -------------------------------------------------------------------------
  // C. Clothe the Upper Transition & Flexible Nodding J-Curved Leader
  // -------------------------------------------------------------------------
  // Softly bridge the upper crown (t=0.80..0.90) with short feathery drooping
  // boughlets so there is zero bare trunk gap below the nodding whip, then clothe
  // the arching J-curve whip itself with slender asymmetric trailing tip plumes
  // so the drooping shepherd's-crook leader silhouettes crisply against the sky!
  const nodLat=point(-nodDz,0,nodDx).normalize()
  const collarBoughs=lod===0?12:lod===1?5:3
  for(let cb=0;cb<collarBoughs;cb++){
    const f=cb/Math.max(1,collarBoughs-1)
    const hT=mix(.60,.895,f)
    const {p:ap}=trunkAt(hT)
    const az=cb*2.39996+r(-.22,.22)
    const dVec=point(Math.cos(az)*.86,mix(-.24,-.04,f),Math.sin(az)*.86).normalize()
    const sl=clamp(reach*(.40-.20*f)*r(.86,1.16)*(lod===2?1.2:1),.24,.96)
    emitHemlockSpray(ap,dVec,r(-.28,.28),sl,sl*.82,cb%2?2:0,hT,.58,trunkPhase,mix(.92,1.06,f),-sl*.22,false)
  }

  const whipNodes=lod===0?8:lod===1?5:3
  for(let wn=0;wn<whipNodes;wn++){
    const f=wn/Math.max(1,whipNodes-1)
    const hT=mix(.87,.992,f)
    const {p:ap,tang}=trunkAt(hT)
    const baseLen=clamp(reach*(.24*(1-f*.74)+.042)*r(.92,1.08)*(lod===2?1.2:1),.14,.68)
    const baseWid=baseLen*.62
    const sidesHere=f>.74?[0]:(lod===0?[-1,1,0]:[-1,1])
    for(const sgn of sidesHere){
      let dVec
      if(sgn===0){
        // Clothe the dorsal crest & forward curve of the slender nodding whip cleanly
        // so zero bare wooden pipe ridge shows along the top of the J-arch!
        dVec=tang.clone().multiplyScalar(.92)
          .addScaledVector(UP,mix(.22,-.08,f))
          .addScaledVector(nodLat,r(-.12,.12))
          .normalize()
      }else{
        dVec=tang.clone().multiplyScalar(.68)
          .addScaledVector(nodLat,sgn*.70)
          .addScaledVector(UP,mix(.06,-.16,f))
          .normalize()
      }
      const sl=baseLen*(sgn===0?.88:1.0)
      const sw=baseWid*(sgn===0?.78:1.0)
      const roll=sgn*r(.14,.28)
      emitHemlockSpray(plus(ap,UP,sgn===0?.008:0),dVec,roll,sl,sw,2,hT,clamp(.58+f*.34),trunkPhase,mix(.98,1.08,f),-sl*.14,false)
    }
  }
  const leaderTip=trunkPath.at(-1)
  const tipTang=whipTangents.at(-1)??point(nodDx,-.55,nodDz).normalize()
  const tipLen=clamp(reach*.082,.14,.30)
  emitHemlockSpray(plus(leaderTip,tipTang,-tipLen*.28),tipTang,0,tipLen,tipLen*.54,2,1,.92,trunkPhase,1.08,-tipLen*.10,false)

  // -------------------------------------------------------------------------
  // D. Three Targeted `model.tags.inspect` Macro Cameras (Panels 3..5)
  // -------------------------------------------------------------------------
  // Panel 3 (`root-flare`, bareWood): framed slightly wider down to y=0 so the full
  // sweeping buttressed root flare grounding footprint reads cleanly inside Panel 3!
  const rootSpan=Math.max(.50,R*5.8)
  const rootFocus=point(0,Math.max(.11,R*1.35),0)
  let bestRootCamDir=point(.72,.16,.66).normalize(),bestRootScore=-Infinity
  for(let k=0;k<24;k++){
    const az=(k/24)*TAU
    const cd=point(Math.cos(az)*.98,.16,Math.sin(az)*.98).normalize()
    const eyePt=plus(rootFocus,cd,rootSpan*1.62)
    const fwd=rootFocus.clone().sub(eyePt).normalize()
    let block=0
    for(const rec of boughRecords){
      if(rec.origin.y>Math.max(1.8,rootSpan*3.2))continue
      for(const pt of rec.bPath){
        const rel=pt.clone().sub(eyePt)
        const along=rel.dot(fwd)
        if(along<.04||along>rootSpan*2.8)continue
        const perp=rel.clone().addScaledVector(fwd,-along).length()
        if(perp<along*.68)block+=(1-perp/(along*.68))*8
      }
    }
    const sc=cd.dot(sunDir)*2.0-block
    if(sc>bestRootScore){bestRootScore=sc;bestRootCamDir=cd}
  }
  const rootFlareCam={
    name:'root-flare',
    point:rootFocus.toArray(),
    eye:plus(rootFocus,bestRootCamDir,rootSpan*1.62).toArray(),
    width:rootSpan,fov:32,bareWood:true
  }
  const collarCam=sampleCollar??{
    name:'branch-collar',point:[R,H*.24,0],
    eye:[R*3.5,H*.22,R*4.2],width:R*2.8,fov:34,bareWood:true
  }
  const sprayCam=sampleSpray??{
    name:'bough-spray',point:[reach*.7,H*.38,0],
    eye:[reach*1.4,H*.48,reach*.7],width:.78,fov:32
  }
  const coneCam=sampleCone??{
    name:'pendant-cone',point:[reach*.75,H*.42,0],
    eye:[reach*.95,H*.40,.14],width:.125,fov:32
  }

  let inspect
  if(variant===1){
    inspect=[collarCam,sprayCam,coneCam]
  }else if(variant===2){
    inspect=[rootFlareCam,sprayCam,coneCam]
  }else{
    inspect=[rootFlareCam,collarCam,sprayCam]
  }

  model.tags={
    species:species.id,archetype:'conifer',variant,lod,
    ...(lod<2&&joints.shoots?{junctions:joints}:{}),
    inspect,
    animation:{wind:wProf,touchRadius:0,height:H,reach}
  }
  return model
}
