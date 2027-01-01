// Western hemlock (Tsuga heterophylla) — AAA temperate rainforest conifer module.
//
// Dedicated 512x512 cutout foliage atlas (hemlock.cutout.png) using two
// original seedling shoots and MIT studio conifer scans (bough.png, fan.png) in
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
import {familyForm} from '../branch-family.mjs'
import {join} from 'node:path'
import sharp from 'sharp'
import {sources as mitSources} from '../files.mjs'
import {bleed,rawImage} from '../materials.mjs'
import {Model,spray} from '../mesh.mjs'
import {axisFrame,collaredBranch,coniferTrunk,crownSprays,samplePath} from '../conifer.mjs'
import {junctionStats} from '../shoot-junction.mjs'
import {fillHemlockShade,leaderSprigs,nurseBough,nurseLeader,shadeRect} from '../hemlock-shoot.mjs'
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
    await fillHemlockShade(out,tile)
  }

  await rawImage(out,W,4).png().toFile(outFile)
  return {file:outFile,width:W,height:W}
}

export const atlasGroups={
  'hemlock-leaves':{
    file:'hemlock.cutout.png',width:512,height:512,traceGrid:2,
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
    {role:'understory',height:5.4,radius:.086,reach:1.64,crown:.20,rings:28,lean:.035,droop:.32,nodding:.94},
    {role:'pole',height:13.2,radius:.205,reach:3.05,crown:.20,rings:34,lean:.028,droop:.40,nodding:.96},
    {role:'mature',height:19.6,radius:.32,reach:3.85,crown:.22,rings:35,lean:.024,droop:.44,nodding:.92},
    {role:'nurse',height:3.2,radius:.052,reach:1.08,crown:.18,rings:23,lean:.065,droop:.28,nodding:.96}
  ],
  family:{},generators:['conifer','branch-family','shoot-junction','hemlock-shoot'],
  estMeshKiB:1770,libraryMeshKiB:2610
}

// ============================================================================
// 2. Hemlock Wood, Collared Fork & Sculpted 3D Pendant Cone Helpers
// ============================================================================

function hemlockTileRect(tileIdx,anchor=.50,end=.955){
  const col=tileIdx%2,row=Math.floor(tileIdx/2),pad=.006
  const rect=[col*.5+pad,row*.5+pad,(col+1)*.5-pad,(row+1)*.5-pad,anchor,end]
  return tileIdx===3?shadeRect(rect):rect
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
  const form=familyForm(species,variant,spec.forms,{density:1},{
    height:[1.6,49],radius:[.031,1.3],reach:[.65,7],crown:[.10,.48],rings:[10,64,true],
    lean:[0,.086],droop:[.2,.77],nodding:[.76,1.1],density:[.7,1.35]})
  // Existing seedlings carry the proven nurse-log crown. A site may
  // supply a new seed without changing the branch count of the form.
  const legacy=form.role==='nurse'&&variant===3&&species.family?.seed===undefined&&species.forms[variant].seed===undefined
  const r=legacy?random('hemlock-aaa-v2',3):form.stream('shaft')
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const leaf=model.part(species.foliageMat)
  const {height:H,radius:R,reach,crown,lean,droop,nodding=.94}=form
  const wProf=species.wind
  const strip=species.barkStrip??2
  const joints=junctionStats()
  const isSmall=form.role==='understory'||form.role==='nurse'
  const nurse=form.role==='nurse'?{leaf,helpers,lod,margins:env?.margins,wind:wProf,samplePath}:null
  const isMature=form.role==='mature'
  const isConeBearing=form.role==='pole'||isMature
  const tileRects=[0,1,2,3].map(i=>hemlockTileRect(i))
  const sunDir=point(.62,.72,.48).normalize()

  // Honour in-situ hero-tree env hooks: lightAzimuth, leanBoost, boughScale
  const gap=r(0,TAU)
  const leanAz=env?.lightAzimuth??gap
  const leanAmt=lean*(env?.leanBoost??1)
  const leanX=Math.cos(leanAz)*leanAmt*H,leanZ=Math.sin(leanAz)*leanAmt*H

  // A shaded leader bends towards a gap. Stock forms keep a legible
  // side profile, while individually grown trees can face any azimuth.
  const nodAz=species.family?.seed!==undefined||env?.lightAzimuth!==undefined?
    leanAz+r(-.63,.63):(variant%2===0?-.35:2.96)+r(-.06,.06)
  const nodDx=Math.cos(nodAz),nodDz=Math.sin(nodAz)

  // -------------------------------------------------------------------------
  // A. Grounded Root-Flared Dark Scaly Trunk + Signature Nodding J-Leader
  // -------------------------------------------------------------------------
  const rootDepth=-Math.max(.29,R*1.48)
  const trunkBaseStops=!nurse||lod===0
    ?[
      rootDepth/H,-Math.max(.08,R*.28)/H,0,.012,.028,.052,.088,.135,.20,
      .28,.37,.46,.55,.64,.72,.80,.86
    ]
    :lod===1
      ?[rootDepth/H,0,.035,.10,.22,.38,.55,.72,.86]
      :[rootDepth/H,0,.08,.28,.54,.78,.86]

  const leaderSteps=8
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
  const whipLen=H*(isSmall?.182:.145)*nodding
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
  const rings=nurse?[16,8,4]:[24,10,6],trunkSides=rings[lod]
  const trunkHalfRepeats=lod===0?(isSmall?4:isMature?6:4):lod===1?2:1
  const flutePhase1=variant*1.63+.55,flutePhase2=variant*2.31+1.12
  const fluteAmp=isSmall?.24:isMature?.28:.25

  // Keep the entire leader, including the node defining maximum height.
  const keep=lod===0||nurse?null:[...(lod===1?[0,2,4,6,8,10,12,14,15]:[0,2,5,8,11,14,15]),16,17,18,19,20,21,22,23,24]
  const reduced=rows=>keep?keep.map(i=>rows[i]):rows
  const supports=[]
  const trunkSocket=coniferTrunk(wood,reduced(trunkPath),reduced(trunkRad),trunkSides,strip,trunkHalfRepeats,{
    supports,rings,soil:env?.supportFloor,
    pointed:true,contour:lod<2,support:lod<2,barkTile:[3.4,.22,1.85],
    flute:(t,p,a)=>{
      if(lod===2&&p.y>0)return 1
      // Keep organic root buttress flutes growing smoothly all the way down into soil!
      const baseEnv=Math.min(1.38,Math.exp(-p.y/(R*3.8)))
      const upperRib=.026*(1-t)
      const wave=.58*Math.cos(5*a+flutePhase1)+.30*Math.cos(3*a-flutePhase2)+.12*Math.cos(7*a+flutePhase1*1.4)
      const toe=Math.max(0,Math.cos(3*a-flutePhase2))**3
      const root=(isSmall?.12:.25)*Math.exp(-Math.max(0,p.y)/(R*.85))*(toe-.21)
      return 1+root+(fluteAmp*baseEnv+upperRib)*wave
    },
    color:(t,q,i,a,fluteVal)=>{
      const groundDamp=ramp(-.08,R*2.2,q.y)
      const furrowAO=clamp(.74+(fluteVal-1)*1.45,.56,1.18)
      const hLift=mix(.98,1.16,t)
      // Crisp dark purplish-brown scaly hemlock bark with clear ridge/furrow contrast
      const baseC=[mix(.82,1.22,groundDamp),mix(.76,1.15,groundDamp),mix(.72,1.12,groundDamp)]
      return [baseC[0]*furrowAO*hLift,baseC[1]*furrowAO*hLift,baseC[2]*furrowAO*hLift]
    },
    wind:(t,p,i)=>p.y<=.001?still:helpers.windTuple(wProf,clamp(trunkT[keep?.[i]??i]),0,0,trunkPhase)
  })

  // Emit one feathery flat-ranked photographic hemlock needle spray
  const fan=crownSprays({helpers,leaf,lod,sunDir,tiles:tileRects,margins:env?.margins,wind:wProf,height:H,soil:env?.supportFloor,
    tipLight:.14,cup:.08,shade:[.80,.84,.79],sun:[1.03,1.05,1]})

  // -------------------------------------------------------------------------
  // B. Fine Feathery Horizontal-to-Drooping Primary Boughs & Sub-Boughs
  // -------------------------------------------------------------------------
  const totalBoughs=form.rings
  const boughSegs=3
  const subSides=4

  let golden=r(0,TAU)
  const axisRandom=r
  const boughRecords=[]
  let heroCollarRecord=null,heroCollarScore=-Infinity
  let heroSprayRecord=null,heroSprayScore=-Infinity
  let heroConeRecord=null,heroConeScore=-Infinity

  for(let idx=0;idx<totalBoughs;idx++){
    const r=legacy?axisRandom:form.stream('bough',idx)
    const bt=idx/Math.max(1,totalBoughs-1)
    // Gentle bias packing slightly more staggered boughs into mid/upper crown (no upper gaps!)
    const hT=clamp(mix(crown,.885,Math.pow(bt,.90))+r(-.018,.018),crown*.92,.895)
    const {p:socketPoint,rad:tRad}=trunkAt(hT)
    const origin=nurse&&hT<.86?shaftPosAt(hT):socketPoint
    golden+=2.399963+(nurse?r(-.24,.24):r(-.61,.61))
    const az=golden
    const dx=Math.cos(az),dz=Math.sin(az)
    const sx=-dz,sz=dx

    const crownT=clamp((hT-crown)/Math.max(.1,.895-crown))
    // Soft organic conical Western hemlock profile tapering smoothly into the nodding whip,
    // with asymmetric vigor jitter in the upper crown so spacing never looks tidy or mechanical!
    const profile=Math.pow(1-crownT,.66)*(1+.18*Math.sin(crownT*Math.PI))+.17*(1-crownT)
    const vigor=!nurse?r(.76,1.16)+.07*Math.cos(az-leanAz):crownT>.55
      ?(idx%3===0?r(1.10,1.26):idx%2===0?r(.70,.88):r(.86,1.14))
      :(idx%5===0?r(1.06,1.18):idx%3===0?r(.76,.92):r(.88,1.10))
    let len=reach*clamp(profile,.22,1.18)*vigor
    if(env?.boughScale)len*=env.boughScale(origin.x,origin.y,origin.z,dx,dz,len)
    if(len<.22)continue

    const bPhase=r(.04,.96)
    const woodLen=len*(nurse?.72:.74)
    const bR0=Math.min(tRad*.34,Math.max(.010,len*.022))

    const lowWeight=1-crownT*.72
    const bDroop=droop*(.84+.34*lowWeight)*r(.84,1.22)
    // Natural organic emergence angle (~16-22 deg gentle downward sweep on lower-mid boughs,
    // gently ascending then drooping in upper crown — never a rigid 90-deg T-pipe!)
    const startLift=nurse?mix(-.105,.43,crownT)+r(-.16,.16):mix(-.34,.4,crownT)+r(-.24,.22)
    const latSway=r(-.15,.15)*woodLen
    const latFreq=r(1.0,1.5)

    // Keep the seedling socket stations independent of the detail used
    // on the trunk. Short laterals only need one bend beyond the collar.
    const neck=nurse?R*(1-hT*.945)**.8:tRad
    const collarClear=Math.min(woodLen*.50,neck+Math.max(.14,bR0*4.0))
    const u1=clamp(collarClear/Math.max(1e-4,woodLen),.18,.50)
    const minBoughY=nurse?.324:Math.max(.72,H*.13)
    const bPath=[],bRad=[]
    const segments=nurse?(len>.9?3:2):boughSegs
    for(let s=0;s<=segments;s++){
      const u=s===0?0:mix(u1,1,(s-1)/Math.max(1,segments-1))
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
    const r=form.stream('twigs',idx)
    const isHeroCollar=rec===heroCollarRecord
    const isHeroSpray=rec===heroSprayRecord
    const isHeroCone=rec===heroConeRecord
    const sidesHere=lod===0?(isHeroCollar?10:hT<.48?6:5):lod===1?4:3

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

    // The attachment of an outer cone shoot adds knots beyond the
    // bough tip. The extra knots must never change the parent's paint.
    const arm=u=>nurse?0:Math.min(.24,.34*len/H)*u
    const subArm=(at,u)=>arm(at)+.32*arm(u)
    const boughSock=collaredBranch(helpers.barkTube,wood,woodPath,woodRad,sidesHere,strip,{
      pointed:true,aspect:3.4,
      // Match trunk vertex tone seamlessly right at the collar (zero tonal seam line!)
      color:u=>{
        const hLift=mix(.98,1.16,hT)
        return [mix(1.22*hLift,1.16,u),mix(1.15*hLift,1.10,u),mix(1.12*hLift,1.06,u)]
      },
      wind:u=>helpers.windTuple(wProf,hT,arm(clamp(u*(woodPath.length-1)/(bPath.length-1))),0,bPhase)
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

    if(nurse){
      nurseBough(nurse,rec)
      if(isHeroSpray){
        const out=point(dx,0,dz),focus=plus(bPath.at(-1),out,.13*len)
        const eye=plus(focus,out,.66).addScaledVector(UP,.78)
        sampleSpray={name:'bough-spray',point:focus.toArray(),eye:eye.toArray(),width:.61,fov:33}
      }
      continue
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
      collaredBranch(helpers.barkTube,wood,sPath,sRad,subSides,strip,{
        pointed:true,aspect:3.4,
        color:u=>[mix(.96,1.14,u),mix(.92,1.08,u),mix(.88,1.04,u)],
        wind:u=>helpers.windTuple(wProf,hT,subArm(su,u),0,bPhase)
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
          fan({base:ap,dir:dVec,roll,length:spLen,width:spWid,tile,
            h:hT,weight:subArm(su,u),phase:bPhase,light:ao,arc:-spLen*r(.18,.26),detail:isHeroSpray,pin:term})
        }
      }
    }

    // Retain stations on the same nonlinear path, including the first
    // and last pairs. Only thin the intermediate fans at distance.
    const pairs=Math.max(3,Math.round(len*(isMature?1.64:1.88)*form.density))
    let outerTipFocus=null,outerTipLen=0
    for(let k=0;k<=pairs;k++){
      const r=form.stream('frond',idx,k)
      const terminal=k===pairs
      if(lod===2&&!terminal&&k%2&&k!==pairs-1)continue
      const u=terminal?.97:mix(.15,.86,(k+r(-.16,.16))/(pairs-1))
      const {p:anchorPt,tang}=samplePath(bPath,bRad,u)
      const sideVec=point(-tang.z,0,tang.x)
      if(sideVec.lengthSq()<1e-5)sideVec.set(1,0,0)
      sideVec.normalize()

      const smallBoost=isSmall?1.20:1
      const upperBoost=mix(1.0,isMature?1.36:1.28,crownT)
      const baseScale=(terminal?.49:.54)*smallBoost*upperBoost
      // Naturally taper outer bough lateral sprays on cone-bearing boughs toward the
      // delicate weeping outer cone shootlet (broad mid-bough -> fine outer branchlets)
      const tipTaper=lod===0&&isConeBough?mix(1.0,.52,ramp(.58,.90,u)):1.0
      const sprayLen=clamp(len*baseScale*(1-.16*u)*tipTaper*r(.88,1.14),.30,isMature?1.36:1.23)
      const sprayWid=sprayLen*r(.84,1.10)
      const ao=mix(.74,1.08,clamp(hT*.45+u*.55))

      if(terminal){
        // On cone-bearing boughs, fan medium-fine flanking & dorsal terminal sprays cleanly
        // around the base of the collinear weeping outer cone shootlet so the bough tapers
        // naturally with full lush cover and zero oversized cards intruding on the outer cones!
        const termFan=isConeBough?[
          {yaw:-.78,pitch:-.18,roll:-.20,lM:.76,wM:.76,tile:0,back:.32},
          {yaw:.78,pitch:-.18,roll:.20,lM:.76,wM:.76,tile:1,back:.32},
          {yaw:0,pitch:.10,roll:.04,lM:.68,wM:.72,tile:2,back:.36}
        ]:[
          {yaw:0,pitch:-.18,roll:0,lM:1.06,wM:.88,tile:2,back:.14,tip:true},
          {yaw:-.50,pitch:-.28,roll:-.24,lM:.94,wM:.86,tile:0,back:.22},
          {yaw:.50,pitch:-.28,roll:.24,lM:.94,wM:.86,tile:1,back:.22},
          {yaw:0,pitch:.04,roll:.04,lM:.82,wM:.80,tile:2,back:.26}
        ].slice(0,lod===0?4:lod===1?3:1)
        for(const tf of termFan){
          const dVec=tang.clone().multiplyScalar(Math.cos(tf.yaw))
            .addScaledVector(sideVec,Math.sin(tf.yaw))
            .addScaledVector(UP,anchorPt.y<Math.max(.95,H*.16)?Math.max(-.04,tf.pitch):tf.pitch)
            .normalize()
          const at=u-tf.back*.28
          const base=samplePath(bPath,bRad,at).p
          const startPt=tf.tip?bPath.at(-1):base
          const fLen=sprayLen*tf.lM-startPt.distanceTo(base),fWid=sprayWid*tf.wM
          const bend=anchorPt.y<Math.max(.95,H*.16)?.10:.20
          fan({base:startPt,dir:dVec,roll:tf.roll,length:fLen,width:fWid,tile:tf.tile,
            h:hT,weight:arm(tf.tip?1:at),phase:bPhase,light:ao*1.04,arc:-fLen*bend,detail:isHeroSpray||tf.yaw===0,pin:true})
        }
        outerTipFocus=plus(anchorPt,tang,sprayLen*.34)
        outerTipLen=sprayLen
      }else{
        const floorY=Math.max(.34,H*.075)
        for(const sgn of [-1,1]){
          let pitch=mix(-.43,-.21,crownT)-.10*u+r(-.22,.19)
          const sLenHere=sprayLen*r(.91,1.11),sWidHere=sprayWid
          let arcHere=-sLenHere*r(.16,.24)
          if(anchorPt.y+pitch*sLenHere+arcHere<floorY){
            pitch=Math.max(pitch,(floorY-anchorPt.y-arcHere*.45)/Math.max(.2,sLenHere))
            arcHere=-sLenHere*.10
          }
          const dVec=tang.clone().multiplyScalar(.54)
            .addScaledVector(sideVec,sgn*.78)
            .addScaledVector(UP,pitch)
            .normalize()
          const roll=sgn*r(.12,.57)
          const tile=u>.62?2:u<.28?3:(k%2?1:0)
          fan({base:anchorPt,dir:dVec,roll,length:sLenHere,width:sWidHere,tile,
            h:hT,weight:arm(u),phase:bPhase,light:ao,arc:arcHere,detail:isHeroSpray,pin:u>.76})
        }
        // Soft feathery upper cover shingle along EVERY bough (zero bare wood from above!)
        if(lod===0&&(isHeroSpray||crownT>.38||k%2===1)&&u>.18&&u<.90){
          const topDir=tang.clone().multiplyScalar(.88)
            .addScaledVector(sideVec,r(-.22,.22))
            .addScaledVector(UP,.08-crownT*.06+r(-.04,.06))
            .normalize()
          const topLen=sprayLen*.84,topWid=sprayWid*.86
          fan({base:anchorPt,dir:topDir,roll:r(-.16,.16),length:topLen,width:topWid,tile:u>.56?2:0,
            h:hT,weight:arm(u),phase:bPhase,light:ao*1.06,arc:-topLen*.18,detail:isHeroSpray})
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
          fan({base:mOrig,dir:mDir,roll:sgn*.20,length:mLen,width:mLen*.84,tile:sgn>0?2:0,
            h:hT,weight:arm(1),phase:bPhase,light:1.02,arc:-mLen*.12,detail:isHeroCone,pin:true})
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
          wind:()=>helpers.windTuple(wProf,hT,arm(1),0,bPhase)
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
          ly=>helpers.windTuple(wProf,hT,arm(1),.47*ly,bPhase),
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
        emitOuterSprig(spOrig,spDir,sLen,sWid,1.14)
      }
      if(forkB){
        const {p:fbMid}=samplePath(forkB.path,forkB.rad,.45)
        emitOuterSprig(fbMid,
          forkB.dir.clone().multiplyScalar(.55).addScaledVector(backLat,.78).addScaledVector(UP,.28).normalize(),
          .148,.118,1.10)
      }

      // Hang botanically scaled (1.6-2.0 cm) sleek ovoid 3D pendant hemlock cones from
      // clearly-visible non-pointed 3D outer twiglet tips on EVERY cone-bearing bough!
      // (Attach terminal cone at u=0.86..0.88 of shootPath / u=0.66 of forks so pedicel
      // starts strictly inside the non-pointed solid cylinder -> 100% bearing() pass!)
      const cWind=helpers.windTuple(wProf,hT,arm(1),0,bPhase)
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
  const nodLat=point(-nodDz,0,nodDx).normalize()
  const collarBoughs=nurse?0:12
  for(let cb=0;cb<collarBoughs;cb++){
    const r=form.stream('leader-skirt',cb)
    const f=cb/(collarBoughs-1)
    const hT=trunkT[12+Math.floor(cb/2)],ap=trunkAt(hT).p
    const az=cb*2.39996+r(-.22,.22)
    const dVec=point(Math.cos(az)*.86,mix(-.24,-.04,f),Math.sin(az)*.86).normalize()
    const sl=clamp(reach*(.40-.20*f)*r(.86,1.16),.24,.96)
    fan({base:ap,dir:dVec,roll:r(-.28,.28),length:sl,width:sl*.82,tile:cb%2?2:0,
      h:hT,phase:trunkPhase,light:mix(.92,1.06,f),arc:-sl*.22})
  }

  // Paint onto exact nodes. Between them the thin leader moves by
  // interpolation and a centimetre-long twig could peel off.
  const whipNodes=nurse?0:8
  for(let wn=0;wn<whipNodes;wn++){
    const r=form.stream('leader',wn)
    const f=wn/(whipNodes-1)
    const hT=trunkT[16+wn],ap=trunkPath[16+wn],tang=whipTangents[wn]
    const baseLen=clamp(reach*(.22*(1-f*.74)+.031)*r(.86,1.12),.14,.65)
    const baseWid=baseLen*.62
    // At the exposed tip individual needle ranks replace the broad
    // composite shoots of the crown.
    if(wn>=2)leaderSprigs({leaf,helpers,lod,margins:env?.margins,wind:wProf},form.stream('whip',wn),
      ap,tang,nodLat,hT,trunkPhase,segArc)
    const sidesHere=f>.74?[]:[-1,1,0]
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
      fan({base:ap,dir:dVec,roll,length:sl,width:sw,tile:2,
        h:hT,phase:trunkPhase,light:mix(.98,1.08,f),arc:-sl*.14})
    }
  }
  const leaderTip=trunkPath.at(-1)
  const tipTang=whipTangents.at(-1)??point(nodDx,-.55,nodDz).normalize()
  const tipLen=clamp(reach*.082,.14,.30)
  if(nurse)nurseLeader(nurse,trunkAt,nodLat,trunkPhase)
  else fan({base:leaderTip,dir:tipTang,roll:0,length:tipLen,width:tipLen*.54,tile:2,
    h:1,phase:trunkPhase,light:1.08,arc:-tipLen*.10,pin:true})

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
  if(form.role==='pole'){
    inspect=[collarCam,sprayCam,coneCam]
  }else if(isMature){
    inspect=[rootFlareCam,sprayCam,coneCam]
  }else{
    inspect=[rootFlareCam,collarCam,sprayCam]
  }

  const nod=trunkAt(.95).p,width=whipLen*1.37
  inspect.push({name:'leader',point:nod.toArray(),eye:plus(nod,nodLat,width*1.88).toArray(),width,fov:32})
  model.tags={
    species:species.id,archetype:'conifer',variant,lod,
    growth:{role:form.role,radius:R,boughs:boughRecords.length,short:totalBoughs-boughRecords.length,
      leaderTip:leaderTip.toArray(),coneBoughs:coneBoughsPlaced},
    ...(lod<2&&joints.shoots?{junctions:joints}:{}),
    inspect,supports,
    animation:{wind:wProf,touchRadius:0,height:H,reach}
  }
  return model
}
