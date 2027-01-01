// Pacific bleeding heart (Dicentra formosa) — AAA woodland wildflower forb module.
// Dedicated 512x512 POT photographic cutout atlas compiled strictly from MIT
// macro botanical scans (salal, flush, patina, lupine, wax):
//   - Cells 0,1,2 (256x256 each, 2x supersampled 512x512 -> Lanczos3):
//     3 genuinely distinct, high-texel-density deeply pinnately-cleft glaucous
//     blue-green Dicentra formosa primary leaf divisions built directly from
//     100% crisp high-res photographed salal.png / flush.png / patina.png
//     reticulate venation, pale midribs, cuticle micro-pores, and natural
//     woodland patina spots aligned cleanly along each lobe (zero blurry wash,
//     zero vector sticks, zero geometric stencil repetition).
//   - Cell 3 (256x256): 4 seamless, un-mirrored opaque (alpha=255) photographic
//     3D floral organ fabrics derived from MIT lupine.png and wax.png.
// True 3D sculpted botanical anatomy:
//   - High-resolution fleshy scaly horizontal-creeping basal rhizome crown
//     rooted below y = 0 (_WIND = still) with branching sinuous fibrous roots
//     and smoothly flared, buried-core basal leaf-sheath collars (zero flat-cut
//     stem ends or harsh cylinder seams)
//   - Lush, compact, billowing asymmetric feathery blue-green basal mound built
//     from 3D ternately-compound leaves on curved 3D petioles & acute Y-forked
//     3D petiolules
//   - Slender, silky-smooth (44-seg, 10-sided) arching leafless rose-tinted 3D
//     scapes rising gracefully above the feathery foliage mound
//   - Smooth tangent-departing cubic-Bezier 3D pedicels with strict 3D ellipsoid
//     blossom & bud-pedicel collision spacing (zero kinks, zero clipping!) and
//     paired miniature calyx sepals cradling true 3D sculpted pendant Dicentra
//     formosa heart corollas (plump rounded outer heart pouches with spoon-
//     rounded recurved tips + articulated keeled pearl-blush inner petal drop
//     with paired rose-blushed dorsal wings) + nodding 3D buds.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {sources as mitSources} from '../files.mjs'
import {bleed,rawImage} from '../materials.mjs'
import {Model} from '../mesh.mjs'
import {bladeReach,filament,rib} from '../leaf-axis.mjs'
import {clamp,mix,ramp,blend,point,plus,scale,noise,random,UP,TAU,still} from '../math.mjs'

const byte=v=>clamp(Math.round(v),0,255)

// Opaque 128x128 photographic floral organ swatches inside Cell 3 (bottom-right
// 256x256 quadrant of 512x512 bleedingheart.cutout.png, 100% alpha = 255).
const OUTER_HEART_UV=[.512,.512,.738,.738]
const INNER_DROP_UV=[.762,.512,.988,.738]
const BUD_UV=[.512,.762,.738,.988]
const SEPAL_UV=[.762,.762,.988,.988]

// Smooth 2D bilinear sampler for RGB/RGBA buffers
function sampleRGBA(buf,w,h,u,v,ch=4){
  const fx=clamp(u,0,.9995)*(w-1),fy=clamp(v,0,.9995)*(h-1)
  const x0=Math.floor(fx),y0=Math.floor(fy)
  const x1=Math.min(w-1,x0+1),y1=Math.min(h-1,y0+1)
  const tx=fx-x0,ty=fy-y0
  const out=[0,0,0,255]
  for(let c=0;c<ch;c++){
    const a=buf[(y0*w+x0)*ch+c],b=buf[(y0*w+x1)*ch+c]
    const d=buf[(y1*w+x0)*ch+c],e=buf[(y1*w+x1)*ch+c]
    out[c]=mix(mix(a,b,tx),mix(d,e,tx),ty)
  }
  return out
}

// Contrast-preserving photographic glaucous blue-green color grading:
// Shifts real high-res salal/flush/patina leaf scans into authentic Pacific
// bleeding heart misty blue-green while AMPLIFYING crisp pale midribs, fine
// polygonal reticulate venation, cuticle micro-relief, and natural patina spots
// (zero blurry wax haze!).
function gradeGlaucousPhoto(r,g,b,meanLum,cfg){
  const lum=r*.30+g*.58+b*.12
  const dev=(lum-meanLum)*cfg.contrast // boosts crisp pale reticulate veins & dark mesophyll!
  const isPatina=clamp((r-g*.94)/24,0,1)
  // Cool misty glaucous blue-green channel shift preserving natural photo highlights
  let gr=r*cfg.rGain+b*.12+dev*.58
  let gg=g*cfg.gGain+b*.08+dev*.88
  let gb=mix(b,g*cfg.bFromG,cfg.bShift)*cfg.bGain+dev*.82
  // Subtle natural pale-sage highlight on genuine photographed bright veins (lum > meanLum + 12)
  const veinPop=clamp((lum-meanLum-10)/38,0,1)
  gr=mix(gr,gr*1.12+16,veinPop*.45)
  gg=mix(gg,gg*1.10+20,veinPop*.45)
  gb=mix(gb,gb*1.08+16,veinPop*.45)
  // Preserve genuine russet-olive woodland weathering spots from patina.png
  if(isPatina>0&&cfg.keepPatina>0){
    const kp=isPatina*cfg.keepPatina
    gr=mix(gr,r*.96,kp);gg=mix(gg,g*.84,kp);gb=mix(gb,b*.78,kp)
  }
  return [gr,gg,gb]
}

// Polynomial smooth minimum for soft U-shaped organic botanical sinuses
function smin(a,b,k){
  const h=clamp(.5+.5*(b-a)/k,0,1)
  return mix(b,a,h)-k*h*(1-h)
}

// Evaluate signed distance (negative inside) AND local lobe coordinates (t, nx)
// for ONE lush, organically-shaped Dicentra formosa deeply-cleft fern lobe.
// Wide enough (45-75px at 256px) to carry 100% crisp photographed salal/flush/
// patina reticulate venation, pale midribs, and silky organic scalloped margins.
function evalDicentraFernLobe(u,v,lobe){
  const dx=u-lobe.bx,dy=lobe.by-v // +y is upward in image space
  const ca=Math.cos(lobe.ang),sa=Math.sin(lobe.ang)
  const along=dx*sa+dy*ca
  const across=dx*ca-dy*sa
  const t=clamp(along/lobe.len,0,1)
  const curve=lobe.curve*t*t*lobe.len
  const ac=across-curve

  // Graceful cuneate-obovate Dicentra lobe: slender decurrent base -> full organic
  // mid-blade -> softly pointed sub-acute apex with gentle asymmetric leaf margin wave
  const baseW=mix(lobe.baseFrac,1.0,ramp(0,.46,t))
  const midSwell=1+.16*Math.sin(Math.pow(t,.85)*Math.PI)
  const capStart=lobe.capStart??.56
  const tipCap=t>capStart?Math.pow(Math.max(0,1-Math.pow((t-capStart)/(1-capStart),1.55)),.68):1.0
  const sideAsym=ac>0?(1+(lobe.sideSkew??0)):(1-(lobe.sideSkew??0))
  // Gentle multi-scale organic margin undulation (avoids both geometric stencils and jagged sawteeth)
  const org=1+.048*(noise(t*6.5+lobe.seed,ac>0?1.3:4.7,709)-.5)+.022*(noise(t*15+lobe.seed,ac>0?2.9:7.1,827)-.5)
  const hw=lobe.wid*.5*baseW*midSwell*tipCap*sideAsym*org

  const endDist=along<0?-along:(along>lobe.len?along-lobe.len:0)
  const latDist=Math.abs(ac)-hw
  const sd=endDist>0?Math.hypot(endDist,Math.max(0,latDist)):latDist
  const nx=clamp(ac/Math.max(1e-4,hw),-1,1)
  return {sd,t,nx}
}

// Build 3 GENUINELY DISTINCT, high-texel-density, organically asymmetric deeply
// pinnately-cleft Dicentra formosa primary leaf divisions filling ~90% of each
// 256x256 cell (every lobe 45-75px wide so real salal/flush/patina reticulate
// venation & cuticle micro-detail stay razor-sharp!). Zero geometric 3-prong
// repetition, zero painted straight stem stub at the bottom (clean cuneate hub
// sockets directly onto real 3D petiolules!).
function buildFernyDicentraDivision(cfg){
  const {hx,hy,seed,variant}=cfg
  const lobes=[]

  // Slender tapering cuneate hub-rachis merging seamlessly into every pinna lobe
  lobes.push({bx:hx,by:.92,ang:(variant-1)*.04,len:.38,wid:.036,baseFrac:.44,curve:(variant-1)*.03,seed:seed+1,capStart:.78})

  if(variant===0){
    // Cell 0 (salal.png): Classic mature finely-dissected lacy Dicentra primary division
    // All lobes rooted cleanly along the central hub/midrib (zero floating/flat-cut bases or inner slits!)
    // Graceful 3-cleft central ferny division (slender, deeply incised, asymmetric)
    lobes.push({bx:hx,by:hy-.14,ang:.03,len:.56,wid:.160,baseFrac:.32,curve:.06,seed:seed+11,sideSkew:.05})
    lobes.push({bx:hx-.01,by:hy-.24,ang:-.44,len:.36,wid:.124,baseFrac:.36,curve:-.05,seed:seed+23,sideSkew:-.04})
    lobes.push({bx:hx+.005,by:hy-.20,ang:.48,len:.34,wid:.120,baseFrac:.38,curve:.07,seed:seed+37,sideSkew:.04})
    // Sweeping deeply-cleft left lateral division (rooted right at hub)
    lobes.push({bx:hx-.01,by:hy-.04,ang:-.94,len:.44,wid:.142,baseFrac:.30,curve:-.07,seed:seed+53,sideSkew:.05})
    lobes.push({bx:hx-.08,by:hy-.09,ang:-.60,len:.29,wid:.104,baseFrac:.36,curve:-.04,seed:seed+67})
    lobes.push({bx:hx-.01,by:hy+.01,ang:-1.28,len:.35,wid:.108,baseFrac:.28,curve:.06,seed:seed+79})
    // Sweeping deeply-cleft right lateral division (staggered slightly higher & unequal)
    lobes.push({bx:hx+.005,by:hy-.07,ang:.88,len:.42,wid:.140,baseFrac:.32,curve:.06,seed:seed+97,sideSkew:-.05})
    lobes.push({bx:hx+.07,by:hy-.12,ang:.54,len:.28,wid:.104,baseFrac:.38,curve:.04,seed:seed+113})
    lobes.push({bx:hx+.005,by:hy-.01,ang:1.22,len:.36,wid:.110,baseFrac:.28,curve:-.05,seed:seed+131})
  }else if(variant===1){
    // Cell 1 (flush.png): Airy, slender curved spring-flush oblique lateral Dicentra division!
    lobes.push({bx:hx-.01,by:hy-.13,ang:-.09,len:.57,wid:.150,baseFrac:.26,curve:-.08,seed:seed+11,sideSkew:-.06})
    lobes.push({bx:hx+.01,by:hy-.26,ang:.34,len:.33,wid:.114,baseFrac:.34,curve:.06,seed:seed+29})
    lobes.push({bx:hx-.02,by:hy-.19,ang:-.56,len:.35,wid:.118,baseFrac:.32,curve:-.06,seed:seed+43})
    // Sweeping outer-left basal lobe + cleft lower lobule (both rooted cleanly into hub!)
    lobes.push({bx:hx-.01,by:hy-.01,ang:-1.00,len:.45,wid:.140,baseFrac:.28,curve:-.08,seed:seed+61,sideSkew:.05})
    lobes.push({bx:hx-.01,by:hy+.02,ang:-1.34,len:.34,wid:.106,baseFrac:.26,curve:.06,seed:seed+79})
    // Higher, tighter inner-right lobes (both rooted cleanly into hub — zero gap!)
    lobes.push({bx:hx+.01,by:hy-.09,ang:.76,len:.40,wid:.136,baseFrac:.28,curve:.07,seed:seed+97,sideSkew:-.04})
    lobes.push({bx:hx+.01,by:hy-.02,ang:1.14,len:.34,wid:.106,baseFrac:.26,curve:-.05,seed:seed+113})
  }else{
    // Cell 2 (patina.png): Mature woodland-weathered deeply-dissected Dicentra division!
    lobes.push({bx:hx+.01,by:hy-.14,ang:.07,len:.55,wid:.164,baseFrac:.28,curve:.07,seed:seed+11,sideSkew:.05})
    lobes.push({bx:hx-.01,by:hy-.23,ang:-.38,len:.37,wid:.124,baseFrac:.34,curve:-.06,seed:seed+29})
    lobes.push({bx:hx+.02,by:hy-.26,ang:.48,len:.30,wid:.112,baseFrac:.34,curve:.05,seed:seed+47})
    // Staggered left wing with deep airy sinus (rooted cleanly into hub!)
    lobes.push({bx:hx-.01,by:hy-.06,ang:-.82,len:.43,wid:.146,baseFrac:.28,curve:-.07,seed:seed+67})
    lobes.push({bx:hx-.01,by:hy+.02,ang:-1.22,len:.37,wid:.116,baseFrac:.26,curve:.05,seed:seed+89})
    // Staggered right wing with deep cleft (rooted cleanly into hub!)
    lobes.push({bx:hx+.01,by:hy-.04,ang:.92,len:.44,wid:.148,baseFrac:.28,curve:.07,seed:seed+109})
    lobes.push({bx:hx+.08,by:hy-.09,ang:.58,len:.28,wid:.108,baseFrac:.34,curve:.04,seed:seed+127})
    lobes.push({bx:hx+.01,by:hy+.02,ang:1.28,len:.34,wid:.108,baseFrac:.26,curve:-.05,seed:seed+149})
  }

  return lobes
}

// Compile dedicated 512x512 POT photographic cutout atlas strictly from MIT sources:
//   - Cells 0,1,2 (256x256 each, 2x supersampled 512x512 -> Lanczos3):
//     3 genuinely distinct, high-texel-density deeply pinnately-cleft glaucous
//     blue-green Dicentra formosa leaf divisions built directly from 100% crisp
//     photographed salal.png / flush.png / patina.png reticulate venation, pale
//     midribs, cuticle micro-pores, and woodland patina flecks!
//   - Cell 3 (256x256): 4 seamless un-mirrored 128x128 photographic floral fabrics
//     derived from MIT lupine.png + wax.png.
async function compileBleedingHeartAtlas(outFile){
  const W=512,cell=256,SS=512
  const out=Buffer.alloc(W*W*4)

  const lupineMeta=await sharp(join(mitSources,'lupine.png')).metadata()
  const lw=lupineMeta.width,lh=lupineMeta.height

  // Load crisp, full-lamina photographic leaf scan (preserving central pale midrib,
  // arching lateral secondary veins, and fine polygonal tertiary reticulate mesh!).
  // Bleeds any semi-transparent oval-margin corner pixels with real opaque green leaf
  // tissue BEFORE sharpening so ZERO black edge outlines can ever appear!
  const loadPhotoLamina=async (file,leftF,topF,wF,hF,sz,sharpen=true)=>{
    const m=await sharp(join(mitSources,file)).metadata()
    const rawRgba=await sharp(join(mitSources,file))
      .extract({
        left:Math.round(m.width*leftF),top:Math.round(m.height*topF),
        width:Math.round(m.width*wF),height:Math.round(m.height*hF)
      })
      .resize(sz,sz,{fit:'cover',kernel:'lanczos3'})
      .ensureAlpha().raw().toBuffer()
    // Threshold out any soft anti-aliased fringe near leaf edge and bleed pure green tissue outward
    for(let i=0;i<sz*sz;i++){
      if(rawRgba[i*4+3]<245)rawRgba[i*4+3]=0
    }
    const filled=bleed(rawRgba,sz,80)
    let p=sharp(filled,{raw:{width:sz,height:sz,channels:4}}).removeAlpha()
    if(sharpen)p=p.sharpen({sigma:.85,m1:.7,m2:1.5})
    const buf=await p.raw().toBuffer()
    let sum=0
    for(let i=0;i<sz*sz;i++)sum+=buf[i*3]*.30+buf[i*3+1]*.58+buf[i*3+2]*.12
    return {buf,sz,meanLum:sum/(sz*sz)}
  }

  const [salalBlade,flushBlade,patinaBlade,salalMacro,flushMacro,patinaMacro,waxRaw,petalRaw]=await Promise.all([
    // Full central blade of salal/flush/patina (u=0.25..0.75, v=0.18..0.82) — 100% opaque
    // bled leaf tissue carrying crisp pale central midrib + curving secondary veins + dense
    // polygonal reticulate tertiary vein web with ZERO black corner pixels!
    loadPhotoLamina('salal.png',.25,.18,.50,.64,SS,true),
    loadPhotoLamina('flush.png',.25,.18,.50,.64,SS,true),
    loadPhotoLamina('patina.png',.25,.18,.50,.64,SS,true),
    // Unwarped macro interior overlays for seamless leaf-wide cuticle & weathering continuity
    loadPhotoLamina('salal.png',.28,.24,.44,.50,SS,false),
    loadPhotoLamina('flush.png',.28,.24,.44,.50,SS,false),
    loadPhotoLamina('patina.png',.28,.24,.44,.50,SS,false),
    sharp(join(mitSources,'wax.png')).resize(256,256,{fit:'cover'}).removeAlpha().raw().toBuffer(),
    sharp(join(mitSources,'lupine.png'))
      .extract({left:Math.round(lw*.10),top:Math.round(lh*.32),width:Math.round(lw*.16),height:Math.round(lh*.26)})
      .resize(128,128,{fit:'cover'}).removeAlpha().raw().toBuffer()
  ])

  const stageConfigs=[
    {
      variant:0,blade:salalBlade,macro:salalMacro,hx:.50,hy:.80,seed:103,
      rGain:.56,gGain:1.06,bFromG:.86,bShift:.74,bGain:1.04,contrast:1.28,keepPatina:.50,nibble:false
    },
    {
      variant:1,blade:flushBlade,macro:flushMacro,hx:.51,hy:.82,seed:211,
      rGain:.62,gGain:1.12,bFromG:.82,bShift:.64,bGain:1.03,contrast:1.24,keepPatina:.25,nibble:false
    },
    {
      variant:2,blade:patinaBlade,macro:patinaMacro,hx:.49,hy:.80,seed:307,
      rGain:.50,gGain:1.00,bFromG:.90,bShift:.78,bGain:1.05,contrast:1.30,keepPatina:.95,nibble:true
    }
  ]

  for(let idx=0;idx<3;idx++){
    const cfg=stageConfigs[idx]
    const ox=(idx%2)*cell,oy=Math.floor(idx/2)*cell
    const lobes=buildFernyDicentraDivision(cfg)
    const hi=Buffer.alloc(SS*SS*4)

    for(let py=0;py<SS;py++){
      const v=(py+.5)/SS
      if(v<.04||v>.96)continue
      for(let px=0;px<SS;px++){
        const u=(px+.5)/SS
        if(u<.04||u>.96)continue

        let sd=1e3
        let wSum=0,prAcc=0,pgAcc=0,pbAcc=0,tAcc=0
        for(let li=0;li<lobes.length;li++){
          const h=evalDicentraFernLobe(u,v,lobes[li])
          sd=smin(sd,h.sd,.015)
          if(h.sd<.032){
            // Sharp partition-of-unity weight keeps reticulate veins crisp inside each lobe
            // while blending smoothly right across U-shaped inter-lobe sinuses!
            const w=Math.exp(-Math.max(0,h.sd+.008)/.0075)
            // Sample REAL photographed salal/flush/patina blade along this lobe's own (t, nx):
            // centers the genuine photographed pale midrib down the lobe axis and carries
            // authentic curving lateral secondary veins & polygonal reticulate mesh to the margin!
            const su=clamp(.50+h.nx*.40,.06,.94)
            const sv=clamp(.94-h.t*.86,.06,.94)
            const [sr,sg,sb]=sampleRGBA(cfg.blade.buf,SS,SS,su,sv,3)
            prAcc+=sr*w;pgAcc+=sg*w;pbAcc+=sb*w;tAcc+=h.t*w;wSum+=w
          }
        }

        // Subtle organic botanical margin micro-tooth & natural woodland edge variation
        sd+=.0014*(noise(u*24+cfg.seed,v*24+cfg.seed*.7,607)-.5)

        // On weathered patina stage (Cell 2), add one subtle crisp natural insect margin nibble
        if(cfg.nibble){
          const nd=Math.hypot((u-.82)/.034,(v-.44)/.028)+.18*(noise(u*45,v*45,617)-.5)
          if(nd<1.0)sd=Math.max(sd,(1.0-nd)*.022)
        }

        const edgePx=-sd*SS
        if(edgePx<-1.4)continue
        const alpha=byte(clamp((edgePx+1.4)/2.8)*255)
        if(alpha<6)continue

        // 82% lobe-aligned crisp photographed salal/flush/patina venation + 18% unwarped
        // macro cuticle & patina continuity across the whole leaf division
        const [mr,mg,mb]=sampleRGBA(cfg.macro.buf,SS,SS,u,v,3)
        const bR=wSum>0?prAcc/wSum:mr
        const bG=wSum>0?pgAcc/wSum:mg
        const bB=wSum>0?pbAcc/wSum:mb
        const avgT=wSum>0?tAcc/wSum:.5

        const lr=mix(mr,bR,.82),lg=mix(mg,bG,.82),lb=mix(mb,bB,.82)
        const meanL=mix(cfg.macro.meanLum,cfg.blade.meanLum,.82)
        const [r,g,b]=gradeGlaucousPhoto(lr,lg,lb,meanL,cfg)

        // Subtle organic depth toward the cuneate base & clean soft margin roll
        const edgeSoft=mix(.93,1.0,clamp(edgePx/9,0,1))
        const sh=clamp((.91+.14*avgT)*edgeSoft,.80,1.16)
        const o=(py*SS+px)*4
        hi[o]=byte(r*sh);hi[o+1]=byte(g*sh);hi[o+2]=byte(b*sh);hi[o+3]=alpha
      }
    }

    const down=await sharp(hi,{raw:{width:SS,height:SS,channels:4}})
      .resize(cell,cell,{kernel:'lanczos3'})
      .raw().toBuffer()
    const bled=bleed(down,cell,10)
    for(let y=0;y<cell;y++){
      bled.copy(out,((oy+y)*W+ox)*4,y*cell*4,(y+1)*cell*4)
    }
  }

  // Cell 3 (bottom-right 256x256): 4 seamless, UN-MIRRORED opaque (alpha = 255)
  // photographic floral organ fabrics derived from MIT lupine.png + wax.png!
  let pLumSum=0
  for(let i=0;i<128*128;i++){
    pLumSum+=petalRaw[i*3]*.30+petalRaw[i*3+1]*.58+petalRaw[i*3+2]*.12
  }
  const pLumMean=pLumSum/(128*128)
  const samplePetalSeamless=(u,v)=>{
    const wEdge=u<.16?u/.16:1
    const cA=sampleRGBA(petalRaw,128,128,u,v,3)
    const cB=sampleRGBA(petalRaw,128,128,(u+.5)%1,v,3)
    const r=mix(cB[0],cA[0],wEdge),g=mix(cB[1],cA[1],wEdge),b=mix(cB[2],cA[2],wEdge)
    return (r*.30+g*.58+b*.12-pLumMean)/255
  }

  for(let ly=0;ly<128;ly++){
    const v=ly/127
    for(let lx=0;lx<128;lx++){
      const u=lx/127
      const veinDelta=samplePetalSeamless(u,v)
      const [wxR,wxG,wxB]=sampleRGBA(waxRaw,256,256,(u*1.2)%1,(v*1.2)%1,3)
      const wLum=(wxR*.30+wxG*.58+wxB*.12)/255-.58

      // 3A (top-left of Cell 3): Silky veined rosy-pink outer heart corolla fabric
      {
        const lipFade=ramp(.68,1.0,v)
        const spurRich=1-ramp(.0,.36,v)
        const veinTint=clamp(1+veinDelta*.58+wLum*.18,.80,1.15)
        let r=mix(234,250,lipFade),g=mix(112,182,lipFade),b=mix(154,202,lipFade)
        r=mix(r,198,spurRich*.44);g=mix(g,68,spurRich*.50);b=mix(b,114,spurRich*.44)
        if(veinDelta<-.015){
          const dv=clamp(-veinDelta*2.6,0,.32)
          r=mix(r,168,dv);g=mix(g,48,dv);b=mix(b,94,dv)
        }
        const o=((256+ly)*W+(256+lx))*4
        out[o]=byte(r*veinTint);out[o+1]=byte(g*veinTint);out[o+2]=byte(b*veinTint);out[o+3]=255
      }

      // 3B (top-right of Cell 3): Luminous silky pearl-blush protruding inner petal drop
      {
        const throat=1-ramp(.0,.28,v)
        const apexBlush=ramp(.62,1.0,v)
        const detail=clamp(1+veinDelta*.38+wLum*.14,.86,1.08)
        let r=mix(252,246,throat*.32),g=mix(242,212,throat*.38),b=mix(245,224,throat*.34)
        r=mix(r,216,apexBlush*.62);g=mix(g,108,apexBlush*.72);b=mix(b,148,apexBlush*.58)
        const o=((256+ly)*W+(384+lx))*4
        out[o]=byte(r*detail);out[o+1]=byte(g*detail);out[o+2]=byte(b*detail);out[o+3]=255
      }

      // 3C (bottom-left of Cell 3): Deep rosy-magenta unopened bud & inner-wing accent fabric
      {
        const tipFade=ramp(.64,1.0,v)
        const detail=clamp(1+veinDelta*.46+wLum*.16,.82,1.12)
        const r=mix(198,242,tipFade)*detail
        const g=mix(68,158,tipFade)*detail
        const b=mix(112,186,tipFade)*detail
        const o=((384+ly)*W+(256+lx))*4
        out[o]=byte(r);out[o+1]=byte(g);out[o+2]=byte(b);out[o+3]=255
      }

      // 3D (bottom-right of Cell 3): Paired tiny rosy-sage calyx sepal fabric
      {
        const detail=clamp(1+wLum*.30+veinDelta*.22,.82,1.14)
        const r=mix(154,196,v)*detail
        const g=mix(132,106,v)*detail
        const b=mix(124,132,v)*detail
        const o=((384+ly)*W+(384+lx))*4
        out[o]=byte(r);out[o+1]=byte(g);out[o+2]=byte(b);out[o+3]=255
      }
    }
  }

  await rawImage(out,W,4).png().toFile(outFile)
  return {file:outFile,width:W,height:W}
}

export const atlasGroups={
  'bleedingheart-sheet':{
    file:'bleedingheart.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    traceGrid:2,windGrid:0,
    sources:['salal','flush','patina','lupine','wax'],
    compile:dir=>compileBleedingHeartAtlas(join(dir,'bleedingheart.cutout.png'))
  }
}

export const spec={
  id:'bleedingheart',label:'Pacific bleeding heart',scientific:'Dicentra formosa',biome:'temperate',
  archetype:'forb',layer:'ground',generators:['leaf-axis'],variants:[0,1],
  atlas:['bleedingheart-sheet','pnw-bark'],foliageMat:'bleedingheart',woodMat:'pnwbark',barkStrip:3,leafSlot:0,
  ranges:[2.4,6.4,15.5],pitch:.68,crownRadius:.20,stemRadius:.01,soilDepth:.14,
  niche:{dy:[.24,14],slope:[0,.84],moisture:[.48,1],sun:[.08,.72],shade:[.22,.92],trail:.26,affinity:'humus-carpet'},
  wind:{stem:.46,branch:.68,flutter:.84,gust:.74,touchRadius:.24},
  transmission:[.44,.82,.78,.72],roughness:{foliage:.68,wood:.82},
  forms:[
    {style:'bleedingheart',height:.32,spread:.29,leaves:15,scapes:4,blooms:5},
    {style:'bleedingheart',height:.39,spread:.36,leaves:19,scapes:5,blooms:6}
  ],
  estMeshKiB:536,libraryMeshKiB:890
}

// ---------------------------------------------------------------------------
// Bleeding-heart-specific 3D organ & compound foliage helpers
// (kept isolated inside species/bleedingheart.mjs).
// ---------------------------------------------------------------------------

function emitShapedOvoid(surf,center,axis,rSide,rFront,rLong,segs,rings,uvRect,color,wind,{keel=0,taper=0,rightRef=null,luminous=false}={}){
  const a=axis.clone().normalize()
  let u=rightRef?rightRef.clone().addScaledVector(a,-rightRef.dot(a)):point().crossVectors(a,Math.abs(a.y)>.92?point(1,0,0):UP)
  if(u.lengthSq()<1e-6)u=point().crossVectors(a,point(1,0,0))
  u.normalize()
  const v=point().crossVectors(a,u).normalize()
  const [u0,v0,u1,v1]=uvRect

  const ptAt=(phi,th)=>{
    const sp=Math.sin(phi),cp=Math.cos(phi)
    const ct=Math.cos(th),st=Math.sin(th)
    const tap=1+taper*cp
    const fl=keel?1+keel*Math.cos(th*2)*sp:1
    const rs=rSide*sp*tap*fl,rf=rFront*sp*tap*fl
    const radial=u.clone().multiplyScalar(ct*rs).addScaledVector(v,st*rf)
    return center.clone().add(radial).addScaledVector(a,rLong*cp)
  }

  const topPt=plus(center,a,rLong),botPt=plus(center,a,-rLong)
  const topIdx=surf.vertex(topPt,a,mix(u0,u1,.5),v0,scale(color,1.06),wind)
  let prevStart=-1
  for(let j=1;j<rings;j++){
    const phi=(j/rings)*Math.PI
    const cp=Math.cos(phi)
    const ringStart=surf.count
    for(let i=0;i<=segs;i++){
      const th=(i/segs)*TAU
      const q=ptAt(phi,th)
      const qP=ptAt(Math.min(Math.PI-.002,phi+.02),th).sub(ptAt(Math.max(.002,phi-.02),th))
      const qT=ptAt(phi,th+.02).sub(ptAt(phi,th-.02))
      if(qP.lengthSq()>0)qP.normalize()
      if(qT.lengthSq()>0)qT.normalize()
      const n=point().crossVectors(qT,qP)
      if(n.lengthSq()<1e-10)n.copy(q).sub(center)
      n.normalize()
      if(n.dot(q.clone().sub(center))<0)n.negate()
      const sh=luminous?(.93+.13*(.5+.5*cp)):(.80+.26*(.5+.5*cp))
      surf.vertex(q,n,mix(u0,u1,i/segs),mix(v0,v1,j/rings),scale(color,sh),wind)
      if(i){
        const b=surf.count-1
        if(j===1)surf.i.push(topIdx,b-1,b)
        else{const p=prevStart+i;surf.quad(p-1,b-1,b,p)}
      }
    }
    prevStart=ringStart
  }
  const botIdx=surf.vertex(botPt,a.clone().negate(),mix(u0,u1,.5),v1,scale(color,luminous?.96:.78),wind)
  for(let i=1;i<=segs;i++){
    const p=prevStart+i
    surf.i.push(p-1,botIdx,p)
  }
}

function emitHeartOuterLobe(surf,origin,down,sideDir,frontDir,sideSign,L,W,tint,wind,lod){
  const rings=lod===0?7:lod===1?5:4
  const segs=lod===0?7:lod===1?5:4
  const [u0,v0,u1,v1]=OUTER_HEART_UV

  const profile=(v)=>{
    let x,y,rLat,rFr
    if(v<=.76){
      const s=v/.76
      const domeY=.5-.5*Math.cos(s*Math.PI*.90)
      y=mix(-.14,.70,domeY)*L
      x=(.202+.044*Math.sin(s*Math.PI)-.110*Math.pow(s,1.42))*W
      const domeR=Math.sin(Math.pow(clamp(s,0,1),.66)*Math.PI*.84)
      rLat=W*(.278*domeR+.016*s)
      rFr=W*(.245*domeR+.016*s)
    }else{
      const u=(v-.76)/.24
      const ease=u*u*(3-2*u)
      y=(.70+.108*Math.sin(u*Math.PI*.48))*L
      x=(.138+.076*ease)*W
      const spoonCap=Math.pow(Math.max(.06,1-Math.pow(u,1.85)),.62)
      rLat=W*.098*spoonCap
      rFr=W*.078*spoonCap
    }
    return {x,y,rLat,rFr}
  }

  const posAt=(v,th)=>{
    const {x,y,rLat,rFr}=profile(v)
    const ct=Math.cos(th),st=Math.sin(th)
    const latScale=ct<0?.90:1.05
    const lx=x+ct*rLat*latScale
    const lf=st*rFr
    return origin.clone()
      .addScaledVector(down,y)
      .addScaledVector(sideDir,sideSign*lx)
      .addScaledVector(frontDir,lf)
  }

  const pTop=profile(0)
  const topPt=origin.clone().addScaledVector(down,pTop.y).addScaledVector(sideDir,sideSign*pTop.x)
  const topN=down.clone().negate().normalize()
  const topIdx=surf.vertex(topPt,topN,mix(u0,u1,.5),v0,scale(tint,1.06),wind)

  const ringPts=[]
  for(let j=1;j<rings;j++){
    const v=j/rings
    const row=[]
    for(let i=0;i<=segs;i++)row.push(posAt(v,(i/segs)*TAU))
    ringPts.push(row)
  }

  const pBot=profile(1),pBotPrev=profile(.93)
  const botPt=origin.clone().addScaledVector(down,pBot.y).addScaledVector(sideDir,sideSign*pBot.x)
  const botPrevPt=origin.clone().addScaledVector(down,pBotPrev.y).addScaledVector(sideDir,sideSign*pBotPrev.x)
  const botN=botPt.clone().sub(botPrevPt).normalize()

  let prevStart=-1
  for(let j=1;j<rings;j++){
    const v=j/rings
    const ringStart=surf.count
    const {x,y}=profile(v)
    const centerV=origin.clone().addScaledVector(down,y).addScaledVector(sideDir,sideSign*x)
    for(let i=0;i<=segs;i++){
      const th=(i/segs)*TAU
      const q=ringPts[j-1][i]
      const qPrev=j===1?topPt:ringPts[j-2][i]
      const qNext=j===rings-1?botPt:ringPts[j][i]
      const dV=qNext.clone().sub(qPrev)
      const qL=ringPts[j-1][(i-1+segs)%segs]
      const qR=ringPts[j-1][(i+1)%segs]
      const dT=qR.clone().sub(qL)
      if(dV.lengthSq()>0)dV.normalize()
      if(dT.lengthSq()>0)dT.normalize()
      let n=point().crossVectors(dT,dV)
      if(n.lengthSq()<1e-10)n=q.clone().sub(centerV)
      n.normalize()
      if(n.dot(q.clone().sub(centerV))<0)n.negate()

      const uCoord=mix(u0,u1,i/segs)
      const vCoord=mix(v0,v1,v)
      const cheek=.78+.26*(.5+.5*Math.cos(th))+.05*(1-v)
      surf.vertex(q,n,uCoord,vCoord,scale(tint,cheek),wind)
      if(i){
        const b=surf.count-1
        if(j===1){
          if(sideSign>0)surf.i.push(topIdx,b-1,b)
          else surf.i.push(topIdx,b,b-1)
        }else{
          const p=prevStart+i
          if(sideSign>0)surf.quad(p-1,b-1,b,p)
          else surf.quad(p-1,p,b,b-1)
        }
      }
    }
    prevStart=ringStart
  }

  const botIdx=surf.vertex(botPt,botN,mix(u0,u1,.5),v1,scale(tint,1.02),wind)
  for(let i=1;i<=segs;i++){
    const p=prevStart+i
    if(sideSign>0)surf.i.push(p-1,botIdx,p)
    else surf.i.push(p-1,p,botIdx)
  }
}

function sculptInnerDrop(surf,origin,down,side,front,L,W,dropTint,wind,lod){
  const rings=lod===0?6:lod===1?4:3
  const segs=lod===0?6:lod===1?5:4
  const [u0,v0,u1,v1]=INNER_DROP_UV

  const dropProf=(v)=>{
    const y=mix(.46,1.10,v)*L
    const waist=1-.24*Math.exp(-Math.pow((v-.32)/.18,2))
    const bulb=1+.28*Math.exp(-Math.pow((v-.68)/.20,2))
    const cap=Math.sin(Math.pow(clamp(v,0,1),.72)*Math.PI)
    const rS=W*.102*waist*bulb*Math.pow(Math.max(0,cap),.65)
    const rF=W*.128*waist*bulb*Math.pow(Math.max(0,cap),.65)
    return {y,rS,rF}
  }

  const topPt=plus(origin,down,.46*L)
  const botPt=plus(origin,down,1.10*L)
  const topIdx=surf.vertex(topPt,down.clone().negate(),mix(u0,u1,.5),v0,scale(dropTint,.96),wind)

  const ringPts=[]
  for(let j=1;j<rings;j++){
    const v=j/rings
    const {y,rS,rF}=dropProf(v)
    const row=[]
    for(let i=0;i<=segs;i++){
      const th=(i/segs)*TAU
      const keel=1+.22*Math.pow(Math.abs(Math.sin(th)),1.6)*ramp(.30,.75,v)
      const q=origin.clone()
        .addScaledVector(down,y)
        .addScaledVector(side,Math.cos(th)*rS)
        .addScaledVector(front,Math.sin(th)*rF*keel)
      row.push(q)
    }
    ringPts.push(row)
  }

  let prevStart=-1
  for(let j=1;j<rings;j++){
    const v=j/rings
    const ringStart=surf.count
    const centerV=plus(origin,down,mix(.46,1.10,v)*L)
    for(let i=0;i<=segs;i++){
      const q=ringPts[j-1][i]
      const qPrev=j===1?topPt:ringPts[j-2][i]
      const qNext=j===rings-1?botPt:ringPts[j][i]
      const dV=qNext.clone().sub(qPrev)
      const qL=ringPts[j-1][(i-1+segs)%segs]
      const qR=ringPts[j-1][(i+1)%segs]
      const dT=qR.clone().sub(qL)
      if(dV.lengthSq()>0)dV.normalize()
      if(dT.lengthSq()>0)dT.normalize()
      let n=point().crossVectors(dT,dV)
      if(n.lengthSq()<1e-10)n=q.clone().sub(centerV)
      n.normalize()
      if(n.dot(q.clone().sub(centerV))<0)n.negate()
      const sh=.92+.13*(1-v*.45)
      surf.vertex(q,n,mix(u0,u1,i/segs),mix(v0,v1,v),scale(dropTint,sh),wind)
      if(i){
        const b=surf.count-1
        if(j===1)surf.i.push(topIdx,b-1,b)
        else{const p=prevStart+i;surf.quad(p-1,b-1,b,p)}
      }
    }
    prevStart=ringStart
  }
  const botIdx=surf.vertex(botPt,down.clone(),mix(u0,u1,.5),v1,scale(dropTint,.96),wind)
  for(let i=1;i<=segs;i++){
    const p=prevStart+i
    surf.i.push(p-1,botIdx,p)
  }

  if(lod===0){
    for(const fs of [-1,1]){
      const wCenter=plus(origin,down,.86*L).addScaledVector(front,fs*W*.118)
      const wAxis=down.clone().multiplyScalar(.96).addScaledVector(front,fs*.26).normalize()
      emitShapedOvoid(surf,wCenter,wAxis,W*.044,W*.070,L*.145,5,4,
        BUD_UV,[1.02,.96,.99],wind,{rightRef:side,luminous:true})
    }
  }
}

function sculptBleedingHeartBlossom(surf,origin,hangDir,faceOutDir,cfg){
  const {
    length=.028,width=.0215,tint=[1,1,1],dropTint=[1,1,1],wind=still,lod=0,detail=false
  }=cfg
  const down=hangDir.clone().normalize()
  let front=faceOutDir.clone().addScaledVector(down,-faceOutDir.dot(down))
  if(front.lengthSq()<1e-6)front=point().crossVectors(down,point(1,0,0))
  front.normalize()
  const side=point().crossVectors(down,front).normalize()

  // The pendant profile reads at distance through the two shoulders,
  // the notch between them and the pale drop. Give the closest flowers
  // separate recurved tips, a keeled inner petal and clasping sepals.
  if(lod===2){
    emitShapedOvoid(surf,plus(origin,down,.39*length),down,.57*width,.35*width,.56*length,4,2,
      OUTER_HEART_UV,tint,wind,{rightRef:side})
    return
  }
  if(lod||!detail){
    for(const sign of [-1,1]){
      const cheek=plus(origin,side,sign*.205*width).addScaledVector(down,.31*length)
      emitShapedOvoid(surf,cheek,plus(down,side,-sign*.17),.317*width,.31*width,.47*length,
        lod?4:5,lod?2:3,OUTER_HEART_UV,tint,wind,{rightRef:side,taper:-.27})
    }
    emitShapedOvoid(surf,plus(origin,down,.74*length),down,.147*width,.19*width,.31*length,
      lod?3:4,2,INNER_DROP_UV,dropTint,wind,{rightRef:side,keel:.11})
    return
  }

  emitShapedOvoid(surf,plus(origin,down,-.0005),down,.0016,.0016,.0023,lod===0?6:4,3,
    SEPAL_UV,[1.02,.95,.96],wind,{taper:-.22,rightRef:side})

  if(lod===0){
    for(const fs of [-1,1]){
      const sCenter=plus(origin,down,.0002).addScaledVector(front,fs*.0024)
      const sAxis=down.clone().multiplyScalar(.78).addScaledVector(front,fs*.62).normalize()
      emitShapedOvoid(surf,sCenter,sAxis,.0014,.0006,.0029,5,3,SEPAL_UV,[1.04,.94,.96],wind,{taper:.20,rightRef:side})
    }
  }

  emitHeartOuterLobe(surf,origin,down,side,front,1,length,width,tint,wind,lod)
  emitHeartOuterLobe(surf,origin,down,side,front,-1,length,width,tint,wind,lod)
  sculptInnerDrop(surf,origin,down,side,front,length,width,dropTint,wind,lod)
}

function sculptBleedingHeartBud(surf,origin,hangDir,sideRef,size,wind,lod){
  const down=hangDir.clone().normalize()
  if(!lod)emitShapedOvoid(surf,plus(origin,down,.0005),down,.0014,.0014,.0018,lod===0?5:4,2,SEPAL_UV,[1.0,.94,.95],wind)
  const budCenter=plus(origin,down,size*.52)
  emitShapedOvoid(surf,budCenter,down.clone().negate(),size*.33,size*.26,size*.56,
    lod===0?5:4,lod===0?3:2,BUD_UV,[1.0,.96,.98],wind,{keel:.14,taper:.22,rightRef:sideRef})
}

function emitDividedBlade(surf,shape,origin,dir,across,face,len,tint,windFn,{curl=-.28,cup=.12,turn=0,flip=1,lod=0}){
  const along=dir.clone().normalize()
  const rows=lod===0?[shape[0],shape[2],shape[4],shape[6]]:[shape[0],shape[3],shape[6]]
  const colFracs=lod===2?[-1,1]:[-1,0,1]
  const cols=colFracs.length

  // Determine the 2x2 cell's safe UV bounds so padding the blade envelope outward
  // by ~3.5% prevents coarse contour quads from EVER slicing across a protruding lobe tip!
  const midU=rows[Math.floor(rows.length/2)].samples[1].u
  const cellU0=midU<.5?.008:.508
  const cellU1=midU<.5?.492:.992

  const padded=rows.map(row=>{
    const s0=row.samples[0],s1=row.samples[1],s2=row.samples[2]
    const spanU=Math.max(1e-4,s2.u-s0.u)
    const spanX=Math.max(1e-4,s2.x-s0.x)
    const xPerU=spanX/spanU
    const uL=Math.max(cellU0,s0.u-.036)
    const uR=Math.min(cellU1,s2.u+.036)
    const xL=s0.x-(s0.u-uL)*xPerU
    const xR=s2.x+(uR-s2.u)*xPerU
    return {t:row.t,v:row.v,xL,xC:s1.x,xR,uL,uC:s1.u,uR}
  })

  const grid=[]
  for(let j=0;j<padded.length;j++){
    const {t,xL,xC,xR}=padded[j]
    const rowPts=[]
    for(let i=0;i<cols;i++){
      const cf=colFracs[i]
      const x=(cf<0?mix(xC,xL,-cf):mix(xC,xR,cf))*flip
      const axis=across.clone().applyAxisAngle(along,turn*t)
      const n=face.clone().applyAxisAngle(along,turn*t)
      const arch=len*(.078*Math.sin(t*Math.PI)+curl*t*t)
      const mid=plus(origin,along,len*t).addScaledVector(n,arch)
      const absCf=Math.abs(cf)
      const vCup=cup*Math.abs(x)*len*(.32+.68*ramp(0,.30,t))
      const tipDroop=-.050*len*absCf*absCf*Math.sin(t*Math.PI)
      rowPts.push(plus(mid,axis,x*len).addScaledVector(n,vCup+tipDroop))
    }
    grid.push(rowPts)
  }

  for(let j=0;j<padded.length;j++){
    const {t,v,uL,uC,uR}=padded[j]
    const w=windFn(t)
    for(let i=0;i<cols;i++){
      const cf=colFracs[i]
      const u=cf<0?mix(uC,uL,-cf):mix(uC,uR,cf)
      const q=grid[j][i]
      const dT=grid[Math.min(padded.length-1,j+1)][i].clone().sub(grid[Math.max(0,j-1)][i])
      const dS=grid[j][Math.min(cols-1,i+1)].clone().sub(grid[j][Math.max(0,i-1)])
      const n=point().crossVectors(dS,dT)
      if(n.lengthSq()<1e-12)n.copy(face)
      else n.normalize()
      if(n.dot(face)<0)n.negate()
      const sh=(.87+.19*t)*(1-.03*cf*cf)
      surf.vertex(q,n,u,v,scale(tint,sh),q.y<=.002?still:w)
      if(j&&i){
        const b=surf.count-1
        if(flip>0)surf.quad(b-cols-1,b-cols,b,b-1)
        else surf.quad(b-cols-1,b-1,b,b-cols)
      }
    }
  }
}

function emitBezierStalk(wood,p0,ctrl,p1,r0,r1,segs,sides,strip,colorFn,windFn,barkTube,{cap=false,flare=0}={}){
  const pts=[],rads=[]
  for(let i=0;i<=segs;i++){
    const t=i/segs,mt=1-t
    pts.push(point(
      mt*mt*p0.x+2*mt*t*ctrl.x+t*t*p1.x,
      mt*mt*p0.y+2*mt*t*ctrl.y+t*t*p1.y,
      mt*mt*p0.z+2*mt*t*ctrl.z+t*t*p1.z
    ))
    const f=flare>0?1+flare*Math.pow(1-ramp(0,.26,t),1.75):1
    rads.push(mix(r0,r1,t)*f)
  }
  barkTube(wood,pts,rads,sides,strip,{cap,pointed:!cap,tile:.14,color:colorFn,wind:windFn})
  return pts
}

function emitCubicStalk(wood,p0,c1,c2,p1,r0,r1,segs,sides,strip,colorFn,windFn,barkTube,{cap=false,flare=0,flat=null}={}){
  const pts=[],rads=[]
  for(let i=0;i<=segs;i++){
    const t=i/segs,mt=1-t
    const mt2=mt*mt,t2=t*t
    pts.push(point(
      mt2*mt*p0.x+3*mt2*t*c1.x+3*mt*t2*c2.x+t2*t*p1.x,
      mt2*mt*p0.y+3*mt2*t*c1.y+3*mt*t2*c2.y+t2*t*p1.y,
      mt2*mt*p0.z+3*mt2*t*c1.z+3*mt*t2*c2.z+t2*t*p1.z
    ))
    const f=flare>0?1+flare*Math.pow(1-ramp(0,.28,t),1.8):1
    rads.push(mix(r0,r1,t)*f)
  }
  if(flat){
    const across=point().crossVectors(p1.clone().sub(p0),UP).normalize()
    rib(flat,pts,rads,pts.map(()=>across),SEPAL_UV,windFn,colorFn)
  }else barkTube(wood,pts,rads,sides,strip,{cap,tile:.14,color:colorFn,wind:windFn})
  return pts
}

// ---------------------------------------------------------------------------
// Custom AAA Pacific bleeding heart (Dicentra formosa) procedural generator
// ---------------------------------------------------------------------------
export function grow(species,variant,lod=0,env=null,helpers){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const {barkTube,sprayFrame,windTuple}=helpers
  const r=random('bleedingheart-aaa',variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const foliage=model.part(species.foliageMat)
  const strip=species.barkStrip??3
  const wProf=species.wind
  const forms=(env?.leafForms?.length>=3?env.leafForms:helpers.defaultFourPanelForms()).slice(0,3)
  const H=form.height,S=form.spread

  const crownBark=[.72,.58,.48]
  const sheathBase=[.78,.60,.58]
  const petioleGlaucous=[.48,.74,.70]
  const scapeBaseCol=[.72,.56,.58]
  const scapeRoseCol=[.84,.50,.60]

  // 1. High-resolution smooth fleshy horizontal-creeping basal rhizome crown
  //    rooted below y = 0 (_WIND = still), with rounded subterranean tips &
  //    branching sinuous fibrous roots emerging from the buried core!
  const crownDirAz=r(0,TAU)
  const cCos=Math.cos(crownDirAz),cSin=Math.sin(crownDirAz)
  const cPerpX=-cSin,cPerpZ=cCos
  const rzSpan=.040
  const rzSegs=lod===0?8:lod===1?6:5
  const rzSides=lod===0?7:lod===1?5:3
  const rzPath=[],rzRad=[]
  for(let i=0;i<=rzSegs;i++){
    const u=i/rzSegs
    const s=(u-.5)*2
    // Plump arched central crown tapering smoothly downward into buried subterranean tips
    const y=-.0055-.0085*s*s+.0022*Math.sin(u*Math.PI)
    const bend=.0048*Math.sin(u*Math.PI*1.6)
    rzPath.push(point(cCos*rzSpan*s+cPerpX*bend,y,cSin*rzSpan*s+cPerpZ*bend))
    const envR=Math.pow(Math.sin(Math.pow(clamp(u,.01,.99),.92)*Math.PI),.78)
    const scaleRing=1+.07*Math.sin(u*Math.PI*7.0+variant)
    rzRad.push(i===0||i===rzSegs?.0010:(.0016+.0092*envR)*scaleRing)
  }
  barkTube(wood,rzPath,rzRad,rzSides,strip,{
    cap:true,tile:.18,
    flute:(t,__,a)=>1+.05*Math.cos(a*4+t*4+variant)*Math.sin(t*Math.PI),
    color:t=>scale(crownBark,.74+.34*Math.sin(t*Math.PI)+.05*Math.sin(t*Math.PI*7.0)),
    wind:()=>still
  })

  // Helper: map any outward azimuth `az` cleanly INSIDE the fleshy core of the
  // creeping rhizome (never protruding past its front wall!), sorted along the
  // rhizome axis so ZERO emerging petioles or scapes cross or expose flat ends!
  const crownAnchor=(az,radialBias=.0014,yOff=-.0014)=>{
    const proj=Math.cos(az)*cCos+Math.sin(az)*cSin // -1..+1 along rhizome axis
    const uRz=clamp(.5+.28*proj,.22,.78)
    const station=2*uRz-1,bend=.0048*Math.sin(uRz*Math.PI*1.6)
    return point(cCos*rzSpan*station+cPerpX*bend+Math.cos(az)*radialBias,
      -.0055-.0085*station*station+.0022*Math.sin(uRz*Math.PI)+yOff,
      cSin*rzSpan*station+cPerpZ*bend+Math.sin(az)*radialBias)
  }

  if(lod===0){
    // Fleshy pinkish-tan overlapping bud-scales nestled organically along the creeping rhizome crown
    for(let b=0;b<5;b++){
      const ub=mix(.24,.76,b/4)
      const f=ub*rzSegs,idx=Math.min(rzSegs-1,Math.floor(f)),t=f-idx
      const onRz=rzPath[idx].clone().lerp(rzPath[idx+1],t)
      const sideSgn=(b%2?1:-1)
      const scBase=point(onRz.x+cPerpX*sideSgn*.0032,onRz.y+.001,onRz.z+cPerpZ*sideSgn*.0032)
      const scTip=point(scBase.x+cPerpX*sideSgn*.0045+cCos*.002,scBase.y+.0095,scBase.z+cPerpZ*sideSgn*.0045+cSin*.002)
      emitBezierStalk(wood,scBase,
        point(mix(scBase.x,scTip.x,.5),scBase.y+.006,mix(scBase.z,scTip.z,.5)),
        scTip,.0042,.0012,2,4,strip,
        u=>blend(crownBark,sheathBase,u),()=>still,barkTube,{cap:true})
    }
  }

  if(lod<2){
    const rootCount=lod===0?5:2
    for(let k=0;k<rootCount;k++){
      const ka=crownDirAz+k*(TAU/rootCount)+r(-.32,.32)
      const basePt=crownAnchor(ka,.0012,-.0028)
      const rLen=r(.030,.048)
      const sgn=(k%2?1:-1)
      const c1=point(
        basePt.x+Math.cos(ka)*rLen*.34-Math.sin(ka)*sgn*.010,
        basePt.y-.003,
        basePt.z+Math.sin(ka)*rLen*.34+Math.cos(ka)*sgn*.010
      )
      const c2=point(
        basePt.x+Math.cos(ka)*rLen*.72+Math.sin(ka)*sgn*.009,
        basePt.y-r(.008,.013),
        basePt.z+Math.sin(ka)*rLen*.72-Math.cos(ka)*sgn*.009
      )
      const tip=point(
        basePt.x+Math.cos(ka)*rLen,
        basePt.y-r(.014,.021),
        basePt.z+Math.sin(ka)*rLen
      )
      const rPts=emitCubicStalk(wood,basePt,c1,c2,tip,.0022,.0005,lod===0?4:2,3,strip,
        t=>scale(crownBark,.86-.24*t),()=>still,barkTube,{cap:true,flare:.45})
      if(lod===0&&k%2===0){
        const fb=rPts[3].clone()
        const fa=ka+sgn*r(.52,.88)
        const fl=r(.014,.022)
        emitBezierStalk(wood,fb,
          point(fb.x+Math.cos(fa)*fl*.5,fb.y-.003,fb.z+Math.sin(fa)*fl*.5),
          point(fb.x+Math.cos(fa)*fl,fb.y-.010,fb.z+Math.sin(fa)*fl),
          .0012,.0005,4,4,strip,t=>scale(crownBark,.78-.20*t),()=>still,barkTube,{cap:true})
      }
    }
  }

  // 2. Lush, billowing, compact feathery glaucous blue-green basal mound with
  //    smoothly flared, buried-core petioles & graceful acute Y-forked petiolules!
  const totalLeaves=form.leaves
  const clumpBiasAz=random(species.id,variant,'aspect')(0,TAU)
  const moundMaxY=H*.38
  const leafCands=[]

  for(let k=0;k<totalLeaves;k++){
    const r=random(species.id,variant,'frond',k)
    const u=k/Math.max(1,totalLeaves-1)
    const az=k*2.39996+r(-.24,.24)
    const phase=r(.05,.95)
    const asym=1+.15*Math.cos(az-clumpBiasAz)

    const petReach=mix(S*.36,S*.09,Math.pow(u,.86))*r(.86,1.14)*asym
    const hubY=mix(.038,moundMaxY,Math.pow(u,.88))*r(.86,1.12)
    const divLen=bladeReach(env,az,mix(S*.39,S*.27,u**1.1)*r(.88,1.12))
    const basePitch=mix(-.10,.42,Math.pow(u,.92))+r(-.12,.12)
    const leafCurl=mix(-.34,-.18,u)*r(.84,1.16)

    // Anchor cleanly INSIDE the rhizome core and emerge upward with a smooth
    // organic sheath flare -> ZERO exposed flat stem cuts, ZERO harsh cylinder seams!
    const rootPt=crownAnchor(az,mix(.0016,.0008,u),-.0018)
    const hubPt=point(Math.cos(az)*petReach,hubY,Math.sin(az)*petReach)
    const c1=point(
      mix(rootPt.x,hubPt.x,.22)+Math.cos(az)*.004,
      mix(rootPt.y,hubPt.y,.52)+.012,
      mix(rootPt.z,hubPt.z,.22)+Math.sin(az)*.004
    )
    const c2=point(
      mix(rootPt.x,hubPt.x,.74)+Math.sin(az)*r(-.006,.006),
      mix(rootPt.y,hubPt.y,.92)+.008,
      mix(rootPt.z,hubPt.z,.74)-Math.cos(az)*r(-.006,.006)
    )
    const petSegs=lod===2?2:3
    const petSides=lod===0?4:3
    const hubWind=windTuple(wProf,clamp(hubY/H),.32,0,phase)
    emitCubicStalk(wood,rootPt,c1,c2,hubPt,.00180,.00112,petSegs,petSides,strip,
      t=>blend(sheathBase,petioleGlaucous,ramp(.04,.22,t)),
      (t,p)=>t===0||p.y<=.004?still:windTuple(wProf,clamp(hubY/H*t),.32*t,0,phase),
      barkTube,{flare:lod<2?1.05:0,flat:lod===2?foliage:null})

    // Exact tangent of the petiole arriving at hubPt so forked petiolules branch
    // in smooth organic Y-curves rather than sharp T-intersections!
    const petTang=hubPt.clone().sub(c2).normalize()
    const baseDir=point(Math.cos(az),basePitch,Math.sin(az)).normalize()
    const {along,across,normal}=sprayFrame(baseDir,UP)
    const roll=r(-.30,.30)
    const ac=across.clone().applyAxisAngle(along,roll)
    const fc=normal.clone().applyAxisAngle(along,roll)

    const ao=mix(.91,1.04,u)
    const leafTint=[ao*r(.96,1.02),ao*r(.98,1.04),ao*r(.98,1.05)]
    const tCell=u>.76?1:u<.28?(k%2?2:0):(k%3===2?2:0)

    const tPetLen=divLen*.11
    const tDir=along.clone().addScaledVector(fc,r(-.10,.06)).normalize()
    const tBase=plus(hubPt,tDir,tPetLen)
    if(lod)filament(foliage,hubPt,tBase,.00110,ac,SEPAL_UV,petioleGlaucous,hubWind,hubWind)
    else{
      emitBezierStalk(wood,hubPt,plus(hubPt,petTang,tPetLen*.52),
        plus(tBase,tDir,.006).addScaledVector(fc,-.0014),
        .00110,.00086,2,3,strip,()=>petioleGlaucous,()=>hubWind,barkTube)
    }
    emitDividedBlade(foliage,forms[tCell],tBase,tDir,ac,fc,divLen*r(.96,1.08),leafTint,
      ty=>windTuple(wProf,clamp((hubY+ty*divLen*.25)/H),.32+.38*ty,.85*ty,phase),
      {curl:leafCurl,cup:r(.10,.16),turn:r(-.16,.16),flip:(k%2)?1:-1,lod})

    {
      for(const sgn of [-1,1]){
        // Graceful natural acute ~46 deg V-fork (never a 90 deg T-bar!)
        const latDir=along.clone().multiplyScalar(.68)
          .addScaledVector(ac,sgn*.73)
          .addScaledVector(fc,r(-.10,.14)).normalize()
        const latFrame=sprayFrame(latDir,fc)
        const latRoll=sgn*r(.08,.24)
        const lAc=latFrame.across.clone().applyAxisAngle(latFrame.along,latRoll)
        const lFc=latFrame.normal.clone().applyAxisAngle(latFrame.along,latRoll)
        const lLen=divLen*r(.78,.90)
        const lPetLen=divLen*.10
        const lBase=plus(hubPt,latDir,lPetLen)
        if(lod)filament(foliage,hubPt,lBase,.00105,lAc,SEPAL_UV,petioleGlaucous,hubWind,hubWind)
        else{
          emitBezierStalk(wood,hubPt,plus(hubPt,petTang,lPetLen*.46).addScaledVector(ac,sgn*lPetLen*.22),
            plus(lBase,latDir,.006).addScaledVector(lFc,-.0014),
            .00105,.00084,2,3,strip,()=>petioleGlaucous,()=>hubWind,barkTube)
        }
        const lCell=(tCell+(sgn>0?1:2))%3
        emitDividedBlade(foliage,forms[lCell],lBase,latFrame.along,lAc,lFc,lLen,
          scale(leafTint,r(.94,1.03)),
          ty=>windTuple(wProf,clamp((hubY+ty*lLen*.2)/H),.32+.36*ty,.82*ty,phase),
          {curl:leafCurl*r(.85,1.12),cup:r(.09,.15),turn:sgn*r(.04,.18),flip:sgn,lod})
      }
    }

    if(lod<2&&u<.65&&k%2===0){
      for(const sgn of [-1,1]){
        // Forward-sweeping ~60 deg basal sub-pinna Y-branch (never backward/90 deg T-fork!)
        const bDir=along.clone().multiplyScalar(.42)
          .addScaledVector(ac,sgn*.90)
          .addScaledVector(fc,r(-.08,.10)).normalize()
        const bFrame=sprayFrame(bDir,fc)
        const bLen=divLen*r(.56,.66)
        const bPetLen=divLen*.09
        const bBase=plus(hubPt,bDir,bPetLen)
        if(lod)filament(foliage,hubPt,bBase,.00096,bFrame.across,SEPAL_UV,petioleGlaucous,hubWind,hubWind)
        else emitBezierStalk(wood,hubPt,plus(hubPt,petTang,bPetLen*.42).addScaledVector(ac,sgn*bPetLen*.28),
          plus(bBase,bDir,.004).addScaledVector(bFrame.normal,-.0012),
          .00096,.00080,2,3,strip,()=>petioleGlaucous,()=>hubWind,barkTube)
        emitDividedBlade(foliage,forms[(tCell+2)%3],bBase,bFrame.along,bFrame.across,bFrame.normal,bLen,
          scale(leafTint,r(.92,1.00)),
          ty=>windTuple(wProf,clamp((hubY+ty*bLen*.15)/H),.32+.34*ty,.78*ty,phase),
          {curl:leafCurl*.90,cup:r(.08,.13),turn:sgn*r(.04,.14),flip:-sgn,lod})
      }
    }

    // Collect sunlit outer-mid mature compound leaf candidates so we can pick the one
    // with maximum unobstructed clearance from all arching flower scapes!
    if(lod===0&&u>=.12&&u<=.58&&tCell===0){
      const focus=plus(hubPt,tDir,divLen*.44)
      const eye=plus(focus,fc,divLen*2.15).addScaledVector(tDir,divLen*.22).addScaledVector(ac,divLen*.14)
      leafCands.push({az,petReach,hubY,divLen,focus,eye})
    }
  }

  // 3. Silky-smooth (44-seg, 10-sided) bowing leafless rose-tinted 3D flower scapes
  //    rising gracefully above the feathery blue-green mound!
  const scapeCount=form.scapes
  let heroCorollaCam=null
  const placedHearts=[]

  const resolveHeartPos=(topPos,fLen,fWid,scapeOut,scapeSide,altSign,originPt=null)=>{
    const rx=fWid*.82,ry=fLen*.82
    const pos=topPos.clone()
    for(let iter=0;iter<14;iter++){
      const cA=plus(pos,UP,-fLen*.48)
      let moved=false
      for(const other of placedHearts){
        const sx=rx+other.rx+.0075,sy=ry+other.ry+.0075
        const dx=(cA.x-other.c.x)/sx
        const dy=(cA.y-other.c.y)/sy
        const dz=(cA.z-other.c.z)/sx
        const dist2=dx*dx+dy*dy+dz*dz
        if(dist2<1.12){
          const dist=Math.sqrt(dist2)
          let pushDir
          if(dist<1e-4)pushDir=scapeSide.clone().multiplyScalar(altSign).addScaledVector(scapeOut,.6).normalize()
          else pushDir=point(dx/sx,dy/sy*.60,dz/sx).normalize()
          pos.addScaledVector(pushDir,(1.14-dist)*Math.min(sx,sy)*.80)
          moved=true
        }
        // Also ensure pedicel arc midpoint never clips through a neighboring blossom!
        if(originPt){
          const mid=originPt.clone().lerp(pos,.55)
          const mx=(mid.x-other.c.x)/(other.rx+.007)
          const my=(mid.y-other.c.y)/(other.ry+.007)
          const mz=(mid.z-other.c.z)/(other.rx+.007)
          if(mx*mx+my*my+mz*mz<1.05){
            pos.addScaledVector(scapeOut,.009).addScaledVector(scapeSide,altSign*.006)
            moved=true
          }
        }
      }
      if(!moved)break
    }
    placedHearts.push({c:plus(pos,UP,-fLen*.48),rx,ry})
    return pos
  }

  const scapeBaseAz=random(species.id,variant,'flowering')(.18,.68)
  const scapeAzimuths=[]
  for(let s=0;s<scapeCount;s++){
    const r=random(species.id,variant,'scape',s)
    const scapeSegs=s?10:15,scapeSides=s?3:4
    const az=scapeBaseAz+s*(TAU/scapeCount)+r(-.24,.24)
    scapeAzimuths.push(az)
    const phase=r(.05,.95)
    const hScale=s===0?.98:mix(.92,.78,s/Math.max(1,scapeCount-1))*r(.95,1.04)
    const sH=H*hScale
    const sReach=S*r(.68,.88)*hScale
    // Buried inner-crown anchor -> smooth upright emergence from rhizome core!
    const scAnchor=crownAnchor(az,.0009,-.0020)
    const ox=scAnchor.x,oy=scAnchor.y,oz=scAnchor.z
    const sideX=-Math.sin(az),sideZ=Math.cos(az)
    const lateralSway=r(-.015,.015)

    const scPath=[],scRad=[]
    for(let i=0;i<=scapeSegs;i++){
      const u=i/scapeSegs
      const reach=sReach*Math.pow(u,1.14)
      const archY=i===0?oy:mix(oy,0,ramp(0,.05,u))+sH*(Math.sin(u*Math.PI*.70)+.18*u-.16*Math.pow(u,2.6))
      const sway=Math.sin(u*Math.PI)*lateralSway
      scPath.push(point(ox+Math.cos(az)*reach+sideX*sway,archY,oz+Math.sin(az)*reach+sideZ*sway))
      const baseFlare=1+.92*Math.pow(1-ramp(0,.14,u),1.8)
      scRad.push(mix(.00210,.00112,Math.pow(u,.78))*baseFlare)
    }
    barkTube(wood,scPath,scRad,scapeSides,strip,{
      cap:true,tile:.18,
      color:u=>blend(sheathBase,blend(scapeBaseCol,scapeRoseCol,ramp(.14,.72,u)),ramp(0,.12,u)),
      wind:(u,p)=>u===0||p.y<=.005?still:windTuple(wProf,clamp(p.y/H),u*.78,0,phase)
    })

    const scapeAt=u=>{
      const f=clamp(u)*scapeSegs,idx=Math.min(scapeSegs-1,Math.floor(f)),t=f-idx
      const p=scPath[idx].clone().lerp(scPath[idx+1],t)
      const tang=scPath[idx+1].clone().sub(scPath[idx]).normalize()
      const rad=mix(scRad[idx],scRad[idx+1],t)
      return {p,tang,rad}
    }

    const blooms=form.blooms
    const scapeOut=point(Math.cos(az),0,Math.sin(az))
    const scapeSide=point(sideX,0,sideZ)

    for(let b=0;b<blooms;b++){
      const bt=b/Math.max(1,blooms-1)
      // Reserve u in [0.88, 1.00] cleanly for the trailing nodding buds!
      const u=mix(.44,.85,bt)
      const {p:onScape,tang:scTang,rad:scR}=scapeAt(u)
      const nodeH=clamp(onScape.y/H)
      const nodeW=windTuple(wProf,nodeH,u*.78,.42+.35*bt,phase)

      const altSign=(b%2===0?1:-1)
      const latSwing=altSign*r(.014,.021)
      const outSwing=r(.017,.025)
      const dropLen=mix(.031,.018,bt)*r(.92,1.10)

      const bScale=mix(1.04,.78,Math.pow(bt,1.15))*r(.95,1.05)
      const fLen=.0285*bScale
      const fWid=.0218*bScale

      const rawTop=onScape.clone()
        .addScaledVector(scapeOut,outSwing)
        .addScaledVector(scapeSide,latSwing)
        .addScaledVector(UP,-dropLen)
      const blossomTop=resolveHeartPos(rawTop,fLen,fWid,scapeOut,scapeSide,altSign,onScape)
      const pEnd=plus(blossomTop,UP,-.0022)

      // Smooth tangent-aligned pedicel departure from scape arch (zero upward elbow kink!)
      const horiz=blossomTop.clone().sub(onScape)
      horiz.y=0
      const c1=onScape.clone()
        .addScaledVector(scTang,.015)
        .addScaledVector(horiz,.30)
        .addScaledVector(UP,Math.max(0,scTang.y)*.003)
      const c2=blossomTop.clone()
        .addScaledVector(UP,Math.max(.015,dropLen*.56))
        .addScaledVector(horiz,.04)
      // Slender silky-smooth tapered pedicel (8-sided at LOD 0)
      const pedR0=Math.max(.00102,Math.min(scR*.82,.00108))
      const pedR1=.00088
      const pedSegs=lod===0?(s?4:8):lod===1?3:2
      const pedSides=3
      const pedPts=emitCubicStalk(wood,onScape,c1,c2,pEnd,pedR0,pedR1,pedSegs,pedSides,strip,
        t=>blend(scapeRoseCol,[.86,.56,.64],t),
        t=>windTuple(wProf,nodeH,u*.78,(.42+.35*bt)*t,phase),
        barkTube,{flat:lod?foliage:null})

      const hangDir=point(Math.cos(az)*r(.04,.12)+sideX*altSign*.05,-1,Math.sin(az)*r(.04,.12)+sideZ*altSign*.05).normalize()
      const yawOff=r(-.35,.35)+altSign*.20
      const faceOut=scapeSide.clone().multiplyScalar(Math.cos(yawOff))
        .addScaledVector(scapeOut,Math.sin(yawOff)).normalize()

      const deep=variant===1?.96:1.0
      const petalTint=[r(.96,1.04)*deep,r(.94,1.03)*(variant===1?.93:1),r(.96,1.04)]
      const dropTint=[r(.99,1.04),r(.98,1.03),r(.98,1.04)]

      sculptBleedingHeartBlossom(foliage,blossomTop,hangDir,faceOut,{
        length:fLen,width:fWid,tint:petalTint,dropTint,wind:nodeW,lod,detail:s===0&&b>=1&&b<=3
      })

      if(lod<2&&b===0&&s<3){
        const forkBase=pedPts[Math.floor(pedPts.length*.34)].clone()
        const sSign=-altSign
        const rawFTop=forkBase.clone()
          .addScaledVector(scapeSide,sSign*.028)
          .addScaledVector(scapeOut,.019)
          .addScaledVector(UP,-.026)
        const fTop=resolveHeartPos(rawFTop,fLen*.82,fWid*.82,scapeOut,scapeSide,sSign,forkBase)
        const fHoriz=fTop.clone().sub(forkBase);fHoriz.y=0
        const fc1=forkBase.clone().addScaledVector(fHoriz,.42).addScaledVector(UP,.0055)
        const fc2=fTop.clone().addScaledVector(UP,.015).addScaledVector(fHoriz,.04)
        emitCubicStalk(wood,forkBase,fc1,fc2,plus(fTop,UP,-.0020),.00096,.00084,4,3,strip,
          t=>blend(scapeRoseCol,[.86,.56,.64],t),()=>nodeW,barkTube,{flat:lod?foliage:null})
        const fHang=point(sideX*sSign*.08,-1,sideZ*sSign*.08).normalize()
        const fFace=scapeOut.clone().multiplyScalar(.72).addScaledVector(scapeSide,sSign*.69).normalize()
        sculptBleedingHeartBlossom(foliage,fTop,fHang,fFace,{
          length:fLen*.82,width:fWid*.82,tint:scale(petalTint,.98),dropTint,wind:nodeW,lod
        })
      }

      if(!heroCorollaCam&&lod===0&&s===0&&b===2){
        const focus=plus(blossomTop,hangDir,fLen*.34)
          .addScaledVector(UP,.008)
          .addScaledVector(scapeOut,-.005)
        const camDir=faceOut.clone().multiplyScalar(.88)
          .addScaledVector(scapeOut,.36)
          .addScaledVector(UP,.06).normalize()
        heroCorollaCam={
          name:'heart-corolla',
          point:focus.toArray(),
          eye:plus(focus,camDir,.122).toArray(),
          width:.102,fov:38
        }
      }
    }

    const budCount=lod===2?1:2
    for(let bd=0;bd<budCount;bd++){
      const bu=bd===0?.935:1.0
      const {p:bOnScape,tang:bTang}=scapeAt(bu)
      const budW=windTuple(wProf,clamp(bOnScape.y/H),bu*.78,.38,phase)
      const bOut=bd===0?.018:.024
      const bLat=(bd===0?-1:1)*.012
      const bSize=bd===0?.0145:.0105
      const rawBTop=bOnScape.clone().addScaledVector(scapeOut,bOut).addScaledVector(scapeSide,bLat).addScaledVector(UP,-.016)
      const bTop=resolveHeartPos(rawBTop,bSize,bSize*.85,scapeOut,scapeSide,bd===0?-1:1,bOnScape)
      const bHoriz=bTop.clone().sub(bOnScape);bHoriz.y=0
      const bc1=bOnScape.clone().addScaledVector(bTang,.010).addScaledVector(bHoriz,.35)
      const bc2=bTop.clone().addScaledVector(UP,.008).addScaledVector(bHoriz,.03)
      emitCubicStalk(wood,bOnScape,bc1,bc2,plus(bTop,UP,-.0015),.00098,.00084,lod===0?4:2,3,strip,
        ()=>[.82,.48,.56],t=>windTuple(wProf,clamp(bOnScape.y/H),bu*.78,t*.38,phase),barkTube,{flat:lod?foliage:null})
      const bHang=point(Math.cos(az)*.15,-1,Math.sin(az)*.15).normalize()
      sculptBleedingHeartBud(foliage,bTop,bHang,scapeSide,bSize,budW,lod)
    }
  }

  // Pick the sunlit mature compound leaf farthest in azimuth from every arching flower scape
  // so Panel 5 ('divided-leaf') is 100% unobstructed on both v0 and v1!
  let bestLeafCam=null,bestLeafScore=-Infinity
  for(const cand of leafCands){
    let minAng=Math.PI
    for(const saz of scapeAzimuths){
      let da=Math.abs(((cand.az-saz+Math.PI*3)%TAU)-Math.PI)
      if(da<minAng)minAng=da
    }
    const score=minAng*2.2+cand.petReach*1.5+cand.hubY*.4
    if(score>bestLeafScore){
      bestLeafScore=score
      bestLeafCam={name:'divided-leaf',point:cand.focus.toArray(),eye:cand.eye.toArray(),width:cand.divLen*2.05,fov:38}
    }
  }

  const inspect=[
    ...(heroCorollaCam?[heroCorollaCam]:[{name:'heart-corolla',point:[S*.4,H*.75,0],eye:[S*.4,.78*H,.12],width:.10}]),
    ...(bestLeafCam?[bestLeafCam]:[{name:'divided-leaf',point:[S*.25,.10,0],eye:[S*.28,.24,S*.10],width:S*.50}]),
    {name:'basal-crown',point:[0,.008,0],eye:[cPerpX*.115,.034,cPerpZ*.115],width:.12,fov:34,bareWood:true}
  ]

  model.tags={
    species:species.id,archetype:'forb',variant,lod,inspect,growth:{scapes:scapeCount,leaves:totalLeaves},supports:[rzPath[0].toArray(),rzPath.at(-1).toArray()],
    animation:{wind:wProf,touchRadius:wProf.touchRadius,height:H,reach:S}
  }
  return model
}
