// Deer fern (Struthiopteris spicant) — AAA Pacific Northwest dimorphic evergreen fern module.
//
// Dedicated 512x512 POT MIT photographic cutout atlas (deerfern.cutout.png,
// blockMips: 349525, windGrid: 1) packed in full-height 512px vertical columns
// matching real fern frond aspect ratios (1:1 world-space square texels, 2x
// sharper pinna edges & venation!) derived strictly from local MIT macro scans
// in factory/environments/grove/sources/ (swordpair, salal, patina, flush,
// notch, bark, moss):
//   - Col 0 (x:   0..139, 140x512): Mature glossy deep forest-green pectinate
//     (ladder-like) sterile frond blade — closely ranked oblong-linear,
//     gently falcate leathery pinnae with real photographed evergreen cuticle,
//     impressed central costae, branching lateral veins, and classic brisk
//     basal taper down to tiny rounded bead-like basal auricles.
//   - Col 1 (x: 144..283, 140x512): Weathered winter-patina / asymmetric
//     evergreen sterile frond blade with authentic photographed patina flecks,
//     subtle bronze-tipped older pinnae, and organic margin wear.
//   - Col 2 (x: 288..363,  76x512): Dedicated tall skeletal spore-bearing
//     fertile frond blade — widely spaced narrow curved comb-like linear pinnae
//     showing dark glossy olive-mahogany ridges flanked by rich velvety
//     rust-cinnamon spore-bearing sori along a dark chestnut-black rachis spine.
//   - Col 3 (x: 368..435,  68x512): Mature dehiscing fertile frond variant with
//     richer warm cinnamon-russet sori and slightly recurved tips.
//   - Col 4 (x: 440..511,  72x512, 3 wind-block-isolated opaque photo strips):
//       * x: 440..455: Sterile 3D lower stipe (dark scaly) -> grooved green rachis
//       * x: 456..471: Fertile 3D wiry glossy chestnut-black stipe & rachis
//       * x: 472..479: 1-wind-block isolation gap
//       * x: 480..511: Grounded dark scaly rhizome caudex, fibrous roots &
//                      clasping papery cinnamon-umber ramenta chaff scales
//
// Sculpted 3D dimorphic anatomy:
// - Low, half-buried gnarled scaly basal rhizome caudex rooted below y = 0
//   (_WIND strictly pinned to still at y <= 0.0001), clothed in closely
//   clasping layered 3D papery chestnut-umber chaff scales, fibrous anchoring
//   root toes, and tiny emerging coiled fiddlehead croziers.
// - Lush low-spreading evergreen rosette of 13-21 outer sterile fronds with
//   short dark scaly 3D stipes transitioning into 3D grooved green rachises
//   and 5-column (cols=4) 3D cambered blades with convex pinna arch.
// - 3-7 taller (1.35-1.55x) stiffly erect central spore-bearing fertile spikes
//   on long wiry dark chestnut-black 3D stipes & rachises carrying V-angled
//   skeletal fertile pinnae with rich rust-cinnamon sori (retained across LODs).
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {sources as mitSources} from '../files.mjs'
import {bleed,rawImage} from '../materials.mjs'
import {Model} from '../mesh.mjs'
import {clamp,mix,ramp,point,plus,scale,noise,random,UP,TAU,still} from '../math.mjs'

const byte=v=>clamp(Math.round(v),0,255)

function fbm(x,y,seed,oct=3){
  let s=0,a=.5,f=1
  for(let i=0;i<oct;i++){
    s+=a*noise(x*f,y*f,seed+i*43)
    f*=2.03
    a*=.5
  }
  return s
}

async function loadMitPhoto(name,size=512,{contain=false}={}){
  const pipe=sharp(join(mitSources,name+'.png'))
    .resize(size,size,contain
      ?{fit:'contain',background:{r:0,g:0,b:0,alpha:0}}
      :{fit:'cover'})
    .ensureAlpha()
    .raw()
  const {data,info:{width,height,channels}}=await pipe.toBuffer({resolveWithObject:true})
  const sample=(u,v,wrap=true)=>{
    if(!wrap&&(u<0||u>1||v<0||v>1))return [0,0,0,0]
    const uu=wrap?((u%1)+1)%1:clamp(u,0,1)
    const vv=wrap?((v%1)+1)%1:clamp(v,0,1)
    const fx=uu*(width-1),fy=vv*(height-1)
    const x0=Math.floor(fx),y0=Math.floor(fy)
    const x1=wrap?(x0+1)%width:Math.min(width-1,x0+1)
    const y1=wrap?(y0+1)%height:Math.min(height-1,y0+1)
    const tx=fx-x0,ty=fy-y0
    const o00=(y0*width+x0)*channels,o10=(y0*width+x1)*channels
    const o01=(y1*width+x0)*channels,o11=(y1*width+x1)*channels
    if(contain){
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
    return [
      mix(mix(data[o00],data[o10],tx),mix(data[o01],data[o11],tx),ty),
      mix(mix(data[o00+1],data[o10+1],tx),mix(data[o01+1],data[o11+1],tx),ty),
      mix(mix(data[o00+2],data[o10+2],tx),mix(data[o01+2],data[o11+2],tx),ty),
      mix(mix(data[o00+3],data[o10+3],tx),mix(data[o01+3],data[o11+3],tx),ty)
    ]
  }
  return {data,width,height,sample}
}

// Sample strictly inside the opaque central photographic leaf lamina of
// salal/patina/flush/notch where the real midrib runs vertically at u = 0.50
// and crisp branching secondary + tertiary reticulate veins fan outward.
function sampleLeafCuticle(photo,along,across,vShift=0){
  const su=clamp(.50+across*.24,.26,.74)
  const sv=clamp(.80-along*.60+vShift,.18,.84)
  return photo.sample(su,sv,false)
}

// Sample real fern epidermis micro-detail from swordpair.png's left frond
function sampleFernGrain(sword,u,v){
  const su=.24+clamp(u,0,1)*.13
  const sv=.32+clamp(v,0,1)*.34
  const [r,g,b,a]=sword.sample(su,sv,false)
  return a>200?[r,g,b,1]:[0,0,0,0]
}

// Edge-bleed rectangular RGBA buffer (w x h) so alpha edges stay halo-free in mipmaps
function bleedRect(buf,w,h,iters=10){
  let cur=Buffer.from(buf)
  let nxt=Buffer.alloc(buf.length)
  for(let it=0;it<iters;it++){
    cur.copy(nxt)
    for(let y=0;y<h;y++){
      for(let x=0;x<w;x++){
        const o=(y*w+x)*4
        if(cur[o+3]>4)continue
        let sr=0,sg=0,sb=0,cnt=0
        for(let dy=-1;dy<=1;dy++){
          const ny=y+dy
          if(ny<0||ny>=h)continue
          for(let dx=-1;dx<=1;dx++){
            const nx=x+dx
            if(nx<0||nx>=w||(dx===0&&dy===0))continue
            const no=(ny*w+nx)*4
            if(cur[no+3]>24){sr+=cur[no];sg+=cur[no+1];sb+=cur[no+2];cnt++}
          }
        }
        if(cnt>0){
          nxt[o]=byte(sr/cnt);nxt[o+1]=byte(sg/cnt);nxt[o+2]=byte(sb/cnt)
        }
      }
    }
    const tmp=cur;cur=nxt;nxt=tmp
  }
  // Restore original alpha strictly
  for(let i=3;i<buf.length;i+=4)cur[i]=buf[i]
  return cur
}

// ============================================================================
// 1. Dedicated 512x512 POT MIT Photographic Cutout Atlas (deerfern.cutout.png)
//    Full 512px vertical columns = 2x vertical texel density & 1:1 square texels!
// ============================================================================

// Render one 2x supersampled (280x1024 -> Lanczos3 140x512) glossy evergreen
// ladder-pinnate (pectinate) sterile frond blade strictly from MIT photo scans.
async function renderSterileColumn(photos,outW,outH,cfg){
  const W=outW*2,H=outH*2
  const aspect=H/W // ~3.66 — work in physical (xPhys, yPhys) where x in [-0.5, 0.5], y in [0, aspect]
  const buf=Buffer.alloc(W*H*4)
  const r=random('deerfern-sterile-col',cfg.seed)
  const {salal,patina,flush,notch,swordpair,bark}=photos
  const primaryLeaf=cfg.primaryLeaf==='patina'?patina:salal
  const accentLeaf=cfg.accentLeaf==='notch'?notch:flush

  const pairs=cfg.pairs
  const baseV=.982,tipV=.014
  const vSpan=baseV-tipV
  const pinnae=[]

  // Build 26-29 pairs of closely ranked oblong-linear, gently falcate sterile
  // pinnae tapering briskly down to tiny rounded bead-like basal auricles near
  // the crown and gracefully up to an acute apex.
  for(const side of [-1,1]){
    for(let i=0;i<pairs;i++){
      const uRaw=(i+.5)/pairs
      const stag=side>0?(.004+.007*uRaw):0
      const tb=clamp(uRaw+stag+r(-.004,.004),.008,.976)
      const vy=baseV-tb*vSpan
      const yPhys=(1-vy)*aspect

      // Classic Struthiopteris spicant oblanceolate-lanceolate sterile silhouette:
      // Brisk basal taper down to tiny rounded bead-like basal auricles (tb < 0.28),
      // widest just above middle (tb ~ 0.58), clean taper to acute terminal tip.
      let env
      if(tb<.09){
        // Tiny rounded stubby basal auricles!
        const k=tb/.09
        env=mix(.11,.24,k)
      }else if(tb<.30){
        const k=(tb-.09)/.21
        env=mix(.24,.82,Math.pow(k,.84))
      }else if(tb<.64){
        const k=(tb-.30)/.34
        env=.82+.18*Math.sin(k*Math.PI*.84)
      }else{
        const k=(tb-.64)/.36
        env=Math.pow(Math.max(0,1-k),.86)
      }
      env=clamp(env*r(.94,1.05),0,1)
      const len=cfg.maxHalfW*env
      if(len<.028)continue

      // Physical vertical pitch per pinna in x-width units
      const pitchPhys=(vSpan*aspect)/pairs
      // Closely ranked oblong ladder pinnae (leaving crisp 2-3px clean dark slits
      // between adjacent pinnae, broadly adnate at their base along the rachis)
      const halfThick=pitchPhys*(tb<.12?.40:tb>.82?.42:.415)*r(.95,1.04)
      // Gentle natural upward sweep (only ~6-24 deg, true pectinate ladder habit!)
      const baseTilt=mix(.05,.38,Math.pow(tb,1.25))+r(-.025,.025)
      const curve=mix(.05,.12,tb)*r(.88,1.14)
      const tipRound=tb<.18?.78:mix(.58,.40,tb) // rounded-blunt to subacute tips!
      const leafPick=r()<.36?1:0
      const vOff=r(-.08,.08)
      const bronze=cfg.patinaAmt*clamp((tb>.70||tb<.18?.55:.24)*r(.4,1.3),0,1)
      const nick=cfg.nicks&&r()<.10&&tb>.24&&tb<.78?r(.35,.72):0

      pinnae.push({
        side,tb,yPhys,len,halfThick,baseTilt,curve,tipRound,
        leafPick,vOff,bronze,nick,seed:i*19+(side>0?5:0)+cfg.seed
      })
    }
  }

  for(let py=0;py<H;py++){
    const v=(py+.5)/H
    if(v<tipV||v>baseV+.012)continue
    const tBlade=clamp((baseV-v)/vSpan,0,1)
    const yPhys=(1-v)*aspect
    const midX=.50+cfg.spineSway*Math.sin(tBlade*Math.PI*1.3+cfg.seed*.3)
    const rachisHW=mix(.026,.008,Math.pow(tBlade,.76))*clamp(1-ramp(.95,1.0,tBlade)*.65,.35,1)

    for(let px=0;px<W;px++){
      const u=(px+.5)/W
      const dxMid=u-midX
      const absMid=Math.abs(dxMid)
      const side=dxMid>=0?1:-1

      let bestDist=1e9,bestP=null,bestAlong=0,bestAcross=0
      for(let k=0;k<pinnae.length;k++){
        const p=pinnae[k]
        if(p.side!==side)continue
        if(Math.abs(yPhys-p.yPhys)>p.halfThick*2.8+p.len*.52)continue

        const lx=dxMid*side
        const ly=yPhys-p.yPhys
        if(lx<-rachisHW*.5||lx>p.len*1.12)continue

        const ct=Math.cos(p.baseTilt),st=Math.sin(p.baseTilt)
        const alongRaw=lx*ct+ly*st
        const acrossRaw=-lx*st+ly*ct
        const sNorm=clamp(alongRaw/Math.max(1e-4,p.len),0,1)
        const archY=p.curve*p.len*sNorm*sNorm
        const across=acrossRaw-archY

        // Broadly adnate base fusing smoothly into rachis wing, parallel-sided
        // oblong pinna, rounded-blunt to subacute tip
        const baseFlare=1+.38*Math.exp(-Math.pow(sNorm/.14,2))
        const tipCap=sNorm>.70
          ?Math.pow(clamp(1-Math.pow((sNorm-.70)/.30,1.72)),p.tipRound)
          :1.0
        const marginWave=1+.026*(noise(sNorm*14+p.seed,across>0?2.1:6.4,503)-.5)
        let hw=p.halfThick*baseFlare*tipCap*marginWave

        if(p.nick>0&&Math.abs(sNorm-p.nick)<.11&&across>0){
          const dn=1-Math.abs(sNorm-p.nick)/.11
          hw*=1-.28*dn*dn
        }

        const endD=alongRaw<0?-alongRaw:(alongRaw>p.len?alongRaw-p.len:0)
        const latD=Math.abs(across)-hw
        const sd=endD>0?Math.hypot(endD,Math.max(0,latD)):latD
        if(sd<bestDist){
          bestDist=sd
          bestP=p
          bestAlong=sNorm
          bestAcross=clamp(across/Math.max(1e-4,hw),-1,1)
        }
      }

      // Fused terminal apex pinna tapering cleanly to a crisp acute fern tip
      let apexDist=1e9,apexAlong=0,apexAcross=0
      if(tBlade>.90&&v>=tipV){
        const at=clamp((tBlade-.90)/.10,0,1)
        const aw=mix(cfg.maxHalfW*.26,.003,Math.pow(at,.86))
        const sd=absMid-aw
        if(sd<apexDist){
          apexDist=sd;apexAlong=at;apexAcross=clamp(dxMid/Math.max(1e-4,aw),-1,1)
        }
      }

      const wingHW=tBlade>.95?mix(rachisHW*1.5,.003,(tBlade-.95)/.05):rachisHW*(tBlade<.06?1.08:1.58)
      const wingDist=absMid-wingHW
      const mergedDist=Math.min(bestDist,apexDist,wingDist)
      if(mergedDist>1.6/W)continue

      const alpha=byte(clamp((1.0/W-mergedDist)/(2.0/W))*255)
      if(alpha<4)continue

      let cr,cg,cb
      const onRachis=absMid<rachisHW*1.10
      if(onRachis&&bestDist>rachisHW*.24){
        const [lr,lg,lb]=salal.sample(.50+.015*(dxMid/rachisHW),clamp(.86-tBlade*.62,.20,.90),false)
        const [br,bg,bb]=bark.sample(u*2.8,v*2.8,true)
        const baseDark=1-ramp(.02,.18,tBlade)
        const groove=.84+.22*Math.pow(absMid/Math.max(1e-4,rachisHW),1.3)
        cr=mix(lr*.78,br*.46,baseDark*.85)*groove
        cg=mix(lg*.88,bg*.34,baseDark*.85)*groove
        cb=mix(lb*.66,bb*.26,baseDark*.85)*groove
      }else{
        const useApex=apexDist<bestDist&&apexDist<=wingDist
        const along=useApex?apexAlong:(bestP?bestAlong:tBlade)
        const across=useApex?apexAcross:(bestP?bestAcross:clamp(dxMid/wingHW,-1,1))
        const leafSrc=bestP?.leafPick===1?accentLeaf:primaryLeaf
        const [lr,lg,lb]=sampleLeafCuticle(leafSrc,along,across,bestP?.vOff??0)

        const [sr,sg,sb,sa]=sampleFernGrain(swordpair,along,across*.5+.5)
        const r0=sa>.5?mix(lr,sr,.20):lr
        const g0=sa>.5?mix(lg,sg,.20):lg
        const b0=sa>.5?mix(lb,sb,.20):lb

        // Luminous glossy deep evergreen forest-green Struthiopteris spicant:
        // Preserves crisp photographed reticulate venation & cuticle grain
        // matching gold-salal.png without crushing shadows!
        const lum=r0*.30+g0*.58+b0*.12
        const dev=(lum-102)*cfg.contrast
        cr=Math.max(18,r0*cfg.grade[0]+dev*.42)
        cg=Math.max(36,g0*cfg.grade[1]+dev*.68)
        cb=Math.max(14,b0*cfg.grade[2]+dev*.30)

        // Impressed glossy pale-olive pinna central costa
        const costa=Math.exp(-Math.pow(across/.16,2))*ramp(1,.84,along)
        cr=mix(cr,cr*1.14+14,costa*.36)
        cg=mix(cg,cg*1.15+20,costa*.36)
        cb=mix(cb,cb*1.08+9,costa*.36)

        // Subtle convex leathery lamina sheen & rachis-sinus AO
        const camberSheen=1+.10*Math.cos(across*Math.PI*.84)-.08*Math.pow(Math.abs(across),2.2)
        const rachisAO=.85+.15*ramp(0,.16,along)
        const shade=camberSheen*rachisAO
        cr*=shade;cg*=shade;cb*=shade

        if(bestP&&bestP.bronze>0){
          const tipW=ramp(.60,.98,along)*bestP.bronze
          const fleck=ramp(.66,.84,fbm(u*22,v*60,bestP.seed,3))*bestP.bronze
          const wAmt=clamp(tipW*.52+fleck*.42,0,.52)
          cr=mix(cr,124,wAmt);cg=mix(cg,84,wAmt);cb=mix(cb,42,wAmt)
        }

        if(r0>g0*1.08){
          const spot=clamp((r0-g0)/26,0,1)*.62
          cr=mix(cr,r0*.95,spot);cg=mix(cg,g0*.84,spot);cb=mix(cb,b0*.74,spot)
        }
      }

      const o=(py*W+px)*4
      buf[o]=byte(cr)
      buf[o+1]=byte(cg)
      buf[o+2]=byte(cb)
      buf[o+3]=alpha
    }
  }

  const bled=bleedRect(buf,W,H,10)
  return sharp(bled,{raw:{width:W,height:H,channels:4}})
    .resize(outW,outH,{kernel:'lanczos3'})
    .raw()
    .toBuffer()
}

// Render one 2x supersampled (152x1024 -> Lanczos3 76x512) dedicated tall
// narrow skeletal spore-bearing fertile frond column strictly from MIT scans.
// Widely spaced comb-like curved narrow linear pinnae emerging at ~55-75 deg
// from the dark chestnut-black rachis with dark olive-mahogany central ridges
// flanked by rich velvety rust-cinnamon spore-bearing sori!
async function renderFertileColumn(photos,outW,outH,cfg){
  const W=outW*2,H=outH*2
  const aspect=H/W // ~6.7 — true tall narrow skeletal fertile proportion!
  const buf=Buffer.alloc(W*H*4)
  const r=random('deerfern-fertile-col',cfg.seed)
  const {bark,patina,moss,salal,swordpair}=photos

  const pairs=cfg.pairs
  const baseV=.982,tipV=.014
  const vSpan=baseV-tipV
  const pinnae=[]

  for(const side of [-1,1]){
    for(let i=0;i<pairs;i++){
      const uRaw=(i+.45)/pairs
      const stag=side>0?.010:0
      const tb=clamp(uRaw+stag+r(-.005,.005),.012,.974)
      const vy=baseV-tb*vSpan
      const yPhys=(1-vy)*aspect

      // Narrow skeletal spindle silhouette with tiny distant basal pinnae stubs
      let env
      if(tb<.20){
        env=mix(.20,.84,Math.pow(tb/.20,.82))
      }else if(tb<.62){
        env=.84+.16*Math.sin(((tb-.20)/.42)*Math.PI*.84)
      }else{
        env=Math.pow(Math.max(0,1-(tb-.62)/.38),.85)
      }
      env=clamp(env*r(.92,1.07),0,1)
      const len=cfg.maxHalfW*env
      if(len<.065)continue

      // Widely spaced narrow skeletal comb pinnae (~24-30% of vertical slot pitch ->
      // crisp ~70-76% open sky gaps between consecutive narrow fertile pinnae!).
      const pitchPhys=(vSpan*aspect)/pairs
      const halfThick=pitchPhys*mix(.155,.130,tb)*r(.92,1.08)
      // Authentic Struthiopteris spicant fertile pinna posture:
      // Broadly spreading (~12-30 deg upward tilt, NOT steep 55 deg broom needles!)
      // curving gently upward like delicate skeletal fishbone ribs!
      const baseTilt=mix(.14,.44,Math.pow(tb,1.18))+r(-.03,.03)
      const curve=mix(.14,.26,tb)*r(.88,1.14)

      pinnae.push({
        side,tb,yPhys,len,halfThick,baseTilt,curve,
        soriHeavy:cfg.soriHeavy*r(.88,1.12),
        seed:i*31+(side>0?11:0)+cfg.seed
      })
    }
  }

  for(let py=0;py<H;py++){
    const v=(py+.5)/H
    if(v<tipV||v>baseV+.012)continue
    const tBlade=clamp((baseV-v)/vSpan,0,1)
    const yPhys=(1-v)*aspect
    const midX=.50+cfg.spineSway*Math.sin(tBlade*Math.PI*1.2+cfg.seed*.4)
    // Glossy dark chestnut-black central rachis spine tapering smoothly into acute spore tip
    const rachisHW=mix(.064,.024,Math.pow(tBlade,.70))*mix(1,.32,ramp(.93,1.0,tBlade))

    for(let px=0;px<W;px++){
      const u=(px+.5)/W
      const dxMid=u-midX
      const absMid=Math.abs(dxMid)
      const side=dxMid>=0?1:-1

      let bestDist=1e9,bestP=null,bestAlong=0,bestAcross=0
      for(let k=0;k<pinnae.length;k++){
        const p=pinnae[k]
        if(p.side!==side)continue
        if(Math.abs(yPhys-p.yPhys)>p.halfThick*3.6+p.len*.68)continue

        const lx=dxMid*side
        const ly=yPhys-p.yPhys
        if(lx<-rachisHW*.4||lx>p.len*1.12)continue

        const ct=Math.cos(p.baseTilt),st=Math.sin(p.baseTilt)
        const alongRaw=lx*ct+ly*st
        const acrossRaw=-lx*st+ly*ct
        const sNorm=clamp(alongRaw/Math.max(1e-4,p.len),0,1)
        const archY=p.curve*p.len*sNorm*sNorm
        const across=acrossRaw-archY

        // Firm decurrent basal attachment onto the dark chestnut-black rachis
        // (botanically accurate AND guarantees 0 detached silhouette islands!)
        const baseFlare=1+.62*Math.exp(-Math.pow(sNorm/.18,2))
        const tipCap=sNorm>.74?Math.pow(clamp(1-(sNorm-.74)/.26),.52):1.0
        const hw=p.halfThick*baseFlare*tipCap

        const endD=alongRaw<0?-alongRaw:(alongRaw>p.len?alongRaw-p.len:0)
        const latD=Math.abs(across)-hw
        const sd=endD>0?Math.hypot(endD,Math.max(0,latD)):latD
        if(sd<bestDist){
          bestDist=sd
          bestP=p
          bestAlong=sNorm
          bestAcross=clamp(across/Math.max(1e-4,hw),-1,1)
        }
      }

      // Continuous acute spore-bearing apex tine tapering smoothly to tipV
      let apexDist=1e9,apexAlong=0,apexAcross=0
      if(tBlade>.88&&v>=tipV){
        const at=clamp((tBlade-.88)/.12,0,1)
        const aw=mix(rachisHW*2.4,.008,Math.pow(at,.78))
        const sd=absMid-aw
        if(sd<apexDist){
          apexDist=sd;apexAlong=at;apexAcross=clamp(dxMid/Math.max(1e-4,aw),-1,1)
        }
      }

      const rachisDist=tBlade>.94?1e9:absMid-rachisHW
      const mergedDist=Math.min(bestDist,apexDist,rachisDist)
      if(mergedDist>1.6/W)continue

      const alpha=byte(clamp((1.0/W-mergedDist)/(2.0/W))*255)
      if(alpha<4)continue

      let cr,cg,cb
      if(rachisDist<=bestDist*.45&&absMid<rachisHW*1.12){
        // Glossy dark chestnut-black / deep mahogany wiry fertile rachis from bark + patina
        const [br,bg,bb]=bark.sample(u*3.6+cfg.seed*.1,v*3.6,true)
        const [pr,pg,pb]=patina.sample(.50+.05*(dxMid/rachisHW),clamp(.84-tBlade*.58,.24,.86),false)
        const lum=(br*.3+bg*.58+bb*.12)/255
        const cyl=.68+.46*Math.sqrt(clamp(1-Math.pow(absMid/Math.max(1e-4,rachisHW),2)))
        const spec=Math.pow(clamp(1-Math.abs(dxMid/rachisHW-.22)*2.5),3)*32
        cr=(mix(34,86,lum)*.80+pr*.12)*cyl+spec
        cg=(mix(18,46,lum)*.78+pg*.09)*cyl+spec*.68
        cb=(mix(14,34,lum)*.76+pb*.07)*cyl+spec*.50
      }else{
        // Dedicated photographic fertile pinna anatomy:
        // Deep glossy dark olive-green / bronze central ridge flanked by rich
        // velvety rust-cinnamon / burnt-sienna sporangial sori!
        const along=bestP?bestAlong:apexAlong
        const across=bestP?bestAcross:apexAcross
        const [br,bg,bb]=bark.sample(u*4.2+along*1.6,v*8.2+across*.4,true)
        const [mr,mg,mb]=moss.sample(u*5.4,v*10.4,true)
        const [pr,pg,pb]=sampleLeafCuticle(patina,along,across*.65,0)
        const [lr,lg,lb]=sampleLeafCuticle(salal,along,across*.65,0)
        const [sr,sg,sb,sa]=sampleFernGrain(swordpair,along,across*.5+.5)

        const gran=(br*.32+bg*.52+bb*.16)/255
        const mGran=(mr*.3+mg*.58+mb*.12)/255
        const sporeGrain=.76+.52*clamp(gran*.65+mGran*.35,0,1)

        // Natural velvety rust-cinnamon / mahogany-sienna sporangial sori
        // mottled organically along each narrow dark-olive fertile pinna!
        const soriNoise=fbm(u*28,v*76,bestP?.seed??cfg.seed,3)
        const soriBand=clamp(
          ramp(.10,.66,Math.abs(across)+.22*(soriNoise-.5))*(bestP?.soriHeavy??cfg.soriHeavy)
          +cfg.soriBase
          +.24*(soriNoise-.45),
          0,1
        )

        const kR=mix(mix(pr,lr,.45),sa>.5?sr:pr,.22)*.56
        const kG=mix(mix(pg,lg,.45),sa>.5?sg:pg,.22)*.70
        const kB=mix(mix(pb,lb,.45),sa>.5?sb:pb,.22)*.44

        // Earthy roasted cinnamon-mahogany sori (photorealistic sporangia, never neon orange!)
        const sR=mix(108,162,clamp(gran*1.20,0,1))*sporeGrain
        const sG=mix(48,78,clamp(gran*1.12,0,1))*sporeGrain
        const sB=mix(22,38,clamp(gran*1.08,0,1))*sporeGrain

        cr=mix(kR,sR,soriBand)
        cg=mix(kG,sG,soriBand)
        cb=mix(kB,sB,soriBand)

        // Fine dark chestnut-olive central pinna midrib
        const vein=Math.exp(-Math.pow(across/.18,2))*.46
        cr=mix(cr,40,vein);cg=mix(cg,32,vein);cb=mix(cb,20,vein)
      }

      const o=(py*W+px)*4
      buf[o]=byte(cr)
      buf[o+1]=byte(cg)
      buf[o+2]=byte(cb)
      buf[o+3]=alpha
    }
  }

  const bled=bleedRect(buf,W,H,10)
  return sharp(bled,{raw:{width:W,height:H,channels:4}})
    .resize(outW,outH,{kernel:'lanczos3'})
    .raw()
    .toBuffer()
}

// Paint Col 4 opaque photographic 3D stem/rachis/caudex strips (x: 440..511, y: 0..511):
// - x: 440..455 (16x512): Sterile 3D lower stipe (dark mahogany scaly) -> grooved forest-green rachis
// - x: 456..471 (16x512): Fertile 3D wiry glossy chestnut-black / dark mahogany stipe & rachis
// - x: 472..479 ( 8x512): 1-wind-block isolation buffer between moving rachises & pinned caudex
// - x: 480..511 (32x512): High-detail gnarled scaly rhizome caudex & papery cinnamon-umber chaff
function paintOrganColumns(out,W,H,photos){
  const {bark,patina,salal,moss}=photos

  for(let py=0;py<H;py++){
    const t=1-(py+.5)/H // 0 = base (v=1.0), 1 = tip (v=0.0)
    for(let px=440;px<512;px++){
      let cr=48,cg=34,cb=24

      if(px<456){
        // Strip A: Sterile 3D lower stipe -> grooved glossy green rachis
        const su=(px-440+.5)/16
        const [br,bg,bb]=bark.sample(su*1.8,t*3.2,true)
        const [lr,lg,lb]=salal.sample(.46+su*.08,clamp(.84-t*.56,.24,.86),false)
        const greenMix=ramp(.10,.28,t)
        const groove=.84+.24*Math.sin(su*Math.PI)
        const bLum=(br*.3+bg*.58+bb*.12)/255
        const sR=mix(44,102,bLum),sG=mix(26,64,bLum),sB=mix(18,42,bLum)
        cr=mix(sR,lr*.76,greenMix)*groove
        cg=mix(sG,lg*.90,greenMix)*groove
        cb=mix(sB,lb*.64,greenMix)*groove
      }else if(px<472){
        // Strip B: Fertile 3D wiry glossy chestnut-black / dark mahogany stipe & rachis
        const su=(px-456+.5)/16
        const [br,bg,bb]=bark.sample(su*2.0+.3,t*4.0,true)
        const [pr,pg,pb]=patina.sample(.48+su*.06,clamp(.82-t*.52,.25,.85),false)
        const lum=(br*.3+bg*.58+bb*.12)/255
        const sheen=.76+.38*Math.sin(su*Math.PI)
        cr=(mix(32,84,lum)*.86+pr*.10)*sheen
        cg=(mix(16,44,lum)*.84+pg*.08)*sheen
        cb=(mix(12,32,lum)*.82+pb*.06)*sheen
      }else if(px<480){
        // Isolation buffer (clean dark umber)
        cr=38;cg=26;cb=18
      }else{
        // Strip C (32x512): Tactile photographic gnarled dark scaly rhizome caudex
        // (bottom half t in [0..0.52]) & papery cinnamon-umber chaff ramenta (top half t in [0.52..1.0])
        const su=(px-480+.5)/32
        const [br,bg,bb]=bark.sample(su*2.4+.12,t*4.8+.15,true)
        const [mr,mg,mb]=moss.sample(su*2.2,t*4.2,true)
        const lum=(br*.3+bg*.58+bb*.12)/255
        const hiCon=clamp((lum-.42)*1.55+.48,0,1) // tactile high-contrast photographic fibers & scales!
        const isChaff=ramp(.48,.58,t)
        // Dark fibrous woodland caudex with occasional damp moss specks
        const cR=mix(30,96,hiCon),cG=mix(20,62,hiCon),cB=mix(14,40,hiCon)
        // Warm papery chestnut-cinnamon chaff scales (ramenta) with dark center mid-stripe
        const chaffStripe=Math.exp(-Math.pow((su-.50)/.20,2))
        const rR=mix(mix(88,162,hiCon),52,chaffStripe*.48)
        const rG=mix(mix(52,98,hiCon),30,chaffStripe*.48)
        const rB=mix(mix(28,54,hiCon),18,chaffStripe*.48)
        const dampMoss=ramp(.64,.86,fbm(su*9,t*24,911,2))*(1-isChaff)*.34
        cr=mix(mix(cR,rR,isChaff),mr*.58,dampMoss)
        cg=mix(mix(cG,rG,isChaff),mg*.68,dampMoss)
        cb=mix(mix(cB,rB,isChaff),mb*.44,dampMoss)
      }

      const o=(py*W+px)*4
      out[o]=byte(cr)
      out[o+1]=byte(cg)
      out[o+2]=byte(cb)
      out[o+3]=255
    }
  }
}

async function compileDeerfernAtlas(dir){
  const W=512,H=512
  const out=Buffer.alloc(W*H*4)

  const [swordpair,salal,patina,flush,notch,bark,moss]=await Promise.all([
    loadMitPhoto('swordpair',1024,{contain:true}),
    loadMitPhoto('salal',512,{contain:true}),
    loadMitPhoto('patina',512,{contain:true}),
    loadMitPhoto('flush',512,{contain:true}),
    loadMitPhoto('notch',512,{contain:true}),
    loadMitPhoto('bark',512,{contain:false}),
    loadMitPhoto('moss',512,{contain:false})
  ])
  const photos={swordpair,salal,patina,flush,notch,bark,moss}

  const [col0,col1,col2,col3]=await Promise.all([
    // Col 0 (140x512): Mature glossy deep forest-green pectinate sterile blade
    renderSterileColumn(photos,140,H,{
      seed:101,pairs:28,maxHalfW:.468,spineSway:.014,
      primaryLeaf:'salal',accentLeaf:'flush',
      grade:[.70,.90,.60],contrast:.92,patinaAmt:.10,nicks:false
    }),
    // Col 1 (140x512): Weathered winter-patina / asymmetric evergreen sterile blade
    renderSterileColumn(photos,140,H,{
      seed:217,pairs:26,maxHalfW:.458,spineSway:-.016,
      primaryLeaf:'patina',accentLeaf:'notch',
      grade:[.78,.90,.58],contrast:.88,patinaAmt:.42,nicks:true
    }),
    // Col 2 (76x512): Primary tall narrow skeletal spore-bearing fertile blade
    renderFertileColumn(photos,76,H,{
      seed:331,pairs:23,maxHalfW:.456,spineSway:.012,
      soriHeavy:.94,soriBase:.22
    }),
    // Col 3 (68x512): Mature dehiscing sori-rich fertile blade variant
    renderFertileColumn(photos,68,H,{
      seed:449,pairs:21,maxHalfW:.448,spineSway:-.014,
      soriHeavy:1.08,soriBase:.46
    })
  ])

  const blit=(src,sw,sh,ox,oy)=>{
    for(let y=0;y<sh;y++){
      src.copy(out,((oy+y)*W+ox)*4,y*sw*4,(y+1)*sw*4)
    }
  }
  blit(col0,140,H,0,0)
  blit(col1,140,H,144,0)
  blit(col2,76,H,288,0)
  blit(col3,68,H,368,0)
  paintOrganColumns(out,W,H,photos)

  await rawImage(out,W,4).png().toFile(join(dir,'deerfern.cutout.png'))
  return {file:'deerfern.cutout.png',width:W,height:H}
}

export const atlasGroups={
  'deerfern-leaves':{
    file:'deerfern.cutout.png',
    width:512,height:512,
    rgba8Mips:1398101,
    blockMips:349525,
    cutout:true,
    windGrid:1,
    priority:3.65,
    material:'deerfern',
    rough:.56,
    sources:['swordpair','salal','patina','flush','notch','bark','moss'],
    compile:compileDeerfernAtlas
  }
}

export const spec={
  id:'deerfern',label:'Deer fern',scientific:'Struthiopteris spicant',biome:'temperate',
  archetype:'fern',layer:'ground',variants:[0,1,2],
  atlas:['deerfern-leaves'],foliageMat:'deerfern',leafSlot:0,
  ranges:[3.8,9.8,22],pitch:.84,crownRadius:.25,stemRadius:.018,soilDepth:.14,
  niche:{dy:[.32,26],slope:[.12,1.08],moisture:[.46,1],sun:[0,.58],shade:[.34,1],trail:.28,affinity:'shaded-bank'},
  wind:{stem:.32,branch:.50,flutter:.60,gust:.55,touchRadius:.28},
  transmission:[.20,.42,.66,.18],roughness:{foliage:.56},
  forms:[
    // v0: Mature shaded-bank dimorphic clump (19 sterile rosette fronds + 5 tall erect fertile spikes)
    {fronds:19,height:.46,width:.126,curl:.86,lift:.52,dimorphic:true,fertile:5,fertileScale:1.42,fertileWidth:.068},
    // v1: Lush broad mature clump (22 sterile rosette fronds + 7 tall erect fertile spikes)
    {fronds:22,height:.54,width:.136,curl:.90,lift:.48,dimorphic:true,fertile:7,fertileScale:1.38,fertileWidth:.072},
    // v2: Compact younger bank clump (14 sterile rosette fronds + 3 tall erect fertile spikes)
    {fronds:14,height:.36,width:.110,curl:.76,lift:.58,dimorphic:true,fertile:3,fertileScale:1.48,fertileWidth:.062}
  ],
  estMeshKiB:350
}

// ============================================================================
// 2. Deer-Fern-Specific 3D Botanical Geometry Helpers
// ============================================================================

// Full-height UV columns inside 512x512 deerfern.cutout.png (windGrid: 1 ->
// v runs 0.99 base -> 0.01 tip so blades & 3D rachises sway in perfect lockstep!)
const STERILE_UVS=[
  [2/512, 4/512, 138/512, 508/512],   // Col 0: mature glossy deep evergreen
  [146/512, 4/512, 282/512, 508/512]  // Col 1: winter-patina / asymmetric evergreen
]
const FERTILE_UVS=[
  [290/512, 4/512, 362/512, 508/512], // Col 2: primary tall narrow skeletal fertile spike
  [370/512, 4/512, 434/512, 508/512]  // Col 3: mature dehiscing cinnamon-sori spike
]
const STERILE_RACHIS_UV=[442/512, 6/512, 454/512, 506/512]
const FERTILE_RACHIS_UV=[458/512, 6/512, 470/512, 506/512]
const CAUDEX_UV=[483/512, 260/512, 509/512, 506/512]
const CHAFF_UV=[483/512, 8/512, 509/512, 246/512]

function emitOrganicTube(surf,path,radii,sides,uvRect,{
  colorFn=()=>[1,1,1],
  windFn=()=>still,
  fluteFn=null,
  pointed=false
}={}){
  const [u0,v0,u1,v1]=uvRect
  const segs=path.length-1
  let axis=null,prevTan=null

  for(let i=0;i<=segs;i++){
    const p=path[i],t=i/segs
    const before=Math.max(0,i-1),after=Math.min(segs,i+1)
    const tang=path[after].clone().sub(path[before])
    const len=Math.max(1e-5,tang.length())
    const slope=(radii[before]-radii[after])/len
    tang.normalize()

    if(!axis)axis=Math.abs(tang.y)>.92?point(1,0,0):UP.clone()
    else{
      const cross=point().crossVectors(prevTan,tang)
      const sinA=cross.length()
      if(sinA>1e-6)axis.applyAxisAngle(cross.divideScalar(sinA),Math.atan2(sinA,clamp(prevTan.dot(tang),-1,1)))
    }
    axis.addScaledVector(tang,-axis.dot(tang)).normalize()
    prevTan=tang.clone()
    const other=point().crossVectors(tang,axis)

    const col=colorFn(t,p,i)
    const w=windFn(t,p,i)
    const vCoord=mix(v1,v0,t)

    if(pointed&&i===segs){
      const prev=surf.count-sides-1
      const tip=surf.vertex(p,tang,mix(u0,u1,.5),v0,col,w)
      for(let k=0;k<sides;k++)surf.i.push(prev+k,prev+k+1,tip)
      continue
    }

    for(let k=0;k<=sides;k++){
      const a=(k%sides)/sides*TAU
      const dir=axis.clone().multiplyScalar(Math.cos(a)).addScaledVector(other,Math.sin(a))
      const fl=fluteFn?fluteFn(t,a,i):1
      const q=plus(p,dir,radii[i]*fl)
      const n=plus(dir,tang,slope).normalize()
      const sh=.88+.14*Math.max(0,n.y)
      surf.vertex(q,n,mix(u0,u1,k/sides),vCoord,scale(col,sh),w)
      if(i&&k){
        const b=surf.count-1
        surf.quad(b-sides-2,b-sides-1,b,b-1)
      }
    }
  }
}

function recomputeSmoothNormals(surf,vStart,vEnd,iStart,iEnd){
  const nVerts=vEnd-vStart
  const acc=new Float32Array(nVerts*3)
  const ab=point(),ac=point(),fn=point()
  for(let t=iStart;t<iEnd;t+=3){
    const ia=surf.i[t],ib=surf.i[t+1],ic=surf.i[t+2]
    const ax=surf.p[3*ia],ay=surf.p[3*ia+1],az=surf.p[3*ia+2]
    ab.set(surf.p[3*ib]-ax,surf.p[3*ib+1]-ay,surf.p[3*ib+2]-az)
    ac.set(surf.p[3*ic]-ax,surf.p[3*ic+1]-ay,surf.p[3*ic+2]-az)
    fn.crossVectors(ab,ac)
    for(const idx of [ia,ib,ic]){
      if(idx<vStart||idx>=vEnd)continue
      const k=(idx-vStart)*3
      acc[k]+=fn.x;acc[k+1]+=fn.y;acc[k+2]+=fn.z
    }
  }
  for(let v=vStart;v<vEnd;v++){
    const k=(v-vStart)*3
    const len=Math.hypot(acc[k],acc[k+1],acc[k+2])
    if(len>1e-8){
      surf.n[3*v]=acc[k]/len
      surf.n[3*v+1]=acc[k+1]/len
      surf.n[3*v+2]=acc[k+2]/len
    }
  }
}

// Low, half-buried gnarled scaly basal rhizome caudex + anchoring root toes +
// tightly clasping layered 3D papery chestnut-umber chaff scales (ramenta) +
// tiny coiled emerging fiddlehead croziers.
function emitScalyRhizomeCrown(surf,rScale,lod,r){
  // 1. Low, broad, organically gnarled dark scaly caudex mound nestled at y = 0
  const rings=lod===0?5:lod===1?3:2
  const sides=lod===0?10:lod===1?6:5
  const cPath=[],cRad=[]
  const seedOff=r(0,10)
  for(let i=0;i<=rings;i++){
    const t=i/rings
    const y=mix(-.038*rScale,.022*rScale,t)
    const rad=rScale*(i===0?.044:i===rings?.014:mix(.056,.032,Math.pow(t,.90)))
    cPath.push(point(r(-.003,.003)*t,y,r(-.003,.003)*t))
    cRad.push(rad)
  }
  emitOrganicTube(surf,cPath,cRad,sides,CAUDEX_UV,{
    pointed:true,
    fluteFn:(t,a)=>1+.16*Math.sin(a*3+seedOff)+.10*Math.cos(a*5-t*2.4)+.05*Math.sin(a*7+seedOff),
    colorFn:t=>[mix(.84,1.06,t),mix(.82,1.04,t),mix(.80,1.00,t)],
    windFn:()=>still
  })

  // 2. Fibrous anchoring root buttresses / flared rhizome toes hugging steeply into soil
  const rootCount=lod===0?6:lod===1?3:0
  for(let k=0;k<rootCount;k++){
    const az=k*(TAU/rootCount)+r(-.30,.30)
    const ca=Math.cos(az),sa=Math.sin(az)
    const reach=.052*rScale*r(.85,1.12)
    const rPath=[
      point(ca*.024*rScale,.004*rScale,sa*.024*rScale),
      point(ca*reach*.68,-.008*rScale,sa*reach*.68),
      point(ca*reach,-.032*rScale,sa*reach)
    ]
    emitOrganicTube(surf,rPath,[.012*rScale,.0075*rScale,.003*rScale],lod===0?4:3,CAUDEX_UV,{
      pointed:true,
      colorFn:t=>[mix(.96,.74,t),mix(.94,.72,t),mix(.90,.68,t)],
      windFn:()=>still
    })
  }

  // 3. Closely clasping, upward-overlapping 3D papery chestnut-umber ramenta
  //    chaff scales sheathing the caudex & emerging stipe collars (like natural
  //    fern crown bracts, hugging upward rather than poking out like spikes!)
  const scaleCount=lod===0?18:lod===1?8:0
  const [cu0,cv0,cu1,cv1]=CHAFF_UV
  for(let k=0;k<scaleCount;k++){
    const az=k*2.39996+r(-.18,.18)
    const tier=k/Math.max(1,scaleCount-1)
    const ca=Math.cos(az),sa=Math.sin(az)
    const rad=mix(.014,.044,tier)*rScale
    const baseY=mix(.014,-.002,tier)*rScale
    const sLen=mix(.024,.034,r())*rScale
    const sWid=sLen*r(.38,.52)
    // Hugging steep upward pitch (55-82 deg) so scales clasp the emerging stipes!
    const pitch=mix(1.36,.92,tier)+r(-.10,.10)
    const along=point(ca*Math.cos(pitch),Math.sin(pitch),sa*Math.cos(pitch)).normalize()
    const across=point(-sa,0,ca)
    const norm=point().crossVectors(across,along).normalize()
    const base=point(ca*rad,baseY,sa*rad)
    const mid=plus(base,along,sLen*.54).addScaledVector(norm,sLen*.06)
    const tip=plus(base,along,sLen).addScaledVector(norm,-.003*rScale)
    const col=[r(.94,1.10),r(.90,1.06),r(.86,1.00)]

    const v0=surf.count
    const i0=surf.i.length
    surf.vertex(plus(base,across,-sWid*.46),norm,cu0,cv1,scale(col,.78),still)
    surf.vertex(plus(base,across,sWid*.46),norm,cu1,cv1,scale(col,.78),still)
    surf.vertex(plus(mid,across,-sWid*.50),norm,cu0,mix(cv1,cv0,.55),col,still)
    surf.vertex(plus(mid,across,sWid*.50),norm,cu1,mix(cv1,cv0,.55),col,still)
    surf.vertex(tip,norm,mix(cu0,cu1,.5),cv0,scale(col,1.12),still)
    surf.quad(v0,v0+1,v0+3,v0+2)
    surf.i.push(v0+2,v0+3,v0+4)
    recomputeSmoothNormals(surf,v0,surf.count,i0,surf.i.length)
  }

  // 4. Tiny coiled scaly emerging fiddlehead croziers nestled in crown center (LOD 0)
  if(lod===0){
    const croziers=3
    for(let k=0;k<croziers;k++){
      const az=k*(TAU/croziers)+r(-.4,.4)
      const ca=Math.cos(az),sa=Math.sin(az)
      const h=.040*rScale*r(.84,1.14)
      const cPts=[],cRads=[]
      const steps=7
      let px=ca*.010*rScale,py=.004*rScale,pz=sa*.010*rScale
      const ds=(h*1.45)/steps
      for(let j=0;j<=steps;j++){
        const u=j/steps
        const pitch=mix(1.42,-1.12,Math.pow(u,1.65))
        if(j>0){
          px+=ca*Math.cos(pitch)*ds
          py+=Math.sin(pitch)*ds
          pz+=sa*Math.cos(pitch)*ds
        }
        cPts.push(point(px,py,pz))
        cRads.push(mix(.0038,.0016,u)*rScale)
      }
      emitOrganicTube(surf,cPts,cRads,4,CHAFF_UV,{
        pointed:true,
        colorFn:t=>[mix(.94,1.10,t),mix(.90,1.04,t),mix(.82,.94,t)],
        windFn:()=>still
      })
    }
  }
}

function sampleFrondSpine(az,totalLen,pitch0,archCurl,sideSway,rStart,yStart,steps){
  const ca=Math.cos(az),sa=Math.sin(az)
  const side=point(-sa,0,ca)
  const pts=[],tans=[],ups=[]
  let x=ca*rStart,y=yStart,z=sa*rStart
  const ds=totalLen/steps
  for(let j=0;j<=steps;j++){
    const t=j/steps
    const pitch=pitch0-archCurl*Math.pow(t,1.26)
    if(j>0){
      const cp=Math.cos(pitch),sp=Math.sin(pitch)
      x+=ca*cp*ds+side.x*sideSway*ds*t
      y+=sp*ds
      z+=sa*cp*ds+side.z*sideSway*ds*t
    }
    const tang=point(ca*Math.cos(pitch)+side.x*sideSway*t,Math.sin(pitch),sa*Math.cos(pitch)+side.z*sideSway*t).normalize()
    const up=point().crossVectors(side,tang).normalize()
    pts.push(point(x,y,z))
    tans.push(tang)
    ups.push(up)
  }
  return {pts,tans,ups,side}
}

function interpSpine(spine,u){
  const n=spine.pts.length-1
  const f=clamp(u,0,1)*n
  const i=Math.min(n-1,Math.floor(f)),t=f-i
  return {
    p:spine.pts[i].clone().lerp(spine.pts[i+1],t),
    tang:spine.tans[i].clone().lerp(spine.tans[i+1],t).normalize(),
    up:spine.ups[i].clone().lerp(spine.ups[i+1],t).normalize()
  }
}

// ============================================================================
// 3. Custom Dimorphic Deer Fern Generator
// ============================================================================

export function grow(species,variant,lod=0,_env=null,helpers){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const r=random('deerfern-v3',species.id,variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const surf=model.part(species.foliageMat)
  const wProf=species.wind
  const {fronds,height:H,width:W,curl,lift,fertile,fertileScale,fertileWidth}=form

  const rScale=.86+H*.40
  emitScalyRhizomeCrown(surf,rScale,lod,r)

  const sterileCount=lod===0?fronds:lod===1?Math.max(8,Math.round(fronds*.58)):Math.max(5,Math.round(fronds*.36))
  const fertileCount=lod===0?fertile:lod===1?Math.max(2,Math.round(fertile*.70)):Math.max(2,Math.round(fertile*.45))

  // LOD 0 uses cols=4 (5 vertices across sterile width!) for true glossy 3D
  // convex pinna camber + grooved central rachis channel!
  const sRows=lod===0?7:lod===1?4:3
  const sCols=lod===0?4:lod===1?2:1
  const fRows=lod===0?7:lod===1?4:3
  const fCols=lod===0?2:lod===1?2:1

  let heroSterile=null
  let heroFertile=null
  const sterileAzs=[]

  // --------------------------------------------------------------------------
  // A. Low Spreading Outer Evergreen Sterile Rosette (13-22 fronds)
  // --------------------------------------------------------------------------
  const azBase=r(0,TAU)
  for(let k=0;k<sterileCount;k++){
    const ring=k/Math.max(1,sterileCount-1)
    const az=azBase+k*2.399963+r(-.17,.17)
    if(lod===0&&ring<.55)sterileAzs.push(((az%TAU)+TAU)%TAU)
    const phase=r(.04,.96)
    const totalLen=H*mix(.70,1.14,Math.pow(ring,.62))*r(.88,1.10)
    const bladeW=W*mix(.86,1.08,ring)*r(.92,1.08)*(lod===2?1.16:1)

    // Lush natural Struthiopteris spicant rosette:
    // Inner younger sterile fronds lift softly (~45-58 deg) around the center;
    // outer mature evergreen fronds sweep low (~16-36 deg) hugging the bank!
    const pitch0=mix(lift+.30,lift-.20,ring)+r(-.07,.07)
    const archCurl=curl*mix(.64,1.14,ring)*r(.88,1.12)
    const sideSway=r(-.14,.14)
    const twist=r(-.26,.26)
    const rStart=mix(.014,.026,ring)*rScale
    const yStart=mix(.005,-.003,ring)*rScale

    const spine=sampleFrondSpine(az,totalLen,pitch0,archCurl,sideSway,rStart,yStart,12)

    // 1. Real 3D short dark scaly lower stipe -> grooved green sterile rachis
    if(lod<2){
      const rSegs=lod===0?6:4
      const rPath=[],rRad=[]
      for(let j=0;j<=rSegs;j++){
        const u=mix(0,.95,j/rSegs)
        const s=interpSpine(spine,u)
        rPath.push(plus(s.p,s.up,-mix(.0003,.0010,ramp(.08,.22,u))))
        rRad.push(mix(.0035,.0008,Math.pow(u,.76))*rScale)
      }
      emitOrganicTube(surf,rPath,rRad,3,STERILE_RACHIS_UV,{
        pointed:true,
        colorFn:t=>[mix(.94,1.05,t),mix(.94,1.06,t),mix(.92,1.02,t)],
        windFn:(t,p)=>(p.y<=.0001&&Math.hypot(p.x,p.z)<.15)||t===0?still:helpers.windTuple(wProf,clamp(Math.max(p.y,t*H*.42)/(H*fertileScale)),t,t*t*.5,phase)
      })
    }

    // 2. 3D cambered glossy evergreen sterile blade (starts right after short
    //    bare scaly stipe ~9-12% with tiny rounded basal auricles!)
    const stipeFrac=.09+r(0,.03)
    const uvRect=STERILE_UVS[(k+variant)%2===0?0:1]
    const [u0,v0,u1,v1]=uvRect
    const baseBright=mix(1.05,.94,ring)*r(.96,1.04)

    const vStart=surf.count
    const iStart=surf.i.length
    for(let j=0;j<=sRows;j++){
      const t=j/sRows
      const uSpine=mix(stipeFrac,1.0,t)
      const s=interpSpine(spine,uSpine)
      const sideRot=spine.side.clone().applyAxisAngle(s.tang,twist*t)
      const upRot=point().crossVectors(sideRot,s.tang).normalize()
      const halfW=bladeW*.5
      const w=(s.p.y<=.0001&&Math.hypot(s.p.x,s.p.z)<.15)?still:helpers.windTuple(wProf,clamp(Math.max(s.p.y,uSpine*H*.42)/(H*fertileScale)),uSpine,t*t,phase)

      for(let i=0;i<=sCols;i++){
        const u=i/sCols,sx=(u-.5)*2,asx=Math.abs(sx)
        // Natural 3D glossy-evergreen pinna camber (cols=4):
        // Shallow V-groove at rachis center (asx=0), lifting softly over mid-pinna
        // (asx=0.5), then gently arching convexly downward toward the pinna tips (asx=1)!
        const camber=sCols>=4
          ?(Math.sin(asx*Math.PI*.84)*halfW*.14 - asx*asx*halfW*.06)*(1-.40*t)
          :asx*halfW*.15*(1-.42*t)
        const q=plus(s.p,sideRot,sx*halfW).addScaledVector(upRot,camber+.0010)
        const n=plus(upRot,sideRot,-sx*.18).normalize()
        const sh=baseBright*(.90+.14*t+.04*(1-asx))
        surf.vertex(q,n,mix(u0,u1,u),mix(v1,v0,t),[sh,sh,sh],w)
        if(i&&j){
          const b=surf.count-1
          surf.quad(b-sCols-2,b-sCols-1,b,b-1)
        }
      }
    }
    recomputeSmoothNormals(surf,vStart,surf.count,iStart,surf.i.length)

    // Pick a clean sunlit outer-mid sterile frond for unobstructed `sterile-pinnae` macro!
    if(lod===0&&!heroSterile&&ring>.50&&ring<.82&&Math.sin(az)>-.25){
      const midS=interpSpine(spine,.50)
      const outDir=point(Math.cos(az),0,Math.sin(az))
      heroSterile={
        point:midS.p.clone(),
        up:midS.up.clone(),
        out:outDir,
        side:spine.side.clone(),
        span:bladeW*1.60
      }
    }
  }

  // --------------------------------------------------------------------------
  // B. Taller Stiffly Erect Central Spore-Bearing Fertile Spikes (3-7 fronds)
  // --------------------------------------------------------------------------
  const fAzBase=azBase+.45
  const fH=H*fertileScale
  for(let k=0;k<fertileCount;k++){
    const az=fAzBase+k*(TAU/fertileCount)+r(-.25,.25)
    const phase=r(.04,.96)
    const totalLen=fH*r(.90,1.08)
    const bladeW=fertileWidth*r(.93,1.08)*(lod===2?1.24:1)

    // Stiffly erect central fertile posture (80-87 deg at base, rising straight
    // out of the heart of the rosette with varied natural heights & graceful tip nod!)
    const pitch0=1.42+r(-.06,.08)
    const archCurl=.32*r(.78,1.25)
    const sideSway=r(-.07,.07)
    const twist=r(-.20,.20)
    const rStart=r(.004,.012)*rScale
    const yStart=-.004*rScale

    const spine=sampleFrondSpine(az,totalLen,pitch0,archCurl,sideSway,rStart,yStart,12)

    // 1. Long glossy dark chestnut-black 3D wiry stipe & rachis running all the
    //    way to u = 0.99 so tips stay solid and connected (worstDetached === 0!).
    if(lod<2){
      const rSegs=lod===0?7:4
      const rSides=lod===0?4:3
      const rPath=[],rRad=[]
      for(let j=0;j<=rSegs;j++){
        const u=mix(0,.99,j/rSegs)
        const s=interpSpine(spine,u)
        rPath.push(s.p.clone())
        rRad.push(mix(.0046,.0022,Math.pow(u,.65))*rScale)
      }
      emitOrganicTube(surf,rPath,rRad,rSides,FERTILE_RACHIS_UV,{
        pointed:true,
        colorFn:t=>[mix(.94,1.06,t),mix(.94,1.05,t),mix(.92,1.03,t)],
        windFn:(t,p)=>p.y<=.0001||t===0?still:helpers.windTuple(wProf,clamp(p.y/fH),t*.85,t*t*.4,phase)
      })
    }

    // 2. Narrow skeletal fertile pinna blade with rich rust-cinnamon sori
    //    starting above the bare wiry dark lower stipe (stipeFrac ~ 0.19-0.22)
    const stipeFrac=.19+r(0,.03)
    const uvRect=FERTILE_UVS[k%2===0?0:1]
    const [u0,v0,u1,v1]=uvRect

    const vStart=surf.count
    const iStart=surf.i.length
    for(let j=0;j<=fRows;j++){
      const t=j/fRows
      const uSpine=mix(stipeFrac,1.0,t)
      const s=interpSpine(spine,uSpine)
      const sideRot=spine.side.clone().applyAxisAngle(s.tang,twist*t)
      const upRot=point().crossVectors(sideRot,s.tang).normalize()
      const halfW=bladeW*.5
      const w=s.p.y<=.0001?still:helpers.windTuple(wProf,clamp(s.p.y/fH),uSpine*.90,t*t*.85,phase)

      for(let i=0;i<=fCols;i++){
        const u=i/fCols,sx=(u-.5)*2
        const dihedral=Math.abs(sx)*halfW*.24*(1-.35*t)
        const q=plus(s.p,sideRot,sx*halfW).addScaledVector(upRot,dihedral)
        const n=plus(upRot,sideRot,-sx*.26).normalize()
        const sh=.95+.09*t
        surf.vertex(q,n,mix(u0,u1,u),mix(v1,v0,t),[sh,sh,sh],w)
        if(i&&j){
          const b=surf.count-1
          surf.quad(b-fCols-2,b-fCols-1,b,b-1)
        }
      }
    }
    recomputeSmoothNormals(surf,vStart,surf.count,iStart,surf.i.length)

    if(lod===0&&!heroFertile&&k===0){
      const midF=interpSpine(spine,.62)
      const outDir=point(Math.cos(az),0,Math.sin(az))
      heroFertile={
        point:midF.p.clone(),
        out:outDir,
        side:spine.side.clone(),
        span:Math.max(.14,bladeW*2.35)
      }
    }
  }

  // --------------------------------------------------------------------------
  // C. 3 Named Unobstructed Macro Close-Up Inspection Cameras (within slice(0,3))
  // --------------------------------------------------------------------------
  const sterileCam=heroSterile
    ?{
      name:'sterile-pinnae',
      point:heroSterile.point.toArray(),
      eye:plus(heroSterile.point,heroSterile.up,heroSterile.span*1.16)
        .addScaledVector(heroSterile.out,heroSterile.span*.56)
        .addScaledVector(heroSterile.side,heroSterile.span*.34).toArray(),
      width:heroSterile.span,
      fov:36
    }
    :{name:'sterile-pinnae',point:[H*.42,.10,0],eye:[H*.52,.28,.16],width:.20,fov:36}

  const fertileCam=heroFertile
    ?{
      name:'fertile-frond',
      point:heroFertile.point.toArray(),
      eye:plus(heroFertile.point,heroFertile.out,heroFertile.span*1.12)
        .addScaledVector(heroFertile.side,heroFertile.span*.62)
        .addScaledVector(UP,heroFertile.span*.16).toArray(),
      width:heroFertile.span,
      fov:36
    }
    :{name:'fertile-frond',point:[0,fH*.62,0],eye:[.18,fH*.65,.14],width:.18,fov:36}

  // Low oblique bank-level close-up aimed cleanly through the widest gap between
  // inner sterile fronds directly into the grounded scaly basal caudex where both
  // outer spreading sterile 3D stipes and central erect dark fertile 3D stipes emerge!
  let crownAz=.72
  if(sterileAzs.length>=2){
    sterileAzs.sort((a,b)=>a-b)
    let bestGap=-1
    for(let i=0;i<sterileAzs.length;i++){
      const a0=sterileAzs[i]
      const a1=i+1<sterileAzs.length?sterileAzs[i+1]:sterileAzs[0]+TAU
      const gap=a1-a0
      if(gap>bestGap){bestGap=gap;crownAz=a0+gap*.5}
    }
  }
  const crownDist=.225*rScale
  const crownCam={
    name:'rhizome-crown',
    point:[0,.044*rScale,0],
    eye:[Math.cos(crownAz)*crownDist,.122*rScale,Math.sin(crownAz)*crownDist],
    width:.21*rScale,
    fov:36
  }

  model.tags={
    species:species.id,archetype:'fern',variant,lod,
    inspect:[sterileCam,fertileCam,crownCam],
    animation:{wind:wProf,touchRadius:wProf.touchRadius,height:fH,reach:H*.96}
  }
  return model
}
