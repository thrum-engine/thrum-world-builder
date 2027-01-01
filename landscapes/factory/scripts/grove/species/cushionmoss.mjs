// Forest cushion moss (Hylocomium splendens) — AAA Pacific Northwest bryophyte module.
//
// Dedicated 512x512 POT MIT photographic cutout atlas (cushionmoss.cutout.png)
// derived strictly from MIT scans (moss, bough, fan, salal, patina, bark) in
// factory/environments/grove/sources/:
//   - Q0 (top-left, 256x256): Opaque velvety photographic moss micro-carpet
//     graded from luminous golden-chartreuse/emerald upper shoots into deeper
//     woodland olive-green inner recesses (baked directly in RGB so color
//     contrast survives vertex-color stripping in in-situ Thrum Metal batches).
//   - Q1 (top-right, 256x256): Photographic feathery bipinnate Hylocomium
//     splendens current-year gametophyte spray cutout (bright golden-chartreuse
//     to fresh emerald plumes over a slender russet stem, composed from MIT
//     bough + fan + moss scans — zero synthetic Math.sin vector combs).
//   - Q2 (bottom-left, 256x256): Asymmetric deeper woodland olive-emerald
//     older-tier & mid-slope gametophyte spray cutout (from MIT fan + bough +
//     moss scans).
//   - Q3 left (128x256): Soft spreading feathery bryophyte margin tuft cutout
//     for lush ground-hugging perimeter skirts and dense hummock tufting.
//   - Q3 right (128x256): Opaque photographic 3D sporophyte fabrics (lustrous
//     reddish-amber seta from bark+patina, curved olive-amber spore capsule
//     from salal+patina+moss, and russet peristome/operculum beak from bark+patina).
//
// Botanical anatomy & nurse-flora draping contract:
// - Coalescing, irregular multi-lobed bryophyte pillows (v0: compact rock-and-
//   root hummock; v1: broader spreading nurse-log cushion mat) with shaded
//   inter-lobe crevices and a smooth S-curved tangential skirt hugging y ≈ 0.
// - Dense shingled 3D curved feathery bipinnate gametophyte fronds arching
//   outward in stair-step tiers across the cushions and spilling softly along
//   the entire perimeter margin (no bald domes, no rigid slab edges).
// - Slender 3D upright reddish-amber sporophyte setae rising continuously out
//   of the cushions into smooth curving swan-necks topped by sculpted nodding
//   3D olive-amber banana-ovoid spore capsules with russet peristome rims and
//   beaked conical opercula at LOD 0 (simplified at LOD 1, omitted at LOD 2).
// - Executes identically with env === undefined for growInSituNurseFlora()
//   draping over curved 3D logs, roots, and boulders (minY >= -0.025, maxY <= 0.25,
//   <= 96 KiB raw in-situ cost per LOD-0 variant, <= 280 KiB total across 6 models).
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {sources as mitSources} from '../files.mjs'
import {bleed,rawImage} from '../materials.mjs'
import {Model,spray} from '../mesh.mjs'
import {clamp,mix,ramp,point,plus,noise,random,UP,TAU,still} from '../math.mjs'

const byte=v=>clamp(Math.round(v),0,255)

// ============================================================================
// 1. Dedicated 512x512 POT MIT Photographic Bryophyte Cutout Atlas
//    Sources: moss, bough, fan, salal, patina, bark (all bare MIT keys).
// ============================================================================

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

function blendOver(buf,W,H,px,py,r,g,b,a){
  if(px<0||py<0||px>=W||py>=H||a<=0)return
  const i=(py*W+px)*4
  const sa=clamp(a,0,255)/255
  const da=buf[i+3]/255
  const oa=sa+da*(1-sa)
  if(oa<1e-4)return
  buf[i]=byte((r*sa+buf[i]*da*(1-sa))/oa)
  buf[i+1]=byte((g*sa+buf[i+1]*da*(1-sa))/oa)
  buf[i+2]=byte((b*sa+buf[i+2]*da*(1-sa))/oa)
  buf[i+3]=byte(oa*255)
}

function blurField(src,W,H,rad){
  const tmp=new Float32Array(W*H),out=new Float32Array(W*H)
  const inv=1/(2*rad+1)
  for(let y=0;y<H;y++){
    const row=y*W
    let sum=0
    for(let x=-rad;x<=rad;x++)sum+=src[row+clamp(x,0,W-1)]
    for(let x=0;x<W;x++){
      tmp[row+x]=sum*inv
      sum+=src[row+clamp(x+rad+1,0,W-1)]-src[row+clamp(x-rad,0,W-1)]
    }
  }
  for(let x=0;x<W;x++){
    let sum=0
    for(let y=-rad;y<=rad;y++)sum+=tmp[clamp(y,0,H-1)*W+x]
    for(let y=0;y<H;y++){
      out[y*W+x]=sum*inv
      sum+=tmp[clamp(y+rad+1,0,H-1)*W+x]-tmp[clamp(y-rad,0,H-1)*W+x]
    }
  }
  return out
}

// Stamp a genuine MIT photographic feathery spray (bough / fan) into a buffer
// with triangular-ovate Hylocomium step-moss frond taper and crisp natural edges.
function stampFeatheryPhoto(buf,W,H,photo,opt){
  const {
    dstX=.5,dstY=.5,scaleX=1,scaleY=1,rot=0,flipX=false,
    srcCx=.5,srcCy=.5,srcBox=[0,0,1,1],
    tint=[1,1,1],alphaMul=1,softBot=null,taperTop=0,softRim=false
  }=opt
  const cr=Math.cos(-rot),sr=Math.sin(-rot)
  const [uLo,vLo,uHi,vHi]=srcBox
  for(let py=0;py<H;py++){
    const ny=(py+.5)/H-dstY
    const vNorm=(py+.5)/H
    const widthWarp=1+taperTop*(1-vNorm)
    for(let px=0;px<W;px++){
      const nx=((px+.5)/W-dstX)*widthWarp
      let lx=(nx*cr-ny*sr)/scaleX
      const ly=(nx*sr+ny*cr)/scaleY
      if(flipX)lx=-lx
      const su=srcCx+lx,sv=srcCy+ly
      if(su<uLo||su>uHi||sv<vLo||sv>vHi)continue
      const [r,g,b,a0]=photo.sample(su,sv,false)
      if(a0<6)continue
      let a=a0*alphaMul
      if(softBot&&sv>softBot[0])a*=1-ramp(softBot[0],softBot[1],sv)
      if(softRim){
        const ex=Math.min((px+.5)/W,1-(px+.5)/W)
        const ey=Math.min((py+.5)/H,1-(py+.5)/H)
        a*=ramp(.015,.060,Math.min(ex,ey))
      }
      if(a<4)continue
      blendOver(buf,W,H,px,py,r*tint[0],g*tint[1],b*tint[2],a)
    }
  }
}

// Grade a photographic feathery cutout buffer into luminous Hylocomium splendens:
// vibrant golden-chartreuse/emerald current-year feathery step-moss fronds over
// rich woodland emerald-olive inner pinnae and a delicate russet-amber central stem,
// enriched with velvety moss.png micro-grain and crisp alpha (zero hazy fringe).
function gradeMossFrondTile(hiBuf,hiW,hiH,outW,outH,mossPhoto,cfg){
  const {
    deepRgb=[58,104,28],
    midRgb=[118,172,42],
    tipRgb=[204,228,68],
    stemRgb=[132,76,34],
    flushBoost=1.0,
    mossMix=.20,
    alphaFloor=58,
    alphaCeil=174
  }=cfg

  const alphaField=new Float32Array(hiW*hiH)
  const woodField=new Float32Array(hiW*hiH)
  for(let i=0;i<hiW*hiH;i++){
    const o=i*4,a=hiBuf[o+3]/255
    alphaField[i]=a
    if(a>.45){
      const r=hiBuf[o],g=hiBuf[o+1],b=hiBuf[o+2]
      woodField[i]=r>g*.96&&r>b*1.16?1:0
    }
  }
  const dens=blurField(alphaField,hiW,hiH,Math.max(2,Math.round(hiW*.036)))
  const nearWood=blurField(woodField,hiW,hiH,Math.max(2,Math.round(hiW*.018)))

  for(let y=0;y<hiH;y++){
    const v=(y+.5)/hiH
    for(let x=0;x<hiW;x++){
      const u=(x+.5)/hiW
      const idx=y*hiW+x,o=idx*4
      const a=hiBuf[o+3]
      if(a<4)continue
      const r=hiBuf[o],g=hiBuf[o+1],b=hiBuf[o+2]
      const centerDist=Math.abs(u-.50)
      const isCentralAxis=1-ramp(.03,.11,centerDist)
      const greenExcess=(g-Math.max(r*.92,b))/Math.max(18,g)
      const rawWood=1-ramp(-.06,.16,greenExcess)
      const isStem=rawWood*isCentralAxis*.70
      const lum=(r*.299+g*.587+b*.114)/255
      const micro=clamp((lum-.24)/.46,0,1)

      const airyTip=1-ramp(.16,.66,dens[idx])
      const awayStem=1-ramp(.08,.36,nearWood[idx])
      const apical=ramp(.94,.08,v)
      const tipMask=clamp((airyTip*.62+apical*.54)*(.48+.52*awayStem)*flushBoost,0,1)

      const [mr,mg,mb]=mossPhoto.sample(u*.36+.12,v*.36+.24,true)
      const mLum=(mr*.299+mg*.587+mb*.114)/108

      let fr=mix(mix(deepRgb[0],midRgb[0],micro),tipRgb[0],tipMask*.86)
      let fg=mix(mix(deepRgb[1],midRgb[1],micro),tipRgb[1],tipMask*.86)
      let fb=mix(mix(deepRgb[2],midRgb[2],micro),tipRgb[2],tipMask*.86)

      const detailGain=clamp(.78+.46*micro+.16*(mLum-1),.62,1.34)
      fr=mix(fr*detailGain,mr*1.58,mossMix)
      fg=mix(fg*detailGain,mg*1.74,mossMix)
      fb=mix(fb*detailGain,mb*1.12,mossMix)

      const stemGain=clamp(.72+.62*lum,.54,1.24)
      const sr=stemRgb[0]*stemGain,sg=stemRgb[1]*stemGain,sb=stemRgb[2]*stemGain

      hiBuf[o]=byte(mix(fr,sr,isStem))
      hiBuf[o+1]=byte(mix(fg,sg,isStem))
      hiBuf[o+2]=byte(mix(fb,sb,isStem))
    }
  }

  // Box-downsample with premultiplied-alpha RGB weighting + crisp cutout alpha ramp
  const out=Buffer.alloc(outW*outH*4)
  const sx=hiW/outW,sy=hiH/outH
  for(let y=0;y<outH;y++){
    for(let x=0;x<outW;x++){
      let sr=0,sg=0,sb=0,sa=0,wSum=0
      for(let dy=0;dy<sy;dy++)for(let dx=0;dx<sx;dx++){
        const o=((y*sy+dy)*hiW+(x*sx+dx))*4
        const a=hiBuf[o+3]
        sa+=a
        if(a>0){sr+=hiBuf[o]*a;sg+=hiBuf[o+1]*a;sb+=hiBuf[o+2]*a;wSum+=a}
      }
      const dst=(y*outW+x)*4
      const avgA=sa/(sx*sy)
      if(wSum>0&&avgA>alphaFloor){
        const crisp=byte(clamp((avgA-alphaFloor)/(alphaCeil-alphaFloor))*255)
        if(crisp>=24){
          out[dst]=byte(sr/wSum)
          out[dst+1]=byte(sg/wSum)
          out[dst+2]=byte(sb/wSum)
          out[dst+3]=crisp
        }
      }
    }
  }

  // Keep only the main connected feathery spray (zero floating micro-specks)
  const seen=new Uint8Array(outW*outH)
  const queue=new Int32Array(outW*outH)
  const comps=[]
  for(let i=0;i<outW*outH;i++){
    if(seen[i]||out[i*4+3]<128)continue
    let qh=0,qt=0
    queue[qt++]=i;seen[i]=1
    const members=[]
    while(qh<qt){
      const k=queue[qh++],cx=k%outW,cy=(k-cx)/outW
      members.push(k)
      for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
        if(!dx&&!dy)continue
        const nx=cx+dx,ny=cy+dy
        if(nx<0||nx>=outW||ny<0||ny>=outH)continue
        const ni=ny*outW+nx
        if(!seen[ni]&&out[ni*4+3]>=128){seen[ni]=1;queue[qt++]=ni}
      }
    }
    comps.push(members)
  }
  comps.sort((a,b)=>b.length-a.length)
  const minKeep=Math.max(40,Math.floor((comps[0]?.length??0)*.04))
  for(let ci=1;ci<comps.length;ci++){
    if(comps[ci].length<minKeep){
      for(const k of comps[ci])out[k*4+3]=0
    }
  }
  // Clean stray translucent haze below cutoff outside the main connected silhouette
  for(let i=0;i<outW*outH;i++){
    if(out[i*4+3]>0&&out[i*4+3]<128){
      const cx=i%outW,cy=(i-cx)/outW
      let nearOpaque=false
      for(let dy=-1;dy<=1&&!nearOpaque;dy++)for(let dx=-1;dx<=1;dx++){
        const nx=cx+dx,ny=cy+dy
        if(nx>=0&&nx<outW&&ny>=0&&ny<outH&&out[(ny*outW+nx)*4+3]>=128)nearOpaque=true
      }
      if(!nearOpaque)out[i*4+3]=0
    }
  }
  return out
}

// Sample lush living velvety moss micro-carpet from MIT moss.png while healing
// dark bare-soil patches so the cushion reads as dense plush bryophyte velvet.
function sampleLushMoss(mossPhoto,u,v){
  const [r1,g1,b1]=mossPhoto.sample(u,v,true)
  const [r2,g2,b2]=mossPhoto.sample(u*1.58+.37,v*1.58+.61,true)
  const gExc1=(g1-r1*.90)/Math.max(18,g1)
  const isDirt=1-ramp(.00,.20,gExc1)
  const r=mix(r1,r2,isDirt*.84)
  const g=mix(g1,g2,isDirt*.84)
  const b=mix(b1,b2,isDirt*.84)
  const [f1,f2,f3]=mossPhoto.sample(u*2.1+.19,v*2.1+.43,true)
  const fLum=(f1*.3+f2*.58+f3*.12)/96-1
  return [
    clamp(r*(1+.11*fLum),0,255),
    clamp(g*(1+.12*fLum),0,255),
    clamp(b*(1+.08*fLum),0,255)
  ]
}

// Sample genuine interior photographic lamina tissue from MIT salal / patina scans
function sampleLeafInterior(photo,u,v){
  const su=.32+(((u%1)+1)%1)*.36
  const sv=.26+(((v%1)+1)%1)*.46
  return photo.sample(su,sv,false)
}

async function compileCushionMossAtlas(outFile){
  const W=512,cell=256
  const out=Buffer.alloc(W*W*4)

  const [mossHi,boughPhoto,fanPhoto,salalPhoto,patinaPhoto,barkPhoto]=await Promise.all([
    loadMitPhoto('moss',1024),
    loadMitPhoto('bough',512,{contain:true}),
    loadMitPhoto('fan',512,{contain:true}),
    loadMitPhoto('salal',512,{contain:true}),
    loadMitPhoto('patina',512,{contain:true}),
    loadMitPhoto('bark',512)
  ])

  // -------------------------------------------------------------------------
  // Q0 (top-left 256x256): Opaque lush velvety photographic moss carpet swatch.
  // Tight macro crop of MIT moss.png (u*0.24) with coherent velvety shoot tufts
  // (softened against single-texel salt-and-pepper noise), graded radially from
  // luminous golden-chartreuse/emerald crown into deep woodland olive crevices.
  // -------------------------------------------------------------------------
  for(let py=0;py<cell;py++){
    const v=(py+.5)/cell
    for(let px=0;px<cell;px++){
      const u=(px+.5)/cell
      const [mr,mg,mb]=sampleLushMoss(mossHi,u*.24+.11,v*.24+.18)
      const [hr,hg,hb]=sampleLushMoss(mossHi,u*.56+.51,v*.56+.29)
      const lum=(mr*.299+mg*.587+mb*.114)/255
      const hiDetail=((hr*.299+hg*.587+hb*.114)/255-lum)*.34

      const rad=Math.hypot((u-.5)*2,(v-.5)*2)
      const crown=1-ramp(.18,.98,rad)
      const microTip=clamp((lum-.18)/.34+hiDetail,0,1)

      const gain=mix(1.04,1.56,crown)*mix(.86,1.22,microTip)
      let r=mr*gain*mix(.88,1.24,crown*microTip)
      let g=mg*gain*mix(1.14,1.42,crown*.7+microTip*.3)
      let b=mb*gain*mix(.66,.62,crown*microTip)

      // Velvety golden-chartreuse sunlit shoot tips popping softly over the cushion crown
      const shootPop=ramp(.48,.92,microTip)*mix(.28,.80,crown)
      r=mix(r,182,shootPop*.42)
      g=mix(g,212,shootPop*.44)
      b=mix(b,58,shootPop*.38)

      // Rich shaded olive-green inner recesses (natural mossy depth, zero black mud)
      const recess=1-ramp(.16,.52,microTip)
      r=mix(r,42,recess*.26)
      g=mix(g,72,recess*.22)
      b=mix(b,24,recess*.24)

      const o=(py*W+px)*4
      out[o]=byte(r);out[o+1]=byte(g);out[o+2]=byte(b);out[o+3]=255
    }
  }

  // -------------------------------------------------------------------------
  // Q1 (top-right 256x256): Bright golden-chartreuse/emerald current-year
  // feathery bipinnate Hylocomium splendens gametophyte spray cutout.
  // -------------------------------------------------------------------------
  {
    const hiS=512,hiBuf=Buffer.alloc(hiS*hiS*4)
    stampFeatheryPhoto(hiBuf,hiS,hiS,boughPhoto,{
      dstX:.50,dstY:.50,scaleX:.86,scaleY:.92,rot:.03,
      srcCx:.48,srcCy:.45,srcBox:[.03,.03,.97,.85],
      tint:[1.04,1.10,.88],softBot:[.76,.85],taperTop:.28,softRim:true
    })
    stampFeatheryPhoto(hiBuf,hiS,hiS,fanPhoto,{
      dstX:.34,dstY:.64,scaleX:.58,scaleY:.58,rot:-.62,
      srcCx:.48,srcCy:.50,srcBox:[.04,.04,.96,.88],
      tint:[1.08,1.14,.86],softBot:[.78,.88],softRim:true
    })
    stampFeatheryPhoto(hiBuf,hiS,hiS,fanPhoto,{
      dstX:.66,dstY:.64,scaleX:.58,scaleY:.58,rot:.58,flipX:true,
      srcCx:.48,srcCy:.50,srcBox:[.04,.04,.96,.88],
      tint:[1.08,1.14,.86],softBot:[.78,.88],softRim:true
    })
    stampFeatheryPhoto(hiBuf,hiS,hiS,fanPhoto,{
      dstX:.50,dstY:.30,scaleX:.54,scaleY:.54,rot:-.08,flipX:true,
      srcCx:.48,srcCy:.48,srcBox:[.04,.04,.96,.88],
      tint:[1.14,1.18,.84],softBot:[.76,.88],softRim:true
    })
    const q1=gradeMossFrondTile(hiBuf,hiS,hiS,cell,cell,mossHi,{
      deepRgb:[64,114,30],
      midRgb:[134,186,44],
      tipRgb:[214,236,74],
      stemRgb:[138,76,34],
      flushBoost:1.24,
      mossMix:.18,
      alphaFloor:54,
      alphaCeil:168
    })
    const bled=bleed(q1,cell,10)
    for(let y=0;y<cell;y++)bled.copy(out,(y*W+cell)*4,y*cell*4,(y+1)*cell*4)
  }

  // -------------------------------------------------------------------------
  // Q2 (bottom-left 256x256): Asymmetric deeper woodland emerald-olive
  // older-tier / mid-slope Hylocomium gametophyte spray cutout.
  // -------------------------------------------------------------------------
  {
    const hiS=512,hiBuf=Buffer.alloc(hiS*hiS*4)
    stampFeatheryPhoto(hiBuf,hiS,hiS,boughPhoto,{
      dstX:.51,dstY:.52,scaleX:.90,scaleY:.88,rot:-.07,flipX:true,
      srcCx:.48,srcCy:.46,srcBox:[.03,.03,.97,.86],
      tint:[.96,1.06,.88],softBot:[.76,.86],taperTop:.20,softRim:true
    })
    stampFeatheryPhoto(hiBuf,hiS,hiS,fanPhoto,{
      dstX:.36,dstY:.62,scaleX:.60,scaleY:.58,rot:-.52,flipX:true,
      srcCx:.48,srcCy:.50,srcBox:[.04,.04,.96,.88],
      tint:[.98,1.08,.88],softBot:[.78,.88],softRim:true
    })
    stampFeatheryPhoto(hiBuf,hiS,hiS,fanPhoto,{
      dstX:.64,dstY:.56,scaleX:.56,scaleY:.56,rot:.48,
      srcCx:.48,srcCy:.50,srcBox:[.04,.04,.96,.88],
      tint:[.98,1.08,.88],softBot:[.78,.88],softRim:true
    })
    const q2=gradeMossFrondTile(hiBuf,hiS,hiS,cell,cell,mossHi,{
      deepRgb:[44,84,26],
      midRgb:[92,144,36],
      tipRgb:[162,196,56],
      stemRgb:[116,64,30],
      flushBoost:.96,
      mossMix:.22,
      alphaFloor:56,
      alphaCeil:172
    })
    const bled=bleed(q2,cell,10)
    for(let y=0;y<cell;y++)bled.copy(out,((cell+y)*W)*4,y*cell*4,(y+1)*cell*4)
  }

  // -------------------------------------------------------------------------
  // Q3 Left (x: 256..383, y: 256..511 -> 128x256): Lush multi-shoot feathery
  // creeping bryophyte margin & skirt spray cutout.
  // -------------------------------------------------------------------------
  {
    const hiW=256,hiH=512,hiBuf=Buffer.alloc(hiW*hiH*4)
    stampFeatheryPhoto(hiBuf,hiW,hiH,fanPhoto,{
      dstX:.50,dstY:.56,scaleX:1.18,scaleY:.84,rot:.05,
      srcCx:.48,srcCy:.48,srcBox:[.04,.04,.96,.90],
      tint:[1.02,1.10,.88],softBot:[.80,.90],softRim:true
    })
    stampFeatheryPhoto(hiBuf,hiW,hiH,fanPhoto,{
      dstX:.44,dstY:.40,scaleX:1.08,scaleY:.68,rot:-.16,flipX:true,
      srcCx:.48,srcCy:.46,srcBox:[.04,.04,.96,.86],
      tint:[1.06,1.14,.86],softBot:[.76,.86],softRim:true
    })
    stampFeatheryPhoto(hiBuf,hiW,hiH,boughPhoto,{
      dstX:.54,dstY:.64,scaleX:1.05,scaleY:.62,rot:.14,
      srcCx:.48,srcCy:.42,srcBox:[.05,.04,.95,.82],
      tint:[1.00,1.08,.88],softBot:[.72,.82],softRim:true
    })
    const q3l=gradeMossFrondTile(hiBuf,hiW,hiH,128,256,mossHi,{
      deepRgb:[52,96,28],
      midRgb:[108,158,40],
      tipRgb:[186,214,62],
      stemRgb:[122,68,32],
      flushBoost:1.10,
      mossMix:.20,
      alphaFloor:54,
      alphaCeil:170
    })
    const bled=bleed(q3l,128,8)
    for(let y=0;y<256;y++)bled.copy(out,((cell+y)*W+cell)*4,y*128*4,(y+1)*128*4)
  }

  // -------------------------------------------------------------------------
  // Q3 Right (x: 384..511, y: 256..511 -> 128x256): Opaque photographic 3D
  // sporophyte organ fabrics (derived strictly from MIT bark, patina, salal, moss).
  // -------------------------------------------------------------------------
  for(let ly=0;ly<256;ly++){
    for(let lx=0;lx<128;lx++){
      const u=lx/127
      let r=128,g=100,b=60
      if(ly<85){
        const sv=ly/84
        const [br,bg,bb]=barkPhoto.sample(u*.8+.1,sv*1.6+.2,true)
        const [pr,pg,pb]=sampleLeafInterior(patinaPhoto,u,sv)
        const fibre=((br*.3+bg*.58+bb*.12)/128-1)*.24+((pr*.3+pg*.58+pb*.12)/128-1)*.12
        const sheen=.88+.18*Math.sin(u*Math.PI)
        r=mix(154,204,sv)*(1+fibre)*sheen
        g=mix(44,82,sv)*(1+fibre)*sheen
        b=mix(24,34,sv)*(1+fibre)*sheen
      }else if(ly<171){
        const cv=(ly-85)/85
        const [sr,sg,sb]=sampleLeafInterior(salalPhoto,u*.9,cv*.9)
        const [pr,pg,pb]=sampleLeafInterior(patinaPhoto,u*.8+.1,cv*.8+.1)
        const [mr,mg,mb]=mossHi.sample(u*.4+.2,cv*.4+.2,true)
        const stria=((sr*.3+sg*.58+sb*.12)*.5+(pr*.3+pg*.58+pb*.12)*.5)/112
        const fineGrain=((mr*.3+mg*.58+mb*.12)/110-1)*.10
        const rib=.065*Math.cos(u*TAU*8)
        const sh=clamp(.82+.30*stria+fineGrain+rib,.66,1.24)
        const belly=Math.sin(cv*Math.PI)
        r=mix(mix(120,198,cv),214,belly*.42)*sh
        g=mix(mix(148,140,cv),174,belly*.36)*sh
        b=mix(mix(42,40,cv),46,belly*.28)*sh
      }else{
        const ov=(ly-171)/84
        const [br,bg,bb]=barkPhoto.sample(u*.9+.3,ov*.9+.4,true)
        const [pr,pg,pb]=sampleLeafInterior(patinaPhoto,u,ov)
        const grain=(((br*.3+bg*.58+bb*.12)*.6+(pr*.3+pg*.58+pb*.12)*.4)/118)
        const collar=1-ramp(0,.26,ov)
        const sh=clamp(.78+.32*grain,.60,1.22)
        r=mix(188,162,ov)*sh*(1-.34*collar)
        g=mix(102,78,ov)*sh*(1-.48*collar)
        b=mix(34,28,ov)*sh*(1-.38*collar)
      }
      const o=((cell+ly)*W+(384+lx))*4
      out[o]=byte(r);out[o+1]=byte(g);out[o+2]=byte(b);out[o+3]=255
    }
  }

  await rawImage(out,W,4).png().toFile(outFile)
  return {file:outFile,width:W,height:W}
}

export const atlasGroups={
  'cushionmoss-sheet':{
    file:'cushionmoss.cutout.png',
    width:512,
    height:512,
    rgba8Mips:1398101,
    blockMips:349525,
    cutout:true,
    windGrid:0,
    sources:['moss','bough','fan','salal','patina','bark'],
    compile:dir=>compileCushionMossAtlas(join(dir,'cushionmoss.cutout.png'))
  }
}

export const spec={
  id:'cushionmoss',label:'Forest cushion moss',scientific:'Hylocomium splendens',biome:'temperate',
  archetype:'bryophyte',layer:'ground',variants:[0,1],
  atlas:['cushionmoss-sheet'],foliageMat:'cushionmoss',leafSlot:0,
  ranges:[2.8,7.8,18.0],pitch:.54,crownRadius:.24,stemRadius:0,soilDepth:.02,
  niche:{dy:[.16,38],slope:[0,1.15],moisture:[.55,1],sun:[0,.56],shade:[.30,1],trail:.35,affinity:'rock-and-root'},
  wind:{stem:0,branch:0,flutter:.08,gust:.1,touchRadius:0},
  transmission:null,roughness:{foliage:.90},
  forms:[
    // v0: compact multi-lobed rock-and-root bryophyte cushion
    {lobes:5,radius:.24,height:.082,aspect:.88,sporophytes:5,fronds:108},
    // v1: broader spreading asymmetric nurse-log step-moss mat
    {lobes:7,radius:.34,height:.100,aspect:.74,sporophytes:6,fronds:112}
  ],
  estMeshKiB:180,libraryMeshKiB:305
}

// ============================================================================
// 2. Cushion-Moss-Specific 3D Bryophyte Geometry Builders
// ============================================================================

const FROND_FRESH_RECT=[.506,.008,.994,.492,.50,.96]  // Q1: bright golden-chartreuse/emerald
const FROND_OLIVE_RECT=[.006,.508,.494,.992,.50,.96]  // Q2: deeper olive-emerald older tier
const FROND_FRINGE_RECT=[.508,.508,.742,.992,.50,.95] // Q3L: soft feathery perimeter/tuft fringe
const SETA_UV=[.760,.508,.990,.660]                   // Q3R top: reddish-amber seta
const CAPSULE_UV=[.760,.672,.990,.828]                // Q3R mid: olive-amber sporangium
const OPERCULUM_UV=[.760,.840,.990,.992]              // Q3R bot: russet peristome/operculum

function pillowProfile(rv){
  const c=Math.cos(clamp(rv,0,1)*Math.PI*.5)
  return Math.pow(c,1.88)*(1+.26*rv*(1-rv))
}

function evalPillowField(x,z,lobes){
  let hMax=0,sumExp=0,bestR=Infinity,bestIdx=0
  const k=28
  for(let i=0;i<lobes.length;i++){
    const l=lobes[i]
    const dx=x-l.cx,dz=z-l.cz
    const rx=dx*l.cos+dz*l.sin
    const rz=-dx*l.sin+dz*l.cos
    const rr=Math.hypot(rx/l.rx,rz/l.rz)
    if(rr<bestR){bestR=rr;bestIdx=i}
    if(rr<1.06){
      const t=clamp(rr,0,1)
      const dome=pillowProfile(t)
      const micro=1+.065*Math.sin(Math.atan2(rz,rx)*3+l.phase)+.04*noise(x*18+l.phase,z*18-l.phase,401)
      const hi=l.h*dome*micro
      if(hi>hMax)hMax=hi
      sumExp+=Math.exp(k*hi)
    }
  }
  const smoothH=sumExp>0?(Math.log(sumExp/lobes.length+Math.exp(k*hMax)*.75)/k):0
  const h=Math.max(hMax,smoothH*.96)
  let overlap=0
  for(let i=0;i<lobes.length;i++){
    const l=lobes[i]
    const dx=x-l.cx,dz=z-l.cz
    const rx=dx*l.cos+dz*l.sin,rz=-dx*l.sin+dz*l.cos
    const rr=Math.hypot(rx/l.rx,rz/l.rz)
    if(rr<1.0)overlap+=Math.cos(rr*Math.PI*.5)
  }
  const crevice=clamp(1-Math.max(0,overlap-1.18)*.28,.62,1)
  return {h,bestR,bestIdx,crevice}
}

function recomputeSmoothNormals(surf,startVert,firstIdx){
  const count=surf.count-startVert
  const acc=Array.from({length:count},()=>point(0,0,0))
  const a=point(),b=point(),c=point(),ab=point(),ac=point(),fn=point()
  for(let t=firstIdx;t<surf.i.length;t+=3){
    const ia=surf.i[t],ib=surf.i[t+1],ic=surf.i[t+2]
    a.fromArray(surf.p,3*ia)
    b.fromArray(surf.p,3*ib)
    c.fromArray(surf.p,3*ic)
    ab.copy(b).sub(a)
    ac.copy(c).sub(a)
    fn.crossVectors(ab,ac)
    if(fn.lengthSq()<1e-18)continue
    if(ia>=startVert)acc[ia-startVert].add(fn)
    if(ib>=startVert)acc[ib-startVert].add(fn)
    if(ic>=startVert)acc[ic-startVert].add(fn)
  }
  for(let i=0;i<count;i++){
    const n=acc[i]
    if(n.lengthSq()>1e-16)n.normalize()
    else n.copy(UP)
    n.toArray(surf.n,3*(startVert+i))
  }
}

function emitMossPillow(surf,lobe,segA,rings,seed,maxH,isSubLobe=false){
  const startVert=surf.count,firstIdx=surf.i.length
  const {cx,cz,rx,rz,h,cos,sin,phase,uvOffU,uvOffV}=lobe
  const uvRad=isSubLobe?.150:.208
  const rimY=isSubLobe?lobe.baseY-.004:-.005
  const peakY=(isSubLobe?lobe.baseY:0)+h

  const centerCol=isSubLobe?[1.06,1.10,.96]:[1.04,1.08,.96]
  const centerIdx=surf.vertex(
    point(cx,peakY,cz),UP,
    clamp(.25+uvOffU,.04,.46),clamp(.25+uvOffV,.04,.46),
    centerCol,still
  )

  let prevStart=-1
  for(let j=1;j<=rings;j++){
    const tLin=j/rings
    const rv=j===rings?1:Math.pow(tLin,.92)
    const ringStart=surf.count
    for(let i=0;i<=segA;i++){
      const a=(i%segA)/segA*TAU
      const ca=Math.cos(a),sa=Math.sin(a)
      const lobing=1
        +.14*Math.sin(a*3+phase)
        +.075*Math.cos(a*5-phase*1.3)
        +.038*Math.sin(a*7+seed)
      const lx=ca*rx*rv*lobing
      const lz=sa*rz*rv*lobing
      const wx=cx+lx*cos-lz*sin
      const wz=cz+lx*sin+lz*cos

      const prof=pillowProfile(rv)
      const hummockRipple=1+.08*(noise(wx*22+phase,wz*22-phase,521)-.5)*Math.sin(rv*Math.PI)
      const y=j===rings
        ?rimY
        :mix(rimY,peakY,clamp(prof*hummockRipple,0,1))

      const u=clamp(.25+uvOffU+ca*rv*uvRad*lobing*.96,.016,.484)
      const v=clamp(.25+uvOffV+sa*rv*uvRad*lobing*.96,.016,.484)

      const hFrac=clamp((y-rimY)/Math.max(.02,maxH),0,1)
      const col=[
        mix(.84,1.06,hFrac),
        mix(.90,1.10,hFrac),
        mix(.78,.96,hFrac)
      ]
      surf.vertex(point(wx,y,wz),UP,u,v,col,still)
      if(i){
        const b=surf.count-1
        if(j===1)surf.i.push(centerIdx,b,b-1)
        else{
          const aIdx=prevStart+i
          surf.quad(aIdx-1,aIdx,b,b-1)
        }
      }
    }
    prevStart=ringStart
  }
  recomputeSmoothNormals(surf,startVert,firstIdx)
}

function emitGametophyteFrond(surf,rect,origin,dir,upHint,len,wid,opt){
  const {arc=-len*.24,cup=wid*.10,rows=2,cols=1,flip=1,tint=[1,1,1],phase=.5,flutter=.06,pinBase=true}=opt
  const along=dir.clone().normalize()
  let across=point().crossVectors(along,upHint)
  if(across.lengthSq()<1e-5)across=point().crossVectors(along,point(1,0,0))
  across.normalize()
  const normal=point().crossVectors(across,along).normalize()
  if(normal.y<0){normal.negate();across.negate()}

  spray(surf,rect,origin,along.multiplyScalar(len),across.multiplyScalar(wid),normal,tint,
    (ly,lx,q)=>{
      if((pinBase&&ly===0)||q.y<=.0035)return still
      const f=clamp(flutter*ly*ly,0,.18)
      return [0,0,f,phase]
    },
    {arc,cup,rows,cols,flip,tipLight:.14})
}

// Build one museum-grade C1-continuous 3D bryophyte sporophyte:
//   1. Slender reddish-amber 3D seta rising smoothly from 10mm inside the cushion
//      through a silky 10-segment Bezier swan-neck (zero angular kinks!).
//   2. C1-continuous sculpted 3D nodding olive-amber banana-ovoid spore capsule
//      flowing straight out of the seta tip tangent (zero disconnected helmet
//      step!) with olive apophysis, curved fluted urn, russet peristome collar,
//      and slender curved conical operculum beak!
function emitSporophyte(surf,basePos,height,leanAz,nodAz,lod,r,phase){
  const setaSegs=[8,4,3][lod]
  const setaSides=[5,4,3][lod]
  const capSides=[7,5,3][lod]

  const rBase=.00150
  const rMid=.00116
  const rNeck=.00105

  const lx=Math.cos(leanAz),lz=Math.sin(leanAz)
  const nx=Math.cos(nodAz),nz=Math.sin(nodAz)

  // Cubic Bezier swan-neck seta: P0 rooted inside cushion -> P1 rising gracefully ->
  // P2 arching over the crest -> P3 tipping cleanly into the nodding capsule axis!
  const p0=point(basePos.x,basePos.y-.010,basePos.z)
  const p1=point(basePos.x+lx*height*.10,basePos.y+height*.58,basePos.z+lz*height*.10)
  const p2=point(basePos.x+lx*height*.18+nx*.0045,basePos.y+height*1.12,basePos.z+lz*height*.18+nz*.0045)
  const p3=point(basePos.x+lx*height*.18+nx*.0115,basePos.y+height*.98,basePos.z+lz*height*.18+nz*.0115)

  const bezierPt=t=>{
    const mt=1-t
    return point(
      mt*mt*mt*p0.x+3*mt*mt*t*p1.x+3*mt*t*t*p2.x+t*t*t*p3.x,
      mt*mt*mt*p0.y+3*mt*mt*t*p1.y+3*mt*t*t*p2.y+t*t*t*p3.y,
      mt*mt*mt*p0.z+3*mt*mt*t*p1.z+3*mt*t*t*p2.z+t*t*t*p3.z
    )
  }

  const path=[],radii=[]
  for(let i=0;i<=setaSegs;i++){
    // Slightly cluster segments near the upper swan-neck arch so the bend is silky smooth
    const u=lod&&i>=setaSegs-2?1-(setaSegs-i)/8:i/setaSegs
    // Keep the last tangent shared so the capsule nods in the same direction.
    const t=u<.5?u*1.12:1-Math.pow(1-u,.88)*.88
    path.push(bezierPt(clamp(t,0,1)))
    radii.push(t<.55?mix(rBase,rMid,t/.55):mix(rMid,rNeck,(t-.55)/.45))
  }

  // Parallel-transported 3D seta tube mapped into Q3R top lustrous reddish-amber tissue
  const [su0,sv0,su1,sv1]=SETA_UV
  let axis=null,prevT=null
  for(let i=0;i<=setaSegs;i++){
    const t=i/setaSegs
    const p=path[i]
    const before=Math.max(0,i-1),after=Math.min(setaSegs,i+1)
    const tang=path[after].clone().sub(path[before]).normalize()
    if(!axis)axis=Math.abs(tang.y)>.92?point(1,0,0):UP.clone()
    else{
      const cr=point().crossVectors(prevT,tang)
      const sa=cr.length()
      if(sa>1e-6)axis.applyAxisAngle(cr.divideScalar(sa),Math.atan2(sa,clamp(prevT.dot(tang),-1,1)))
    }
    axis.addScaledVector(tang,-axis.dot(tang)).normalize()
    prevT=tang.clone()
    const other=point().crossVectors(tang,axis)
    const w=p.y<=.0035||i===0?still:[0,0,clamp(.05*t*t,0,.12),phase]
    const col=[mix(.92,1.06,t),mix(.88,1.04,t),mix(.86,1.00,t)]
    for(let k=0;k<=setaSides;k++){
      const a=(k%setaSides)/setaSides*TAU
      const dir=axis.clone().multiplyScalar(Math.cos(a)).addScaledVector(other,Math.sin(a))
      const q=plus(p,dir,radii[i])
      surf.vertex(q,dir,mix(su0,su1,k/setaSides),mix(sv0,sv1,t),col,w)
      if(i&&k){
        const b=surf.count-1
        surf.quad(b-setaSides-2,b-setaSides-1,b,b-1)
      }
    }
  }

  // C1-continuous nodding olive-amber banana-ovoid spore capsule following exact endTang!
  const tip=path.at(-1)
  const capDir=tip.clone().sub(path.at(-2)).normalize()
  let capSide=point().crossVectors(capDir,UP)
  if(capSide.lengthSq()<1e-5)capSide=point(1,0,0)
  capSide.normalize()
  const capUp=point().crossVectors(capSide,capDir).normalize()

  const capLen=.0132*r(.92,1.10)
  const capRad=.00235*r(.94,1.08)
  // Overlap 1.2mm cleanly over the curved seta neck so the olive apophysis collars seamlessly
  const capOrigin=plus(tip,capDir,-.0012)

  // Smooth curved spine for the nodding Hylocomium capsule (arches gracefully forward & down)
  // [t along capsule, radius fraction, vertical curve offset, UV band (0=olive-amber urn, 1=russet operculum)]
  const full=[
      [0.00,rNeck*1.06/capRad, 0.0000,0], // seamless apophysis collar embracing seta neck
      [0.14,.70,               0.0005,0], // tapering olive apophysis throat
      [0.32,.98,          0.0013,0], // swelling curved olive-amber urn
      [0.52,1.08,         0.0014,0], // plump mid-theca belly
      [0.70,.90,          0.0006,0], // upper urn taper
      [0.78,.72,         -0.0002,1], // cinched russet peristome rim
      [0.86,.52,         -0.0010,1], // domed warm-amber operculum shoulder
      [0.94,.22,         -0.0019,1], // slender rostrate operculum beak
      [1.00,.00,         -0.0026,1]  // pointed operculum apex
    ]
  // The arched capsule sets the crest. Keep its belly and the two
  // adjacent stations so the tangent and uppermost point do not move.
  const profile=lod?[0,1,2,3,5,8].map(i=>full[i]):full

  const [cu0,cv0,cu1,cv1]=CAPSULE_UV
  const [ou0,ov0,ou1,ov1]=OPERCULUM_UV
  const startV=surf.count,firstI=surf.i.length
  const capWind=[0,0,.055,phase]
  const ringsCount=profile.length

  // Precompute curved capsule centerline positions & tangents so cross-sections stay perpendicular!
  const cPts=profile.map(([t,,archY])=>plus(capOrigin,capDir,t*capLen).addScaledVector(capUp,archY))
  for(let j=0;j<ringsCount;j++){
    const [t,rf,,isOp]=profile[j]
    const cPos=cPts[j]
    const prevP=cPts[Math.max(0,j-1)],nextP=cPts[Math.min(ringsCount-1,j+1)]
    const cTang=nextP.clone().sub(prevP).normalize()
    const localUp=point().crossVectors(capSide,cTang).normalize()
    const u0=isOp?ou0:cu0,u1=isOp?ou1:cu1
    const vBand=isOp?mix(ov0,ov1,clamp((t-.76)/.24,0,1)):mix(cv0,cv1,clamp(t/.78,0,1))
    const col=isOp?[1.04,.98,.94]:[mix(.96,1.06,t),mix(.98,1.08,t),mix(.90,.98,t)]

    if(j===ringsCount-1){
      const prevRing=surf.count-capSides-1
      const apex=surf.vertex(cPos,cTang,(ou0+ou1)*.5,ov1,col,capWind)
      for(let k=0;k<capSides;k++)surf.i.push(prevRing+k,prevRing+k+1,apex)
      continue
    }

    for(let k=0;k<=capSides;k++){
      const a=TAU*(.25+(k%capSides)/capSides)
      const ca=Math.cos(a),sa=Math.sin(a)
      const asym=1+.14*sa*Math.sin(t*Math.PI)+.025*Math.cos(a*4)*Math.sin(t*Math.PI)
      const dir=capSide.clone().multiplyScalar(ca).addScaledVector(localUp,sa)
      const q=plus(cPos,dir,capRad*rf*asym)
      surf.vertex(q,dir,mix(u0,u1,k/capSides),vBand,col,capWind)
      if(j&&k){
        const b=surf.count-1
        surf.quad(b-capSides-2,b-capSides-1,b,b-1)
      }
    }
  }
  recomputeSmoothNormals(surf,startV,firstI)
  return {base:basePos.clone(),neck:tip.clone(),capsuleCenter:cPts[Math.floor(cPts.length*.55)].clone()}
}

// ============================================================================
// 3. Main Per-Species grow() Override
//    Works identically with env === undefined (growInSituNurseFlora contract).
// ============================================================================

export function grow(species,variant,lod=0){
  const form=species.forms[variant]
  assert(form,`Missing cushionmoss form ${variant}`)
  const r=random('species','cushionmoss',variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const surf=model.part(species.foliageMat)

  const {lobes:lobeCount,radius:R,height:H,aspect,sporophytes:sporoCount,fronds:frondBudget}=form
  const isMat=variant===1

  // 1. Coalescing asymmetric bryophyte pillow layout
  const pillows=[]
  for(let l=0;l<lobeCount;l++){
    const isCore=l===0
    const ang=isCore?0:(l*2.39996+r(-.26,.26))
    const ringFrac=isCore?0:clamp(l/(lobeCount-.5),.25,1)
    const dist=isCore?0:R*mix(.32,.72,ringFrac)*r(.86,1.10)
    const cx=Math.cos(ang)*dist*(isMat?1.16:1.0)
    const cz=Math.sin(ang)*dist*(isMat?aspect:.94)
    const rx=R*(isCore?.66:mix(.52,.38,ringFrac))*r(.88,1.14)
    const rz=rx*r(.80,1.16)
    const h=H*(isCore?1.0:mix(.92,.64,ringFrac))*r(.88,1.10)
    const yaw=r(0,TAU)
    pillows.push({
      cx,cz,rx,rz,h,baseY:0,
      cos:Math.cos(yaw),sin:Math.sin(yaw),
      phase:r(0,TAU),
      uvOffU:r(-.03,.03),uvOffV:r(-.03,.03)
    })
  }

  // All tiers bear on exactly the same skirt. Only reduce the interior rings.
  const segA=14,rings=[4,2,1][lod]
  let radius=0
  for(let l=0;l<lobeCount;l++){
    emitMossPillow(surf,pillows[l],segA,rings,variant*31+l*13,H,false)
    for(let i=surf.count-segA;i<surf.count;i++)
      radius=Math.max(radius,Math.hypot(surf.p[3*i],surf.p[3*i+2]))
  }

  // Nestled upper step-hummocks at LOD 0 for tactile multi-tiered cushion relief
  for(let s=0;s<2;s++){
    const host=pillows[s%Math.min(3,pillows.length)]
    const ang=r(0,TAU),off=host.rx*r(.16,.34)
    const scx=host.cx+Math.cos(ang)*off,scz=host.cz+Math.sin(ang)*off
    const baseEval=evalPillowField(scx,scz,pillows)
    const step={
      cx:scx,cz:scz,
      rx:host.rx*r(.40,.50),rz:host.rz*r(.38,.48),
      h:H*r(.24,.34),
      baseY:Math.max(.010,baseEval.h*.66),
      cos:Math.cos(ang),sin:Math.sin(ang),
      phase:r(0,TAU),
      uvOffU:r(-.025,.025),uvOffV:r(-.025,.025)
    }
    if(!lod)emitMossPillow(surf,step,10,3,900+variant*19+s*7,H,true)
  }

  // Choose deterministic, unobstructed exterior shoulders for the 3 macro cameras:
  //   - Margin hero lobe: most prominent front-right outer pillow (x>0, z>0)
  //   - Frond hero shoulder: upper front-left pillow shoulder (distinct from sporophyte lobe!)
  let marginLobe=pillows[0],bestMarginScore=-Infinity
  for(let l=0;l<lobeCount;l++){
    const p=pillows[l]
    const sc=p.cx*.85+p.cz*.95+p.rx*.45
    if(sc>bestMarginScore){bestMarginScore=sc;marginLobe=p}
  }
  const marginAz=Math.atan2(marginLobe.cz+.08,marginLobe.cx+.08)
  const mLobing=1+.14*Math.sin(marginAz*3+marginLobe.phase)+.075*Math.cos(marginAz*5-marginLobe.phase*1.3)
  const mLocalX=Math.cos(marginAz)*marginLobe.rx*.86*mLobing
  const mLocalZ=Math.sin(marginAz)*marginLobe.rz*.86*mLobing
  const marginAnchorX=marginLobe.cx+mLocalX*marginLobe.cos-mLocalZ*marginLobe.sin
  const marginAnchorZ=marginLobe.cz+mLocalX*marginLobe.sin+mLocalZ*marginLobe.cos
  const marginOutDir=point(marginAnchorX,0,marginAnchorZ).normalize()
  const heroMarginPt=point(marginAnchorX+marginOutDir.x*.012,.015,marginAnchorZ+marginOutDir.z*.012)

  // Hero gametophyte shoulder on the front-left / central crown for rich stair-step shingling
  const frondLobe=pillows[0]
  const frondAz=Math.PI*.72
  const fx0=frondLobe.cx+Math.cos(frondAz)*frondLobe.rx*.38
  const fz0=frondLobe.cz+Math.sin(frondAz)*frondLobe.rz*.38
  const fEval0=evalPillowField(fx0,fz0,pillows)
  const heroFrondPt=point(fx0,fEval0.h+.012,fz0)
  const heroFrondDir=point(Math.cos(frondAz),0,Math.sin(frondAz)).normalize()

  // 2. Dense Shingled 3D Feathery Bipinnate Hylocomium Gametophyte Sprays
  // Sample an even subset of one layout. Draw the random parameters before
  // thinning so the next shoulder and the spores keep their original anchors.
  const stride=[1,2,4][lod]
  const marginFronds=Math.round(frondBudget*.38)
  const slopeFronds=frondBudget-marginFronds

  // 2A. Dense feathered ground-hugging perimeter skirt around the entire cushion edge
  for(let k=0;k<marginFronds;k++){
    const isHeroRim=k<8
    const lobe=isHeroRim?marginLobe:pillows[k%lobeCount]
    const az=isHeroRim
      ?(marginAz+(k-3.5)*.22+r(-.04,.04))
      :(k*2.39996+r(-.18,.18))
    const ca=Math.cos(az),sa=Math.sin(az)
    const lobing=1+.14*Math.sin(az*3+lobe.phase)+.075*Math.cos(az*5-lobe.phase*1.3)
    const rFrac=r(.68,.92)
    const lx=ca*lobe.rx*rFrac*lobing,lz=sa*lobe.rz*rFrac*lobing
    const wx=lobe.cx+lx*lobe.cos-lz*lobe.sin
    const wz=lobe.cz+lx*lobe.sin+lz*lobe.cos
    const outDir=point(wx,0,wz)
    if(outDir.lengthSq()<1e-5)outDir.set(ca,0,sa)
    else outDir.normalize()

    const field=evalPillowField(wx,wz,pillows)
    const startY=clamp(field.h*.66,.002,.032)
    const origin=point(wx,startY,wz)
    const fLen=(isMat?.084:.076)*r(.84,1.22)
    const fWid=fLen*r(.84,1.10)
    const pitch=clamp(-.03-startY/(fLen+1e-4)*.24,-.26,.16)+r(-.04,.08)
    const dir=point(outDir.x*Math.cos(pitch),Math.sin(pitch),outDir.z*Math.cos(pitch)).normalize()
    const rect=k%3===0?FROND_FRINGE_RECT:(k%2===0?FROND_OLIVE_RECT:FROND_FRESH_RECT)
    const tint=k%3===1?[r(.90,1.02),r(.94,1.06),r(.84,.96)]:[r(.96,1.08),r(.98,1.08),r(.88,.98)]
    const phase=r(.05,.95)
    if(k%stride)continue
    emitGametophyteFrond(surf,rect,origin,dir,UP,fLen,fWid,{
      arc:-fLen*.16,
      cup:fWid*.10,
      rows:lod===0?2:1,
      cols:1,
      flip:k%2?1:-1,
      tint,
      phase,
      flutter:.03,
      pinBase:true
    })
  }

  // 2B. Lush shingled stair-step dome & crown feathery gametophyte plumes
  //     First 10 fronds at LOD 0 form a dense overlapping stair-step cascade right
  //     across the hero gametophyte-fronds shoulder so macro close-ups showcase
  //     shingled golden-chartreuse over emerald-olive 3D bipinnate step-moss!
  const heroClusterCount=10
  for(let k=0;k<slopeFronds;k++){
    let wx,wz,dirAz,pitch,isCrown,isFresh
    if(k<heroClusterCount){
      const tier=Math.floor(k/2) // 5 stair-step tiers cascading down the shoulder!
      const sideOff=(k%2?1:-1)*r(.010,.034)+(tier-2)*.004
      const radialOff=(tier-2)*.020+r(-.006,.006)
      const fTan=point(-heroFrondDir.z,0,heroFrondDir.x)
      wx=fx0+heroFrondDir.x*radialOff+fTan.x*sideOff
      wz=fz0+heroFrondDir.z*radialOff+fTan.z*sideOff
      dirAz=frondAz+r(-.42,.42)
      isCrown=tier<3
      isFresh=(k%2===0)||tier<2
      pitch=isFresh?r(.22,.46):r(.10,.30)
    }else{
      const lobe=pillows[k%lobeCount]
      const az=k*2.39996+r(-.26,.26)
      const radFrac=Math.sqrt(r(.01,.78))
      const ca=Math.cos(az),sa=Math.sin(az)
      const lx=ca*lobe.rx*radFrac,lz=sa*lobe.rz*radFrac
      wx=lobe.cx+lx*lobe.cos-lz*lobe.sin
      wz=lobe.cz+lx*lobe.sin+lz*lobe.cos
      const outX=wx-lobe.cx+ca*.02,outZ=wz-lobe.cz+sa*.02
      const outLen=Math.hypot(outX,outZ)||1
      dirAz=Math.atan2(outZ/outLen,outX/outLen)+r(-.44,.44)
      isCrown=radFrac<.46
      isFresh=isCrown?r()<.78:r()<.52
      pitch=isCrown?r(.24,.64):r(.14,.46)
    }

    const field=evalPillowField(wx,wz,pillows)
    const origin=point(wx,Math.max(.004,field.h-.005),wz)
    const dir=point(Math.cos(dirAz)*Math.cos(pitch),Math.sin(pitch),Math.sin(dirAz)*Math.cos(pitch)).normalize()

    const fLen=(k<heroClusterCount?.084:isCrown?.084:.092)*r(.82,1.20)
    const fWid=fLen*(isFresh?r(.80,1.00):r(.86,1.08))
    const rect=isFresh?FROND_FRESH_RECT:(k%4===0?FROND_FRINGE_RECT:FROND_OLIVE_RECT)

    const ao=mix(.88,1.08,clamp(field.h/Math.max(.03,H),0,1))*field.crevice
    const tint=isFresh
      ?[ao*r(1.00,1.10),ao*r(1.02,1.10),ao*r(.88,.98)]
      :[ao*r(.86,.98),ao*r(.92,1.04),ao*r(.82,.94)]

    const useRichCols=lod===0&&(k<heroClusterCount||k%4===0)
    const arc=-fLen*r(.26,.38),cup=fWid*r(.10,.16),phase=r(.05,.95)
    if(k%stride)continue
    emitGametophyteFrond(surf,rect,origin,dir,UP,fLen,fWid,{
      arc,cup,
      rows:lod===0?2:1,
      cols:useRichCols?2:1,
      flip:k%2?1:-1,
      tint,
      phase,
      flutter:.065,
      pinBase:true
    })
  }

  // 3. Delicate upright 3D sporophytes (C1-continuous reddish-amber swan-neck setae +
  //    sculpted nodding 3D olive-amber banana-ovoid capsules with russet opercula)
  const emittedSporos=[]
  {
    const anchors=[]
    // Pick a hero sporophyte lobe cleanly separated from both the frond camera sightline
    // and the cushion-margin lobe so no sporophyte photobombs gametophyte-fronds!
    const fEyePreview=plus(heroFrondPt,heroFrondDir,.105)
    let heroLobe=pillows[Math.min(1,pillows.length-1)],bestSpScore=-Infinity
    for(let l=1;l<lobeCount;l++){
      const p=pillows[l]
      if(p===marginLobe)continue
      const dFrond=Math.hypot(p.cx-heroFrondPt.x,p.cz-heroFrondPt.z)
      const dEye=Math.hypot(p.cx-fEyePreview.x,p.cz-fEyePreview.z)
      const sc=Math.min(dFrond,dEye)
      if(sc>bestSpScore){bestSpScore=sc;heroLobe=p}
    }
    const heroOutAz=Math.atan2(heroLobe.cz+.04,heroLobe.cx+.04)
    for(let s=0;s<sporoCount;s++){
      let sx,sz
      if(s<3){
        // Natural staggered trio spaced ~22-28mm apart on the hero lobe shoulder
        const ang=heroOutAz+(s-1)*.58+r(-.08,.08)
        const dist=heroLobe.rx*mix(.18,.44,s/2)
        sx=heroLobe.cx+Math.cos(ang)*dist
        sz=heroLobe.cz+Math.sin(ang)*dist
      }else{
        const lobe=pillows[(s*2)%Math.min(lobeCount,pillows.length)]
        const ang=r(0,TAU),dist=lobe.rx*r(.08,.40)
        sx=lobe.cx+Math.cos(ang)*dist
        sz=lobe.cz+Math.sin(ang)*dist
      }
      // Keep sporophytes clear of the gametophyte-fronds close-up camera corridor
      const midFrondX=(heroFrondPt.x+fEyePreview.x)*.5,midFrondZ=(heroFrondPt.z+fEyePreview.z)*.5
      if(Math.hypot(sx-midFrondX,sz-midFrondZ)<.105||Math.hypot(sx-heroFrondPt.x,sz-heroFrondPt.z)<.095){
        const awayA=Math.atan2(sz-midFrondZ+.01,sx-midFrondX+.01)
        sx=heroLobe.cx+Math.cos(awayA)*.045;sz=heroLobe.cz+Math.sin(awayA)*.045
      }
      for(const a of anchors){
        if(Math.hypot(sx-a.x,sz-a.z)<.022){
          const pushA=Math.atan2(sz-a.z+.001,sx-a.x+.001)
          sx=a.x+Math.cos(pushA)*.025;sz=a.z+Math.sin(pushA)*.025
        }
      }
      anchors.push({x:sx,z:sz})
    }

    for(let s=0;s<anchors.length;s++){
      const {x:sx,z:sz}=anchors[s]
      const field=evalPillowField(sx,sz,pillows)
      const basePos=point(sx,Math.max(.024,field.h),sz)
      const sH=s===0?.045:s===1?.053:s===2?.038:r(.038,.052)
      const leanAz=Math.atan2(sz,sx)+r(-.42,.42)
      // Orient hero trio capsules in crisp side profile perpendicular to the exterior view!
      const nodAz=s<3?(heroOutAz+Math.PI*.50+(s-1)*.24):(leanAz+r(-.48,.48))
      const info=emitSporophyte(surf,basePos,sH,leanAz,nodAz,lod,r,r(.05,.95))
      emittedSporos.push(info)
    }
  }

  // 4. Three unobstructed exterior tags.inspect macro close-up cameras (no bareWood)
  // [1] gametophyte-fronds: grazing macro view across the shingled stair-step frond cascade
  const fSide=point(-heroFrondDir.z,0,heroFrondDir.x)
  const fEye=plus(heroFrondPt,heroFrondDir,.105).addScaledVector(fSide,.036).addScaledVector(UP,.054)

  // [2] sporophyte-capsules: unobstructed side-profile framing of all 2-3 nodding capsules
  //     with clean headroom above the tallest swan-neck and lush mossy fronds at the bases!
  const spA=emittedSporos[0]??{base:point(0,H*.8,0),capsuleCenter:point(.01,H+.044,0)}
  const spB=emittedSporos[1]??spA
  const spMid=spA.base.clone().lerp(spA.capsuleCenter,.72).lerp(
    spB.base.clone().lerp(spB.capsuleCenter,.72),.42
  )
  const spRadial=point(spMid.x,0,spMid.z)
  if(spRadial.lengthSq()<1e-5)spRadial.set(1,0,1)
  spRadial.normalize()
  const spTan=point(-spRadial.z,0,spRadial.x)
  const spEye=plus(spMid,spRadial,.098).addScaledVector(spTan,.034).addScaledVector(UP,.014)

  // [3] cushion-margin: low ground-level grazing angle along the outer feathered skirt hugging y ≈ 0
  const mTan=point(-marginOutDir.z,0,marginOutDir.x)
  const mEye=plus(heroMarginPt,marginOutDir,.132).addScaledVector(mTan,.072).addScaledVector(UP,.026)

  const inspect=[
    {name:'gametophyte-fronds',point:heroFrondPt.toArray(),eye:fEye.toArray(),width:.11,fov:34},
    {name:'sporophyte-capsules',point:spMid.toArray(),eye:spEye.toArray(),width:.095,fov:34},
    {name:'cushion-margin',point:heroMarginPt.toArray(),eye:mEye.toArray(),width:.14,fov:34}
  ]

  let height=0,reach=0
  for(let i=0;i<surf.p.length;i+=3){
    height=Math.max(height,surf.p[i+1])
    reach=Math.max(reach,Math.hypot(surf.p[i],surf.p[i+2]))
  }
  model.tags={
    species:species.id,
    archetype:species.archetype,
    variant,
    lod,
    inspect,
    footprint:{kind:'mat',radius:Math.ceil(radius*1000)/1000,skirt:.005},
    animation:{wind:species.wind,touchRadius:0,height,reach}
  }
  return model
}
