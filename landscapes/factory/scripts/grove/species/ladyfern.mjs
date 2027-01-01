// Lady fern (Athyrium filix-femina) — AAA lacy doubly-pinnate wet-hollow fern module.
//
// Dedicated 512x512 POT MIT photographic cutout atlas (ladyfern.cutout.png)
// derived strictly from MIT botanical scans (swordpair, salal, flush, patina,
// willow, moss, bark, drift) in factory/environments/grove/sources/:
//   - Q0 (top-left, 256x256, 2 lanes of 128x256, 2x supersampled):
//     Lane 0: Mature mid-blade doubly-pinnate Athyrium pinna (slender pale
//       yellow-green costa carrying alternating deeply incised/toothed
//       photographic pinnules composed from swordpair.png pinnatifid fern
//       apices & serrations enriched with salal/flush/willow cuticle venation).
//     Lane 1: Fresh bright spring-flush yellow-green doubly-pinnate pinna.
//   - Q1 (top-right, 256x256, 2 lanes of 128x256, 2x supersampled):
//     Lane 2: Aged woodland olive-green outer-frond pinna with natural patina
//       flecks from patina.png and subtle organic tip weathering.
//     Lane 3: Shortened, compact basal/lower-blade doubly-pinnate pinna for
//       Athyrium filix-femina's diagnostic reflexed basal blade taper.
//   - Q2 (bottom-left, 256x256, 2x supersampled):
//     Seamless slender lacy acuminate upper frond apex (upper ~28% of a Lady
//     fern blade) tapering through progressively smaller alternating doubly-
//     pinnate pinnae into a delicate weeping pinnatifid point.
//   - Q3 (bottom-right, 256x256):
//     Left strip (u 0.515..0.645, v 0.515..0.985): Opaque photographic 3D
//       stipe-to-rachis gradient (dark chestnut-black scaly base from bark+drift
//       transitioning smoothly to pale straw-green grooved upper rachis).
//     Upper-right (u 0.70..0.98, v 0.52..0.72): Opaque photographic coiled young
//       fiddlehead crosier fabric (fresh chartreuse tissue with silky tawny scales).
//     Lower-right (u 0.70..0.98, v 0.76..0.98): Crisp cutout dark mahogany/tawny
//       fibrous papery basal chaff scales (paleae) clothing the crown & stipes.
//
// True 3D botanical anatomy:
//   - Grounded low broad gnarled dark scaly rhizome crown (pnwbark, anchored
//     below y = 0, _WIND = still) with creeping humus-hugging rootstock lobes,
//     dense shaggy dark papery chaff paleae, and 3 smooth 18-segment coiled 3D
//     young fiddlehead crosiers unfurling in the crown center.
//   - Slender continuous 3D grooved stipes and tapering central rachises emerging
//     directly from the grounded rhizome crown (dark scaly base -> pale straw-green
//     grooved upper blade; zero floating bases, worstDetached === 0).
//   - Graceful asymmetric upright fountain-like vase rosette (12-19 arching fronds
//     across v0, v1, v2) with textbook diamond-lanceolate blade taper (shortened
//     slightly reflexed basal pinnae -> broad feathery mid-blade -> delicate weeping
//     acuminate apex) and crisp 3D V-trough pinna dihedral, staying strictly
//     <= 360 KiB total serialized glTF mesh across all 9 variant-LOD models.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {sources as mitSources} from '../files.mjs'
import {bleed,rawImage} from '../materials.mjs'
import {Model} from '../mesh.mjs'
import {bladeReach,rib} from '../leaf-axis.mjs'
import {clamp,mix,ramp,point,plus,scale,noise,random,UP,TAU,still} from '../math.mjs'

const byte=v=>clamp(Math.round(v),0,255)

// ============================================================================
// 1. Dedicated 512x512 POT MIT Photographic Lady Fern Cutout Atlas
//    Sources: swordpair, salal, flush, patina, willow, moss, bark, drift.
// ============================================================================

async function loadMitRGBA(name,width,height,{contain=false}={}){
  const pipe=sharp(join(mitSources,name+'.png'))
    .resize(width,height,contain
      ?{fit:'contain',background:{r:0,g:0,b:0,alpha:0},kernel:'lanczos3'}
      :{fit:'cover',kernel:'lanczos3'})
    .ensureAlpha()
    .raw()
  const {data,info}=await pipe.toBuffer({resolveWithObject:true})
  const w=info.width,h=info.height
  const sample=(u,v,wrap=false)=>{
    if(!wrap&&(u<0||u>1||v<0||v>1))return [0,0,0,0]
    const uu=wrap?((u%1)+1)%1:clamp(u,0,1)
    const vv=wrap?((v%1)+1)%1:clamp(v,0,1)
    const fx=uu*(w-1),fy=vv*(h-1)
    const x0=Math.floor(fx),y0=Math.floor(fy)
    const x1=wrap?(x0+1)%w:Math.min(w-1,x0+1)
    const y1=wrap?(y0+1)%h:Math.min(h-1,y0+1)
    const tx=fx-x0,ty=fy-y0
    const o00=(y0*w+x0)*4,o10=(y0*w+x1)*4,o01=(y1*w+x0)*4,o11=(y1*w+x1)*4
    if(!wrap){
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
  return {data,w,h,sample}
}

// Load a clean, opaque, high-detail lamina interior swatch (bled before sharpen
// so zero dark border halo can ever leak from leaf margins).
async function loadOpaqueLamina(name,leftF,topF,wF,hF,sz){
  const m=await sharp(join(mitSources,name+'.png')).metadata()
  const raw=await sharp(join(mitSources,name+'.png'))
    .extract({
      left:Math.round(m.width*leftF),top:Math.round(m.height*topF),
      width:Math.round(m.width*wF),height:Math.round(m.height*hF)
    })
    .resize(sz,sz,{fit:'cover',kernel:'lanczos3'})
    .ensureAlpha().raw().toBuffer()
  for(let i=0;i<sz*sz;i++)if(raw[i*4+3]<240)raw[i*4+3]=0
  const filled=bleed(raw,sz,64)
  const buf=await sharp(filled,{raw:{width:sz,height:sz,channels:4}})
    .removeAlpha().sharpen({sigma:.75,m1:.6,m2:1.3}).raw().toBuffer()
  let sum=0
  for(let i=0;i<sz*sz;i++)sum+=buf[i*3]*.30+buf[i*3+1]*.58+buf[i*3+2]*.12
  const meanLum=sum/(sz*sz)
  const sample=(u,v,mirror=false)=>{
    let uu,vv
    if(mirror){
      const cu=Math.abs(((u%2)+2)%2)
      const cv=Math.abs(((v%2)+2)%2)
      uu=cu>1?2-cu:cu
      vv=cv>1?2-cv:cv
    }else{
      uu=clamp(u,0,1);vv=clamp(v,0,1)
    }
    const fx=uu*(sz-1),fy=vv*(sz-1)
    const x0=Math.floor(fx),y0=Math.floor(fy)
    const x1=Math.min(sz-1,x0+1),y1=Math.min(sz-1,y0+1)
    const tx=fx-x0,ty=fy-y0
    const o00=(y0*sz+x0)*3,o10=(y0*sz+x1)*3,o01=(y1*sz+x0)*3,o11=(y1*sz+x1)*3
    return [
      mix(mix(buf[o00],buf[o10],tx),mix(buf[o01],buf[o11],tx),ty),
      mix(mix(buf[o00+1],buf[o10+1],tx),mix(buf[o01+1],buf[o11+1],tx),ty),
      mix(mix(buf[o00+2],buf[o10+2],tx),mix(buf[o01+2],buf[o11+2],tx),ty)
    ]
  }
  return {buf,sz,meanLum,sample}
}

// Extract a crisp MIT photographic pinnatifid fern blade segment directly from
// swordpair.png's upper apices (which naturally carry deeply incised, finely
// toothed fern lobes along a delicate central vein — genuine photographic
// pinnule structure with real fern cuticle and forked venation!).
async function extractSwordPinnule(srcFile,leftF,topF,wF,hF,outW,outH){
  const m=await sharp(srcFile).metadata()
  const {data,info}=await sharp(srcFile)
    .extract({
      left:Math.round(m.width*leftF),top:Math.round(m.height*topF),
      width:Math.round(m.width*wF),height:Math.round(m.height*hF)
    })
    .resize(outW,outH,{fit:'fill',kernel:'lanczos3'})
    .ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const w=info.width,h=info.height
  let lumSum=0,nPx=0
  for(let i=0;i<w*h;i++){
    if(data[i*4+3]>160){
      lumSum+=data[i*4]*.30+data[i*4+1]*.58+data[i*4+2]*.12
      nPx++
    }
  }
  const meanLum=nPx?lumSum/nPx:95
  const sample=(u,v)=>{
    if(u<0||u>1||v<0||v>1)return [0,0,0,0]
    const fx=u*(w-1),fy=v*(h-1)
    const x0=Math.floor(fx),y0=Math.floor(fy)
    const x1=Math.min(w-1,x0+1),y1=Math.min(h-1,y0+1)
    const tx=fx-x0,ty=fy-y0
    const o00=(y0*w+x0)*4,o10=(y0*w+x1)*4,o01=(y1*w+x0)*4,o11=(y1*w+x1)*4
    const a00=data[o00+3],a10=data[o10+3],a01=data[o01+3],a11=data[o11+3]
    const a=mix(mix(a00,a10,tx),mix(a01,a11,tx),ty)
    if(a<2)return [0,0,0,0]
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
  return {data,w,h,meanLum,sample}
}

function blendPx(buf,W,H,px,py,r,g,b,a){
  if(px<0||py<0||px>=W||py>=H||a<=1)return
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

// Grade real photographed fern pixels (swordpair.png + lamina micro-cuticle) into
// authentic Pacific Northwest Athyrium filix-femina bright fresh yellow-green while
// preserving natural pale veins, dark mesophyll crevices, cuticle sheen, and patina.
function gradeLadyfernTissue(sr,sg,sb,srcMean,lamina,u,v,stage,tAlong,distMid){
  const [lr,lg,lb]=lamina.sample(u*1.5+stage.seed*.07,v*1.5+stage.seed*.11,true)
  const sLum=sr*.30+sg*.58+sb*.12
  const lLum=lr*.30+lg*.58+lb*.12
  const micro=(sLum-srcMean)/48*.76+(lLum-lamina.meanLum)/54*.46
  const veinBoost=clamp((sLum-srcMean-5)/30,0,1)*.56+clamp((lLum-lamina.meanLum-9)/34,0,1)*.26
  const isPatina=stage.patina>0?clamp((lr-lg*.92)/22,0,1)*stage.patina:0

  const baseR=mix(stage.baseRgb[0],stage.tipRgb[0],tAlong)
  const baseG=mix(stage.baseRgb[1],stage.tipRgb[1],tAlong)
  const baseB=mix(stage.baseRgb[2],stage.tipRgb[2],tAlong)

  const gain=clamp(.89+.36*micro-.06*distMid,.54,1.38)
  let r=baseR*gain
  let g=baseG*gain
  let b=baseB*gain

  // Crisp pale yellow-green fern veins & costules preserved from source scans
  r=mix(r,stage.veinRgb[0],veinBoost*.50)
  g=mix(g,stage.veinRgb[1],veinBoost*.50)
  b=mix(b,stage.veinRgb[2],veinBoost*.50)

  if(isPatina>0){
    r=mix(r,126,isPatina*.42)
    g=mix(g,94,isPatina*.42)
    b=mix(b,44,isPatina*.42)
  }
  return [r,g,b]
}

// Stamp a slender tapering photographic costa / rachis textured from real MIT lamina
function stampPhotoCosta(buf,W,H,x0,y0,x1,y1,r0,r1,curveAmp,lamina,stage){
  const dx=x1-x0,dy=y1-y0,len=Math.hypot(dx,dy)
  if(len<1)return
  const nx=-dy/len,ny=dx/len
  const steps=Math.max(12,Math.ceil(len*1.6))
  for(let s=0;s<=steps;s++){
    const t=s/steps
    const bend=Math.sin(t*Math.PI)*curveAmp
    const cx=mix(x0,x1,t)+nx*bend
    const cy=mix(y0,y1,t)+ny*bend
    const rad=mix(r0,r1,Math.pow(t,.76))
    const pxLo=Math.max(0,Math.floor(cx-rad-1.5)),pxHi=Math.min(W-1,Math.ceil(cx+rad+1.5))
    const pyLo=Math.max(0,Math.floor(cy-rad-1.5)),pyHi=Math.min(H-1,Math.ceil(cy+rad+1.5))
    for(let py=pyLo;py<=pyHi;py++)for(let px=pxLo;px<=pxHi;px++){
      const d=Math.hypot(px+.5-cx,py+.5-cy)
      if(d>rad+1.2)continue
      const a=byte(clamp((rad+1.2-d)/1.6)*255)
      const [lr,lg,lb]=lamina.sample((px/W)*2.2,(py/H)*2.2,true)
      const lMod=(lr*.3+lg*.58+lb*.12)/lamina.meanLum
      const cyl=.76+.30*(1-clamp(d/Math.max(.5,rad)))
      const cRgb=stage.costaRgb
      const sh=cyl*clamp(.84+.20*lMod,.68,1.24)
      blendPx(buf,W,H,px,py,cRgb[0]*sh,cRgb[1]*sh,cRgb[2]*sh,a)
    }
  }
}

// Stamp one genuine MIT photographic doubly-incised pinnule (extracted directly
// from swordpair.png's real pinnatifid fern apex!) onto a supersampled pinna canvas.
function stampPhotoPinnule(buf,W,H,pinnuleSrc,lamina,stage,opt){
  const {
    bx,by,angle,len,wid,curve=0,flipX=false,
    tPinna=.5,vCropTop=.03,vCropBot=.96,alphaBoost=1.14
  }=opt
  const ca=Math.cos(angle),sa=Math.sin(angle)
  const pad=Math.ceil(Math.hypot(len,wid))+4
  const x0=Math.max(0,Math.floor(bx-pad)),x1=Math.min(W-1,Math.ceil(bx+pad))
  const y0=Math.max(0,Math.floor(by-pad)),y1=Math.min(H-1,Math.ceil(by+pad))

  for(let py=y0;py<=y1;py++){
    for(let px=x0;px<=x1;px++){
      const rx=px+.5-bx,ry=py+.5-by
      const along=rx*ca+ry*sa
      if(along<-2.5||along>len+2)continue
      const t=clamp(along/len,0,1)
      const bend=curve*t*t*len
      const across=(-rx*sa+ry*ca)-bend
      const uNorm=across/Math.max(1e-4,wid)
      if(Math.abs(uNorm)>.56)continue

      // Slight oblong-lanceolate pinnule fullness with real photographed incisions
      const basePinch=mix(1.10,.94,ramp(0,.28,t))
      const su=.5+uNorm*basePinch*(flipX?-1:1)
      const sv=mix(vCropBot,vCropTop,t)
      if(su<0||su>1||sv<0||sv>1)continue

      const [sr,sg,sb,sa0]=pinnuleSrc.sample(su,sv)
      if(sa0<16)continue
      const baseFade=ramp(-.05,.06,along/len)
      const a=byte(clamp(sa0*alphaBoost*baseFade,0,255))
      if(a<16)continue

      const [r,g,b]=gradeLadyfernTissue(
        sr,sg,sb,pinnuleSrc.meanLum,lamina,
        px/W,py/H,stage,clamp(tPinna*.68+t*.32),Math.abs(uNorm)*2
      )
      const baseAO=mix(.86,1.03,ramp(0,.24,t))
      blendPx(buf,W,H,px,py,r*baseAO,g*baseAO,b*baseAO,a)
    }
  }
}

// Keep main connected silhouette in a cutout cell (eliminates stray 1-2px specks).
function cleanCutoutCell(buf,W,H,alphaFloor=54,alphaCeil=160){
  for(let i=0;i<W*H;i++){
    const a=buf[i*4+3]
    if(a<=alphaFloor)buf[i*4+3]=0
    else buf[i*4+3]=byte(clamp((a-alphaFloor)/(alphaCeil-alphaFloor))*255)
  }
  const seen=new Uint8Array(W*H)
  const q=new Int32Array(W*H)
  const comps=[]
  for(let i=0;i<W*H;i++){
    if(seen[i]||buf[i*4+3]<128)continue
    let h=0,t=0
    q[t++]=i;seen[i]=1
    const members=[]
    while(h<t){
      const k=q[h++],cx=k%W,cy=(k-cx)/W
      members.push(k)
      for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
        if(!dx&&!dy)continue
        const nx=cx+dx,ny=cy+dy
        if(nx<0||nx>=W||ny<0||ny>=H)continue
        const ni=ny*W+nx
        if(!seen[ni]&&buf[ni*4+3]>=128){seen[ni]=1;q[t++]=ni}
      }
    }
    comps.push(members)
  }
  comps.sort((a,b)=>b.length-a.length)
  const minKeep=Math.max(20,Math.floor((comps[0]?.length??0)*.02))
  for(let ci=1;ci<comps.length;ci++){
    if(comps[ci].length<minKeep){
      for(const k of comps[ci])buf[k*4+3]=0
    }
  }
  for(let i=0;i<W*H;i++){
    const a=buf[i*4+3]
    if(a>0&&a<128){
      const cx=i%W,cy=(i-cx)/W
      let near=false
      for(let dy=-1;dy<=1&&!near;dy++)for(let dx=-1;dx<=1;dx++){
        const nx=cx+dx,ny=cy+dy
        if(nx>=0&&nx<W&&ny>=0&&ny<H&&buf[(ny*W+nx)*4+3]>=128)near=true
      }
      if(!near)buf[i*4+3]=0
    }
  }
}

function downsample2x(hi,hiW,hiH){
  const outW=hiW>>1,outH=hiH>>1
  const out=Buffer.alloc(outW*outH*4)
  for(let y=0;y<outH;y++)for(let x=0;x<outW;x++){
    let sr=0,sg=0,sb=0,sa=0,wSum=0
    for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++){
      const o=((y*2+dy)*hiW+(x*2+dx))*4
      const a=hi[o+3]
      sa+=a
      if(a>0){sr+=hi[o]*a;sg+=hi[o+1]*a;sb+=hi[o+2]*a;wSum+=a}
    }
    const dst=(y*outW+x)*4
    if(wSum>0){
      out[dst]=byte(sr/wSum)
      out[dst+1]=byte(sg/wSum)
      out[dst+2]=byte(sb/wSum)
      out[dst+3]=byte(sa*.25)
    }
  }
  return out
}

// Render ONE 2x-supersampled (256x512 -> 128x256) photographic doubly-pinnate
// Athyrium filix-femina pinna lane oriented vertically: base at bottom (y=hiH*0.975)
// -> delicate continuous lacy acuminate tip at top (y=hiH*0.028).
function buildPhotoPinnaLane(pinnuleA,pinnuleB,lamina,stage){
  const hiW=256,hiH=512
  const hi=Buffer.alloc(hiW*hiH*4)
  const r=random('ladyfern-pinna-lane',stage.seed)
  const cx=hiW*.5,yBot=hiH*.982,yTop=hiH*.028
  const spanY=yBot-yTop
  const costaCurve=stage.curve*hiW

  // 1. Sturdy pale yellow-green central costa fusing cleanly from rachis to tip
  stampPhotoCosta(hi,hiW,hiH,cx,yBot,cx,yTop,stage.costaR0,stage.costaR1,costaCurve,lamina,stage)

  // 2. Dense alternating pairs of genuine photographed deeply-incised pinnules
  //    reaching smoothly all the way into the terminal apex (zero bare upper gap!)
  const pairs=stage.pairs
  for(let i=0;i<pairs;i++){
    const t=i/Math.max(1,pairs-1)
    // Broad lower-mid pinna tapering smoothly into fine apical pinnules
    const env=stage.maxReach*(.84*Math.pow(1-t*.82,.68)*(.84+.28*Math.sin(Math.pow(t,.52)*Math.PI))+.16*(1-t*.88))
    for(const side of [-1,1]){
      const stagger=side>0?(.40/pairs):0
      const tp=clamp(t+stagger,0,.97)
      if(tp>.96&&side>0)continue
      const py=mix(yBot-spanY*.03,yTop+spanY*.075,tp)
      const px=cx+Math.sin(tp*Math.PI)*costaCurve+side*(mix(stage.costaR0,stage.costaR1,tp)*.25)
      const forwardPitch=mix(1.26,.64,tp)+r(-.06,.06)
      const angle=side>0?(-Math.PI*.5+forwardPitch):(-Math.PI*.5-forwardPitch)
      const pLen=env*hiW*r(.93,1.08)*(tp<.08?stage.basalBoost:1)
      const pWid=pLen*mix(.46,.56,tp)*stage.pinnuleWidthMul*r(.94,1.06)
      const src=(i+side)&1?pinnuleA:pinnuleB
      stampPhotoPinnule(hi,hiW,hiH,src,lamina,stage,{
        bx:px,by:py,angle,len:pLen,wid:pWid,
        curve:side*r(-.04,.10),flipX:side<0,
        tPinna:tp,
        vCropTop:.03,
        vCropBot:mix(.92,.64,tp),
        alphaBoost:1.18
      })
    }
  }

  // 3. Delicate photographed lacy pinnatifid terminal apex fusing seamlessly at top
  stampPhotoPinnule(hi,hiW,hiH,pinnuleA,lamina,stage,{
    bx:cx+Math.sin(.92*Math.PI)*costaCurve,by:yTop+spanY*.135,
    angle:-Math.PI*.5+stage.curve*.25,
    len:spanY*.13,wid:hiW*.22,curve:0,flipX:false,
    tPinna:.96,vCropTop:.02,vCropBot:.72,alphaBoost:1.20
  })

  const out=downsample2x(hi,hiW,hiH)
  cleanCutoutCell(out,128,256,50,154)
  return out
}

// Render Q2 (512x512 -> 256x256): Slender, lacy, color-matched photographic
// acuminate upper Lady fern frond apex (exact visual continuity with mid-blade
// pinnae — airy alternating pinnae tapering gracefully into a weeping point!).
function buildPhotoApexCell(pinnuleA,pinnuleB,lamina,stage){
  const hiW=512,hiH=512
  const hi=Buffer.alloc(hiW*hiH*4)
  const r=random('ladyfern-apex-cell',409)
  const cx=hiW*.5,yBot=hiH*.982,yTop=hiH*.026
  const spanY=yBot-yTop

  // Slender tapering pale straw-green upper rachis
  stampPhotoCosta(hi,hiW,hiH,cx,yBot,cx,yTop,4.8,1.5,5,lamina,stage)

  // 8 slender alternating pairs tapering smoothly from lower-apex width -> gossamer point
  const pairs=8
  for(let i=0;i<pairs;i++){
    const t=i/(pairs-1)
    // Sleek acuminate diamond-lanceolate taper (NOT a broad clumped triangle!)
    const reach=hiW*(.36*Math.pow(1-t*.88,.96))
    for(const side of [-1,1]){
      const stag=side>0?(.42/pairs):0
      const tp=clamp(t+stag,0,.95)
      if(tp>.93&&side>0)continue
      const py=mix(yBot-spanY*.05,yTop+spanY*.10,tp)
      const px=cx+Math.sin(tp*Math.PI)*5
      const sweep=mix(1.04,.54,tp)+r(-.05,.05)
      const pAng=side>0?(-Math.PI*.5+sweep):(-Math.PI*.5-sweep)
      const pLen=reach*r(.93,1.07)
      const tipX=px+Math.cos(pAng)*pLen,tipY=py+Math.sin(pAng)*pLen

      if(pLen>68){
        // Lower apex pinnae: delicate costa + spaced incised photographed pinnules
        stampPhotoCosta(hi,hiW,hiH,px,py,tipX,tipY,2.4,1.0,side*2.5,lamina,stage)
        const subPairs=Math.max(4,Math.round(pLen/24))
        for(let k=0;k<subPairs;k++){
          const u=k/Math.max(1,subPairs-1)
          const sx=mix(px,tipX,u*.84),sy=mix(py,tipY,u*.84)
          const sLen=pLen*(.25*(1-.54*u)+.07)*r(.92,1.08)
          for(const s2 of [-1,1]){
            const a2=pAng+s2*mix(1.10,.64,u)
            stampPhotoPinnule(hi,hiW,hiH,(k+i)&1?pinnuleA:pinnuleB,lamina,stage,{
              bx:sx,by:sy,angle:a2,len:sLen,wid:sLen*.54,
              curve:0,flipX:s2<0,tPinna:clamp(tp*.55+u*.45),
              vCropTop:.04,vCropBot:.78,alphaBoost:1.16
            })
          }
        }
        stampPhotoPinnule(hi,hiW,hiH,pinnuleA,lamina,stage,{
          bx:mix(px,tipX,.76),by:mix(py,tipY,.76),angle:pAng,
          len:pLen*.28,wid:pLen*.14,curve:0,flipX:side<0,
          tPinna:tp,vCropTop:.03,vCropBot:.66,alphaBoost:1.16
        })
      }else{
        // Uppermost tiny pinnae: direct photographed incised fern blade lobes
        stampPhotoPinnule(hi,hiW,hiH,(i+side)&1?pinnuleA:pinnuleB,lamina,stage,{
          bx:px,by:py,angle:pAng,len:pLen*1.12,wid:pLen*.48,
          curve:side*.05,flipX:side<0,tPinna:tp,
          vCropTop:.03,vCropBot:.84,alphaBoost:1.18
        })
      }
    }
  }

  // Delicate weeping terminal acuminate tip
  stampPhotoPinnule(hi,hiW,hiH,pinnuleB,lamina,stage,{
    bx:cx,by:yTop+spanY*.145,angle:-Math.PI*.5,
    len:spanY*.14,wid:hiW*.15,curve:0,flipX:false,
    tPinna:.98,vCropTop:.02,vCropBot:.70,alphaBoost:1.20
  })

  const out=downsample2x(hi,hiW,hiH)
  cleanCutoutCell(out,256,256,50,154)
  return out
}

// Render Q3 (256x256): Seamless photographic stipe-to-rachis gradient strip,
// silky coiled fiddlehead crosier fabric (zero wrap seams!), and 3 fibrous
// ragged-edged dark mahogany/tawny papery basal chaff scales (paleae)!
function buildCrownAndStemCell(barkPhoto,driftPhoto,mossPhoto,flushLam,patinaLam){
  const W=256,H=256
  const buf=Buffer.alloc(W*H*4)

  // 1. Left column (x 4..78, y 4..252 -> u 0.508..0.652, v 0.508..0.992):
  //    Opaque photographic 3D stipe & grooved rachis continuous gradient!
  //    Smooth fibrous bark+drift transition (ZERO blocky threshold squares!).
  for(let y=4;y<252;y++){
    const t=1-(y-4)/248 // 0=soil base -> 1=frond apex
    for(let x=4;x<78;x++){
      const u=(x-4)/74
      const [br,bg,bb]=barkPhoto.sample(u*.85,t*1.4,true)
      const [dr,dg,db]=driftPhoto.sample(u*1.2,t*2.8,true)
      const [fr,fg,fb]=flushLam.sample(.30+u*.40,.24+t*.52,false)
      const bLum=(br*.3+bg*.58+bb*.12)/255
      const dLum=(dr*.3+dg*.58+db*.12)/255
      const fLum=(fr*.3+fg*.58+fb*.12)/255

      // Organic fibrous height-modulated transition from dark scaly chestnut base
      // into warm olive-straw and pale chartreuse-green grooved upper rachis!
      const transitionShift=(dLum-.5)*.10+(bLum-.5)*.08
      const greenT=ramp(.13,.42,t+transitionShift)
      // Subtle elongated scaly streaks on lower stipe (continuous smooth fiber, not blocks!)
      const streak=ramp(.54,.82,1-bLum)*ramp(.42,.04,t)*(0.5+0.5*dLum)
      // Adaxial central groove shading along u ≈ 0.5
      const groove=Math.exp(-(((u-.5)/.13)**2))*ramp(.22,.46,t)
      const ridge=Math.exp(-(((Math.abs(u-.5)-.17)/.09)**2))*ramp(.22,.46,t)

      const darkR=mix(34,82,bLum*.52+dLum*.48)
      const darkG=mix(22,52,bLum*.52+dLum*.48)
      const darkB=mix(14,32,bLum*.52+dLum*.48)

      const strawGain=clamp(.78+.34*dLum+.16*(fLum-.42),.68,1.22)
      const strawR=146*strawGain
      const strawG=176*strawGain
      const strawB=82*strawGain

      let r=mix(darkR,strawR,greenT)
      let g=mix(darkG,strawG,greenT)
      let b=mix(darkB,strawB,greenT)
      r=r*(1-.17*groove+.07*ridge)
      g=g*(1-.14*groove+.07*ridge)
      b=b*(1-.15*groove+.05*ridge)
      // Smooth fibrous dark chestnut chaff streaks climbing lower stipe
      r=mix(r,46,streak*.55);g=mix(g,28,streak*.55);b=mix(b,16,streak*.55)

      const o=(y*W+x)*4
      buf[o]=byte(r);buf[o+1]=byte(g);buf[o+2]=byte(b);buf[o+3]=255
    }
  }

  // 2. Upper-right (x 100..248, y 8..116 -> u 0.695..0.984, v 0.516..0.727):
  //    Seamless opaque photographic coiled young fiddlehead crosier fabric!
  //    Sampled strictly inside [0.22..0.78] interior of flush.png (ZERO seams!)
  //    blended with fine silky golden-russet bark/drift hairs & scales.
  for(let y=8;y<116;y++){
    const v=(y-8)/108
    for(let x=100;x<248;x++){
      const u=(x-100)/148
      const [fr,fg,fb]=flushLam.sample(.25+u*.50,.22+v*.56,false)
      const [dr,dg,db]=driftPhoto.sample(u*1.8,v*3.2,true)
      const [br,bg,bb]=barkPhoto.sample(u*1.4,v*2.2,true)
      const fLum=(fr*.3+fg*.58+fb*.12)/255
      const dLum=(dr*.3+dg*.58+db*.12)/255
      const bLum=(br*.3+bg*.58+bb*.12)/255
      // Silky bright yellow-green young crosier stem with fine longitudinal tawny scales
      const fineScale=ramp(.54,.84,(1-bLum)*.55+dLum*.45)*ramp(.12,.88,v)
      const baseG=clamp(.84+.34*fLum+.16*(dLum-.5),.68,1.24)
      let r=mix(144*baseG,122*(.65+.55*dLum),fineScale*.48)
      let g=mix(186*baseG,84*(.65+.55*dLum),fineScale*.48)
      let b=mix(66*baseG,40*(.65+.55*dLum),fineScale*.48)
      const o=(y*W+x)*4
      buf[o]=byte(r);buf[o+1]=byte(g);buf[o+2]=byte(b);buf[o+3]=255
    }
  }

  // 3. Lower-right (x 100..248, y 134..248 -> u 0.695..0.984, v 0.762..0.984):
  //    Three shaggy, ragged-edged, fibrous dark mahogany & warm golden-chestnut
  //    papery basal chaff scales (paleae) derived from bark + drift + patina + moss!
  const scales=[
    {cx:124,yBot:242,yTop:140,halfW:19,curve:-6,dark:[58,34,20],edge:[164,108,58],seed:11},
    {cx:174,yBot:242,yTop:138,halfW:21,curve:4,dark:[72,44,24],edge:[184,126,68],seed:29},
    {cx:224,yBot:242,yTop:144,halfW:18,curve:7,dark:[48,30,18],edge:[148,96,52],seed:53}
  ]
  for(const sc of scales){
    const span=sc.yBot-sc.yTop
    for(let y=sc.yTop-2;y<=sc.yBot+2;y++){
      const t=clamp((sc.yBot-y)/span,0,1)
      const midX=sc.cx+Math.sin(t*Math.PI)*sc.curve
      // Slender tapering lance-acuminate fern palea with natural papery edge irregularity
      const ragged=1+.18*(noise(t*14,sc.seed,401)-.5)+.10*(noise(t*30,sc.seed+7,613)-.5)
      const env=sc.halfW*Math.pow(1-t,.96)*(.76+.36*Math.sin(Math.pow(t,.45)*Math.PI))*ragged
      for(let x=Math.floor(midX-env-2);x<=Math.ceil(midX+env+2);x++){
        if(x<100||x>=248||y<134||y>=248)continue
        const dx=Math.abs(x+.5-midX)
        const edge=(env-dx)
        if(edge<-1.1)continue
        const a=byte(clamp((edge+1.1)/1.8)*255)
        const uLocal=.5+(x-midX)/(sc.halfW*2)
        const [br,bg,bb]=barkPhoto.sample(uLocal*1.6+sc.seed*.1,t*1.8,true)
        const [dr,dg,db]=driftPhoto.sample(uLocal*2.6,t*3.2,true)
        const [pr,pg,pb]=patinaLam.sample(.30+clamp(uLocal,0,1)*.40,.25+t*.50,false)
        const [mr,mg,mb]=mossPhoto.sample(uLocal*.8,t*.8,true)
        const fib=(dr*.3+dg*.58+db*.12)/255
        const brk=(br*.3+bg*.58+bb*.12)/255
        const pat=(pr*.3+pg*.58+pb*.12)/255
        const rim=ramp(.38,.94,dx/Math.max(1,env))
        const lum=clamp(.60+.62*(brk*.42+fib*.44+pat*.14),.46,1.28)
        const r=mix(sc.dark[0],sc.edge[0],rim*.76+t*.28)*lum
        const g=mix(sc.dark[1],sc.edge[1],rim*.76+t*.28)*lum
        const b=mix(sc.dark[2],sc.edge[2],rim*.76+t*.28)*lum
        const soilMoss=ramp(.20,0,t)*.20
        blendPx(buf,W,H,x,y,mix(r,mr*.55,soilMoss),mix(g,mg*.58,soilMoss),mix(b,mb*.45,soilMoss),a)
      }
    }
  }

  return buf
}

async function compileLadyfernAtlas(outFile){
  const W=512,cell=256
  const out=Buffer.alloc(W*W*4)
  const swordFile=join(mitSources,'swordpair.png')

  const [
    pinnuleLeft,pinnuleRight,
    flushLam,salalLam,patinaLam,willowLam,
    barkPhoto,driftPhoto,mossPhoto
  ]=await Promise.all([
    extractSwordPinnule(swordFile,.218,.034,.166,.225,160,260),
    extractSwordPinnule(swordFile,.616,.044,.166,.225,160,260),
    loadOpaqueLamina('flush',.26,.20,.48,.60,256),
    loadOpaqueLamina('salal',.26,.20,.48,.60,256),
    loadOpaqueLamina('patina',.26,.20,.48,.60,256),
    loadOpaqueLamina('willow',.36,.18,.28,.64,256),
    loadMitRGBA('bark',256,256),
    loadMitRGBA('drift',256,256),
    loadMitRGBA('moss',256,256)
  ])

  // Calibrated Pacific Northwest Athyrium filix-femina bright yellow-green palettes
  // with cohesive value continuity between mid-blade pinnae (Q0/Q1) and apex (Q2)!
  const matureStage={
    seed:101,pairs:13,maxReach:.47,basalBoost:1.06,pinnuleWidthMul:1.12,curve:.018,
    costaR0:3.8,costaR1:1.5,patina:.10,
    baseRgb:[98,158,44],tipRgb:[156,204,64],veinRgb:[200,226,118],costaRgb:[162,188,88]
  }
  const flushStage={
    seed:211,pairs:13,maxReach:.46,basalBoost:1.04,pinnuleWidthMul:1.06,curve:-.020,
    costaR0:3.6,costaR1:1.4,patina:0,
    baseRgb:[116,178,48],tipRgb:[178,220,72],veinRgb:[214,236,130],costaRgb:[176,202,94]
  }
  const patinaStage={
    seed:307,pairs:12,maxReach:.46,basalBoost:1.05,pinnuleWidthMul:1.12,curve:.016,
    costaR0:3.8,costaR1:1.5,patina:.55,
    baseRgb:[84,136,42],tipRgb:[138,182,58],veinRgb:[178,204,106],costaRgb:[148,172,82]
  }
  const basalStage={
    seed:419,pairs:9,maxReach:.45,basalBoost:.98,pinnuleWidthMul:1.18,curve:-.014,
    costaR0:4.0,costaR1:1.6,patina:.18,
    baseRgb:[90,146,42],tipRgb:[146,192,60],veinRgb:[188,214,110],costaRgb:[154,178,84]
  }
  // Exact luminance/hue match to mature/flush mid-blade pinnae so apex joins seamlessly!
  const apexStage={
    seed:521,patina:.06,
    baseRgb:[102,162,45],tipRgb:[162,208,66],veinRgb:[202,228,120],costaRgb:[164,190,88]
  }

  const lane0=buildPhotoPinnaLane(pinnuleLeft,pinnuleRight,salalLam,matureStage)
  const lane1=buildPhotoPinnaLane(pinnuleRight,pinnuleLeft,flushLam,flushStage)
  const lane2=buildPhotoPinnaLane(pinnuleLeft,pinnuleRight,patinaLam,patinaStage)
  const lane3=buildPhotoPinnaLane(pinnuleRight,pinnuleLeft,willowLam,basalStage)

  const packPair=(leftBuf,rightBuf)=>{
    const q=Buffer.alloc(cell*cell*4)
    for(let y=0;y<cell;y++){
      leftBuf.copy(q,(y*cell)*4,y*128*4,(y+1)*128*4)
      rightBuf.copy(q,(y*cell+128)*4,y*128*4,(y+1)*128*4)
    }
    return bleed(q,cell,10)
  }

  const q0=packPair(lane0,lane1)
  const q1=packPair(lane2,lane3)
  const q2=bleed(buildPhotoApexCell(pinnuleLeft,pinnuleRight,salalLam,apexStage),cell,10)
  const q3=bleed(buildCrownAndStemCell(barkPhoto,driftPhoto,mossPhoto,flushLam,patinaLam),cell,10)

  const blit=(src,ox,oy)=>{
    for(let y=0;y<cell;y++)src.copy(out,((oy+y)*W+ox)*4,y*cell*4,(y+1)*cell*4)
  }
  blit(q0,0,0)
  blit(q1,cell,0)
  blit(q2,0,cell)
  blit(q3,cell,cell)

  await rawImage(out,W,4).png().toFile(outFile)
  return {file:'ladyfern.cutout.png',width:W,height:W}
}

export const atlasGroups={
  'ladyfern-leaves':{
    file:'ladyfern.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    windGrid:2,
    sources:['swordpair','salal','flush','patina','willow','moss','bark','drift'],
    compile:dir=>compileLadyfernAtlas(join(dir,'ladyfern.cutout.png'))
  }
}

export const spec={
  id:'ladyfern',label:'Lady fern',scientific:'Athyrium filix-femina',biome:'temperate',
  archetype:'fern',layer:'ground',generators:['leaf-axis'],variants:[0,1,2],
  atlas:['ladyfern-leaves','pnw-bark'],
  foliageMat:'ladyfern',woodMat:'pnwbark',barkStrip:3,leafSlot:0,
  ranges:[4.4,11.5,26],pitch:.92,crownRadius:.28,stemRadius:.02,soilDepth:.16,
  niche:{dy:[.18,8],slope:[0,.92],moisture:[.58,1],sun:[.05,.65],shade:[.25,1],trail:.35,affinity:'wet-hollow'},
  wind:{stem:.62,branch:.78,flutter:.90,gust:.86,touchRadius:.38},
  transmission:[.44,.74,.96,.30],roughness:{foliage:.79,wood:.88},
  forms:[
    {fronds:15,height:.78,width:.31,curl:1.16,lift:1.40,dimorphic:false,tint:[.99,1.02,.96]},
    {fronds:18,height:1.02,width:.35,curl:1.36,lift:1.30,dimorphic:false,tint:[.96,1.00,.95]},
    {fronds:12,height:.56,width:.26,curl:1.08,lift:1.42,dimorphic:false,tint:[1.01,1.04,.97]}
  ],
  estMeshKiB:276,libraryMeshKiB:590
}

// ============================================================================
// 2. Lady Fern 3D Anatomical Builders (isolated inside ladyfern.mjs)
// ============================================================================

const PINNA_RECTS=[
  [.008,.010,.242,.490], // 0: mature mid-blade doubly-pinnate pinna
  [.258,.010,.492,.490], // 1: fresh bright spring-flush pinna
  [.508,.010,.742,.490], // 2: aged woodland patina pinna
  [.758,.010,.992,.490]  // 3: shortened basal/lower pinna
]
const APEX_RECT=[.012,.512,.488,.988]   // Q2: slender lacy acuminate upper frond apex
const STIPE_UV=[.520,.516,.640,.984]    // Q3 left: chestnut-base -> pale straw-green grooved rachis
const CROSIER_UV=[.712,.528,.968,.714]  // Q3 upper-right: coiled fiddlehead crosier fabric
const CHAFF_RECTS=[
  [.704,.766,.786,.974], // dark mahogany fibrous palea scale 1
  [.798,.764,.886,.974], // warm chestnut-tawny fibrous palea scale 2
  [.896,.772,.978,.974]  // deep espresso fibrous palea scale 3
]

// Emit a slender 3D grooved stipe & tapering central rachis onto the cutout
// surface using the opaque Q3 left photographic gradient strip.
function emitGroovedRachis(surf,path,radii,sides,windFn,opt={}){
  const segs=path.length-1
  const [uLo,vTop,uHi,vBot]=opt.uv??STIPE_UV
  const uMid=(uLo+uHi)*.5
  const grooveDepth=opt.groove??.26
  const pointed=opt.pointed!==false
  const colFn=typeof opt.color==='function'?opt.color:()=>opt.color??[1,1,1]

  let prevTan=null,upAxis=null
  const ringStarts=[]
  for(let i=0;i<=segs;i++){
    const p=path[i],t=i/segs
    const before=Math.max(0,i-1),after=Math.min(segs,i+1)
    const tan=path[after].clone().sub(path[before]).normalize()
    const slope=(radii[before]-radii[after])/Math.max(1e-5,path[after].distanceTo(path[before]))
    if(!upAxis){
      upAxis=opt.upHint?opt.upHint.clone():(Math.abs(tan.y)>.92?point(1,0,0):UP.clone())
    }else{
      const cross=point().crossVectors(prevTan,tan)
      const sinA=cross.length()
      if(sinA>1e-6)upAxis.applyAxisAngle(cross.divideScalar(sinA),Math.atan2(sinA,clamp(prevTan.dot(tan),-1,1)))
    }
    upAxis.addScaledVector(tan,-upAxis.dot(tan)).normalize()
    prevTan=tan.clone()
    const rightAxis=point().crossVectors(tan,upAxis).normalize()

    const vCoord=mix(vBot,vTop,t)
    const w=windFn(t,p,i)
    const col=colFn(t,p,i)

    if(pointed&&i===segs){
      const prev=ringStarts[i-1]
      const tip=surf.vertex(p,tan,uMid,vTop,col,w)
      for(let k=0;k<sides;k++){
        const nextK=(k+1)%sides
        surf.i.push(prev+k,prev+nextK,tip)
      }
      continue
    }

    const rStart=surf.count
    ringStarts.push(rStart)
    for(let k=0;k<sides;k++){
      const frac=k/sides
      const ang=frac*TAU
      const ca=Math.cos(ang),sa=Math.sin(ang)
      const dir=upAxis.clone().multiplyScalar(ca).addScaledVector(rightAxis,sa)
      const groovePinch=ca>0?(1-grooveDepth*ca*ca*ramp(.12,.38,t)):1.06
      const rad=radii[i]*groovePinch
      const q=plus(p,dir,rad)
      const n=plus(dir,tan,slope).normalize()
      const uFrac=sides===3?(k/2):(frac<=.5?frac*2:(1-frac)*2)
      const u=mix(uLo,uHi,uFrac)
      const sh=.90+.12*(.5+.5*ca)
      surf.vertex(q,n,u,vCoord,scale(col,sh),w)
    }
    if(i>0){
      const prev=ringStarts[i-1]
      for(let k=0;k<sides;k++){
        const nk=(k+1)%sides
        surf.quad(prev+k,prev+nk,rStart+nk,rStart+k)
      }
    }
  }
}

// Emit one silky-smooth 3D coiled young fiddlehead crosier (circinate vernation
// spiral) rising from the scaly rhizome crown center with plump curled head!
function emitCoiledCrosier(surf,crownBase,az,height,coilRad,r){
  const ca=Math.cos(az),sa=Math.sin(az)
  const radDir=point(ca,0,sa)
  const sideDir=point(-sa,0,ca)
  const stemSegs=3,coilSegs=13,segs=stemSegs+coilSegs
  const sides=4
  const pts=[],rads=[]
  const turns=1.30 // smooth logarithmic fiddlehead coil!

  // Spiral center sits cleanly tangent to the rising stalk top so there is ZERO elbow kink!
  const stalkTopX=crownBase.x+ca*height*.12
  const stalkTopZ=crownBase.z+sa*height*.12
  const stalkTopY=crownBase.y+height
  const center=point(stalkTopX+ca*coilRad,stalkTopY,stalkTopZ+sa*coilRad)

  for(let i=0;i<=segs;i++){
    if(i<=stemSegs){
      const u=i/stemSegs
      const y=mix(-.012,height,u)
      const lean=u*u*height*.12
      pts.push(point(crownBase.x+ca*lean,crownBase.y+y,crownBase.z+sa*lean))
      rads.push(mix(.0042,.0032,u))
    }else{
      const u=(i-stemSegs)/coilSegs
      const phi=u*turns*TAU
      // Smooth inward-spiraling circinate fiddlehead starting tangent at (-radDir, 0)
      const curR=coilRad*Math.pow(1-u*.74,.88)
      const alongOut=-Math.cos(phi)*curR
      const upOff=Math.sin(phi)*curR
      const latWob=sideDir.clone().multiplyScalar(Math.sin(u*Math.PI)*coilRad*.14)
      pts.push(center.clone()
        .addScaledVector(radDir,alongOut)
        .addScaledVector(UP,upOff)
        .add(latWob))
      const headSwell=1+.20*Math.sin(u*Math.PI*.85)
      rads.push(Math.max(.0016,mix(.0032,.0018,u)*headSwell))
    }
  }
  const col=[r(.96,1.04),r(.98,1.05),r(.94,1.02)]
  emitGroovedRachis(surf,pts,rads,sides,()=>still,{
    uv:CROSIER_UV,groove:.04,pointed:true,color:col
  })
}

// Emit one crisp dark mahogany/tawny fibrous papery basal chaff scale (palea)
// rooted cleanly into the rhizome crown or lower stipe base (_WIND = still).
function emitChaffScale(surf,base,dir,across,len,wid,rectIdx,r){
  const [u0,v0,u1,v1]=CHAFF_RECTS[rectIdx%CHAFF_RECTS.length]
  const d=dir.clone().normalize()
  const ac=across.clone().normalize()
  const nm=point().crossVectors(ac,d).normalize()
  const curl=-len*.22*r(.75,1.25)
  const tip=plus(base,d,len).addScaledVector(nm,curl)
  const col=[r(.94,1.06),r(.94,1.06),r(.92,1.04)]
  const i0=surf.vertex(plus(base,ac,-wid*.46),nm,u0,v1,scale(col,.90),still)
  const i1=surf.vertex(plus(base,ac,wid*.46),nm,u1,v1,scale(col,.90),still)
  const i2=surf.vertex(plus(tip,ac,wid*.24),nm,u1,v0,scale(col,1.06),still)
  const i3=surf.vertex(plus(tip,ac,-wid*.24),nm,u0,v0,scale(col,1.06),still)
  surf.quad(i0,i1,i2,i3)
}

// Emit one individual 3D angled doubly-pinnate pinna attached cleanly ONTO the
// 3D grooved rachis centerline, with natural 3D V-trough dihedral, forward sweep,
// gentle pinna arch, and curved vertex normals.
function emit3DPinna(surf,rect,attach,alongDir,rachisTang,upNormal,len,wid,side,rows,windFn,col){
  const [u0,v0,u1,v1]=rect
  const along=alongDir.clone().normalize()
  let across=rachisTang.clone().addScaledVector(along,-rachisTang.dot(along))
  if(across.lengthSq()<1e-5)across=point().crossVectors(upNormal,along)
  across.normalize()
  let nrm=point().crossVectors(along,across).normalize()
  if(nrm.dot(upNormal)<0){nrm.negate();across.negate()}
  const flip=side<0?-1:1

  // Inset pinna root slightly INTO the 3D rachis so zero gap ever appears at macro zoom!
  const root=plus(attach,along,-Math.min(.004,len*.045))
  const archDrop=-len*(rows>1?.12:.055)
  const camber=wid*.07
  if(!rows){
    // Crop the two transparent upper corners. The pinna tapers to its
    // midrib at the very top of the atlas lane.
    const tip=plus(root,along,len).addScaledVector(nrm,archDrop)
    const w=windFn(0,root)
    const b=surf.vertex(plus(root,across,-.57*wid*flip),nrm,u0,v1,scale(col,.89),w)
    surf.vertex(plus(root,across,.57*wid*flip),nrm,u1,v1,scale(col,.89),w)
    surf.vertex(tip,nrm,(u0+u1)/2,v0,col,windFn(1,tip))
    if(flip>0)surf.i.push(b,b+2,b+1)
    else surf.i.push(b,b+1,b+2)
    return
  }

  for(let j=0;j<=rows;j++){
    const fy=j/rows
    const midPt=plus(root,along,len*fy).addScaledVector(nrm,archDrop*fy*fy)
    const tangSlope=2*archDrop*fy/Math.max(1e-4,len)
    const w=windFn(fy,midPt)
    const sh=mix(.89,1.05,fy)
    for(let i=0;i<=1;i++){
      const sx=(i-.5)*flip
      const q=plus(midPt,across,sx*wid).addScaledVector(nrm,-Math.abs(sx)*camber)
      if(q.y<.008)q.y=.008
      const n=nrm.clone()
        .addScaledVector(along,-tangSlope)
        .addScaledVector(across,sx*.26)
        .normalize()
      const u=mix(u0,u1,i)
      const v=mix(v1,v0,fy)
      surf.vertex(q,n,u,v,scale(col,sh),w)
      if(j>0&&i>0){
        const b=surf.count-1
        if(flip>0)surf.quad(b-3,b-1,b,b-2)
        else surf.quad(b-3,b-2,b,b-1)
      }
    }
  }
}

// Emit the slender 3D V-trough folded acuminate upper frond apex (Q2)
// seamlessly continuing the tapering 3D rachis to a delicate weeping point!
function emit3DFrondApex(surf,spinePts,spineSides,spineUps,baseHalfW,rows,cols,windFn,col){
  const [u0,v0,u1,v1]=APEX_RECT
  const dihedral=.26
  for(let j=0;j<=rows;j++){
    const fy=j/rows
    const fi=fy*(spinePts.length-1),si=Math.min(spinePts.length-2,Math.floor(fi)),fu=fi-si
    const cPt=spinePts[si].clone().lerp(spinePts[si+1],fu)
    const side=spineSides[si].clone().lerp(spineSides[si+1],fu).normalize()
    const up=spineUps[si].clone().lerp(spineUps[si+1],fu).normalize()
    const hw=baseHalfW*mix(1.0,.94,fy)
    const w=windFn(fy,cPt)
    const sh=mix(.92,1.05,fy)
    for(let i=0;i<=cols;i++){
      const uFrac=i/cols,sx=(uFrac-.5)*2
      const vLift=Math.abs(sx)*hw*dihedral
      const q=plus(cPt,side,sx*hw).addScaledVector(up,vLift)
      if(q.y<.008)q.y=.008
      const n=plus(up,side,-sx*dihedral*1.35).normalize()
      surf.vertex(q,n,mix(u0,u1,uFrac),mix(v1,v0,fy),scale(col,sh),w)
      if(j>0&&i>0){
        const b=surf.count-1
        surf.quad(b-cols-2,b-cols-1,b,b-1)
      }
    }
  }
}

// ============================================================================
// 3. Main Per-Species AAA Grower (exported as `grow`)
// ============================================================================

export function grow(species,variant,lod=0,env=null,helpers={}){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const {barkTube,windTuple}=helpers
  const r=random('ladyfern-aaa-v2',variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const leaf=model.part(species.foliageMat)
  const {fronds:baseFronds,height:H,width:W,curl,lift,tint}=form
  const wProf=species.wind

  // -------------------------------------------------------------------------
  // A. Grounded low broad dark scaly perennial rhizome crown (pnwbark < y = 0)
  //    Organic furrowed humus-hugging rootstock — ZERO floating bulb/stump!
  // -------------------------------------------------------------------------
  const rScale=.62+H*.38
  const crownRad=.054*rScale
  const crownTop=.024*rScale
  const rhizomeSides=lod===0?8:lod===1?6:5

  barkTube(wood,
    [
      point(0,-.044*rScale,0),
      point(.003*rScale,-.014*rScale,-.002*rScale),
      point(-.002*rScale,.004*rScale,.002*rScale),
      point(0,.016*rScale,0),
      point(0,crownTop,0)
    ],
    [crownRad*1.36,crownRad*1.28,crownRad*1.12,crownRad*.82,crownRad*.32],
    rhizomeSides,species.barkStrip,{
      cap:true,tile:.11,
      flute:(t,dir,a)=>1+.18*Math.sin(a*3+variant*1.7)+.11*Math.cos(a*5-t*5),
      color:t=>[mix(.14,.25,t),mix(.10,.17,t),mix(.07,.12,t)],
      wind:()=>still
    })

  // Low creeping rootstock shoulders & old frond-base trophopod ridges hugging soil
  const knuckleCount=lod===0?4:0
  for(let k=0;k<knuckleCount;k++){
    const kaz=k*(TAU/knuckleCount)+r(-.35,.35)+variant*.7
    const kLen=crownRad*r(1.18,1.46)
    const ca=Math.cos(kaz),sa=Math.sin(kaz)
    barkTube(wood,
      [
        point(ca*crownRad*.42,.004*rScale,sa*crownRad*.42),
        point(ca*kLen*.72,-.008*rScale,sa*kLen*.72),
        point(ca*kLen,-.038*rScale,sa*kLen)
      ],
      [crownRad*.44,crownRad*.34,crownRad*.22],
      4,species.barkStrip,{
        cap:true,tile:.10,
        color:t=>[mix(.21,.12,t),mix(.15,.08,t),mix(.10,.06,t)],
        wind:()=>still
      })
  }

  // -------------------------------------------------------------------------
  // B. Shaggy papery dark chestnut chaff scales (paleae) & 3D coiled crosiers
  // -------------------------------------------------------------------------
  if(lod===0){
    // Dense layered shaggy skirt of 24 dark mahogany & warm golden-chestnut papery paleae
    // shingled upward around the crown rim and clasping lower stipe bases!
    const chaffCount=24
    for(let c=0;c<chaffCount;c++){
      const caz=c*(TAU/chaffCount)+r(-.18,.18)
      const tierC=c%3
      const rad=crownRad*mix(.32,.96,tierC/2)*r(.88,1.08)
      const yB=mix(.018,.002,tierC/2)*rScale
      const base=point(Math.cos(caz)*rad,yB,Math.sin(caz)*rad)
      // Shingled upward-and-outward clasping posture (NOT horizontal cactus spikes!)
      const outDir=point(
        Math.cos(caz)*mix(.28,.62,tierC/2),
        mix(1.05,.72,tierC/2)+r(-.10,.12),
        Math.sin(caz)*mix(.28,.62,tierC/2)
      ).normalize()
      const ac=point(-Math.sin(caz),0,Math.cos(caz))
      emitChaffScale(leaf,base,outDir,ac,r(.034,.058)*rScale,r(.016,.026)*rScale,c,r)
    }

    // 3 silky-smooth coiled 3D young fiddlehead crosiers nestled cleanly in crown center!
    const crosierCount=3
    for(let cr=0;cr<crosierCount;cr++){
      // Display crosiers cleanly across the sunlit front-right opening!
      const caz=[.64,1.16,2.65][cr]+r(-.12,.12)
      const offset=crownRad*(cr===0?.24:r(.12,.26))
      const cBase=point(Math.cos(caz)*offset,.012*rScale,Math.sin(caz)*offset)
      const cH=(cr===0?.082:r(.058,.094))*rScale
      const cRad=(cr===0?.023:r(.017,.024))*rScale
      emitCoiledCrosier(leaf,cBase,caz,cH,cRad,r)
    }
  }else if(lod===1){
    for(let c=0;c<5;c++){
      const caz=c*(TAU/5)+r(-.2,.2)
      const base=point(Math.cos(caz)*crownRad*.75,.006*rScale,Math.sin(caz)*crownRad*.75)
      const outDir=point(Math.cos(caz)*.52,.85,Math.sin(caz)*.52).normalize()
      const ac=point(-Math.sin(caz),0,Math.cos(caz))
      emitChaffScale(leaf,base,outDir,ac,.044*rScale,.020*rScale,c,r)
    }
  }

  // -------------------------------------------------------------------------
  // C. Graceful Asymmetric Upright Fountain Vase Rosette of Arching 3D Fronds
  // -------------------------------------------------------------------------
  const frondCount=baseFronds
  const rachisSegs=6,rachisSides=lod===0?4:3
  const pinnaPairs=8,bladeStartFrac=.16,apexStartFrac=.73

  // Pick one prominent outer-mid hero frond oriented cleanly toward sunlit +X/+Z
  const heroFrondIdx=Math.min(frondCount-1,Math.max(2,Math.floor(frondCount*.62)))
  const crownViewAz=.82 // clear sunlit viewing corridor into scaly crown & coiled crosiers!
  let inspectPinna=null,inspectArch=null

  for(let f=0;f<frondCount;f++){
    const r=random(species.id,variant,'frond',f)
    const tier=f/Math.max(1,frondCount-1)
    let az=f===heroFrondIdx
      ?.40
      :(f*2.39996323+variant*1.18+r(-.20,.20))
    // Keep neighboring fronds gently clear of both the hero frond (.40) and crown window (.82)
    if(f!==heroFrondIdx){
      const dHero=Math.atan2(Math.sin(az-.40),Math.cos(az-.40))
      if(Math.abs(dHero)<.26)az+=dHero>=0?.26:-.26
      const dCrown=Math.atan2(Math.sin(az-crownViewAz),Math.cos(az-crownViewAz))
      if(Math.abs(dCrown)<.18)az+=dCrown>=0?.18:-.18
    }
    const phase=r(.05,.95)

    // Natural multi-tier frond lengths: upright inner vase -> tall mid fountain -> sweeping outer skirt
    const lenMul=tier<.25?mix(.76,.96,tier/.25):tier<.75?mix(.96,1.10,(tier-.25)/.5):mix(1.08,.86,(tier-.75)/.25)
    const fLen=bladeReach(env,az,H*lenMul*(f===heroFrondIdx?1.04:r(.89,1.11)))
    const maxBladeW=W*(fLen/H)*r(.94,1.08)

    // Classic upright fountain-vase arch: steep graceful launch -> sweeping mid arch -> weeping tip
    const pitch0=clamp(mix(lift+.12,lift-.36,tier)+(f===heroFrondIdx?-.12:r(-.09,.09)),.74,1.48)
    const archCurl=curl*mix(.72,1.16,tier)*(f===heroFrondIdx?1.04:r(.90,1.12))
    const yawCurve=(f===heroFrondIdx?.03:r(-.16,.16))
    const bankRoll=(f===heroFrondIdx?.02:r(-.12,.12))

    const startRad=crownRad*mix(.16,.66,tier)*r(.84,1.06)
    const ca0=Math.cos(az),sa0=Math.sin(az)

    // Smooth 24-step 3D frond spine with subtle natural basal curve out of rhizome
    const SPINE_N=24
    const spinePts=[],spineTans=[],spineSides=[],spineUps=[]
    let cx=ca0*startRad,cy=-.012*rScale,cz=sa0*startRad
    const ds=fLen/SPINE_N
    for(let s=0;s<=SPINE_N;s++){
      const t=s/SPINE_N
      const yaw=az+yawCurve*t*t
      // Slight gentle outward S-bend at very base (t < 0.12) -> smooth graceful weeping arch!
      const pitch=pitch0-archCurl*Math.pow(t,1.44)
      const cyw=Math.cos(yaw),syw=Math.sin(yaw)
      const cp=Math.cos(pitch),sp=Math.sin(pitch)
      if(s>0){
        cx+=cyw*cp*ds
        cy+=sp*ds
        cz+=syw*cp*ds
        if(s>3)cy=Math.max(cy,(env?.supportFloor?.(cx,cz)??0)+.038)
      }
      const tang=point(cyw*cp,sp,syw*cp).normalize()
      let side=point(-syw,0,cyw).normalize()
      side.applyAxisAngle(tang,bankRoll*t)
      const up=point().crossVectors(side,tang).normalize()
      spinePts.push(point(cx,cy,cz))
      spineTans.push(tang)
      spineSides.push(side)
      spineUps.push(up)
    }

    const spineAt=u=>{
      const fIdx=clamp(u,0,1)*SPINE_N
      const i0=Math.min(SPINE_N-1,Math.floor(fIdx)),fu=fIdx-i0
      return {
        p:spinePts[i0].clone().lerp(spinePts[i0+1],fu),
        tan:spineTans[i0].clone().lerp(spineTans[i0+1],fu).normalize(),
        side:spineSides[i0].clone().lerp(spineSides[i0+1],fu).normalize(),
        up:spineUps[i0].clone().lerp(spineUps[i0+1],fu).normalize()
      }
    }

    // 1. Continuous 3D grooved stipe & tapering central rachis
    const rachisPts=[],rachisRads=[],rachisCross=[]
    // Slender herbaceous stipe (~6.8-10.0 mm at basal trophopod) tapering to delicate grooved rachis
    const rBase=clamp(.0032+fLen*.0024,.0035,.0054)
    const rachisEndU=.84
    for(let i=0;i<=rachisSegs;i++){
      const t=i/rachisSegs
      const u=t*rachisEndU
      const st=spineAt(u)
      rachisPts.push(st.p)
      rachisCross.push(st.side)
      const swell=i===0?1.36:i===1?1.12:1.0
      rachisRads.push(Math.max(.0012,rBase*Math.pow(1-t*.72,.82)*swell))
    }

    const frondWind=(u,pt)=>{
      if(u<=.05||pt.y<=.002)return still
      const hNorm=clamp(pt.y/Math.max(.2,H),0,1)
      return windTuple(wProf,hNorm,u*.88,u*u,phase)
    }
    const frondCol=[
      tint[0]*r(.96,1.04),
      tint[1]*r(.96,1.04),
      tint[2]*r(.95,1.03)
    ]

    const pin=(t,p)=>frondWind(t*rachisEndU,p)
    if(lod)rib(leaf,rachisPts,rachisRads,rachisCross,STIPE_UV,pin,()=>frondCol)
    else emitGroovedRachis(leaf,rachisPts,rachisRads,rachisSides,pin,
      {uv:STIPE_UV,groove:.28,pointed:true,upHint:spineUps[0],color:frondCol})

    // Small shaggy papery chaff scales clasping lower bare stipe on LOD 0
    if(lod===0&&f%2===0){
      const r=random(species.id,variant,'scale',f)
      const stCh=spineAt(.075)
      emitChaffScale(leaf,stCh.p,
        stCh.tan.clone().multiplyScalar(.78).addScaledVector(stCh.side,r(-.35,.35)).addScaledVector(stCh.up,.32),
        stCh.side,.028*rScale,.011*rScale,f+1,r)
    }

    // 2. Alternating 3D angled doubly-pinnate pinnae along lower & mid blade!
    //    Textbook Athyrium filix-femina diamond-lanceolate blade taper:
    //    - Basal pair 0: shortened (~32%) & distinctly reflexed downward!
    //    - Pair 1: ~62% max width, slight reflex
    //    - Pairs 2-5 (mid-blade): widest lush feathery plume (86% -> 100% -> 96% -> 84%)
    //    - Pairs 6-7 (upper): tapering smoothly (66% -> 46%) directly into slender Q2 apex!
    const pinnaSlotBase=tier<.30?1:(tier>.78?2:0)
    const bladeLen=fLen*(apexStartFrac-bladeStartFrac)
    const pairStep=bladeLen/Math.max(1,pinnaPairs)

    for(let p=0;p<pinnaPairs;p++){
      const bp=p/Math.max(1,pinnaPairs-1)
      const env=bp<.42
        ?mix(.32,1.0,Math.sin((bp/.42)*Math.PI*.5))
        :mix(1.0,.44,Math.pow((bp-.42)/.58,1.08))

      for(const side of [-1,1]){
        const altShift=side>0?(.36/Math.max(1,pinnaPairs))*ramp(.05,.40,bp):0
        const u=clamp(mix(bladeStartFrac,apexStartFrac-.015,bp)+altShift*(apexStartFrac-bladeStartFrac),bladeStartFrac,apexStartFrac)
        const st=spineAt(u)
        // The rendered support follows chords between the rib stations.
        // Grow from that chord, including on the inside of a tight arch.
        const station=u/rachisEndU*rachisSegs,index=Math.floor(station)
        st.p.lerpVectors(rachisPts[index],rachisPts[index+1],station-index)

        // Basal pinnae slightly reflexed (-0.18..0.04); mid-upper pinnae sweep gracefully forward!
        const forwardSweep=mix(-.16,.46,bp)+r(-.04,.04)
        // Crisp 3D V-trough dihedral lifting left/right pinnae upward off the rachis plane!
        const dihedralLift=mix(.28,.42,1-bp*.32)+r(-.04,.04)

        const pinnaDir=st.side.clone().multiplyScalar(side)
          .addScaledVector(st.tan,forwardSweep)
          .addScaledVector(st.up,dihedralLift)
          .normalize()

        const pLen=maxBladeW*.56*env*r(.94,1.06)
        // Lush lacy width (~1.42x pairStep) so adjacent pinnae brush organically with zero bald gaps!
        const pWid=clamp(pairStep*mix(1.26,1.48,env),pLen*.38,pLen*.62)

        const laneIdx=p===0?3:(p%3===1&&pinnaSlotBase===0?1:pinnaSlotBase)
        // 2-row gracefully arched 3D pinnae on hero mid-blade; clean cambered 1-row elsewhere
        const pRows=lod===2?0:!lod&&f===heroFrondIdx&&p>=2&&p<=5?2:1

        emit3DPinna(
          leaf,PINNA_RECTS[laneIdx],st.p,pinnaDir,st.tan,st.up,
          pLen,pWid,side,pRows,
          (fy,pt)=>frondWind(clamp(u+fy*.16,0,1),pt),
          frondCol
        )

        // Unobstructed sunlit upper-face macro close-up on hero frond's mid-blade pinna + 3D grooved rachis!
        if(lod===0&&f===heroFrondIdx&&p===4&&side===1&&!inspectPinna){
          const targetPt=plus(st.p,pinnaDir,pLen*.34)
          // Position camera on the sunlit outer-upper (+X, +Y, +Z) side looking down onto adaxial pinna face
          const camDir=st.up.clone().multiplyScalar(.76)
            .addScaledVector(st.tan,.44)
            .addScaledVector(st.side,.34)
            .normalize()
          inspectPinna={
            name:'pinna-pinnules',
            point:targetPt.toArray(),
            eye:plus(targetPt,camDir,Math.max(.18,pLen*1.42)).toArray(),
            width:Math.max(.16,pLen*1.22),
            fov:34
          }
        }
      }
    }

    // 3. Seamless slender 3D V-trough folded acuminate upper frond apex (Q2)!
    const apexBaseU=apexStartFrac-.045
    const aPts=[],aSides=[],aUps=[]
    const aSamples=6
    for(let k=0;k<=aSamples;k++){
      const st=spineAt(mix(apexBaseU,1.0,k/aSamples))
      aPts.push(st.p);aSides.push(st.side);aUps.push(st.up)
    }
    const apexRows=lod===0?2:1
    const apexCols=lod===2?1:2
    const apexBaseHalfW=maxBladeW*.26
    emit3DFrondApex(
      leaf,aPts,aSides,aUps,apexBaseHalfW,apexRows,apexCols,
      (fy,pt)=>frondWind(mix(apexBaseU,1.0,fy),pt),
      frondCol
    )

    // Unobstructed 3/4 arch-taper view along the full arching hero frond!
    if(lod===0&&f===heroFrondIdx&&!inspectArch){
      const mid=spineAt(.48)
      const camSide=mid.side.clone().multiplyScalar(.82)
        .addScaledVector(UP,.44)
        .addScaledVector(mid.tan,-.18)
        .normalize()
      inspectArch={
        name:'frond-arch-taper',
        point:mid.p.toArray(),
        eye:plus(mid.p,camSide,fLen*.86).toArray(),
        width:fLen*.74,
        fov:38
      }
    }
  }

  // -------------------------------------------------------------------------
  // D. Three Explicit `tags.inspect` Close-Up Cameras (no bareWood stripping!)
  // -------------------------------------------------------------------------
  const cEyeDist=.27*rScale
  const inspect=[
    inspectPinna??{
      name:'pinna-pinnules',
      point:[H*.34,H*.42,.12],
      eye:[H*.44,H*.62,.28],
      width:.18,fov:34
    },
    inspectArch??{
      name:'frond-arch-taper',
      point:[H*.38,H*.36,.16],
      eye:[H*.54,H*.72,H*.56],
      width:H*.72,fov:38
    },
    {
      name:'rhizome-crown',
      point:[0,.048*rScale,0],
      eye:[Math.cos(crownViewAz)*cEyeDist,.155*rScale,Math.sin(crownViewAz)*cEyeDist],
      width:.28*rScale,fov:38
    }
  ]

  model.tags={
    species:species.id,archetype:'fern',variant,lod,
    inspect,growth:{fronds:frondCount,pinnaPairs},supports:[[0,-.044*rScale,0]],
    animation:{wind:wProf,touchRadius:wProf.touchRadius,height:H,reach:H*.88}
  }
  return model
}
