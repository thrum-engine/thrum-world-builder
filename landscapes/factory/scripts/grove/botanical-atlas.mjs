// Procedural + photogrammetry-backed botanical organ & bark atlas compiler.
// Combines accurate botanical silhouettes, venation and organ structures with
// micro-texture sampled from the repo's MIT photogrammetry sources (bark,
// drift, moss, salal) so 13+ new Pacific Northwest species share just 3
// compact 1024^2 textures (~4.5 MiB ASTC4x4/BC7 on Metal).
import {join} from 'node:path'
import sharp from 'sharp'
import {readFile,writeFile} from 'node:fs/promises'
import {sources,sha} from './files.mjs'
import {clamp,ramp,mix,noise,random,TAU} from './math.mjs'
import {bleed,rawImage} from './materials.mjs'

const byte=v=>clamp(Math.round(v),0,255)
const fbm=(x,y,seed,oct=4)=>{
  let s=0,a=.5,f=1
  for(let i=0;i<oct;i++){s+=a*noise(x*f,y*f,seed+i*37);f*=2.03;a*=.5}
  return s
}

async function loadTile(buffer,size=512){
  const {data,info:{width,height,channels}}=await sharp(buffer)
    .resize(size,size,{fit:'cover'}).removeAlpha().raw().toBuffer({resolveWithObject:true})
  const sample=(u,v)=>{
    const x=Math.floor(((u%1)+1)%1*width),y=Math.floor(((v%1)+1)%1*height)
    const i=(y*width+x)*channels
    return [data[i],data[i+1],data[i+2]]
  }
  return {data,width,height,sample}
}

function setPx(buf,W,x,y,r,g,b,a){
  if(x<0||y<0||x>=W||y>=W)return
  const i=4*(y*W+x)
  const srcA=clamp(a,0,255)/255
  if(srcA<=0)return
  const dstA=buf[i+3]/255
  const outA=srcA+dstA*(1-srcA)
  if(outA<=1e-4)return
  buf[i]=byte((r*srcA+buf[i]*dstA*(1-srcA))/outA)
  buf[i+1]=byte((g*srcA+buf[i+1]*dstA*(1-srcA))/outA)
  buf[i+2]=byte((b*srcA+buf[i+2]*dstA*(1-srcA))/outA)
  buf[i+3]=byte(outA*255)
}

function slotOrigin(slot,W=1024,cols=4,rows=2){
  const cw=W/cols,ch=W/rows
  return {ox:(slot%cols)*cw,oy:Math.floor(slot/cols)*ch,cw,ch}
}

// Generic high-resolution botanical leaf painter with custom outline, teeth,
// venation (herringbone, arcuate, palmate), petiole, natural weathering & grain.
function paintLeafSlot(buf,W,slot,cfg,grain){
  const {ox,oy,cw,ch}=slotOrigin(slot,W)
  const {
    seed=11,baseRgb=[74,116,44],tipRgb=[96,136,52],veinRgb=[132,158,76],
    petioleRgb=[112,68,42],edgeRgb=null,
    widthScale=.38,petioleEnd=.86,topY=.06,
    serrateFreq=16,serrateAmp=.032,doubleTooth=false,
    veinPairs=9,arcuate=false,lobeFn=null,blush=0,speckle=.12
  }=cfg
  const span=petioleEnd-topY
  for(let py=0;py<ch;py++){
    const v=(py+.5)/ch
    for(let px=0;px<cw;px++){
      const u=(px+.5)/cw
      const x=u-.5
      if(v>=petioleEnd-.015&&v<=.965){
        const pt=(v-petioleEnd)/(.965-petioleEnd)
        const bend=.008*Math.sin(pt*3.1+seed)
        const halfW=.015*(1+.25*pt)
        const d=Math.abs(x-bend)
        if(d<halfW){
          const sh=.74+.3*(1-d/halfW)
          setPx(buf,W,ox+px,oy+py,petioleRgb[0]*sh,petioleRgb[1]*sh,petioleRgb[2]*sh,255)
        }
      }
      if(v<topY||v>petioleEnd)continue
      const t=clamp((petioleEnd-v)/span,0,1)
      const mid=.012*Math.sin(t*3.8+seed)
      const dx=x-mid,ax=Math.abs(dx)
      let env=lobeFn?lobeFn(t,dx):widthScale*Math.sin(Math.pow(t,.76)*Math.PI)*(1-.16*t+.16*Math.sin(t*Math.PI))
      if(serrateAmp>0&&t>.06&&t<.97){
        const tooth=Math.pow(.5+.5*Math.sin(t*serrateFreq*Math.PI),1.4)
        const sub=doubleTooth?.38*Math.sin(t*serrateFreq*2.5*Math.PI):0
        env+=serrateAmp*(tooth+sub)*Math.sin(t*Math.PI)
      }
      env*=1+.045*Math.sin(t*5.1+seed+(dx>0?1:-1))
      if(env<.0025)continue
      const edgeDist=(env-ax)*cw
      if(edgeDist<-1.2)continue
      const alpha=byte(clamp((edgeDist+1.2)/2.2)*255)
      if(alpha<4)continue

      const midDist=ax/(env+1e-4)
      const midrib=Math.exp(-((ax/(.011*(1-.62*t)+.002))**2))
      let vein=0
      if(arcuate){
        const phase=(t*veinPairs-Math.pow(midDist,1.22)*veinPairs*.56)*Math.PI
        const wave=Math.exp(-Math.pow(Math.sin(phase)/(.12+.05*midDist),2))
        vein=wave*(1-.22*midDist)*ramp(.03,.14,t)*ramp(1,.82,t)
      }else{
        const slope=t-midDist*(.26+.12*t)-.04*midDist*midDist
        const wave=Math.exp(-Math.pow(Math.sin(slope*veinPairs*Math.PI)/(.14+.05*midDist),2))
        vein=wave*(1-.28*midDist)*ramp(.04,.16,t)*ramp(1,.86,t)
      }
      const micro=fbm(u*38,v*68,seed+91,3)-.5
      const mottle=fbm(u*9,v*16,seed+23,3)-.5
      const crease=.085*Math.sin((t-midDist*.26)*veinPairs*Math.PI*2)*ramp(.06,.22,midDist)*(1-midDist)
      // Real fine cuticle micro-variation from photogrammetry texture
      const gRgb=grain?grain.sample(u*1.7+seed*.13,v*1.7):[128,128,128]
      const gLum=(gRgb[0]*.3+gRgb[1]*.58+gRgb[2]*.12)/128-1

      let r=mix(baseRgb[0],tipRgb[0],t)
      let g=mix(baseRgb[1],tipRgb[1],t)
      let b=mix(baseRgb[2],tipRgb[2],t)
      const vW=clamp(midrib*.88+vein*.48)
      r=mix(r,veinRgb[0],vW);g=mix(g,veinRgb[1],vW);b=mix(b,veinRgb[2],vW)
      const rim=ramp(.74,.98,midDist)
      if(edgeRgb){
        r=mix(r,edgeRgb[0],rim*.45);g=mix(g,edgeRgb[1],rim*.45);b=mix(b,edgeRgb[2],rim*.45)
      }
      if(blush>0){
        const bAmt=clamp(blush*(rim*.65+ramp(.55,.95,t)*.45+.3*mottle))
        r=mix(r,178,bAmt*.55);g=mix(g,66,bAmt*.55);b=mix(b,64,bAmt*.55)
      }
      if(speckle>0){
        const sp=fbm(u*24,v*44,seed+211,2)
        if(sp>.73){
          const f=ramp(.73,.88,sp)*speckle
          r=mix(r,126,f);g=mix(g,86,f);b=mix(b,42,f)
        }
      }
      const shade=.86+.18*t-.08*midDist*midDist+crease+.14*micro+.12*mottle+.15*gLum
      setPx(buf,W,ox+px,oy+py,r*shade,g*shade,b*shade,alpha)
    }
  }
}

function drawTwig(buf,W,ox,oy,cw,ch,pts,r0,r1,rgb){
  for(let s=0;s<pts.length-1;s++){
    const [x0,y0]=pts[s],[x1,y1]=pts[s+1]
    const steps=Math.max(8,Math.ceil(Math.hypot((x1-x0)*cw,(y1-y0)*ch)*1.5))
    for(let k=0;k<=steps;k++){
      const f=k/steps,t=(s+f)/(pts.length-1)
      const cx=(x0+(x1-x0)*f)*cw,cy=(y0+(y1-y0)*f)*ch
      const rad=mix(r0,r1,t)*cw
      const xLo=Math.floor(cx-rad-1),xHi=Math.ceil(cx+rad+1)
      const yLo=Math.floor(cy-rad-1),yHi=Math.ceil(cy+rad+1)
      for(let py=yLo;py<=yHi;py++)for(let px=xLo;px<=xHi;px++){
        const d=Math.hypot(px+.5-cx,py+.5-cy)
        if(d>rad+1)continue
        const sh=.74+.32*(1-d/(rad+1))
        setPx(buf,W,ox+px,oy+py,rgb[0]*sh,rgb[1]*sh,rgb[2]*sh,byte(clamp(rad+1-d)*255))
      }
    }
  }
}

function drawLeaflet(buf,W,ox,oy,cw,ch,cx,cy,angle,len,wid,rgb,veinRgb,seed,teeth=0){
  const ca=Math.cos(angle),sa=Math.sin(angle)
  const radPx=Math.ceil(len*ch*1.15)+2
  const px0=Math.max(0,Math.floor(cx*cw-radPx)),px1=Math.min(cw-1,Math.ceil(cx*cw+radPx))
  const py0=Math.max(0,Math.floor(cy*ch-radPx)),py1=Math.min(ch-1,Math.ceil(cy*ch+radPx))
  const L=len*(ch/cw),Wd=wid*(ch/cw)
  for(let py=py0;py<=py1;py++)for(let px=px0;px<=px1;px++){
    const dx=((px+.5)-cx*cw)/cw,dy=((py+.5)-cy*ch)/cw
    const along=dx*ca+dy*sa,across=-dx*sa+dy*ca
    if(along<-.01||along>L*1.04)continue
    const t=clamp(along/L,0,1)
    let env=Wd*.5*Math.sin(Math.pow(t,.72)*Math.PI)*(1+.18*Math.sin(t*Math.PI))
    if(teeth>0&&t>.1&&t<.95)env*=1+.16*Math.pow(.5+.5*Math.sin(t*teeth*Math.PI),1.5)
    const dist=(env-Math.abs(across))*cw
    if(dist<-1)continue
    const a=byte(clamp((dist+1)/1.8)*255)
    const mid=Math.exp(-((across/(.12*Wd+.002))**2))
    const n=noise(px*.18,py*.18,seed)-.5
    const sh=.76+.28*t+.18*n
    const r=mix(rgb[0],veinRgb[0],mid*.45)*sh
    const g=mix(rgb[1],veinRgb[1],mid*.45)*sh
    const b=mix(rgb[2],veinRgb[2],mid*.45)*sh
    setPx(buf,W,ox+px,oy+py,r,g,b,a)
  }
}

function paintHuckleberryTwig(buf,W,slot){
  const {ox,oy,cw,ch}=slotOrigin(slot,W)
  const stem=[[0.5,.96],[0.48,.78],[0.53,.60],[0.47,.42],[0.52,.25],[0.49,.10]]
  drawTwig(buf,W,ox,oy,cw,ch,stem,.016,.007,[76,124,48])
  const buds=[
    [.49,.81,-2.2,.12,.072],[.51,.72,-.8,.13,.078],[.48,.63,-2.35,.14,.082],
    [.52,.53,-.72,.14,.082],[.48,.44,-2.28,.13,.076],[.52,.35,-.82,.12,.070],
    [.49,.26,-2.15,.11,.064],[.51,.18,-.92,.10,.058],[.49,.11,-1.57,.09,.052]
  ]
  buds.forEach(([x,y,ang,l,w],i)=>{
    const fresh=i>=6
    const rgb=fresh?[134,178,62]:[86,144,48]
    drawLeaflet(buf,W,ox,oy,cw,ch,x,y,ang,l,w,rgb,[158,192,90],310+i*17,0)
  })
}

function paintCedarSpray(buf,W,slot){
  const {ox,oy,cw,ch}=slotOrigin(slot,W)
  const r=random('cedar-spray',7)
  // Flat, feathery braided scale-leaf spray of Western redcedar (Thuja plicata)
  const spine=[[0.5,.96],[0.495,.76],[0.506,.52],[0.496,.28],[0.50,.06]]
  drawTwig(buf,W,ox,oy,cw,ch,spine,.014,.004,[98,74,44])
  const pairs=11
  for(let i=0;i<pairs;i++){
    const t=i/(pairs-1),y=mix(.88,.11,t)
    const reach=(.39*Math.sin(Math.pow(t,.68)*Math.PI)+.05*(1-t))*r(.90,1.10)
    for(const side of [-1,1]){
      const lift=.46+.28*t
      const x1=.5+side*reach*Math.cos(lift),y1=y-reach*.44*Math.sin(lift)
      const ang=Math.atan2((y1-y)*ch,(x1-.5)*cw)
      drawTwig(buf,W,ox,oy,cw,ch,[[.5,y],[x1,y1]],.008*(1-.5*t),.0025,[74,104,42])
      // Secondary lacy scale branchlets with clean daylight between frondlets
      const subCount=Math.max(4,Math.round(reach*20))
      for(let k=0;k<subCount;k++){
        const u=(k+.45)/subCount
        const sx=mix(.5,x1,u),sy=mix(y,y1,u)
        const baseLen=reach*(.22+.18*(1-u))*r(.86,1.14)
        for(const s2 of [-1,1]){
          const a2=ang+s2*(.56+r(-.10,.10))
          const tipBoost=u>.64||t>.72
          const rgb=tipBoost?[124,158,58]:[52,98,40]
          // Fine braided scale plume (narrow serrated chevron ribbon)
          drawLeaflet(buf,W,ox,oy,cw,ch,sx,sy,a2,baseLen*.46,baseLen*.092,rgb,[136,166,72],400+i*31+k*7+s2,7)
          if(baseLen>.075){
            const mx=sx+Math.cos(a2)*baseLen*.22,my=sy+Math.sin(a2)*baseLen*.22*(cw/ch)
            drawLeaflet(buf,W,ox,oy,cw,ch,mx,my,a2+s2*.42,baseLen*.22,baseLen*.062,[98,136,52],[146,174,78],520+i*19+k*11+s2,4)
          }
        }
      }
    }
  }
  // Taper smoothly into fine terminal scale sprays without a detached tuft
  for(let k=-1;k<=1;k++){
    drawLeaflet(buf,W,ox,oy,cw,ch,.5,.11,-Math.PI*.5+k*.32,.072,.015,[112,146,52],[144,172,76],599+k,6)
  }
}

function paintHemlockSpray(buf,W,slot){
  const {ox,oy,cw,ch}=slotOrigin(slot,W)
  const r=random('hemlock-spray',13)
  const branches=[
    [[.5,.95],[.5,.55],[.49,.08]],
    [[.5,.76],[.24,.54],[.12,.38]],
    [[.5,.72],[.76,.50],[.88,.34]],
    [[.5,.52],[.26,.32],[.18,.20]],
    [[.5,.48],[.75,.28],[.84,.17]],
    [[.49,.30],[.33,.16]],
    [[.49,.28],[.66,.14]]
  ]
  for(const [bi,pts] of branches.entries()){
    drawTwig(buf,W,ox,oy,cw,ch,pts,bi===0?.016:.009,.004,[108,76,52])
    for(let s=0;s<pts.length-1;s++){
      const [x0,y0]=pts[s],[x1,y1]=pts[s+1]
      const ang=Math.atan2((y1-y0)*ch,(x1-x0)*cw)
      const needles=Math.round(Math.hypot((x1-x0)*cw,(y1-y0)*ch)*.26)
      for(let k=0;k<needles;k++){
        const u=(k+.5)/needles
        const nx=mix(x0,x1,u),ny=mix(y0,y1,u)
        for(const side of [-1,1]){
          const short=k%2===0
          const len=(short?.032:.058)*r(.82,1.18)*(1-.2*u)
          const na=ang+side*(short?.62:1.08)+r(-.18,.18)
          const rgb=u>.76?[132,172,72]:short?[84,130,62]:[54,96,46]
          drawLeaflet(buf,W,ox,oy,cw,ch,nx,ny,na,len,len*.26,rgb,[146,176,122],700+bi*53+k*5+side,0)
        }
      }
    }
  }
}

function paintFernSlot(buf,W,slot,{doubly=false,pairs=24,baseRgb=[74,132,46],tipRgb=[132,174,64],rachisRgb=[122,148,74],width=.43,seed=55}){
  const {ox,oy,cw,ch}=slotOrigin(slot,W)
  const r=random('fern-slot',seed)
  drawTwig(buf,W,ox,oy,cw,ch,[[.5,.96],[.5,.52],[.5,.04]],.016,.003,rachisRgb)
  for(let i=0;i<pairs;i++){
    const t=i/(pairs-1),y=mix(.88,.06,t)
    const env=width*Math.sin(Math.pow(t,.62)*Math.PI)*(1-.15*t)
    if(env<.02)continue
    for(const side of [-1,1]){
      const lift=-.18-.38*t
      const px1=.5+side*env,py1=y+env*lift*.5
      const rgb=[mix(baseRgb[0],tipRgb[0],t),mix(baseRgb[1],tipRgb[1],t),mix(baseRgb[2],tipRgb[2],t)]
      const ang=Math.atan2((py1-y)*ch,(px1-.5)*cw)
      if(!doubly){
        drawLeaflet(buf,W,ox,oy,cw,ch,.5,y,ang,env*.52,env*.125,rgb,[rgb[0]*1.25,rgb[1]*1.2,rgb[2]*1.1],seed+i*11+side,0)
      }else{
        drawTwig(buf,W,ox,oy,cw,ch,[[.5,y],[px1,py1]],.005*(1-.45*t),.0018,rachisRgb)
        const sub=Math.max(4,Math.round(env*22))
        for(let k=0;k<sub;k++){
          const u=(k+.5)/sub
          const sx=mix(.5,px1,u),sy=mix(y,py1,u)
          const pl=env*(.145+.055*(1-u))*r(.86,1.12)*(1-.22*u)
          for(const s2 of [-1,1]){
            drawLeaflet(buf,W,ox,oy,cw,ch,sx,sy,ang+s2*.92,pl*.42,pl*.145,rgb,[166,202,94],seed+i*41+k*5+s2,3)
          }
        }
      }
    }
  }
}

function paintBleedingHeartFlower(buf,W,slot){
  const {ox,oy,cw,ch}=slotOrigin(slot,W)
  drawTwig(buf,W,ox,oy,cw,ch,[[.5,.04],[.5,.34]],.011,.008,[132,64,78])
  for(let py=0;py<ch;py++){
    const v=(py+.5)/ch
    for(let px=0;px<cw;px++){
      const u=(px+.5)/cw,x=u-.5
      // Smooth continuous heart contour: two rounded upper lobes merging seamlessly into a pointed heart pouch
      const t=(v-.19)/.56
      if(t>=0&&t<=1){
        const ax=Math.abs(x)
        const cleft=t<.24?.12*Math.pow(1-t/.24,1.9):0
        const shoulder=Math.sqrt(clamp(1-Math.pow((t-.28)/.28,2)))
        const upperW=.34*Math.pow(Math.sin(Math.pow(t,.52)*Math.PI),.85)*(1+.12*shoulder)
        const dPx=Math.min((upperW-ax)*cw,(ax-cleft+.012)*cw)
        if(dPx>-1.4&&upperW>.01){
          const a=byte(clamp((dPx+1.4)/2.4)*255)
          const mid=(cleft+upperW)*.5,half=Math.max(.025,(upperW-cleft)*.55)
          const puff=Math.sqrt(clamp(1-Math.pow((ax-mid)/half,2)))
          const mottle=fbm(u*20,v*36,331,3)-.5
          const vein=.055*Math.sin(t*16+ax*22)
          setPx(buf,W,ox+px,oy+py,mix(204,244,puff*.85)+vein*22+mottle*18,
            mix(76,154,puff*.72+t*.22)+vein*14+mottle*14,mix(118,184,puff*.68+t*.22)+vein*16+mottle*14,a)
        }
      }
      const it=(v-.62)/.30
      if(it>=0&&it<=1){
        const iw=.105*Math.sin(Math.pow(it,.58)*Math.PI)
        const d=(iw-Math.abs(x))*cw
        if(d>-1){
          const sh=.86+.14*(1-Math.abs(x)/(iw+.001))+.05*(fbm(u*28,v*40,409,2)-.5)
          setPx(buf,W,ox+px,oy+py,246*sh,232*sh,238*sh,byte(clamp((d+1)/1.8)*255))
        }
      }
    }
  }
}

function paintFoamflowerSlot(buf,W,slot){
  const {ox,oy,cw,ch}=slotOrigin(slot,W)
  const r=random('foamflower',19)
  drawTwig(buf,W,ox,oy,cw,ch,[[.5,.48],[.5,.06]],.011,.005,[96,124,62])
  for(let i=0;i<34;i++){
    const u=i/33,y=mix(.45,.07,u)
    const spread=(.15*(1-.5*u)+.04)*r(.4,1.15)
    const x=.5+(i%2?1:-1)*spread*r(.3,1)
    drawTwig(buf,W,ox,oy,cw,ch,[[.5,y+.015],[x,y]],.004,.002,[118,142,84])
    for(let p=0;p<5;p++){
      const a=p*TAU/5+r(-.2,.2)
      drawLeaflet(buf,W,ox,oy,cw,ch,x,y,a,.030,.011,[248,250,242],[252,240,188],900+i*7+p,0)
    }
  }
  // Basal three-lobed maple-like leaf cleanly centered inside v=[0.54, 0.93]
  const cy=.74
  for(let py=Math.floor(ch*.53);py<Math.floor(ch*.95);py++){
    const v=(py+.5)/ch
    for(let px=0;px<cw;px++){
      const x=(px+.5)/cw-.5
      const dy=(cy-v)*1.95
      const angle=Math.atan2(dy,x)
      const rad=Math.hypot(x,dy)
      const lobes=.28*(.76+.26*Math.cos(angle*3-Math.PI*.5)+.10*Math.cos(angle*6))+.014*Math.sin(angle*22)
      const d=(lobes-rad)*cw
      if(d<-1)continue
      const a=byte(clamp((d+1)/1.8)*255)
      const blotch=Math.exp(-((rad/.12)**2))
      const vein=Math.exp(-Math.pow(Math.sin(angle*3-Math.PI*.5)/.16,2))*ramp(.02,.18,rad)*(1-rad/.30)
      const n=fbm(px*.06,py*.06,81,3)-.5
      let cr=mix(64,98,blotch*.65)+n*22,cg=mix(116,74,blotch*.48)+n*24,cb=mix(42,38,blotch*.5)+n*12
      cr=mix(cr,118,vein*.4);cg=mix(cg,144,vein*.4);cb=mix(cb,74,vein*.4)
      setPx(buf,W,ox+px,oy+py,cr,cg,cb,a)
    }
  }
}

function paintBerriesBlossomsSlot(buf,W,slot){
  const {ox,oy,cw,ch}=slotOrigin(slot,W)
  // Top-left (u 0..0.5, v 0..0.5): solid rich textured magenta petal fabric (for 3D sculpted petals!)
  // Bottom-left (u 0..0.5, v 0.5..1): solid juicy golden-orange/amber berry drupelet skin + ruby gradient
  // Top-right (u 0.5..1, v 0..0.5): flat-topped creamy-white dogwood cyme (cutout)
  // Bottom-right (u 0.5..1, v 0.5..0.75): golden pollen stamen fabric; (v 0.75..1): fuzzy green calyx sepal fabric
  for(let py=0;py<ch;py++){
    const v=(py+.5)/ch
    for(let px=0;px<cw;px++){
      const u=(px+.5)/cw
      const vein=Math.sin(u*56+Math.sin(v*12)*2)*.5+.5
      const grain=fbm(u*32,v*64,1207,3)-.5
      if(u<.5&&v<.5){
        // Deep rose-magenta velvet petal with fine longitudinal veins (darker claw at bottom v=.5, bright at tip v=0)
        const t=1-v*2
        const r=mix(154,234,t)+vein*16+grain*22
        const g=mix(26,96,t)+vein*10+grain*14
        const b=mix(88,158,t)+vein*12+grain*18
        setPx(buf,W,ox+px,oy+py,r,g,b,255)
      }else if(u<.5&&v>=.5){
        // Juicy salmonberry/huckleberry drupelet skin (golden-orange top -> warm ruby-crimson bottom)
        const t=(v-.5)*2
        const micro=fbm(u*44,v*88,1409,3)-.5
        const r=mix(238,194,t)+micro*24
        const g=mix(124,26,t)+micro*16
        const b=mix(22,38,t)+micro*12
        setPx(buf,W,ox+px,oy+py,r,g,b,255)
      }else if(u>=.5&&v>=.5&&v<.75){
        // Golden-amber pollen & stamen anther surface
        const micro=fbm(u*60,v*120,1511,2)-.5
        setPx(buf,W,ox+px,oy+py,238+micro*30,188+micro*28,52+micro*20,255)
      }else if(u>=.5&&v>=.75){
        // Fuzzy green calyx sepal surface with fine axial striations
        const str=fbm(u*40,v*24,1607,3)-.5
        setPx(buf,W,ox+px,oy+py,76+str*26,118+str*30,44+str*16,255)
      }
    }
  }
  // Top-right (u 0.5..1.0, v 0..0.5): flat-topped creamy-white red-osier dogwood cyme!
  const dx0=.75,dy0=.25,rd=random('dogwood-cyme',53)
  drawTwig(buf,W,ox,oy,cw,ch,[[dx0,.44],[dx0,.26]],.010,.005,[96,124,56])
  for(let k=0;k<18;k++){
    const a=k*2.39996,rad=Math.sqrt((k+.5)/18)*.19
    const fx=dx0+Math.cos(a)*rad,fy=dy0+Math.sin(a)*rad*.42
    drawTwig(buf,W,ox,oy,cw,ch,[[dx0,.30],[fx,fy]],.004,.002,[108,134,64])
    for(let p=0;p<4;p++){
      drawLeaflet(buf,W,ox,oy,cw,ch,fx,fy,p*Math.PI*.5+rd(-.2,.2),.028,.014,[246,248,236],[234,228,176],1320+k*5+p,0)
    }
  }
}

function paintPolyporeSlot(buf,W,slot,bark){
  const {ox,oy,cw,ch}=slotOrigin(slot,W)
  for(let py=0;py<ch;py++){
    const v=(py+.5)/ch
    for(let px=0;px<cw;px++){
      const u=(px+.5)/cw,x=u-.5
      const rad=Math.hypot(x*1.9,(v-.5)*1.95)
      const [br,bg,bb]=bark.sample(u*1.2,v*1.2)
      const grain=(br*.3+bg*.58+bb*.12)/128-1
      const rZone=rad+.035*grain+.03*(fbm(u*12,v*12,613,3)-.5)
      const ring=.5+.5*Math.sin(rZone*44)
      let r,g,b
      if(rZone<.46){
        r=mix(52,78,ring);g=mix(40,56,ring);b=mix(34,46,ring)
      }else if(rZone<.74){
        r=mix(144,186,ring);g=mix(46,66,ring);b=mix(24,34,ring)
      }else{
        r=mix(214,240,ring);g=mix(202,228,ring);b=mix(174,202,ring)
      }
      const sh=.9+.18*grain
      setPx(buf,W,ox+px,oy+py,r*sh,g*sh,b*sh,255)
    }
  }
}

function paintCushionMossSlot(buf,W,slot,moss){
  const {ox,oy,cw,ch}=slotOrigin(slot,W)
  for(let py=0;py<ch;py++){
    const v=(py+.5)/ch
    for(let px=0;px<cw;px++){
      const u=(px+.5)/cw
      const [mr,mg,mb]=moss.sample(u*1.4,v*2.8)
      const tuft=fbm(u*28,v*56,977,3)
      const boost=.82+.42*tuft
      setPx(buf,W,ox+px,oy+py,mr*boost*.95,mg*boost*1.12,mb*boost*.82,255)
    }
  }
}

// A publication run may use the same maps in dozens of distinct kits.
// Compare the original images, and retain just one set
// of encoded bytes per shared sheet in this process. Every output receives
// independent files. Never trust a previous directory or cache game code.
function sharedAtlas(file,inputs,paint){
  let previous
  return async dir=>{
    const samples=await Promise.all(inputs.map(name=>readFile(join(sources,name+'.png'))))
    const key=samples.map(sha).join('-')
    if(previous?.key!==key){
      // Share work in flight, too. A failed paint can be retried and an
      // older request cannot replace a newer snapshot of the sources.
      const files=Promise.all(samples.map(buffer=>loadTile(buffer))).then(paint)
      previous={key,files}
      files.catch(()=>{if(previous?.files===files)previous=undefined})
    }
    const files=await previous.files
    await Promise.all(Object.entries(files).map(([name,bytes])=>writeFile(join(dir,name),bytes)))
    return {file,width:1024,height:1024}
  }
}

export const compileLeafAtlas=sharedAtlas('pnw-leaves.cutout.png',['moss'],async ([grain])=>{
  const W=1024,buf=Buffer.alloc(W*W*4)
  paintLeafSlot(buf,W,0,{seed:11,baseRgb:[68,118,40],tipRgb:[108,152,54],veinRgb:[148,174,86],
    petioleRgb:[124,88,52],widthScale:.38,serrateFreq:14,serrateAmp:.042,doubleTooth:true,veinPairs:11,speckle:.16},grain)
  paintLeafSlot(buf,W,1,{seed:23,baseRgb:[64,114,38],tipRgb:[106,146,48],veinRgb:[142,166,78],
    edgeRgb:[128,82,40],petioleRgb:[126,82,48],widthScale:.35,serrateFreq:18,serrateAmp:.046,doubleTooth:true,veinPairs:9,speckle:.18},grain)
  paintHuckleberryTwig(buf,W,2)
  paintLeafSlot(buf,W,3,{seed:37,baseRgb:[60,110,42],tipRgb:[94,136,54],veinRgb:[138,162,84],
    petioleRgb:[162,36,34],widthScale:.34,serrateAmp:0,veinPairs:6,arcuate:true,blush:.36,speckle:.12},grain)
  paintCedarSpray(buf,W,4)
  paintHemlockSpray(buf,W,5)
  paintFernSlot(buf,W,6,{doubly:true,pairs:19,baseRgb:[76,138,42],tipRgb:[142,184,62],rachisRgb:[128,156,74],width:.44,seed:61})
  paintFernSlot(buf,W,7,{doubly:false,pairs:28,baseRgb:[42,88,36],tipRgb:[70,118,48],rachisRgb:[62,90,42],width:.36,seed:73})

  const bled=bleed(buf,W,10)
  return {'pnw-leaves.cutout.png':await rawImage(bled,W,4).png().toBuffer()}
})

export const compileForbAtlas=sharedAtlas('pnw-forbs.cutout.png',['moss','bark'],async ([moss,bark])=>{
  const W=1024,buf=Buffer.alloc(W*W*4)
  paintLeafSlot(buf,W,0,{seed:101,baseRgb:[48,98,38],tipRgb:[78,128,48],veinRgb:[116,152,76],
    petioleRgb:[74,104,48],widthScale:.42,petioleEnd:.92,serrateAmp:0,veinPairs:4,arcuate:true,speckle:.08,
    lobeFn:(t)=>.42*Math.sin(Math.pow(t,.82)*Math.PI)*(1+.22*(1-Math.abs(t-.42)*2))},moss)
  paintLeafSlot(buf,W,1,{seed:113,baseRgb:[246,242,226],tipRgb:[252,248,244],veinRgb:[232,226,214],
    petioleRgb:[196,192,158],widthScale:.34,petioleEnd:.92,serrateAmp:0,veinPairs:5,arcuate:true,blush:.22,speckle:0},null)
  paintFernSlot(buf,W,2,{doubly:true,pairs:11,baseRgb:[68,116,98],tipRgb:[96,146,126],rachisRgb:[88,128,106],width:.44,seed:127})
  paintBleedingHeartFlower(buf,W,3)
  paintFoamflowerSlot(buf,W,4)
  paintBerriesBlossomsSlot(buf,W,5)
  paintPolyporeSlot(buf,W,6,bark)
  paintCushionMossSlot(buf,W,7,moss)

  const bled=bleed(buf,W,10)
  return {'pnw-forbs.cutout.png':await rawImage(bled,W,4).png().toBuffer()}
})

// Four 256 x 1024 strips. Mirror around a trunk and repeat vertically.
// 0=Western redcedar fibrous, 1=Red alder silver-lichen, 2=Western hemlock furrowed, 3=Young woody cane
export const compileBarkAtlas=sharedAtlas('pnw-bark.jpg',['bark','drift','moss'],async ([bark,drift,moss])=>{
  const W=1024,H=1024,stripW=W/4
  const rgb=Buffer.alloc(W*H*3),height=new Float32Array(W*H),rough=new Float32Array(W*H)

  for(let y=0;y<H;y++){
    const v=y/H
    for(let x=0;x<W;x++){
      const strip=Math.floor(x/stripW),u=(x%stripW)/stripW
      const idx=y*W+x
      let r=128,g=110,b=92,h=.5,rg=.86

      if(strip===0){
        // Long, pale weathered ribbons lift from a warmer inner bark.
        // Break their width and colour independently. Both axes of the
        // fibre field meet at the vertical seam, including its slope.
        const veil=(n,m,s)=>mix(noise(u*n,v*m,s),noise(u*n,(v-1)*m,s),ramp(0,1,v))
        const lift=veil(17,4.7,91),wound=veil(37,13,277)
        const q=u+.013*Math.sin(2*TAU*v+u*12)+.006*Math.cos(TAU*v-u*17)+.038*lift+.014*wound
        const [dr,dg,db]=drift.sample(q*1.36,v)
        const [br,bg,bb]=bark.sample(q*1.78,v)
        const fibre=(.3*dr+.58*dg+.12*db-169)/104
        const base=(.3*br+.58*bg+.12*bb-99)/119
        const phase=TAU*(q*11.7+.19*Math.sin(q*43)+.13*fibre+.075*base+.68*veil(11,8,7))
        const edge=.5+.5*Math.cos(phase)
        const lip=ramp(.67,.99,edge)*ramp(.3,.72,lift)
        const dark=ramp(.35,.03,edge)*ramp(-.43,.2,-base)*ramp(.15,.55,wound)
        const exposed=ramp(.27,.73,.6*lift+.4*wound+.24*base+.37*fibre+.13*edge)
        const grain=48*fibre+43*base-49*dark+12*lip+11*(lift-.5)
        r=clamp(104+grain,21,216)
        g=clamp(67+24*exposed+grain,12,204)
        b=clamp(51+30*exposed+.94*grain,9,192)
        h=.46+.33*fibre+.23*base+.12*lip-.27*dark;rg=.89
      }else if(strip===1){
        // Thin epidermis over a warm cambium. Keep the white edges and the
        // olive centres of the lichen on the same relief as the cork.
        const pale=(x,y,n)=>mix(noise(u*x,v*y,n),noise(u*x,(v-1)*y,n),ramp(.82,1,v))
        const warp=pale(9,24,269)-.5
        const [dr,dg,db]=drift.sample(u+.04*warp,2*v)
        const [br,bg,bb]=bark.sample(u*1.1+.024*warp,4*v)
        const [mr,mg,mb]=moss.sample(u,3*v)
        const fibre=(.3*dr+.58*dg+.12*db-169)/104
        const plate=(.3*br+.58*bg+.12*bb-99)/119
        const pores=(.3*mr+.58*mg+.12*mb-106)/100
        const fleck=pale(88,276,51)-.5
        const islands=.54*pale(5.4,16,289)+.32*pale(17,58,991)+.14*pale(39,180,411)
          +.078*plate-.047*pores+.13*fleck
        const crust=ramp(.57,.646,islands),mottle=ramp(.327,.166,islands)
        const stain=ramp(.235,.101,islands)
        const lip=1-ramp(.008,.04,Math.abs(islands-.589))
        const grain=19*fibre+32*plate+16*pores+34*fleck+27*warp
        const value=164+grain+29*crust+24*lip-48*mottle-39*stain
        r=value+3*fibre+4*warp
        g=value+2+4*crust+8*mottle
        b=value-9+5*crust-26*mottle-23*warp
        h=.51+.068*fibre+.096*plate+.027*pores+.19*crust-.12*mottle+.04*fleck+.09*lip
        rg=.78+.12*crust+.05*stain
      }else if(strip===2){
        // Hemlock fissures break into smaller scales than Douglas-fir.
        // Preserve the photographed cracks through the lower mips.
        const [br,bg,bb]=bark.sample(u*1.27+.18,2*v+.13)
        const [fr,fg,fb]=bark.sample(u*2.35,4*v)
        const plate=(.31*br+.58*bg+.11*bb-99)/104
        const flaky=(.31*fr+.58*fg+.11*fb-99)/108
        const shade=21*plate+22*flaky
        r=clamp(br*.89+shade,19,209)
        g=clamp(bg*.85+shade,13,195)
        b=clamp(bb*.91+.92*shade,12,189)
        h=.47+.39*plate+.15*flaky;rg=.91
      }else{
        // Peeling canes. Meet the same flakes across the vertical repeat.
        const layer=(x,y,n,oct)=>mix(fbm(u*x,v*y,n,oct),fbm(u*x,(v-1)*y,n,oct),ramp(.82,1,v))
        const [dr,dg,db]=drift.sample(u*2.4,v*2)
        const [br,bg,bb]=bark.sample(u*2.2,v*2.0)
        const dLum=(dr*.3+dg*.58+db*.12)/255,bLum=(br*.3+bg*.58+bb*.12)/255
        const peel=ramp(.42,.74,layer(14,7,701,3))
        const crack=ramp(.62,.86,1-bLum)*ramp(.38,.72,layer(26,9,809,2))
        const val=clamp(mix(88,242,dLum*.52+bLum*.48)+peel*36-crack*118,22,255)
        r=val*1.04;g=val*.95;b=val*.84
        h=clamp(dLum*.45+bLum*.55+.18*peel-.35*crack)
        rg=.84
      }
      rgb[idx*3]=byte(r);rgb[idx*3+1]=byte(g);rgb[idx*3+2]=byte(b)
      height[idx]=clamp(h);rough[idx]=rg
    }
  }

  // Corky pores split and lengthen across the grain. A few rows join to
  // form old discontinuous scars. Break up both the raised lip and cleft.
  const rl=random('alder-lenticels',91)
  for(let k=0;k<730;k++){
    const x=rl(0,stripW),y=rl(0,H),slope=rl(-.16,.16)
    const w=rl()<.18?rl(6,17):rl(1.3,6.8),th=rl(.68,1.8)
    const deep=rl(.34,.97),wave=rl(.2,.82)
    for(let i=-Math.floor(w);i<=w;i++){
      const cy=y+i*slope+wave*Math.sin(i*.61)+rl(-.45,.45)
      const width=th*rl(.63,1.31)*Math.sqrt(1-(i/w)**2)
      const dry=rl(.39,1)
      for(let j=Math.floor(cy-2*th);j<=cy+2*th;j++){
        const d=Math.abs(j-cy)
        const fissure=clamp(width+.44-d)*deep*dry
        const light=clamp(width*.94)*clamp(1.33-Math.abs(j-cy+1.06*width))*dry
        const px=stripW+(Math.floor(x)+i+stripW)%stripW,py=(j+H)%H,idx=py*W+px
        for(let l=0;l<3;l++)rgb[idx*3+l]=byte(mix(rgb[idx*3+l]+61*light,27-l*4,fissure))
        height[idx]=clamp(height[idx]+.18*light-.37*fissure)
      }
    }
  }

  // A curled lip reveals the brown layer beneath when a wider row tears.
  for(let k=0;k<32;k++){
    const x=rl(7,stripW-7),y=rl(0,H)
    const w=rl(4,17),th=rl(2.4,6.6),bend=rl(-.25,.25)
    for(let i=-Math.floor(w);i<=w;i++){
      const bowl=Math.sqrt(1-(i/w)**2)
      const cy=y+i*bend+th*(.33*Math.sin(i*.47)+.4*bowl)
      const depth=rl(.31,1.14)*bowl*th
      for(let j=Math.floor(cy-th);j<=cy+th*1.7;j++){
        const d=j-cy
        const tear=clamp(depth-Math.abs(d-.33*depth))*rl(.56,1)
        const peel=clamp(1.69-Math.abs(d-1.42*depth))*bowl
        const px=stripW+(Math.floor(x)+i+stripW)%stripW,py=(j+H)%H,idx=py*W+px
        for(let l=0;l<3;l++)rgb[idx*3+l]=byte(mix(rgb[idx*3+l]+57*peel,50-l*11,tear))
        height[idx]=clamp(height[idx]+.32*peel-.4*tear)
      }
    }
  }

  // Stamp crisp pale-lipped horizontal lenticels onto Strip 3 (gnarled woody canes!)
  const rc=random('cane-lenticels',137)
  for(let k=0;k<220;k++){
    const lx=Math.floor(rc(0,stripW)),ly=Math.floor(rc(0,H))
    const w=rc(5,18),th=rc(1.0,2.2)
    for(let dx=-Math.ceil(w);dx<=w;dx++)for(let dy=-Math.ceil(th*2);dy<=th*2;dy++){
      const d=(dx/w)**2+(dy/th)**2
      if(d>1)continue
      const px=3*stripW+((lx+dx)%stripW+stripW)%stripW
      const py=((ly+dy)%H+H)%H
      const idx=py*W+px
      const hollow=dy>0?(1-d)*.7:0,lip=dy<=0?(1-d)*.55:0
      rgb[idx*3]=byte(mix(rgb[idx*3]*(1-.55*hollow),238,lip))
      rgb[idx*3+1]=byte(mix(rgb[idx*3+1]*(1-.55*hollow),222,lip))
      rgb[idx*3+2]=byte(mix(rgb[idx*3+2]*(1-.55*hollow),196,lip))
      height[idx]=clamp(height[idx]-.26*hollow+.14*lip)
    }
  }

  const normal=Buffer.alloc(W*H*3),orm=Buffer.alloc(W*H*3)
  // Mirror the trunk horizontally and tile vertically. A relief sample
  // near a strip edge must not pick up a ridge from the next species.
  const read=(x,y,offset=0)=>{
    const lo=x-x%stripW,v=(y+H)%H
    let u=x-lo+offset
    if(u<0)u=-1-u
    if(u>=stripW)u=2*stripW-u-1
    return height[v*W+lo+u]
  }
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
    const idx=y*W+x,i=idx*3
    let dx=0,dy=0,occ=0
    for(const step of [1,2,4]){
      const a=read(x,y,-step),b=read(x,y,step),c=read(x,y-step),d=read(x,y+step)
      dx+=(a-b)*1.45/Math.sqrt(step);dy+=(c-d)*1.45/Math.sqrt(step)
      occ+=Math.max(0,(a+b+c+d)*.25-height[idx])
    }
    const len=127/Math.hypot(dx,dy,1)
    normal[i]=byte(128+len*dx);normal[i+1]=byte(128+len*dy);normal[i+2]=byte(128+len)
    orm[i]=byte(255*(1-clamp(.68*occ,0,.35)))
    orm[i+1]=byte(255*clamp(rough[idx]+.18*(.5-height[idx]),.52,1))
    orm[i+2]=0
  }

  const rawRect=(b,w,h)=>sharp(b,{raw:{width:w,height:h,channels:3}})
  // The relief and material maps use progressively smaller resolutions.
  return {
    'pnw-bark.jpg':await rawRect(rgb,W,H).jpeg({quality:92,chromaSubsampling:'4:4:4'}).toBuffer(),
    'pnw-bark.normal.jpg':await rawRect(normal,W,H).resize(1024,512).jpeg({quality:94,chromaSubsampling:'4:4:4'}).toBuffer(),
    'pnw-bark.orm.jpg':await rawRect(orm,W,H).resize(512,256).jpeg({quality:88,chromaSubsampling:'4:4:4'}).toBuffer()
  }
})

export async function compilePnwAtlases(dir,needed=['pnw-leaves','pnw-forbs','pnw-bark']){
  const {ATLAS_GROUPS}=await import('./species-registry.mjs')
  const out={}
  if(needed.includes('pnw-leaves'))out['pnw-leaves']=await compileLeafAtlas(dir)
  if(needed.includes('pnw-forbs'))out['pnw-forbs']=await compileForbAtlas(dir)
  if(needed.includes('pnw-bark'))out['pnw-bark']=await compileBarkAtlas(dir)
  for(const key of needed){
    if(out[key])continue
    const group=ATLAS_GROUPS[key]
    if(typeof group?.compile==='function')out[key]=await group.compile(dir)
  }
  return out
}
