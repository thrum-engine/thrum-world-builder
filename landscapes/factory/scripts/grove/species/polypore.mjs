// Red-belted bracket fungus (Fomitopsis pinicola) — AAA mycological deadwood epiphyte.
// Dedicated 512x512 POT MIT photographic atlas (polypore.cutout.png, windGrid: 0)
// compiled strictly from local MIT photogrammetry sources (pileus, bark, heartwood,
// wax, basalt, stipe, drift, moss):
//   - Top-Left  (256x256): Mature weathered hoof cap (charcoal-mahogany crazed crust,
//                          resinous lacquer cinnabar-red-orange belt, ivory growing rim)
//   - Top-Right (256x256): Active younger hoof cap (chestnut-mahogany crown, broad
//                          luminous vermilion-amber belt, plump creamy-ivory rim)
//   - Bot-Left  (256x256): Creamy-buff micro-pored hymenium underside transitioning
//                          smoothly into poreless ivory sterile margin rim
//   - Bot-Right (256x256): Fibrous woody fungal attachment callus & mycelial heel
//
// Sculpted 3D anatomy: watertight ungulate-to-applanate hoof brackets with bold 3D
// concentric sulcate annual growth ridges & furrows, plump semicircular rolled growing
// margins, gently concave micro-pored hymenium undersides, and a contoured, closed
// woody-mycelial deadwood attachment callus spanning z ≈ -0.026..+0.014 around (0,0,0).
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {sources as mitSources} from '../files.mjs'
import {rawImage} from '../materials.mjs'
import {Model} from '../mesh.mjs'
import {clamp,mix,ramp,point,noise,TAU,still} from '../math.mjs'

const byte=v=>clamp(Math.round(v),0,255)

function fbm(x,y,seed,oct=4){
  let s=0,a=.5,f=1
  for(let i=0;i<oct;i++){
    s+=a*noise(x*f,y*f,seed+i*41)
    f*=2.04
    a*=.5
  }
  return s
}

async function loadMitSource(name,size=512){
  const {data,info:{width,height,channels}}=await sharp(join(mitSources,name+'.png'))
    .resize(size,size,{fit:'cover'}).removeAlpha().raw().toBuffer({resolveWithObject:true})
  const sample=(u,v)=>{
    const fx=(((u%1)+1)%1)*(width-1),fy=(((v%1)+1)%1)*(height-1)
    const x0=Math.floor(fx),y0=Math.floor(fy)
    const x1=Math.min(width-1,x0+1),y1=Math.min(height-1,y0+1)
    const tx=fx-x0,ty=fy-y0
    const i00=(y0*width+x0)*channels,i10=(y0*width+x1)*channels
    const i01=(y1*width+x0)*channels,i11=(y1*width+x1)*channels
    const r=mix(mix(data[i00],data[i10],tx),mix(data[i01],data[i11],tx),ty)
    const g=mix(mix(data[i00+1],data[i10+1],tx),mix(data[i01+1],data[i11+1],tx),ty)
    const b=mix(mix(data[i00+2],data[i10+2],tx),mix(data[i01+2],data[i11+2],tx),ty)
    return [r,g,b]
  }
  const lum=(u,v)=>{
    const [r,g,b]=sample(u,v)
    return (r*.30+g*.58+b*.12)/255
  }
  return {sample,lum}
}

// Compile dedicated 512x512 POT MIT photographic atlas for Fomitopsis pinicola.
// Every quadrant is fully opaque (alpha=255) so solid 3D brackets never suffer
// mipmap transparency bleed or empty cutout waste.
async function compilePolyporeAtlas(outFile){
  const W=512,Q=256
  const out=Buffer.alloc(W*W*4)

  const [pileus,bark,heartwood,wax,basalt,stipe,drift,moss]=await Promise.all([
    loadMitSource('pileus',512),
    loadMitSource('bark',512),
    loadMitSource('heartwood',512),
    loadMitSource('wax',512),
    loadMitSource('basalt',512),
    loadMitSource('stipe',512),
    loadMitSource('drift',512),
    loadMitSource('moss',512)
  ])

  // 1 & 2. Top-Left (mature weathered hoof) & Top-Right (younger active hoof) upper cap sheets.
  // Fill nearly the entire 256x256 quadrant (rx=0.49, ry=0.93) to maximize texel density.
  // Genuine MIT photographic grain from pileus.png (velvety fungal mottling, scales, freckles),
  // bark.png (weathered crust plates & fissures), heartwood.png (broad radial drying crazing),
  // wax.png (resinous waxy-lacquer sheen striae), and moss.png (subtle rear crevice patina).
  const capVariants=[
    {
      ox:0,oy:0,seed:107,
      crustEnd:.53,beltEnd:.80,rimStart:.835,
      furrowR:[.22,.40,.55,.72],
      hwScale:.38,hwOff:[.50,.50],pOff:[.08,.14],bOff:[.12,.06],wOff:[.20,.15],
      mossAmt:.34,crustLift:1.0
    },
    {
      ox:Q,oy:0,seed:229,
      crustEnd:.36,beltEnd:.75,rimStart:.795,
      furrowR:[.28,.52,.72],
      hwScale:.34,hwOff:[.49,.51],pOff:[.53,.41],bOff:[.44,.62],wOff:[.61,.37],
      mossAmt:.18,crustLift:1.12
    }
  ]

  for(const cfg of capVariants){
    for(let ly=0;ly<Q;ly++){
      const v=(ly+.5)/Q
      for(let lx=0;lx<Q;lx++){
        const u=(lx+.5)/Q
        const fx=(u-.50)/.485
        const fy=Math.max(0,(v-.04)/.92)
        const r0=Math.hypot(fx,fy)
        const ang=Math.atan2(fx,Math.max(1e-4,fy))

        // Radial drying checks & subtle broad organic ring character from heartwood.png
        const hwu=clamp(cfg.hwOff[0]+fx*cfg.hwScale,.02,.98)
        const hwv=clamp(cfg.hwOff[1]+fy*cfg.hwScale,.02,.98)
        const hwLum=heartwood.lum(hwu,hwv)
        // Smooth radial blur isolates true radial drying cracks without tree-ring pinstriping!
        const hwRadAvg=(
          heartwood.lum(clamp(cfg.hwOff[0]+fx*cfg.hwScale*.96,.02,.98),clamp(cfg.hwOff[1]+fy*cfg.hwScale*.96,.02,.98))+
          heartwood.lum(clamp(cfg.hwOff[0]+fx*cfg.hwScale*1.04,.02,.98),clamp(cfg.hwOff[1]+fy*cfg.hwScale*1.04,.02,.98))
        )*.5
        const radCheck=clamp((hwRadAvg-hwLum)*2.6,0,.6) // crisp real radial drying cracks!

        // Multi-scale photographic fungal skin mottling, scales & freckles from pileus.png
        const [pr,pg,pb]=pileus.sample(u*1.15+cfg.pOff[0],v*1.15+cfg.pOff[1])
        const pLum=(pr*.30+pg*.58+pb*.12)/255
        const [p2r,p2g,p2b]=pileus.sample(u*2.4+cfg.pOff[1],v*2.4+cfg.pOff[0])
        const pMicro=((p2r*.30+p2g*.58+p2b*.12)/255)-.54

        // Weathered dark crust plates & resin fissures from bark.png
        const [br,bg,bb]=bark.sample(u*1.45+cfg.bOff[0],v*1.45+cfg.bOff[1])
        const bLum=(br*.30+bg*.58+bb*.12)/255

        // Waxy-resinous lacquer micro-grain from wax.png
        const wLum=wax.lum(u*1.4+cfg.wOff[0],v*1.4+cfg.wOff[1])-.58
        const wFine=wax.lum(u*3.1+cfg.wOff[1],v*3.1+cfg.wOff[0])-.58

        // Damp woodland moss patina tucked near oldest rear dorsal crust
        const [mr,mg,mb]=moss.sample(u*2.0+.17,v*2.0+.31)

        // Organic irregular zone warp driven by multi-scale fbm + photographic skin mottling
        const warp=(fbm(fx*3.1+cfg.seed*.03,fy*3.1,cfg.seed,3)-.5)*.062
          +(fbm(fx*8.5,fy*8.5,cfg.seed+73,2)-.5)*.020
          +(pLum-.54)*.038
        const r=clamp(r0+warp,0,1.25)

        // Broad sculpted annual growth-furrow darkening & weathered ridge-crest bloom
        // aligned to our 3D geometry furrows (broad organic sulcate bands, not pinstripes!)
        let furrowTrough=0,ridgeCrest=0
        for(const fr of cfg.furrowR){
          const d=r-fr
          furrowTrough=Math.max(furrowTrough,Math.exp(-Math.pow(d/.026,2)))
          ridgeCrest=Math.max(ridgeCrest,Math.exp(-Math.pow((d-.042)/.034,2)))
        }

        // Zone 1: Weathered matte dark charcoal-mahogany crust (rich readable values, not pitch black!)
        const ageGrad=ramp(.06,cfg.crustEnd,r)
        const barkFissure=ramp(.48,.18,bLum)
        const crustyVal=clamp(.74+(bLum-.40)*.72+(pLum-.52)*.48+pMicro*.32,.34,1.30)*cfg.crustLift
        let crR=mix(68,104,ageGrad)*crustyVal*(1-.34*radCheck-.24*barkFissure)
        let crG=mix(52,58,ageGrad)*crustyVal*(1-.34*radCheck-.24*barkFissure)
        let crB=mix(45,42,ageGrad)*crustyVal*(1-.30*radCheck-.20*barkFissure)
        // Weathered dusty ash-taupe spore & resin bloom catching older 3D ridge crests
        const ashBloom=ramp(.40,.74,pLum)*(.32+.68*ridgeCrest)*(1-ramp(.44,cfg.crustEnd,r))
        crR=mix(crR,152,ashBloom*.46)
        crG=mix(crG,132,ashBloom*.44)
        crB=mix(crB,114,ashBloom*.40)
        // Subtle damp moss/algal flecks tucked near the oldest rear deadwood crest
        const mossPatch=(1-ramp(.12,.38,r))*ramp(.46,.74,fbm(fx*6.2,fy*6.2,cfg.seed+151,3))*cfg.mossAmt
        crR=mix(crR,mr*.90+16,mossPatch)
        crG=mix(crG,mg*1.06+20,mossPatch)
        crB=mix(crB,mb*.82+10,mossPatch)

        // Zone 2: Signature glossy lacquer oxblood -> cinnabar-red-orange -> warm amber belt
        const beltT=clamp((r-cfg.crustEnd)/Math.max(.08,cfg.beltEnd-cfg.crustEnd),0,1)
        const bRich=ramp(.0,.40,beltT)
        const bAmber=ramp(.64,1.0,beltT)
        let ltR=mix(126,194,bRich)
        let ltG=mix(34,58,bRich)
        let ltB=mix(20,22,bRich)
        ltR=mix(ltR,220,bAmber)
        ltG=mix(ltG,126,bAmber)
        ltB=mix(ltB,52,bAmber)
        // Rich velvety fungal skin mottling (pileus.png) + waxy resinous sheen (wax.png)
        const lacquerTex=clamp(1+(pLum-.55)*.50+pMicro*.42+wLum*.40+wFine*.22-radCheck*.24,.66,1.24)
        ltR*=lacquerTex;ltG*=lacquerTex;ltB*=lacquerTex
        // Subtle warm glossy sheen highlight along active growth-ridge crowns
        const sheen=ridgeCrest*(.45+.55*ramp(.38,.72,pLum))
        ltR=mix(ltR,236,sheen*.20);ltG=mix(ltG,134,sheen*.18);ltB=mix(ltB,68,sheen*.16)
        // Natural tiny dark resinous freckles from pileus.png
        const freckle=ramp(.35,.18,pLum)
        ltR=mix(ltR,84,freckle*.38);ltG=mix(ltG,26,freckle*.38);ltB=mix(ltB,14,freckle*.38)

        // Zone 3: Plump creamy-white growing margin lip
        const rimT=clamp((r-cfg.beltEnd)/.18,0,1)
        const rimGrain=clamp(1+wLum*.26+wFine*.16+(pLum-.56)*.22+pMicro*.18,.84,1.10)
        let rmR=mix(242,235,rimT)*rimGrain
        let rmG=mix(230,223,rimT)*rimGrain
        let rmB=mix(204,198,rimT)*rimGrain
        // Smooth organic warm amber-apricot blush along the inner red-to-cream lip boundary
        const kiss=Math.exp(-Math.pow((r-cfg.rimStart)/.042,2))*(.55+.45*fbm(fx*5.2,fy*5.2,cfg.seed+211,2))
        rmR=mix(rmR,216,kiss*.28);rmG=mix(rmG,158,kiss*.28);rmB=mix(rmB,94,kiss*.28)

        // Smooth organic zone transitions
        const toBelt=ramp(cfg.crustEnd-.052,cfg.crustEnd+.052,r)
        const toRim=ramp(cfg.beltEnd-.036,cfg.rimStart+.034,r)
        let R=mix(crR,ltR,toBelt),G=mix(crG,ltG,toBelt),B=mix(crB,ltB,toBelt)
        R=mix(R,rmR,toRim);G=mix(G,rmG,toRim);B=mix(B,rmB,toRim)

        // Darken recessed concentric annual furrow grooves for strong tactile depth
        const grooveAO=1-.30*furrowTrough*(1-toRim*.82)
        // Gentle lateral ear darkening where bracket wings wrap toward the bark
        const earShadow=1-.14*ramp(.74,1.0,Math.abs(ang)/(Math.PI*.5))*(1-ramp(.58,.90,r))

        const o=((cfg.oy+ly)*W+(cfg.ox+lx))*4
        out[o]=byte(R*grooveAO*earShadow)
        out[o+1]=byte(G*grooveAO*earShadow)
        out[o+2]=byte(B*grooveAO*earShadow)
        out[o+3]=255
      }
    }
  }

  // 3. Bottom-Left (256x256): Creamy-buff micro-pored hymenium underside.
  // Isotropic circular micro-pore stippling derived from basalt.png pitted vesicles +
  // warm creamy-buff fungal suede & ochre-tan bruising from pileus.png + smooth waxy
  // poreless creamy-ivory sterile margin rim from wax.png (zero gill streaks!).
  for(let ly=0;ly<Q;ly++){
    const v=(ly+.5)/Q
    for(let lx=0;lx<Q;lx++){
      const u=(lx+.5)/Q
      const fx=(u-.50)/.485
      const fy=Math.max(0,(v-.04)/.92)
      const r0=Math.hypot(fx,fy)
      const warp=(fbm(fx*4.0,fy*4.0,409,3)-.5)*.032
      const r=clamp(r0+warp,0,1.25)

      // Smooth poreless sterile ivory margin at r > 0.83
      const poreMask=1-ramp(.77,.86,r)

      // Multi-scale isotropic photographic micro-pore pinholes from basalt.png vesicles
      // Cross-sampled at 3 rotated/offset scales so pores read as dense round micro-pinpricks!
      const b1=basalt.lum(u*4.2+.11,v*4.2+.23)
      const b2=basalt.lum(v*7.8+.47,u*7.8+.19)
      const b3=basalt.lum((u+v)*6.4+.31,(u-v)*6.4+.67)
      const bMean=(
        basalt.lum(u*4.2+.13,v*4.2+.23)+basalt.lum(u*4.2+.09,v*4.2+.23)+
        basalt.lum(u*4.2+.11,v*4.2+.25)+basalt.lum(u*4.2+.11,v*4.2+.21)
      )*.25
      // High-pass isolated micro-pores (3-5 tiny round openings per mm feel!)
      const pitRaw=(bMean-b1)*2.5+(.49-b2)*1.35+(.49-b3)*1.15
      const porePit=ramp(.06,.44,pitRaw)*poreMask

      // Warm velvety fungal suede & natural tan-ochre bruising from pileus.png
      const [pr,pg,pb]=pileus.sample(u*1.35+.33,v*1.35+.57)
      const pLum=(pr*.30+pg*.58+pb*.12)/255
      const pMicro=pileus.lum(u*3.2+.19,v*3.2+.44)-.54
      // Silky waxy smoothness on sterile margin rim from wax.png
      const wLum=(wax.lum(u*1.5+.25,v*1.5+.41)-.58)*.16

      // Base creamy-buff hymenium (warm biscuit near rear throat -> bright ivory sterile rim)
      const throat=1-ramp(.0,.36,r)
      const rimSmooth=ramp(.78,.90,r)
      let R=mix(230,206,throat),G=mix(215,184,throat),B=mix(182,146,throat)
      R=mix(R,238,rimSmooth);G=mix(G,227,rimSmooth);B=mix(B,200,rimSmooth)

      // Authentic F. pinicola ochre-tan contact bruising blotches (subtle, never muddy)
      const bruise=ramp(.52,.78,fbm(fx*3.6+.7,fy*3.6-.4,521,3))*ramp(.64,.32,pLum)*poreMask
      R=mix(R,178,bruise*.50);G=mix(G,136,bruise*.50);B=mix(B,86,bruise*.50)

      // Apply delicate warm pore shading & suede micro-grain
      const microTone=clamp(1+(pLum-.54)*.24+pMicro*.26+wLum,.84,1.10)
      const poreShade=1-porePit*.34
      R=mix(R*microTone,136,porePit*.38)*poreShade
      G=mix(G*microTone,110,porePit*.38)*poreShade
      B=mix(B*microTone,78,porePit*.38)*poreShade

      const o=((Q+ly)*W+lx)*4
      out[o]=byte(R);out[o+1]=byte(G);out[o+2]=byte(B);out[o+3]=255
    }
  }

  // 4. Bottom-Right (256x256): Deadwood fungal attachment callus / mycelial heel.
  // Fibrous pale-ochre mycelial context strands from stipe.png + weathered deadwood
  // drift.png fibers + dark mahogany-umber resupinate bark crust from bark.png + subtle
  // damp woodland moss.png pockets.
  for(let ly=0;ly<Q;ly++){
    const v=(ly+.5)/Q
    for(let lx=0;lx<Q;lx++){
      const u=(lx+.5)/Q
      const [sr,sg,sb]=stipe.sample(u*1.7+.09,v*1.7+.14)
      const [dr,dg,db]=drift.sample(u*1.6+.31,v*1.6+.22)
      const [br,bg,bb]=bark.sample(u*1.5+.27,v*1.5+.33)
      const [mr,mg,mb]=moss.sample(u*2.0+.22,v*2.0+.51)

      const sLum=(sr*.30+sg*.58+sb*.12)/255
      const dLum=(dr*.30+dg*.58+db*.12)/255
      const bLum=(br*.30+bg*.58+bb*.12)/255

      // Radial center = exposed woody-ochre mycelial context where conk grips deadwood;
      // Outer rim = weathered warm mahogany-umber resupinate fungal crust
      const distC=Math.hypot((u-.5)*2,(v-.5)*2)
      const ctxMask=1-ramp(.48,.94,distC+(fbm(u*5.5,v*5.5,613,3)-.5)*.22)

      // Outer resupinate dark crust + bark crevices (readable warm mahogany-umber even in back-shadow)
      const crustVal=clamp(.76+(bLum-.40)*.72+(sLum-.52)*.38,.40,1.26)
      let cR=102*crustVal,cG=72*crustVal,cB=54*crustVal
      // Inner fibrous warm ochre-cork fungal mycelial context (stipe + drift)
      const fibVal=clamp(.84+(sLum-.52)*.58+(dLum-.56)*.45,.52,1.26)
      const mR=198*fibVal,mG=162*fibVal,mB=118*fibVal

      let R=mix(cR,mR,ctxMask*.84)
      let G=mix(cG,mG,ctxMask*.84)
      let B=mix(cB,mB,ctxMask*.84)

      // Subtle crevice depth & damp woodland moss specks along upper callus edges
      const crevice=ramp(.44,.18,bLum)*(1-ctxMask*.55)
      R*=(1-.24*crevice);G*=(1-.24*crevice);B*=(1-.24*crevice)

      const mossM=ramp(.56,.80,fbm(u*6.0,v*6.0,647,3))*(1-ctxMask*.85)
      R=mix(R,mr*.96+18,mossM*.38)
      G=mix(G,mg*1.10+22,mossM*.38)
      B=mix(B,mb*.86+12,mossM*.38)

      const o=((Q+ly)*W+(Q+lx))*4
      out[o]=byte(R);out[o+1]=byte(G);out[o+2]=byte(B);out[o+3]=255
    }
  }

  await rawImage(out,W,4).png().toFile(outFile)
  return {file:outFile,width:W,height:W}
}

export const atlasGroups={
  'polypore-sheet':{
    file:'polypore.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,windGrid:0,
    material:'polypore',rough:.52,
    sources:['pileus','bark','heartwood','wax','basalt','stipe','drift','moss'],
    compile:dir=>compilePolyporeAtlas(join(dir,'polypore.cutout.png'))
  }
}

export const spec={
  id:'polypore',label:'Red-belted bracket fungus',scientific:'Fomitopsis pinicola',biome:'temperate',
  archetype:'fungi',layer:'epiphyte',variants:[0,1],
  atlas:['polypore-sheet'],foliageMat:'polypore',leafSlot:0,
  ranges:[2.6,7.2,16.5],pitch:1.4,crownRadius:.14,stemRadius:.025,soilDepth:0,
  niche:{dy:[.25,40],slope:[0,1.4],moisture:[.42,1],sun:[0,.75],shade:[.20,1],trail:.4,affinity:'deadwood'},
  wind:{stem:0,branch:0,flutter:0,gust:0,touchRadius:0},
  transmission:null,roughness:{foliage:.52},
  forms:[
    {style:'compact-cluster',shelves:3,width:.185,depth:.128,thick:.068},
    {style:'tiered-colony',shelves:5,width:.220,depth:.152,thick:.078}
  ],
  estMeshKiB:160,libraryMeshKiB:265
}

// ---------------------------------------------------------------------------
// Polypore-specific 3D hoof-bracket & deadwood-heel sculpting helpers.
// ---------------------------------------------------------------------------

// Angle-weighted smooth vertex normals computed from actual emitted triangles,
// welding identical 3D positions within [startVert..endVert) so UV seams (such
// as the rolled ivory margin -> hymenium underside transition) shade seamlessly
// with zero opposing or inverted face normals.
function recomputeNormals(surf,startVert,startIdx,weld=true){
  const nV=surf.count-startVert
  const acc=Array.from({length:nV},()=>point())
  const groups=new Map()
  if(weld){
    for(let i=0;i<nV;i++){
      const vi=startVert+i
      const key=`${Math.round(surf.p[3*vi]*2e4)},${Math.round(surf.p[3*vi+1]*2e4)},${Math.round(surf.p[3*vi+2]*2e4)}`
      let g=groups.get(key)
      if(!g){g=[];groups.set(key,g)}
      g.push(i)
    }
  }
  const a=point(),b=point(),c=point(),ab=point(),ac=point(),bc=point(),fn=point()
  for(let t=startIdx;t<surf.i.length;t+=3){
    const ia=surf.i[t],ib=surf.i[t+1],ic=surf.i[t+2]
    a.fromArray(surf.p,3*ia);b.fromArray(surf.p,3*ib);c.fromArray(surf.p,3*ic)
    ab.copy(b).sub(a);ac.copy(c).sub(a);bc.copy(c).sub(b)
    fn.crossVectors(ab,ac)
    const len=fn.length()
    if(len<1e-12)continue
    fn.divideScalar(len)
    const angA=ab.angleTo(ac)
    const angB=Math.PI-ab.angleTo(bc)
    const angC=Math.max(1e-5,Math.PI-angA-angB)
    acc[ia-startVert].addScaledVector(fn,angA)
    acc[ib-startVert].addScaledVector(fn,angB)
    acc[ic-startVert].addScaledVector(fn,angC)
  }
  if(weld){
    for(const list of groups.values()){
      if(list.length<2)continue
      const sum=point()
      for(const idx of list)sum.add(acc[idx])
      if(sum.lengthSq()>1e-14){
        sum.normalize()
        for(const idx of list)acc[idx].copy(sum)
      }
    }
  }
  for(let i=0;i<nV;i++){
    const n=acc[i]
    if(n.lengthSq()>1e-14)n.normalize()
    else n.set(0,1,0)
    n.toArray(surf.n,3*(startVert+i))
  }
}

// Transform local shelf point (lx, ly, lz) into cluster space with yaw, pitch, roll,
// smoothly seating rear-boundary points (lz <= 0.008) onto the shared deadwood plane
// z ≈ -0.010 so yawed imbricate ears fuse organically into the callus with zero saw-cut fins!
function transformShelf(lx,ly,lz,ox,oy,oz,yaw,pitch,roll,seatRear=true){
  const cr=Math.cos(roll),sr=Math.sin(roll)
  const x1=lx*cr-ly*sr,y1=lx*sr+ly*cr,z1=lz
  const cp=Math.cos(pitch),sp=Math.sin(pitch)
  const x2=x1,y2=y1*cp-z1*sp,z2=y1*sp+z1*cp
  const cy=Math.cos(yaw),sy=Math.sin(yaw)
  const wx=ox+x2*cy+z2*sy
  const wy=oy+y2
  let wz=oz-x2*sy+z2*cy
  if(seatRear){
    // Gradually blend rear-edge Z into a clean shared wood-hugging plane (-0.010)
    // as lz approaches the rear root, eliminating sharp yawed rear-fin protrusions
    const rearBlend=1-ramp(-.008,.032,lz)
    wz=mix(wz,Math.min(wz,-.004)*(.35)+(-.011)*.65,rearBlend*.85)
  }
  return point(wx,wy,wz)
}

// Emit one watertight sculpted 3D hoof bracket (Fomitopsis pinicola):
//   - Thick ungulate-to-applanate dorsal hump with bold 3D concentric sulcate annual
//     growth terraces & furrows
//   - Plump semicircular rolled creamy-ivory growing margin wrapping smoothly around
//     the rim and tucking cleanly underneath
//   - Gently concave micro-pored hymenium underside
//   - Sealed rear deadwood-embedded cap flush with the shared fungal callus at z ≈ -0.015
function emitBracketShelf(surf,cfg,lod,wide){
  const {
    ox,oy,oz,width:W,depth:D,thick:T,lipR,
    yaw=0,pitch=0,roll=0,age=0,seed=1,
    lobeA=.088,lobeB=.048,lobeC=.024,
    furrows=[[0.22,.0062,.075],[0.40,.0068,.082],[0.56,.0058,.080],[0.72,.0048,.072]]
  }=cfg

  // Keep the outside of the colony at each level. Smaller shelves get
  // shorter arcs, with enough samples to turn back into the heel.
  const share=W/wide
  const segU=lod===0?(cfg.segU??22):lod===1?
    Math.max(6,Math.ceil(11*share)):Math.max(5,Math.ceil(7*share))
  const startVert=surf.count
  const startIdx=surf.i.length

  const capU0=age===0?0:.5

  // Organic scalloped kidney-to-hoof radial planform lobing
  const lobeScale=ang=>{
    const s1=Math.sin(ang*2+seed*1.7)*lobeA
    const s2=Math.cos(ang*3-seed*2.3)*lobeB
    const s3=Math.sin(ang*5+seed*3.1)*(lobeC??.024)
    const kidney=1+.11*Math.sin(Math.abs(ang)*1.85)
    return (1+s1+s2+s3)*kidney
  }

  // Bold 3D concentric sulcate annual growth ridges & recessed furrows
  const ridgeRelief=(rv,ang)=>{
    let dy=0,dr=0
    const angWarp=.022*Math.sin(ang*2.4+seed*1.9)+.012*Math.cos(ang*4.2-seed)
    const rW=rv+angWarp
    for(let k=0;k<furrows.length;k++){
      const [rc,amp,wid]=furrows[k]
      const d=rW-rc
      const groove=-amp*Math.exp(-Math.pow(d/(wid*.42),2))
      const swell=amp*.82*Math.exp(-Math.pow((d-wid*.62)/(wid*.64),2))
      dy+=(groove+swell)
      dr+=swell*.52
    }
    const edgeFade=ramp(.04,.15,rv)*(1-ramp(.85,.97,rv))
    const earFade=.52+.48*Math.cos(ang)
    return {dy:dy*edgeFade*earFade,dr:dr*edgeFade*earFade}
  }

  const yRim=lipR*1.08
  const angMax=Math.PI*.55
  const upperPt=(rv,ang)=>{
    const lb=lobeScale(ang)
    const {dy,dr}=ridgeRelief(rv,ang)
    const rEff=clamp(rv+dr,0,1.02)
    // Broad solid rear attachment root wrapping gently backward around the ears into the callus
    const earTuck=ramp(.72,1.0,Math.abs(ang)/angMax)
    const heelSpread=.15*W*(1-rv)*(1-rv)*Math.sin(ang)
    const lx=Math.sin(ang)*W*.50*rEff*lb*(1-.14*earTuck)+heelSpread
    const lz=Math.cos(ang)*D*.94*rEff*lb-.008*earTuck-.004
    // Chunky perennial hoof dome dropping into concentric terraces
    const dome=Math.pow(Math.max(0,1-Math.pow(clamp(rv/.94,0,1),1.40)),.68)
    const crownTilt=.85+.15*Math.max(0,Math.cos(ang))
    const ly=yRim+(T-yRim)*dome*crownTilt+dy
    return [lx,ly,lz]
  }

  // Plump semicircular rolled ivory growing lip curling organically inward at the rear ears
  const lipPt=(phi,ang)=>{
    const lb=lobeScale(ang)
    const earTuck=ramp(.72,1.0,Math.abs(ang)/angMax)
    const localLip=lipR*(.58+.48*Math.max(0,Math.cos(ang)))*(.92+.16*Math.cos(ang*3+seed))*(1-.22*earTuck)
    const rOuter=.895
    const rRad=rOuter+(localLip/Math.max(.06,D))*(Math.cos(phi)+.10)
    const lx=Math.sin(ang)*W*.50*rRad*lb*(1-.14*earTuck)
    const lz=Math.cos(ang)*D*.94*rRad*lb-.008*earTuck-.004
    const rimWave=.0048*Math.sin(ang*2.7+seed*2.1)*Math.max(0,Math.cos(ang))
    const ly=yRim+rimWave+localLip*Math.sin(phi)
    return [lx,ly,lz]
  }

  // Gently concave micro-pored hymenium underside tucked behind the rolled lip
  const underPt=(rv,ang)=>{
    const lb=lobeScale(ang)
    const earTuck=ramp(.72,1.0,Math.abs(ang)/angMax)
    const localLip=lipR*(.58+.48*Math.max(0,Math.cos(ang)))*(.92+.16*Math.cos(ang*3+seed))*(1-.22*earTuck)
    const heelSpread=.14*W*(1-rv)*(1-rv)*Math.sin(ang)
    const lx=Math.sin(ang)*W*.50*rv*lb*(1-.14*earTuck)+heelSpread
    const lz=Math.cos(ang)*D*.94*rv*lb-.008*earTuck-.004
    const lipBase=yRim-localLip*Math.sin(1.38)
    const concave=Math.min(.0036,localLip*.30)*Math.sin(clamp(rv/.88,0,1)*Math.PI)
    const rearThroat=-.009*(1-ramp(0,.56,rv))
    const rimWave=.0048*Math.sin(ang*2.7+seed*2.1)*Math.max(0,Math.cos(ang))*ramp(.3,.88,rv)
    const ly=lipBase+concave+rearThroat+rimWave
    return [lx,ly,lz]
  }

  // Fan UV mapping maximizing texel coverage inside each 256x256 quadrant (maps [-angMax..angMax] -> [-PI/2..PI/2])
  const capUV=(rUv,ang)=>{
    const aUv=ang*(Math.PI*.5/angMax)
    const u=capU0+.5*(.50+.48*rUv*Math.sin(aUv))
    const v=.5*(.04+.91*rUv*Math.cos(aUv))
    return [clamp(u,capU0+.004,capU0+.496),clamp(v,.004,.496)]
  }
  const hymUV=(rUv,ang)=>{
    const aUv=ang*(Math.PI*.5/angMax)
    const u=.5*(.50+.48*rUv*Math.sin(aUv))
    const v=.5+.5*(.04+.91*rUv*Math.cos(aUv))
    return [clamp(u,.004,.496),clamp(v,.504,.996)]
  }
  const rearUV=(lx,ly)=>{
    const u=.5+.5*clamp(.5+lx/(W*1.12),.05,.95)
    const v=.5+.5*clamp(.82-ly/(T*1.32),.05,.95)
    return [u,v]
  }

  // Upper dome + concentric furrows + plump rolled lip stations
  // LOD 0 stations align closely with furrow troughs & ridge crests so 3D relief reads sharply!
  const upperStations=lod===0
    ?[
      {kind:'up',rv:.14,ruv:.15,col:[.94,.93,.92]},
      {kind:'up',rv:.23,ruv:.24,col:[.95,.94,.93]},
      {kind:'up',rv:.32,ruv:.33,col:[.98,.97,.96]},
      {kind:'up',rv:.41,ruv:.42,col:[.97,.96,.95]},
      {kind:'up',rv:.50,ruv:.51,col:[1.00,.99,.98]},
      {kind:'up',rv:.59,ruv:.60,col:[1.00,.99,.98]},
      {kind:'up',rv:.70,ruv:.71,col:[1.02,1.01,.99]},
      {kind:'up',rv:.80,ruv:.80,col:[1.03,1.01,.99]},
      {kind:'lip',phi:1.08,ruv:.87,col:[1.02,1.01,.99]},
      {kind:'lip',phi:.46,ruv:.925,col:[1.01,1.00,.98]},
      {kind:'lip',phi:-.14,ruv:.965,col:[.99,.98,.96]},
      {kind:'lip',phi:-.78,ruv:.99,col:[.96,.95,.93]},
      {kind:'lip',phi:-1.38,ruv:1.00,col:[.94,.93,.91]}
    ]
    :lod===1
    ?[
      {kind:'up',rv:.24,ruv:.25,col:[.95,.94,.93]},
      {kind:'up',rv:.50,ruv:.51,col:[.99,.98,.97]},
      {kind:'up',rv:.76,ruv:.77,col:[1.02,1.00,.98]},
      {kind:'lip',phi:.62,ruv:.90,col:[1.01,1.00,.98]},
      {kind:'lip',phi:-.24,ruv:.96,col:[.98,.97,.95]},
      {kind:'lip',phi:-1.38,ruv:1.00,col:[.94,.93,.91]}
    ]
    :[
      {kind:'up',rv:.78,ruv:.79,col:[1.01,1.00,.98]},
      {kind:'lip',phi:.08,ruv:.94,col:[.99,.98,.96]},
      {kind:'lip',phi:-1.38,ruv:1.00,col:[.94,.93,.91]}
    ]

  const [cUx,cUy,cUz]=upperPt(0,0)
  const topHub=surf.vertex(
    transformShelf(cUx,cUy,cUz,ox,oy,oz,yaw,pitch,roll),
    point(0,1,0),...capUV(0,0),[.90,.89,.88],still
  )
  const leftUpperEar=[],rightUpperEar=[]
  let prevRing=-1
  for(let rIdx=0;rIdx<upperStations.length;rIdx++){
    const st=upperStations[rIdx]
    const ringStart=surf.count
    for(let i=0;i<=segU;i++){
      const ang=mix(-angMax,angMax,i/segU)
      const [lx,ly,lz]=st.kind==='up'?upperPt(st.rv,ang):lipPt(st.phi,ang)
      const [u,v]=capUV(st.ruv,ang)
      const furShade=st.kind==='up'?clamp(1+ridgeRelief(st.rv,ang).dy*22,.82,1.08):1
      const col=[st.col[0]*furShade,st.col[1]*furShade,st.col[2]*furShade]
      const vi=surf.vertex(transformShelf(lx,ly,lz,ox,oy,oz,yaw,pitch,roll),point(0,1,0),u,v,col,still)
      if(i===0)leftUpperEar.push([lx,ly,lz])
      if(i===segU)rightUpperEar.push([lx,ly,lz])
      if(i){
        const b=vi
        if(rIdx===0)surf.i.push(topHub,b-1,b)
        else{const a=prevRing+i;surf.quad(a-1,b-1,b,a)}
      }
    }
    prevRing=ringStart
  }

  // Micro-pored hymenium underside sharing exact 3D lip-edge ring with smooth normals
  const underStations=lod===0
    ?[{kind:'lip',phi:-1.38,ruv:.92,col:[.96,.95,.93]},{kind:'un',rv:.78,ruv:.80,col:[.98,.97,.94]},
      {kind:'un',rv:.54,ruv:.56,col:[.96,.94,.91]},{kind:'un',rv:.26,ruv:.28,col:[.91,.89,.84]}]
    :lod===1
    ?[{kind:'lip',phi:-1.38,ruv:.92,col:[.96,.95,.93]},{kind:'un',rv:.56,ruv:.58,col:[.96,.94,.91]},
      {kind:'un',rv:.24,ruv:.26,col:[.91,.89,.84]}]
    :[{kind:'lip',phi:-1.38,ruv:.92,col:[.96,.95,.93]}]

  const leftUnderEar=[],rightUnderEar=[]
  let prevUnder=-1
  for(let rIdx=0;rIdx<underStations.length;rIdx++){
    const st=underStations[rIdx]
    const ringStart=surf.count
    for(let i=0;i<=segU;i++){
      const ang=mix(-angMax,angMax,i/segU)
      const [lx,ly,lz]=st.kind==='lip'?lipPt(st.phi,ang):underPt(st.rv,ang)
      const [u,v]=hymUV(st.ruv,ang)
      const vi=surf.vertex(transformShelf(lx,ly,lz,ox,oy,oz,yaw,pitch,roll),point(0,-1,0),u,v,st.col,still)
      if(i===0&&rIdx>0)leftUnderEar.push([lx,ly,lz])
      if(i===segU&&rIdx>0)rightUnderEar.push([lx,ly,lz])
      if(i&&rIdx>0){
        const a=prevUnder+i,b=vi
        surf.quad(a-1,b-1,b,a)
      }
    }
    prevUnder=ringStart
  }
  const [cLx,cLy,cLz]=underPt(0,0)
  const botHub=surf.vertex(
    transformShelf(cLx,cLy,cLz,ox,oy,oz,yaw,pitch,roll),
    point(0,-1,0),...hymUV(0,0),[.85,.82,.76],still
  )
  for(let i=1;i<=segU;i++){
    surf.i.push(prevUnder+i-1,botHub,prevUnder+i)
  }

  recomputeNormals(surf,startVert,startIdx,true)

  // Sealed rear deadwood-embedded cap seated smoothly behind the rear boundary loop
  const rearLoop=[
    [cUx,cUy,cUz],
    ...rightUpperEar,
    ...rightUnderEar,
    [cLx,cLy,cLz],
    ...[...leftUnderEar].reverse(),
    ...[...leftUpperEar].reverse()
  ]
  const capStart=surf.count,capIdx=surf.i.length
  const rearHubLocal=[0,yRim,-.024]
  const rearHub=surf.vertex(
    transformShelf(rearHubLocal[0],rearHubLocal[1],rearHubLocal[2],ox,oy,oz,yaw,pitch,roll,false),
    point(0,0,-1),...rearUV(rearHubLocal[0],rearHubLocal[1]),[.94,.90,.84],still
  )
  const ringIds=[]
  for(const [lx,ly,lz] of rearLoop){
    ringIds.push(surf.vertex(
      transformShelf(lx,ly,lz,ox,oy,oz,yaw,pitch,roll,true),
      point(0,0,-1),...rearUV(lx,ly),[.92,.88,.82],still
    ))
  }
  const nLoop=ringIds.length
  for(let i=0;i<nLoop;i++){
    const a=ringIds[i],b=ringIds[(i+1)%nLoop]
    // The loop goes from the crest down the right ear. From the back
    // of the colony it is counterclockwise, opposite the cap's seam.
    surf.i.push(rearHub,a,b)
  }
  recomputeNormals(surf,capStart,capIdx,false)
}

// Emit a tight, contoured, closed 3D woody fungal attachment callus / mycelial heel
// spanning z ≈ -0.028..+0.014 that hugs ONLY the real shelf root silhouette (pulling
// empty corners cleanly inward so zero stray bark slab ever pokes out around clusters!).
function emitAttachmentHeel(surf,shelves,lod,seed){
  let xLo=Infinity,xHi=-Infinity,yLo=Infinity,yHi=-Infinity
  for(const s of shelves){
    xLo=Math.min(xLo,s.ox-s.width*.34)
    xHi=Math.max(xHi,s.ox+s.width*.34)
    yLo=Math.min(yLo,s.oy+.004)
    yHi=Math.max(yHi,s.oy+s.thick*.62)
  }
  const cx=(xLo+xHi)*.5,cy=(yLo+yHi)*.5
  const rx=(xHi-xLo)*.50,ry=(yHi-yLo)*.48
  const segA=lod===0?14:lod===1?9:6
  const segB=lod===0?8:lod===1?5:4

  const startVert=surf.count,startIdx=surf.i.length

  // Contoured, shelf-root-hugging mycelial callus (shrinks cleanly wherever no shelf root exists!)
  const heelPt=(theta,phi)=>{
    const ct=Math.cos(theta),st=Math.sin(theta)
    const cp=Math.cos(phi),sp=Math.sin(phi)
    const gnarl=1+.05*Math.sin(theta*3+seed)+.04*Math.cos(phi*3-seed*1.7)
    const rawX=cx+rx*ct*sp*gnarl
    const rawY=cy+ry*st*sp*gnarl
    let near=0
    for(const s of shelves){
      const dx=(rawX-s.ox)/Math.max(.04,s.width*.34)
      const dy=(rawY-(s.oy+s.thick*.34))/Math.max(.02,s.thick*.56)
      near=Math.max(near,Math.exp(-(dx*dx+dy*dy)*1.35))
    }
    // Pull empty corners (where near < 0.35) smoothly inward toward shelf roots
    const hug=mix(.56,1.0,ramp(.08,.72,near))
    const lx=cx+(rawX-cx)*hug
    const ly=cy+(rawY-cy)*hug
    const zFront=.010+.008*near
    const zBack=.019+.006*near
    const lz=-.008+(cp>=0?zFront:zBack)*cp
    return point(lx,ly,lz)
  }

  const uvHeel=(theta,phi)=>{
    // Rear deadwood-seat face displays warm fibrous mycelial context; perimeter transitions into crust
    const rMap=mix(.46,.28,ramp(-.15,.85,-Math.cos(phi)))
    const u=.5+.5*clamp(.5+rMap*Math.cos(theta)*Math.sin(phi),.04,.96)
    const v=.5+.5*clamp(.5-rMap*Math.sin(theta)*Math.sin(phi),.04,.96)
    return [u,v]
  }

  const frontPole=surf.vertex(heelPt(0,0),point(0,0,1),.75,.75,[.92,.88,.82],still)
  let prevRing=-1
  for(let j=1;j<segB;j++){
    const phi=(j/segB)*Math.PI
    const ringStart=surf.count
    for(let i=0;i<=segA;i++){
      const theta=(i%segA)/segA*TAU
      const p=heelPt(theta,phi)
      const [u,v]=uvHeel(theta,phi)
      const sh=mix(.94,.96,j/segB)
      const vi=surf.vertex(p,point(0,0,1),u,v,[sh,sh*.97,sh*.93],still)
      if(i){
        if(j===1)surf.i.push(frontPole,vi-1,vi)
        else{const a=prevRing+i;surf.quad(a-1,vi-1,vi,a)}
      }
    }
    prevRing=ringStart
  }
  const rearPole=surf.vertex(heelPt(0,Math.PI),point(0,0,-1),.75,.75,[.96,.92,.86],still)
  for(let i=1;i<=segA;i++){
    surf.i.push(prevRing+i-1,rearPole,prevRing+i)
  }

  recomputeNormals(surf,startVert,startIdx,true)
}

export function grow(species,variant=0,lod=0,env=null){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const surf=model.part(species.foliageMat)

  // Curated biological shelf colonies:
  //   v0: Compact 3-shelf perennial cluster (dominant mature hoof + upper-right overlap + lower-left active tier)
  //   v1: Mature 5-shelf tiered imbricate deadwood colony (cascading multi-age staircase + plump juvenile cushion)
  const shelves=variant===0
    ?[
      {
        ox:-.006,oy:.052,oz:.003,width:.184,depth:.128,thick:.068,lipR:.0132,
        yaw:-.06,pitch:.03,roll:-.03,age:0,seed:11,segU:24,
        lobeA:.088,lobeB:.048,lobeC:.022,
        furrows:[[.22,.0064,.076],[.40,.0070,.082],[.56,.0058,.080],[.72,.0048,.072]]
      },
      {
        ox:.044,oy:.098,oz:.001,width:.138,depth:.098,thick:.052,lipR:.0112,
        yaw:.24,pitch:.02,roll:.04,age:0,seed:29,segU:20,
        lobeA:.092,lobeB:.044,lobeC:.020,
        furrows:[[.26,.0050,.082],[.48,.0056,.082],[.70,.0044,.074]]
      },
      {
        ox:-.046,oy:.016,oz:.002,width:.124,depth:.088,thick:.044,lipR:.0116,
        yaw:-.26,pitch:.04,roll:-.04,age:1,seed:47,segU:18,
        lobeA:.080,lobeB:.050,lobeC:.024,
        furrows:[[.28,.0044,.086],[.54,.0048,.082],[.74,.0036,.072]]
      }
    ]
    :[
      {
        ox:-.010,oy:.062,oz:.004,width:.214,depth:.148,thick:.078,lipR:.0146,
        yaw:-.05,pitch:.03,roll:-.02,age:0,seed:61,segU:22,
        lobeA:.092,lobeB:.048,lobeC:.024,
        furrows:[[.21,.0068,.075],[.39,.0076,.082],[.56,.0062,.080],[.72,.0050,.072]]
      },
      {
        ox:.054,oy:.116,oz:.001,width:.172,depth:.120,thick:.062,lipR:.0124,
        yaw:.22,pitch:.02,roll:.03,age:0,seed:83,segU:18,
        lobeA:.084,lobeB:.046,lobeC:.022,
        furrows:[[.24,.0056,.080],[.46,.0060,.082],[.68,.0046,.074]]
      },
      {
        ox:-.050,oy:.130,oz:.000,width:.136,depth:.096,thick:.050,lipR:.0108,
        yaw:-.24,pitch:.01,roll:-.04,age:0,seed:109,segU:15,
        lobeA:.088,lobeB:.042,lobeC:.020,
        furrows:[[.28,.0046,.084],[.52,.0050,.082],[.72,.0038,.072]]
      },
      {
        ox:.056,oy:.024,oz:.003,width:.148,depth:.104,thick:.050,lipR:.0118,
        yaw:.28,pitch:.04,roll:.05,age:1,seed:131,segU:15,
        lobeA:.078,lobeB:.052,lobeC:.022,
        furrows:[[.28,.0048,.084],[.54,.0048,.082],[.74,.0038,.072]]
      },
      {
        ox:-.058,oy:.014,oz:.004,width:.104,depth:.074,thick:.040,lipR:.0116,
        yaw:-.32,pitch:.05,roll:-.05,age:1,seed:157,segU:13,
        lobeA:.074,lobeB:.042,lobeC:.018,
        furrows:[[.34,.0038,.088],[.62,.0038,.080]]
      }
    ]

  // Losing the low shelf also pulled the attachment up the trunk. Spend
  // the far budget on every rim and fan the flatter underside to its hub.
  const wide=Math.max(...shelves.map(s=>s.width))
  emitAttachmentHeel(surf,shelves,lod,variant*31+7)
  for(const cfg of shelves){
    emitBracketShelf(surf,cfg,lod,wide)
  }

  // Hero shelf coordinates for crisp, repeatable macro close-up cameras:
  //   1. crust-and-belt: elevated oblique macro framing the full 3D concentric crust -> red belt -> ivory rim progression
  //   2. pored-hymenium: low upward-angled close-up framing rolled ivory lip & creamy-buff micro-pored underside
  //   3. substrate-heel: rear-quarter/side close-up framing the z ≈ 0 deadwood callus & fused imbricate shelf roots
  const hero=shelves[0]
  const inspect=[
    {
      name:'crust-and-belt',
      point:[hero.ox+.010,hero.oy+hero.thick*.50,hero.depth*.48],
      eye:[hero.ox+.125,hero.oy+hero.thick*2.45,hero.depth*1.82],
      width:hero.width*1.32,fov:34
    },
    {
      name:'pored-hymenium',
      point:[hero.ox+.008,hero.oy+.008,hero.depth*.52],
      eye:[hero.ox-.075,hero.oy-.138,hero.depth*1.62],
      width:hero.width*1.25,fov:36
    },
    {
      name:'substrate-heel',
      point:[0,hero.oy+.022,.024],
      eye:[variant===0?-.270:.315,hero.oy+.058,-.078],
      width:hero.width*1.55,fov:38
    }
  ]

  model.tags={
    species:species.id,archetype:'fungi',variant,lod,
    shells:shelves.length+1,
    inspect,
    animation:{wind:species.wind,touchRadius:0,height:form.thick*2.5,reach:form.depth}
  }
  return model
}
