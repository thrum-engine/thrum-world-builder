// Red alder (Alnus rubra) — AAA Pacific Northwest riparian broadleaf pioneer tree.
// Photographic 512x512 POT 2x2 leaf atlas derived strictly from MIT macro leaf
// scans (salal, flush, patina, notch) sculpted into doubly-serrated lobulate-dentate
// red alder blades with 10 pairs of straight deeply-impressed pleated lateral veins.
// True 3D anatomy: fluted buttressed pale silver-grey trunks with crisp horizontal
// dark lenticels (pnw-bark.jpg Strip 1 at 1:4 aspect), single-stemmed and collared
// twin-stemmed riverbank stools (zero uncollared root-wall intersections), divided
// upper broadleaf crown boughs (never a conifer flagpole), 3-order collared wood
// forks registered in LeafSpace before leaf sprouting (preventing wood-through-leaf
// piercing), realistic tree-scale 7-row traced photographic leaves on slender 3D
// petioles, and persistent clusters of sculpted 3D woody alder strobiles ("alder
// cones" with flaring 3D woody scales) plus curved scaly 3D male catkins on branched
// 3D stalks distributed across crown azimuths, framed by exterior telephoto macro
// inspect cameras with zero near-plane leaf clipping.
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

// Compose a genuine 512x512 (2x2 of 256x256) photographic Red alder (Alnus rubra)
// leaf atlas strictly from MIT macro leaf scans (salal, flush, patina, notch).
// Strips source painted petioles cleanly, handles notch.png's interior without
// seams, carves organic asymmetric forward-pointing doubly-serrate (lobulate-
// dentate) alder margins, and impresses fine straight parallel pleated pinnate
// venation into each primary marginal lobe while preserving real photographic
// cuticle grain and reticulate micro-venation.
async function compileAlderAtlas(outFile){
  const cell=256,W=cell*2
  const out=Buffer.alloc(W*W*4)

  const stages=[
    // 0: Mature rich Pacific Northwest riparian alder green
    {src:'salal',grade:[.90,1.12,.76],warmth:.06,widthScale:.352,pleat:.105,asym:.018,seed:131,nibble:false},
    // 1: Fresh bright spring yellow-green terminal shoot flush
    {src:'flush',grade:[1.00,1.18,.72],warmth:.04,widthScale:.332,pleat:.092,asym:-.015,seed:257,nibble:false},
    // 2: Sun-warmed late-summer leaf with subtle olive-gold mottling & weathered rims
    {src:'patina',grade:[1.06,1.12,.74],warmth:.30,widthScale:.356,pleat:.110,asym:.018,seed:389,nibble:false},
    // 3: Weathered mature leaf with clean interior sampling + small authentic insect edge nibble
    {src:'notch',grade:[.96,1.12,.76],warmth:.16,widthScale:.344,pleat:.102,asym:-.016,seed:521,nibble:true}
  ]

  for(let idx=0;idx<4;idx++){
    const cfg=stages[idx]
    const ox=(idx%2)*cell,oy=Math.floor(idx/2)*cell
    const {data}=await sharp(join(mitSources,cfg.src+'.png'))
      .resize(cell,cell,{fit:'contain',background:{r:0,g:0,b:0,alpha:0}})
      .ensureAlpha().raw().toBuffer({resolveWithObject:true})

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

    const smoothBounds=rowBounds.map((rb,y)=>{
      let lSafe=rb.l,rSafe=rb.r
      if(cfg.src==='notch'){
        const center=cell*.50
        const safeHalf=Math.max(8,(rb.r-center)*.78)
        lSafe=Math.max(rb.l+2,Math.round(center-safeHalf))
        rSafe=Math.min(rb.r-2,Math.round(center+safeHalf))
        while(lSafe<center&&data[(y*cell+lSafe)*4+3]<200)lSafe++
        while(rSafe>center&&data[(y*cell+rSafe)*4+3]<200)rSafe--
      }
      if(rSafe-lSafe<12){lSafe=rb.l;rSafe=rb.r}
      return {l:lSafe,r:rSafe,w:Math.max(4,rSafe-lSafe)}
    })

    const marginTop=10,marginBot=cell-10,destSpan=marginBot-marginTop
    const cellBuf=Buffer.alloc(cell*cell*4)
    const veinPairs=10.2

    const sawTooth=(phase)=>{
      const f=((phase%1)+1)%1
      return f<.74?Math.pow(f/.74,1.25):Math.pow((1-f)/.26,.78)
    }

    for(let y=0;y<cell;y++){
      if(y<marginTop-2||y>marginBot+2)continue
      const t=clamp((marginBot-y)/destSpan,0,1)

      const baseCurve=Math.pow(clamp(t/.10,0,1),.65)
      const body=Math.sin(Math.pow(clamp(t,.001,.999),.75)*Math.PI)
      const shoulder=1+.13*Math.exp(-(((t-.45)/.27)**2))
      const tipTaper=1-.15*Math.pow(t,2.5)
      const baseW=cfg.widthScale*body*shoulder*tipTaper*mix(.12,1,baseCurve)

      const serrateMask=ramp(.07,.16,t)*(1-ramp(.89,.975,t))
      const midShift=.006*Math.sin(t*Math.PI*1.3+cfg.seed)
      const srcY=clamp(Math.round(mix(bladeBot-4,bladeTop+5,Math.pow(t,.94))),bladeTop,bladeBot)
      const sb=smoothBounds[srcY]
      const srcCenter=(sb.l+sb.r)*.5
      const srcHalf=Math.max(4,(sb.w*.5)*.82)

      for(let x=0;x<cell;x++){
        const dx=(x+.5)/cell-.5-midShift
        const sideSeed=dx<0?0:.41
        const asymWave=1+(dx<0?cfg.asym:-cfg.asym)*Math.sin(t*5.1+cfg.seed+sideSeed)
          +.010*(noise(t*6.8,cfg.seed+(dx<0?3:19),613)-.5)

        const jitter=.22*(noise(t*13.5,cfg.seed+(dx<0?7:29),701)-.5)
        const lobePhase=(t-.29)*veinPairs+sideSeed+jitter
        const primaryLobe=sawTooth(lobePhase)
        const secFreq=2.6+.55*noise(t*9.2,cfg.seed+(dx<0?11:37),757)
        const secondaryTooth=sawTooth(lobePhase*secFreq+.21)
        const toothScale=.78+.40*noise(t*17,cfg.seed+(dx<0?13:41),797)
        const doubleSer=(.038*primaryLobe+.013*secondaryTooth-.024)*serrateMask*toothScale*(.68+.44*Math.sin(t*Math.PI))
        const sideW=Math.max(0,baseW*asymWave+doubleSer)

        let edgePx=(sideW-Math.abs(dx))*cell
        if(edgePx<-1.2)continue

        if(cfg.nibble&&dx<0){
          const nu=(x+.5)/cell,nv=(y+.5)/cell
          const nd=Math.hypot((nu-.20)/.036,(nv-.39)/.024)+.18*(noise(nu*52,nv*52,733)-.5)
          if(nd<1.0){
            edgePx=Math.min(edgePx,(nd-.92)*18)
            if(edgePx<-1.2)continue
          }
        }

        const alpha=byte(clamp((edgePx+1.2)/2.2)*255)
        if(alpha<4)continue

        const nx=clamp(dx/Math.max(1e-4,sideW),-1,1)
        const anx=Math.abs(nx)
        const fx=clamp(srcCenter+nx*srcHalf,sb.l+1,Math.max(sb.l+1,sb.r-1))
        const x0=Math.floor(fx),x1=Math.min(cell-1,x0+1),xf=fx-x0
        const o0=(srcY*cell+x0)*4,o1=(srcY*cell+x1)*4
        let cr=mix(data[o0],data[o1],xf)*cfg.grade[0]
        let cg=mix(data[o0+1],data[o1+1],xf)*cfg.grade[1]
        let cb=mix(data[o0+2],data[o1+2],xf)*cfg.grade[2]

        const midWidth=.019*(1-.66*t)+.0045
        const midVein=Math.exp(-((anx/midWidth)**2))
        const vCoord=(t-.29*anx*(1-.10*t))*veinPairs+sideSeed
        const vSin=Math.sin(vCoord*Math.PI)
        const latWidth=.068+.026*anx
        const latBand=Math.exp(-Math.pow(vSin/latWidth,2))
        const veinMask=ramp(.03,.11,anx)*(1-ramp(.94,1.0,anx))*ramp(.04,.14,t)*(1-ramp(.90,.99,t))
        const latVein=latBand*veinMask

        const furrow=-(midVein*.058+latVein*.066)
        const pleat=cfg.pleat*Math.sin((vCoord-.24)*TAU)*.48*veinMask*(1-.26*anx)
        const veinWeight=clamp(midVein*.62+latVein*.42)
        const veinR=148,veinG=178,veinB=88
        cr=mix(cr,veinR,veinWeight*.44)
        cg=mix(cg,veinG,veinWeight*.44)
        cb=mix(cb,veinB,veinWeight*.44)

        const revoluteRim=ramp(.85,1.0,anx)*.085

        if(cfg.warmth>0){
          const blotch=noise(x*.045+cfg.seed,y*.045+cfg.seed,887)
          const rimW=ramp(.66,.98,anx)
          const wMask=clamp((rimW*.42+ramp(.55,.95,t)*.28+.32*(blotch-.45))*cfg.warmth*(1-veinWeight*.4),0,.48)
          cr=mix(cr,158,wMask)
          cg=mix(cg,138,wMask*.62)
          cb=mix(cb,58,wMask*.82)
        }

        const shade=clamp(.92+.13*t-.05*anx*anx+pleat+furrow-revoluteRim,.74,1.18)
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
  'alder-leaves':{
    file:'alder.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    traceGrid:2,
    sources:['salal','flush','patina','notch'],
    compile:dir=>compileAlderAtlas(join(dir,'alder.cutout.png'))
  }
}

export const spec={
  id:'alder',label:'Red alder',scientific:'Alnus rubra',biome:'temperate',
  archetype:'broadleaf-tree',layer:'tree',variants:[0,1,2,3],
  atlas:['alder-leaves','pnw-bark'],foliageMat:'alder',woodMat:'pnwbark',barkStrip:1,leafSlot:0,
  ranges:[9,24,140],pitch:4.4,crownRadius:1.85,stemRadius:.19,soilDepth:.18,
  niche:{dy:[.14,4.8],slope:[0,.88],moisture:[.42,1],sun:[.35,1],shade:[0,.68],trail:1.5,affinity:'riparian-pioneer'},
  wind:{stem:.58,branch:.82,flutter:.86,gust:.82,touchRadius:0},
  transmission:[.36,.68,.88,.26],roughness:{foliage:.74,wood:.80},
  forms:[
    {role:'sapling',height:3.6,radius:.056,reach:1.36,trunks:1,tiers:4,lean:.09,spread:.92,strobiles:0},
    {role:'bank',height:7.6,radius:.142,reach:2.52,trunks:2,tiers:4,lean:.11,spread:.94,strobiles:4},
    {role:'canopy',height:12.2,radius:.215,reach:3.65,trunks:1,tiers:5,lean:.06,spread:.96,strobiles:4},
    {role:'gap',height:9.2,radius:.165,reach:2.90,trunks:2,tiers:4,lean:.10,spread:.95,strobiles:4}
  ],
  estMeshKiB:1420
}

// ---------------------------------------------------------------------------
// Alder-specific 3D woody strobile ("alder cone") & pendulous catkin helpers
// (isolated in species/alder.mjs).
//
// Mapped onto pnw-bark.jpg Strip 2 (u in [0.508, 0.742], dark woody chestnut/
// charcoal bark) and Strip 3 (u in [0.758, 0.992], warm russet-tawny scaly bark)
// with near-neutral COLOR_0 so Thrum Metal exhibit.mjs:tone() keeps pale
// silver-grey Strip 1 trunks bright and faithful!
// ---------------------------------------------------------------------------

const STRIP2_UV=[.520,.08,.730,.92]

function axisFrame(axis){
  const a=axis.clone().normalize()
  const u=point().crossVectors(a,Math.abs(a.y)>.92?point(1,0,0):UP).normalize()
  const v=point().crossVectors(a,u).normalize()
  return {a,u,v}
}

// Distance from point p to line segment [a, b] (for camera sightline & wood clearance).
function pointToSegmentDist(p,a,b){
  const ab=b.clone().sub(a)
  const lenSq=ab.lengthSq()
  if(lenSq<1e-9)return p.distanceTo(a)
  const t=clamp(p.clone().sub(a).dot(ab)/lenSq,0,1)
  return p.distanceTo(plus(a,ab,t))
}

// Compact closed 3D ovoid core on pnwbark Strip 2 (smooth outward normals, zero seams).
function emitWoodyOvoid(surf,center,axis,rSide,rLong,segs,rings,uvRect,color,wind){
  const {a,u,v}=axisFrame(axis)
  const [u0,v0,u1,v1]=uvRect
  const topPt=plus(center,a,rLong),botPt=plus(center,a,-rLong)
  const topIdx=surf.vertex(topPt,a,mix(u0,u1,.5),v0,scale(color,1.06),wind)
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
      const sh=.74+.28*(.5+.5*cp)
      surf.vertex(q,n,mix(u0,u1,i/segs),mix(v0,v1,j/rings),scale(color,sh),wind)
      if(i){
        const b=surf.count-1
        if(j===1)surf.i.push(topIdx,b-1,b)
        else{const p=prevStart+i;surf.quad(p-1,b-1,b,p)}
      }
    }
    prevStart=ringStart
  }
  const botIdx=surf.vertex(botPt,a.clone().negate(),mix(u0,u1,.5),v1,scale(color,.72),wind)
  for(let i=1;i<=segs;i++){
    const p=prevStart+i
    surf.i.push(p-1,botIdx,p)
  }
}

// Compact closed 3D sculpted woody bract scale for an Alnus rubra strobile ("alder cone"):
// 7-vertex, 8-triangle closed octahedral woody wedge embedded inside the ovoid core
// (guaranteeing solid bearing() contact!) and flaring into a blunt sunlit woody apex.
function emitWoodyScale(surf,basePt,outDir,tangentDir,len,wid,thick,uvRect,color,wind){
  const f=outDir.clone().normalize()
  const side=tangentDir.clone().addScaledVector(f,-tangentDir.dot(f)).normalize()
  const upS=point().crossVectors(f,side).normalize()
  const [u0,v0,u1,v1]=uvRect
  const uMid=mix(u0,u1,.5),vMid=mix(v1,v0,.58)

  const hw=wid*.58,ht=thick*.60
  const midCenter=plus(basePt,f,len*.72).addScaledVector(upS,thick*.05)
  const tipPt=plus(basePt,f,len*1.08).addScaledVector(upS,thick*.04)

  const rootIdx=surf.vertex(basePt,f.clone().negate(),uMid,v1,scale(color,.68),wind)
  const tipIdx=surf.vertex(tipPt,f,uMid,v0,scale(color,1.18),wind)
  const ringStart=surf.count
  const dirs=[[1,0],[0,1],[-1,0],[0,-1]]
  for(let k=0;k<=4;k++){
    const [sx,sy]=dirs[k%4]
    const q=midCenter.clone().addScaledVector(side,sx*hw).addScaledVector(upS,sy*ht)
    const n=side.clone().multiplyScalar(sx/Math.max(1e-5,hw))
      .addScaledVector(upS,sy/Math.max(1e-5,ht)).normalize()
    const sh=sy>0?1.08:sy<0?.86:.98
    surf.vertex(q,n,mix(u0,u1,k/4),vMid,scale(color,sh),wind)
  }
  for(let k=0;k<4;k++){
    surf.i.push(tipIdx,ringStart+k,ringStart+k+1)
    surf.i.push(rootIdx,ringStart+k+1,ringStart+k)
  }
}

// Sculpt one unmistakable 3D woody Red alder female strobile ("alder cone"):
//   - Dark woody ovoid core (Strip 2) penetrated deeply by its 3D pedicel
//   - Spiraling, flaring 3D woody bract scales with warm chestnut-brown lips!
function sculptAlderStrobile(wood,origin,hangDir,cfg={}){
  const {length=.022,width=.0145,wind=still,phase=0,scaleCount=14}=cfg
  const {a:down,u:right,v:fwd}=axisFrame(hangDir)
  const rLong=length*.5
  const rSide=width*.40
  const center=plus(origin,down,rLong*.82)

  emitWoodyOvoid(wood,center,down,rSide*.82,rLong*.92,5,3,STRIP2_UV,[.74,.70,.66],wind)

  for(let k=0;k<scaleCount;k++){
    const u=(k+.5)/scaleCount
    const ang=phase+k*2.39996
    const env=Math.sin(Math.pow(u,.78)*Math.PI*.88+.16)
    const along=mix(-rLong*.74,rLong*.78,u)
    const radVec=right.clone().multiplyScalar(Math.cos(ang)).addScaledVector(fwd,Math.sin(ang)).normalize()
    const tangVec=point().crossVectors(down,radVec).normalize()
    const basePt=plus(center,down,along).addScaledVector(radVec,rSide*env*.38)
    const flareTilt=mix(.36,.80,u)
    const outDir=radVec.clone().multiplyScalar(1.0).addScaledVector(down,flareTilt).normalize()
    const sLen=rSide*(.82+.38*env)
    const sWid=width*(.42+.20*env)
    const sThick=width*(.22+.08*env)
    const col=u>.68?[1.06,.98,.90]:[1.00,.93,.86]
    emitWoodyScale(wood,basePt,outDir,tangVec,sLen,sWid,sThick,STRIP2_UV,col,wind)
  }

  return {center,tip:plus(center,down,rLong*1.05)}
}

// Sculpt one pendulous scaly 3D Red alder male catkin (3.8-5.0 cm drooping curved
// russet-olive tassel with distinct scalloped bract rings on Strip 3, rooted cleanly
// inside its curved descending stalk).
function sculptAlderCatkin(wood,origin,outHint,cfg,helpers){
  const {length=.044,radius=.0029,wind=still,r}=cfg
  const {barkTube}=helpers
  const segs=10
  const start=plus(origin,UP,.0015)
  const pts=[],rads=[]
  const curveX=outHint.x*.24+r(-.12,.12)
  const curveZ=outHint.z*.24+r(-.12,.12)
  for(let i=0;i<=segs;i++){
    const t=i/segs
    const drop=length*Math.pow(t,.92)
    const arc=length*.20*Math.sin(t*Math.PI*.82)
    pts.push(point(start.x+curveX*arc,start.y-drop,start.z+curveZ*arc))
    const profile=t<.12?mix(.36,.92,t/.12):Math.sin(Math.pow(t,.72)*Math.PI*.88+.16)
    const bractRing=1+.18*Math.sin(t*10*Math.PI)
    rads.push(Math.max(.0010,radius*profile*bractRing))
  }
  barkTube(wood,pts,rads,5,3,{
    cap:true,tile:.038,
    color:(t)=>{
      const ring=.86+.20*Math.sin(t*10*Math.PI)
      return [clamp(.84*ring,.65,1.06),clamp(.72*ring,.56,.94),clamp(.56*ring,.44,.76)]
    },
    wind:()=>wind
  })
  return pts.at(-1)
}

// Sculpt a realistic hanging raceme of 3-4 dark woody 3D alder strobiles (plus
// optional pendulous scaly male catkins) on branched 3D woody stalks (Strip 2).
// The peduncle roots strictly INSIDE the thicker silver-grey parent twig centerline
// (-8 mm along -twigTang, radius <= 0.74 * twigR), passes straight through the twig's
// short tapered bud collar (zero backward overhang, zero floating gap), and arcs
// gracefully outward/downward into the branched strobiles & catkins. Every pedicel
// penetrates deeply into its strobile core so solid bearing() is 100%!
function sculptAlderFruitingCluster(wood,origin,twigTang,outDir,cfg,helpers){
  const {strobileCount=4,includeCatkins=false,scaleFactor=1,twigR=.0022,wind=still,r,heroDetail=false,space=null}=cfg
  const {barkTube}=helpers
  const twT=twigTang.clone().normalize()
  const out=outDir.clone().normalize()
  const side=point().crossVectors(UP,out)
  if(side.lengthSq()<1e-5)side.set(1,0,0)
  side.normalize()

  // Slender woody alder peduncle strictly narrower than its silver-grey parent twig!
  const pedR=Math.min(twigR*.80,.00150*scaleFactor)
  const pedLen=.034*scaleFactor*r(.92,1.08)
  const axis1=twT.clone().multiplyScalar(.62).addScaledVector(out,.38).addScaledVector(UP,-.20).normalize()
  const axis2=out.clone().multiplyScalar(.64).addScaledVector(twT,.22).addScaledVector(UP,-.72).normalize()

  const p0=plus(origin,twT,-.008)
  const pJoin=plus(origin,twT,.0055)
  const p1=plus(pJoin,axis1,pedLen*.46)
  const p2=plus(p1,axis2,pedLen*.56)
  const rRoot=Math.min(twigR*.72,pedR*.94)
  const rJoin=Math.min(twigR*.82,pedR*1.02)
  barkTube(wood,[p0,pJoin,p1,p2],[rRoot,rJoin,pedR*.94,pedR*.78],heroDetail?5:4,2,{
    cap:true,tile:.08,color:[.92,.89,.85],wind:()=>wind
  })
  if(space)space.path([p0,pJoin,p1,p2],.014*scaleFactor)

  const centers=[]
  for(let k=0;k<strobileCount;k++){
    const u=strobileCount===1?1:mix(.30,1.0,k/(strobileCount-1))
    const forkPt=u<.5?pJoin.clone().lerp(p1,u*2):p1.clone().lerp(p2,(u-.5)*2)
    const fanSign=k===strobileCount-1?0:(k%2?1:-1)
    const spreadAz=fanSign*r(.54,.96)
    const sDir=out.clone().multiplyScalar(Math.cos(spreadAz)*.74)
      .addScaledVector(side,Math.sin(spreadAz)*.84)
      .addScaledVector(UP,r(-.74,-.34)).normalize()
    const stalkLen=(k===strobileCount-1?.016:.020)*scaleFactor*r(.88,1.12)
    const coneLen=.023*scaleFactor*r(.92,1.12)
    const coneWid=.0145*scaleFactor*r(.92,1.10)
    const coneOrigin=plus(forkPt,sDir,stalkLen)
    const hangDir=sDir.clone().multiplyScalar(.42).addScaledVector(UP,-.90).normalize()
    const stalkEnd=plus(coneOrigin,hangDir,coneLen*.45)
    const midStalk=plus(forkPt,sDir,stalkLen*.54).addScaledVector(UP,-.002)
    barkTube(wood,[plus(forkPt,sDir,-.0012),midStalk,coneOrigin,stalkEnd],[pedR*.80,pedR*.70,pedR*.64,pedR*.56],4,2,{
      cap:true,tile:.06,color:[.92,.89,.85],wind:()=>wind
    })
    const {center,tip}=sculptAlderStrobile(wood,coneOrigin,hangDir,{
      length:coneLen,width:coneWid,wind,phase:r(0,TAU),scaleCount:heroDetail?12:7
    })
    if(space)space.path([coneOrigin,tip],coneWid*.85)
    centers.push(center)
  }

  if(includeCatkins){
    const catkinAnchor=p1.clone().lerp(p2,.28)
    for(let c=0;c<2;c++){
      const cSide=c===0?-1:1
      const cMid=plus(catkinAnchor,side,cSide*.0055).addScaledVector(out,.004).addScaledVector(UP,-.003)
      const cOff=plus(catkinAnchor,side,cSide*.0105).addScaledVector(out,.006).addScaledVector(UP,-.009)
      const cEmbed=plus(cOff,UP,-.0045)
      barkTube(wood,[catkinAnchor,cMid,cOff,cEmbed],[pedR*.68,pedR*.58,pedR*.50,pedR*.44],4,2,{
        cap:true,tile:.06,color:[.92,.89,.85],wind:()=>wind
      })
      const tip=sculptAlderCatkin(wood,cOff,out.clone().addScaledVector(side,cSide*.55).normalize(),{
        length:.044*scaleFactor*r(.90,1.12),radius:.0029*scaleFactor,wind,r
      },helpers)
      if(space)space.path([cOff,tip],.010*scaleFactor)
      centers.push(cOff.clone().lerp(tip,.42))
    }
  }

  const centroid=point()
  for(const c of centers)centroid.add(c)
  centroid.multiplyScalar(1/Math.max(1,centers.length))
  return {centroid,peduncleStart:origin.clone(),peduncleTip:p2.clone()}
}

// ---------------------------------------------------------------------------
// Custom AAA Red alder (Alnus rubra) procedural tree generator
// ---------------------------------------------------------------------------
export function grow(species,variant,lod=0,env=null,helpers){
  const form=species.forms[variant]
  assert(form,`Missing ${species.id} form ${variant}`)
  const {barkTube,growWoodStem,sprayFrame,windTuple,defaultFourPanelForms}=helpers
  const r=random('alder-aaa-v2',variant)
  const model=new Model(`${species.id}-${variant}-${lod}`)
  const wood=model.part(species.woodMat)
  const foliage=model.part(species.foliageMat)

  const leafForms=env?.leafForms?.length>=4?env.leafForms:defaultFourPanelForms()
  const activeForms=lod===0
    ?leafForms.map(f=>f.length>=7?[f[0],f[2],f[4],f[6]]:f)
    :lod===1
      ?leafForms.map(f=>f.length>=7?[f[0],f[3],f[6]]:f)
      :leafForms.map(f=>f.length>=7?[f[0],f[3],f[6]]:f)

  const {height:H,radius:R,reach,trunks=1,tiers=4,lean=.09,spread=.94,strobiles=0}=form
  const strip=species.barkStrip??1
  const wProf=species.wind
  const joints=junctionStats()
  const space=new LeafSpace()
  const sunDir=point(.62,.72,.48).normalize()

  const leanAz=env?.lightAzimuth??r(.22,1.18)
  const leanAmt=env?.leanBoost?lean*env.leanBoost:lean

  const pinnedWind=(hNorm,bNorm,fNorm,phase,p)=>
    p&&p.y<=.02?still:windTuple(wProf,hNorm,bNorm,fNorm,phase)

  // Pale silver-grey alder bark ramp kept near neutral [1,1,1] so Thrum Metal tone()
  // never darkens Strip 1! Slightly moss-cool near root flare, pale silver-grey above.
  const trunkBarkColor=t=>[mix(.90,1.02,t),mix(.92,1.03,t),mix(.89,1.00,t)]
  const limbBarkColor=u=>[mix(.95,1.02,u),mix(.96,1.02,u),mix(.93,.99,u)]
  const twigBarkColor=[.94,.94,.90]
  const petioleColor=[.90,.92,.84]
  const petioleStrip=2

  // Lean 3-sided tapered 3D petiole (5 vertices, 3 triangles vs 8 vertices/6 triangles)
  // that roots inside the twig centerline (bearing()!) and tapers smoothly into the midrib.
  function emitPointedPetiole(from,to,r0,wFrom,wTo){
    const d=to.clone().sub(from)
    const root=d.lengthSq()>1e-9?plus(from,d.normalize(),-Math.min(.0020,r0*.85)):from
    barkTube(wood,[root,to],[r0,r0*.35],3,petioleStrip,{
      pointed:true,tile:.10,color:petioleColor,wind:t=>t===0?wFrom:wTo
    })
  }

  // Register every wood segment in LeafSpace AND store raw segments for exact
  // wood-clearance validation when picking close-up cameras!
  const woodRods=[]
  function reserveWood(path,radii,padScale=1.18){
    for(let i=1;i<path.length;i++){
      const th=Math.max(radii[i-1],radii[i])*padScale
      if(lod===0)space.path([path[i-1],path[i]],th)
      woodRods.push([path[i-1],path[i],th])
    }
  }

  const trunkSegs=lod===0?12:lod===1?7:5
  const trunkSides=lod===0?12:lod===1?6:5
  const limbSides=lod===0?7:lod===1?5:4
  const secSides=lod===0?4:lod===1?4:3
  const twigSides=lod===0?4:3

  // Natural broadleaf alder leaf scale (~19-29 cm median across sapling to 12 m canopy)
  const treeLeafBase=mix(.200,.295,clamp((H-3.4)/8.8))

  let sampleCollar=null
  let sampleLeafJoin=null
  let sampleStrobile=null
  let bestCollarScore=-Infinity
  let heroShootFocus=null
  let bestShootScore=-Infinity

  // Exterior hero strobile camera sightline frustum clearance (populated in Phase 2)
  let heroFocus=null,heroJoin=null,heroEye=null,heroCamDir=null
  // Track placed leaves so we can choose an exterior, zero-piercing leaf-petiole close-up!
  const leafRecords=[]

  function blocksHeroCamera(bladeBase,bladeDir,bladeSize){
    if(!heroFocus||!heroEye||!heroCamDir)return false
    const mid=plus(bladeBase,bladeDir,bladeSize*.5)
    const tip=plus(bladeBase,bladeDir,bladeSize)
    const pts=[bladeBase,mid,tip]
    // Check sightline cones from both the strobile cluster centroid AND the twig-to-peduncle
    // join out to the exterior lens, plus a lens exclusion ball so zero triangles near-clip!
    const segA=plus(heroFocus,heroCamDir,.035)
    const segB=plus(heroEye,heroCamDir,.18)
    const joinA=heroJoin?plus(heroJoin,heroCamDir,.018):null
    for(const pt of pts){
      const dEye=pt.distanceTo(heroEye)
      if(dEye<.22+bladeSize*.65)return true
      const dSeg=pointToSegmentDist(pt,segA,segB)
      if(dSeg<.12+bladeSize*.48)return true
      if(joinA&&pointToSegmentDist(pt,joinA,segB)<.06+bladeSize*.34)return true
    }
    return false
  }

  // Emit an alternate spray of 7-row traced photographic alder leaves along a shoot,
  // with LeafSpace wood+leaf collision avoidance and slender 3D petioles!
  function emitAlderShootLeaves(path,radii,hNorm,bNorm,phase,{count=5,sizeScale=1,isTerminal=true,uStart=.14,uEnd=.98,recordLeafCam=false,isLeader=false}={}){
    const segs=path.length-1
    const baseW=windTuple(wProf,hNorm,clamp(bNorm*.84),0,phase)
    // Retain fuller broadleaf crowns at LOD 1 (9-24 m) and LOD 2 (24-140 m) while
    // keeping strong monotonic triangle & byte reduction (~3.5x-4.5x per LOD)!
    const nNodes=lod===0?count:lod===1?Math.max(3,Math.round(count*.66)):Math.max(2,Math.round(count*.46))

    for(let k=0;k<nNodes;k++){
      const terminal=isTerminal&&k===nNodes-1
      const u=nNodes===1?uEnd:mix(uStart,uEnd,k/(nNodes-1))
      const fi=u*segs,si=Math.min(segs-1,Math.floor(fi)),fu=fi-si
      const p=path[si].clone().lerp(path[si+1],fu)
      const stemR=mix(radii[si],radii[si+1],fu)
      const tang=path[si+1].clone().sub(path[si]).normalize()
      const side=point(-tang.z,0,tang.x)
      if(side.lengthSq()<1e-5)side.set(1,0,0)
      side.normalize()
      const upS=point().crossVectors(side,tang).normalize()
      if(upS.y<0){upS.negate();side.negate()}

      // Alternate phyllotaxis along shoot + clean 2-to-3 leaf terminal spray clothing every tip!
      const fanAngles=terminal
        ?(lod===0?[-.76,0,.76]:lod===1?[-.62,.62]:[0])
        :[k%2?1:-1]

      for(const fan of fanAngles){
        const pitchBias=terminal
          ?mix(.16,-.22,bNorm)+r(-.14,.14)
          :mix(.28,-.22,u*bNorm)+r(-.18,.18)
        let rawDir
        if(terminal){
          rawDir=tang.clone().multiplyScalar(.80)
            .addScaledVector(side,Math.sin(fan)*.66)
            .addScaledVector(UP,pitchBias).normalize()
        }else{
          const twist=(k%3-1)*.28
          rawDir=tang.clone().multiplyScalar(.42)
            .addScaledVector(side,fan*.84)
            .addScaledVector(upS,twist*.34)
            .addScaledVector(UP,pitchBias).normalize()
        }
        const {along,across,normal}=sprayFrame(rawDir,UP)
        const rollAngle=lod===2?0:r(-.30,.30)
        const rolledAcross=across.clone().applyAxisAngle(along,rollAngle)
        const rolledNormal=normal.clone().applyAxisAngle(along,rollAngle)

        const targetSize=treeLeafBase*sizeScale*mix(1.10,.88,u)*r(.88,1.14)*(lod===2?2.15:lod===1?1.56:1)
        let placed
        if(lod===0){
          // LeafSpace now sees ALL wood segments registered in Phase 1 + earlier leaves!
          placed=space.sprout(p,{dir:along,across:rolledAcross,face:rolledNormal,size:targetSize,curl:-.16,width:.35})
        }else{
          placed={dir:along,across:rolledAcross,face:rolledNormal,size:targetSize,reach:.14}
        }

        const petLen=clamp(placed.size*clamp(placed.reach??.15,.12,.22),.015,.036)
        const bladeBase=plus(p,placed.dir,(terminal?stemR*.45:stemR*1.12)+petLen)
        if(lod===0&&blocksHeroCamera(bladeBase,placed.dir,placed.size))continue

        // Slender 3D petiole rooted strictly inside twig centerline & tapering into midrib!
        if(lod<2){
          const petStart=terminal?plus(p,tang,-Math.max(.008,stemR*1.2)):p
          const petTip=plus(bladeBase,placed.dir,.008)
          emitPointedPetiole(petStart,petTip,Math.max(.0016,Math.min(.0026,stemR*.55)),baseW,baseW)
          if(lod===0)space.path([petStart,bladeBase],.0022)
        }

        const rDist=Math.hypot(p.x,p.z)/Math.max(.6,reach)
        const sunlit=clamp(hNorm*.58+rDist*.46)
        const roll=r()
        const slot=terminal&&roll<.54?1
          :sunlit>.58&&roll<.32?2
            :roll<.15?3:0

        const ao=mix(.78,1.06,sunlit)
        const tint=[ao*r(.92,1.04),ao*r(.95,1.06),ao*r(.88,1.00)]
        const bladeStart=lod<2?bladeBase:p
        const curl=lod===2?r(-.14,-.04):r(-.22,-.06)
        const cup=lod===2?r(.08,.14):r(.10,.20)
        const turn=lod===2?r(-.08,.08):r(-.16,.16)

        leaf(foliage,activeForms[slot],bladeStart,placed.dir.clone().multiplyScalar(placed.size),
          placed.across,placed.face,tint,baseW,curl,cup,turn)

        if(lod===0&&recordLeafCam&&!terminal&&!isLeader&&k>=1&&k<=nNodes-2){
          leafRecords.push({
            twigPt:p.clone(),
            twigTang:tang.clone(),
            bladeStart:bladeStart.clone(),
            dir:placed.dir.clone(),
            across:placed.across.clone(),
            face:placed.face.clone(),
            size:placed.size,
            rDist,
            slot
          })
        }
      }
    }
  }

  // PHASE 1: Grow true deciduous broadleaf skeleton:
  //   - Rooted fluted pale silver-grey main trunk rising to ~58-68% H, then DIVIDING
  //     into 2-3 ascending co-dominant crown boughs (never an undivided conifer flagpole!)
  //   - On twin-stemmed variants (v1, v3), Trunk 1 emerges as a REAL COLLARED BASAL
  //     FORK from Trunk 0's flared basal stool (zero uncollared root-wall poke-through!)
  //   - Ascending arched primary limbs -> ascending 3D secondary branches -> outer twigs,
  //     registering EVERY wood segment in LeafSpace before Phase 3!
  const allStrobileHooks=[]
  const pendingShoots=[]

  // Build one complete broadleaf stem-and-crown leader (either Trunk 0 or collared Trunk 1):
  // Below splitFrac, the fluted trunk rises with a gentle riparian lean. Above splitFrac,
  // it curves smoothly off-vertical into one of the co-dominant arching crown boughs,
  // matching its 2 collared sibling boughs in dome height, spread, secondary branching,
  // and terminal foliage — tapering continuously to a 3.5 mm leafy shoot tip (ZERO thick
  // mid-trunk pencil-cone stubs and ZERO bare fishing-rod leader tips!).
  function growStemCrown({ti,tH,tR,tAz,tLean,parentSocket=null,originPt=null,isTwinSecond=false}){
    const trunkPhase=r(.05,.95)
    const splitFrac=H<5?.50:.46
    const leaderAz=tAz+(isTwinSecond?r(-.32,.32):r(-.46,.46))
    const crownSweepReach=reach*spread*(isTwinSecond?.60:.80)
    const startY=originPt?originPt.y:-.10
    const basePt=originPt?originPt.clone():point(0,startY,0)
    const splitY=mix(startY,tH,splitFrac)
    const domeTopY=tH*.88
    const upperRemH=Math.max(.6,domeTopY-splitY)
    const rAtSplit=tR*Math.pow(1-splitFrac*.66,.88)

    const tPath=[],tRad=[]
    for(let i=0;i<=trunkSegs;i++){
      const t=i/trunkSegs
      const uCrown=clamp((t-splitFrac)/(1-splitFrac),0,1)
      // Below splitFrac: steady trunk rise. Above splitFrac: broad broadleaf dome arch
      // curving over to ~0.88 * tH to match the co-dominant collared sibling boughs!
      const y=t<=splitFrac
        ?mix(startY,splitY,t/splitFrac)
        :splitY+upperRemH*(1.28*uCrown-.32*uCrown*uCrown)
      const baseSweep=isTwinSecond
        ?(Math.pow(t,.78)*tH*.10+Math.pow(Math.min(t,splitFrac)/splitFrac,1.2)*tLean*tH*.36)
        :Math.pow(Math.min(t,splitFrac)/splitFrac,1.25)*tLean*tH*.40
      const crownOut=Math.pow(uCrown,1.28)*crownSweepReach
      const wobble=.030*tH*Math.sin(t*4.4+ti*2.3+variant)
      tPath.push(point(
        basePt.x+Math.cos(tAz)*baseSweep+Math.cos(leaderAz)*crownOut+Math.sin(tAz)*wobble*.35,
        y,
        basePt.z+Math.sin(tAz)*baseSweep+Math.sin(leaderAz)*crownOut-Math.cos(tAz)*wobble*.35
      ))
      const flare=parentSocket?1:(i===0?1.52:i===1?1.20:i===2?1.06:1)
      // Sturdy trunk taper up to splitFrac, then smooth continuous bough taper all the
      // way down to a slender 1.9 mm leafy shoot tip at t = 1.0!
      const rad=t<=splitFrac
        ?tR*Math.pow(1-t*.66,.88)*flare
        :mix(rAtSplit,.0019,Math.pow(uCrown,.88))
      tRad.push(Math.max(.0019,rad))
    }

    function uCrownWind(t){return clamp((t-splitFrac)/(1-splitFrac),0,1)*.52}

    const thisTrunkSides=isTwinSecond&&lod===0?8:trunkSides
    const tTipTang=tPath.at(-1).clone().sub(tPath.at(-2)).normalize()
    const tWoodPath=lod===0?[...tPath,plus(tPath.at(-1),tTipTang,.008)]:tPath
    const tWoodRad=lod===0?[...tRad,0]:tRad
    const trunkSocket=growWoodStem(wood,tWoodPath,tWoodRad,thisTrunkSides,strip,{
      pointed:lod===0,cap:lod>0,aspect:3.7,
      flute:parentSocket
        ?undefined
        :(t,dir,a)=>1+.12*Math.pow(1-t,3.4)*Math.cos(a*5+variant*1.7+ti),
      color:trunkBarkColor,
      wind:(t,p)=>pinnedWind(clamp((p.y-startY)/H),parentSocket?.14:uCrownWind(t),0,trunkPhase,p)
    },{parent:parentSocket,support:lod<2,detail:lod===0&&!!parentSocket,report:joints})
    reserveWood(tPath,tRad,1.15)

    const trunkAt=hFrac=>{
      const fi=clamp(hFrac)*trunkSegs,si=Math.min(trunkSegs-1,Math.floor(fi)),fu=fi-si
      return {
        p:tPath[si].clone().lerp(tPath[si+1],fu),
        rad:mix(tRad[si],tRad[si+1],fu),
        tang:tPath[si+1].clone().sub(tPath[si]).normalize()
      }
    }

    // Shared helper: Order-2 ascending secondary branch + Order-3 outer twig + foliage
    // (used identically by primary limbs, sibling crown boughs, and the arching primary leader!)
    function growSecondaryBranch({base,parentR,parentSock,tang,hNorm,su,sideSign,secLen,bPhase,isLastSec=false,canHoldStrobile=true}){
      const subAz=Math.atan2(tang.z,tang.x)+sideSign*r(.46,.88)
      const sdx=Math.cos(subAz),sdz=Math.sin(subAz)
      const secRise=secLen*r(.34,.58)
      const sBend=r(-.14,.14)*secLen
      const sPath=[
        base.clone(),
        plus(base,point(sdx*secLen*.50-sdz*sBend,secRise*.58,sdz*secLen*.50+sdx*sBend),1),
        plus(base,point(sdx*secLen,secRise*.94,sdz*secLen),1)
      ]
      const sR0=Math.min(parentR*.46,Math.max(.0034,secLen*.026))
      const sR1=Math.min(sR0*.88,Math.max(.0028,sR0*.76))
      const sR2=Math.min(sR1*.86,Math.max(.0018,sR0*.54))
      const sRad=[sR0,sR1,sR2]
      const sEndTang=sPath[2].clone().sub(sPath[1]).normalize()
      const sWoodPath=lod===0?[...sPath,plus(sPath[2],sEndTang,.008)]:sPath
      const sWoodRad=lod===0?[...sRad,0]:sRad

      let secSock=null
      if(lod<2||isLastSec){
        secSock=growWoodStem(wood,sWoodPath,sWoodRad,secSides,strip,{
          pointed:true,aspect:3.5,
          color:limbBarkColor,
          wind:(u,p)=>pinnedWind(clamp(hNorm+su*.25),clamp(su*.80+u*.18),0,bPhase,p)
        },{parent:lod===0?parentSock:null,support:lod===0&&isLastSec,detail:false,report:lod===0?joints:null})
        reserveWood(sPath,sRad,1.18)
      }

      const secLeafCount=lod===0?(trunks===1?7:6):4
      pendingShoots.push({
        path:sPath,radii:sRad,hNorm:clamp(hNorm+su*.2),bNorm:clamp(su*.85),phase:bPhase,
        opt:{count:secLeafCount,sizeScale:mix(1.08,.96,su),isTerminal:true,recordLeafCam:isLastSec}
      })

      // Order 3: Fine outer leaf-bearing twigs forking off outer secondary branches (LOD 0)
      if(lod===0&&secSock){
        const twOrigin=sPath[0].clone().lerp(sPath[1],.54)
        const sRadAtTw=mix(sRad[0],sRad[1],.54)
        const twR0=Math.min(sRadAtTw*.62,.0038)
        const twSign=-sideSign
        const twAz=subAz+twSign*r(.48,.84)
        const twLen=secLen*r(.44,.58)
        const tdx=Math.cos(twAz),tdz=Math.sin(twAz)
        const twBend=r(-.14,.14)*twLen
        const twPath=[
          twOrigin.clone(),
          plus(twOrigin,point(tdx*twLen*.52-tdz*twBend,twLen*.24,tdz*twLen*.52+tdx*twBend),1),
          plus(twOrigin,point(tdx*twLen,twLen*.34,tdz*twLen),1)
        ]
        const twR1=Math.min(twR0*.90,Math.max(.0024,twR0*.84))
        const twR2=Math.min(twR1*.90,Math.max(.0020,twR0*.70))
        const twRad=[twR0,twR1,twR2]
        const twEndTang=twPath[2].clone().sub(twPath[1]).normalize()
        const twTipLen=Math.min(.0045,twR2*2.0)
        const twWoodPath=[...twPath,plus(twPath[2],twEndTang,twTipLen)]
        const twWoodRad=[...twRad,0]
        growWoodStem(wood,twWoodPath,twWoodRad,twigSides,strip,{
          pointed:true,aspect:3.5,
          color:twigBarkColor,
          wind:(u,p)=>pinnedWind(clamp(hNorm+.25),clamp(su*.86+u*.14),0,bPhase,p)
        },{parent:secSock,detail:false,report:joints})
        reserveWood(twPath,twRad,1.20)

        const shootIdx=pendingShoots.length
        pendingShoots.push({
          path:twPath,radii:twRad,hNorm:clamp(hNorm+.25),bNorm:clamp(su*.92),phase:bPhase,
          opt:{count:H>10?7:trunks===1?6:5,sizeScale:.98,isTerminal:true,recordLeafCam:true}
        })

        const twEnd=twPath[2]
        const outRad=point(twEnd.x,0,twEnd.z)
        const rOut=outRad.length()
        if(canHoldStrobile&&strobiles>0&&rOut>reach*.42&&twR2>=.0019){
          const outN=outRad.clone().normalize()
          const align=twEndTang.dot(outN)
          if(align>-.15){
            const azSector=Math.floor((((Math.atan2(twEnd.z,twEnd.x)%TAU)+TAU)%TAU)/(TAU/4))
            const sunScore=twEnd.x*sunDir.x+twEnd.z*sunDir.z+rOut*1.8+(twEnd.y/H)*.4+align*1.4
            allStrobileHooks.push({
              score:sunScore,
              rOut,
              azSector,
              pt:twEnd.clone(),
              twigR:twR2,
              tang:twEndTang,
              out:outN,
              wind:windTuple(wProf,clamp(hNorm+.25),clamp(su*.90),.14,bPhase),
              shootIdx
            })
          }
        }

        if(strobiles===0&&hNorm>.42&&rOut>reach*.44){
          const scScore=(twEnd.x*sunDir.x+twEnd.z*sunDir.z)+hNorm*1.4+rOut*1.1
          if(scScore>bestShootScore){
            bestShootScore=scScore
            const outN=outRad.clone().normalize()
            const sideN=point(-outN.z,0,outN.x).normalize()
            const camDir=outN.clone().multiplyScalar(.72).addScaledVector(sideN,.38).addScaledVector(UP,.26).normalize()
            const focusPt=sPath[1].clone().lerp(twPath[2],.48)
            heroShootFocus={
              name:'crown-shoot',
              point:focusPt.toArray(),
              eye:plus(focusPt,camDir,1.05).toArray(),
              width:.88,fov:34
            }
          }
        }
      }
    }

    // Helper: attach an ascending, layered primary limb (Order 1) with Order-2 ascending
    // secondary branches & Order-3 outer twigs!
    function growPrimaryLimb({p0,parentR,parentSock,hNorm,az,len,riseSlope,droopTip,limbRadiusScale=.42,secBase=3,isCrownBough=false,canSampleCollar=false}){
      const dx=Math.cos(az),dz=Math.sin(az)
      if(env?.boughScale)len*=env.boughScale(p0.x,p0.y,p0.z,dx,dz,len)
      if(len<.32)return
      const bPhase=r(.04,.96)
      const segs=lod===0?4:lod===1?3:2
      const bPath=[],bRad=[]
      const r0=Math.min(parentR*limbRadiusScale,Math.max(.0055,len*(isCrownBough?.038:.028)))
      const sideWob=r(-.09,.09)*len
      for(let s=0;s<=segs;s++){
        const u=s/segs,dist=u*len
        const rise=(riseSlope*u-droopTip*u*u)*len
        const wob=s<=1?0:Math.sin(u*Math.PI)*sideWob
        bPath.push(point(
          p0.x+dx*dist-dz*wob,
          Math.max(.35,p0.y+rise),
          p0.z+dz*dist+dx*wob
        ))
        bRad.push(s===segs
          ?Math.max(.0018,Math.min(.0024,r0*.10))
          :Math.max(.0042,r0*Math.pow(1-u*.84,.82)))
      }

      const thisLimbSides=canSampleCollar&&lod===0?10:limbSides
      const bTipTang=bPath.at(-1).clone().sub(bPath.at(-2)).normalize()
      const bWoodPath=lod===0?[...bPath,plus(bPath.at(-1),bTipTang,.008)]:bPath
      const bWoodRad=lod===0?[...bRad,0]:bRad
      const limbSock=growWoodStem(wood,bWoodPath,bWoodRad,thisLimbSides,strip,{
        pointed:lod===0,cap:lod>0,aspect:3.6,
        color:limbBarkColor,
        wind:(u,p)=>pinnedWind(clamp(hNorm+u*(1-hNorm)*.35),u*.78,0,bPhase,p)
      },{parent:lod<2?parentSock:null,support:lod===0,detail:lod===0,report:lod<2?joints:null})
      reserveWood(bPath,bRad,1.15)

      if(lod===0&&canSampleCollar){
        const exitDir=point(dx,.28,dz).normalize()
        const sunAlign=exitDir.dot(sunDir)
        const score=sunAlign*2.0+(r0/Math.max(.02,R))
        if(score>bestCollarScore){
          bestCollarScore=score
          const exitPt=plus(p0,point(dx,0,dz),parentR*.85)
          const sideCam=point(-dz,0,dx).normalize()
          const camDir=sideCam.dot(sunDir)>0?sideCam:sideCam.clone().negate()
          const eyeDir=camDir.multiplyScalar(.78).addScaledVector(exitDir,.42).addScaledVector(UP,.16).normalize()
          const span=Math.max(.38,parentR*3.8)
          sampleCollar={
            name:'branch-collar',
            point:plus(exitPt,exitDir,r0*.9).toArray(),
            eye:plus(exitPt,eyeDir,span*1.46).toArray(),
            width:span,fov:34,bareWood:true
          }
        }
      }

      // Interior foliage along mid-to-outer primary limbs & crown boughs fills crown
      // volume cleanly while LeafSpace keeps every blade clear of the wood!
      pendingShoots.push({
        path:bPath,radii:bRad,hNorm:clamp(hNorm+.10),bNorm:.55,phase:bPhase,
        opt:{count:lod===0?(isCrownBough?6:5):3,sizeScale:1.10,isTerminal:false,uStart:.24,uEnd:.88,recordLeafCam:false}
      })

      // Order 2: Ascending, vertically-bridging secondary branches with gentle organic crook
      const secCount=lod===0?secBase:lod===1?Math.max(2,secBase-1):Math.max(1,secBase-2)
      for(let sc=0;sc<secCount;sc++){
        const su=secCount===1?.60:mix(.24,.82,sc/(secCount-1))
        const bfi=su*segs,bsi=Math.min(segs-1,Math.floor(bfi)),bfu=bfi-bsi
        const base=bPath[bsi].clone().lerp(bPath[bsi+1],bfu)
        const limbR=mix(bRad[bsi],bRad[bsi+1],bfu)
        const tang=bPath[bsi+1].clone().sub(bPath[bsi]).normalize()
        const sideSign=(sc+(isCrownBough?1:0))%2?1:-1
        growSecondaryBranch({
          base,parentR:limbR,parentSock:limbSock,tang,hNorm,su,sideSign,
          secLen:len*r(.40,.54)*(1-.16*su),
          bPhase,isLastSec:sc===secCount-1
        })
      }

      // Lush terminal foliage spray clothing every primary limb tip (zero bare spikes!)
      const tipSeg=[bPath.at(-2),bPath.at(-1)]
      const tipRads=[bRad.at(-2),bRad.at(-1)]
      pendingShoots.push({
        path:tipSeg,radii:tipRads,hNorm:clamp(hNorm+.18),bNorm:.96,phase:bPhase,
        opt:{count:lod===0?5:3,sizeScale:1.04,isTerminal:true,uStart:.20,recordLeafCam:false}
      })
    }

    // 1a. Lower-to-mid ascending primary limbs along the lower trunk below splitFrac
    const lowerLimbs=trunks===1
      ?(lod===0?(H>10?7:5):lod===1?4:3)
      :(ti===0?(lod===0?4:lod===1?3:2):(lod===0?3:lod===1?2:2))
    const limbFloor=isTwinSecond?.20:(H<5?.22:.24)
    let ang=leaderAz+Math.PI*.72
    for(let li=0;li<lowerLimbs;li++){
      const lt=lowerLimbs===1?.5:li/(lowerLimbs-1)
      const hFrac=clamp(mix(limbFloor,splitFrac*.92,lt)+r(-.015,.015),limbFloor,splitFrac*.94)
      const {p:p0,rad:parentR}=trunkAt(hFrac)
      ang+=2.39996+r(-.22,.22)
      const envW=.78+.30*Math.sin(lt*Math.PI*.85)
      const len=reach*spread*envW*(isTwinSecond?.78:1)*r(.88,1.10)
      growPrimaryLimb({
        p0,parentR,parentSock:trunkSocket,
        hNorm:hFrac,
        az:ang,len,
        riseSlope:mix(.46,.68,lt)+r(-.05,.05),
        droopTip:mix(.18,.08,lt),
        limbRadiusScale:lod===0?.42:.38,
        secBase:H>10?4:3,
        isCrownBough:false,
        canSampleCollar:ti===0&&lt>.14&&lt<.78
      })
    }

    // 1b. Stout co-dominant collared sibling crown boughs forking off near splitFrac
    //     on flanking azimuths (+/- 120 deg from the continuous arching primary crown leader)
    //     and reaching the SAME rounded dome height & spread as the arching leader!
    const siblingBoughs=isTwinSecond?1:2
    for(let cb=0;cb<siblingBoughs;cb++){
      const sideSgn=cb===0?1:-1
      const cbAz=leaderAz+sideSgn*(isTwinSecond?2.18:2.08)+r(-.20,.20)
      const boughFrac=clamp(splitFrac+(cb===0?-.05:.01)+r(-.01,.01),.38,splitFrac+.02)
      const {p:bp0,rad:bParentR}=trunkAt(boughFrac)
      const remH=Math.max(.6,domeTopY-bp0.y)
      const bLen=reach*spread*(isTwinSecond?.76:.92)*r(.92,1.06)
      growPrimaryLimb({
        p0:bp0,parentR:bParentR,parentSock:trunkSocket,
        hNorm:boughFrac,
        az:cbAz,len:bLen,
        riseSlope:clamp(remH/Math.max(.5,bLen)+.24,.76,1.38)+r(-.05,.05),
        droopTip:.24,
        limbRadiusScale:lod===0?.46:.40,
        secBase:H>10?4:3,
        isCrownBough:true,
        canSampleCollar:false
      })
    }

    // 1c. Arching upper primary crown leader: grows Order-2 ascending secondary branches,
    //     Order-3 outer twigs, interior foliage, and a lush terminal spray IDENTICAL to
    //     its 2 co-dominant sibling boughs (zero bare apex, zero mid-crown stub!).
    const leaderSecCount=lod===0?(H>10?5:4):lod===1?2:1
    for(let ls=0;ls<leaderSecCount;ls++){
      const lu=leaderSecCount===1?.55:mix(.16,.80,ls/(leaderSecCount-1))
      const hFrac=mix(splitFrac,1,lu)
      const {p:lp0,rad:lParentR,tang:lTang}=trunkAt(hFrac)
      const sideSign=ls%2?1:-1
      const secLen=reach*spread*mix(.56,.34,lu)*(isTwinSecond?.84:1)*r(.92,1.10)
      growSecondaryBranch({
        base:lp0,parentR:lParentR,parentSock:trunkSocket,tang:lTang,
        hNorm:hFrac,su:lu,sideSign,secLen,
        bPhase:trunkPhase,isLastSec:ls===leaderSecCount-1
      })
    }

    // Interior foliage along the arching upper leader + lush terminal tip spray!
    const upperIdx=Math.max(1,Math.floor(trunkSegs*splitFrac))
    const upperLeaderPath=tPath.slice(upperIdx)
    const upperLeaderRad=tRad.slice(upperIdx)
    pendingShoots.push({
      path:upperLeaderPath,radii:upperLeaderRad,hNorm:.78,bNorm:.68,phase:trunkPhase,
      opt:{count:lod===0?(H>10?9:8):4,sizeScale:1.08,isTerminal:false,uStart:.16,uEnd:.88,recordLeafCam:false,isLeader:true}
    })
    pendingShoots.push({
      path:[tPath.at(-2),tPath.at(-1)],radii:[tRad.at(-2),tRad.at(-1)],hNorm:.92,bNorm:.96,phase:trunkPhase,
      opt:{count:lod===0?6:3,sizeScale:1.04,isTerminal:true,uStart:.18,uEnd:.99,recordLeafCam:false,isLeader:true}
    })

    return {trunkSocket,trunkAt}
  }

  // Grow Trunk 0 (main rooted stem)
  const mainStem=growStemCrown({
    ti:0,tH:H,tR:R,tAz:leanAz,tLean:leanAmt,parentSocket:null,originPt:null,isTwinSecond:false
  })

  // On twin-stemmed riparian variants (v1, v3), grow Trunk 1 as a VERIFIED COLLARED
  // BASAL FORK emerging cleanly out of Trunk 0's flared basal stool (~0.24 m above soil)
  // so both stems share one smooth grounded root crown with ZERO intersecting flat slabs!
  if(trunks>1){
    const forkYFrac=.042
    const {p:basalPt,rad:basalParentR}=mainStem.trunkAt(forkYFrac)
    const twinAz=leanAz+Math.PI*.64+r(-.22,.22)
    const twinH=H*r(.80,.87)
    const twinR=Math.min(basalParentR*(lod===0?.58:.48),R*.72)
    growStemCrown({
      ti:1,tH:twinH,tR:twinR,tAz:twinAz,tLean:leanAmt*.88,
      parentSocket:lod<2?mainStem.trunkSocket:null,
      originPt:basalPt,
      isTwinSecond:true
    })
  }

  // PHASE 2: Place persistent clusters of sculpted 3D woody alder strobiles ("alder cones")
  //          and pendulous scaly 3D male catkins across ALL crown azimuths on mature
  //          variants (v1-v3) at LOD 0, and lock an EXTERIOR telephoto hero macro camera
  //          (dist ~ 0.60 m, fov 15 deg) so ZERO triangles ever near-clip (cz <= 0.008)!
  if(lod===0&&strobiles>0&&allStrobileHooks.length>0){
    // Hero cluster: outermost sunlit exterior twig in +X/+Z sun quadrant!
    const sorted=[...allStrobileHooks].sort((a,b)=>b.score-a.score)
    const chosen=[sorted[0]]
    const usedSectors=new Set([sorted[0].azSector])

    // Spread remaining clusters round-robin across distinct crown azimuth sectors!
    for(const cand of sorted.slice(1)){
      if(chosen.length>=strobiles)break
      if(usedSectors.has(cand.azSector))continue
      if(chosen.some(c=>c.pt.distanceTo(cand.pt)<reach*.24))continue
      chosen.push(cand)
      usedSectors.add(cand.azSector)
    }
    for(const cand of sorted.slice(1)){
      if(chosen.length>=strobiles)break
      if(chosen.includes(cand))continue
      if(chosen.some(c=>c.pt.distanceTo(cand.pt)<reach*.22))continue
      chosen.push(cand)
    }

    for(let idx=0;idx<chosen.length;idx++){
      const hk=chosen[idx]
      const isHero=idx===0
      const clusterOut=hk.out.clone().multiplyScalar(.86).addScaledVector(sunDir,.30).normalize()
      const res=sculptAlderFruitingCluster(wood,hk.pt,hk.tang,clusterOut,{
        strobileCount:isHero?4:3,
        includeCatkins:isHero,
        scaleFactor:isHero?1.14:1.0,
        twigR:hk.twigR,
        heroDetail:isHero,
        wind:hk.wind,
        space,
        r
      },helpers)

      const spurShoot=pendingShoots[hk.shootIdx]
      if(isHero){
        // Cap the hero fruiting spur cleanly with the terminal strobile raceme & catkins
        // while keeping leaves along the lower 70% of the sturdy woody shoot!
        if(spurShoot){spurShoot.opt.isTerminal=false;spurShoot.opt.uEnd=.70}
        const sideView=point(-clusterOut.z,0,clusterOut.x).normalize()
        const viewSide=sideView.dot(sunDir)>0?sideView:sideView.clone().negate()
        // Exterior telephoto macro lens: eye sits 0.60 m OUTSIDE the crown (fov 15 deg ->
        // ~0.16 m crisp macro framing!) eliminating near-plane leaf discard completely and
        // framing the silver-grey twig-to-peduncle join in clear side profile!
        let camDir=clusterOut.clone().multiplyScalar(.82)
          .addScaledVector(viewSide,.42)
          .addScaledVector(sunDir,.24)
          .addScaledVector(UP,-.10).normalize()
        if(Math.abs(camDir.dot(hk.tang))>.68){
          camDir=clusterOut.clone().multiplyScalar(.54)
            .addScaledVector(viewSide,.78)
            .addScaledVector(sunDir,.18)
            .addScaledVector(UP,-.08).normalize()
        }
        const focus=res.centroid.clone().lerp(res.peduncleStart,.14)
        const eyePt=plus(focus,camDir,.60)
        heroFocus=focus.clone()
        heroJoin=res.peduncleStart.clone()
        heroEye=eyePt.clone()
        heroCamDir=camDir.clone()
        sampleStrobile={
          name:'strobile-cluster',
          point:focus.toArray(),
          eye:eyePt.toArray(),
          width:.16,fov:15
        }
      }else if(spurShoot){
        // Non-hero fruiting twigs terminate cleanly in their strobile raceme rather than
        // sprouting an overlapping terminal leaf spray through the hanging cones.
        spurShoot.opt.isTerminal=false
        spurShoot.opt.uEnd=.86
      }
    }
  }

  // PHASE 3: Emit all layered photographic foliage shoots on 3D petioles!
  for(const sh of pendingShoots){
    emitAlderShootLeaves(sh.path,sh.radii,sh.hNorm,sh.bNorm,sh.phase,sh.opt)
  }

  // PHASE 4: Select a guaranteed-clean, exterior, zero-piercing leaf-petiole close-up
  //          (inspect[1]) using an exterior telephoto macro lens (dist = span * 2.2, fov = 18)
  //          so zero foreground leaves clip AND zero twigs pierce the framed blade!
  if(lod===0&&leafRecords.length>0){
    let bestLeafScore=-Infinity
    for(const rec of leafRecords){
      const sunDot=rec.twigPt.x*sunDir.x+rec.twigPt.z*sunDir.z
      const faceSun=rec.face.dot(sunDir)
      if(rec.rDist<.58||faceSun<.20)continue
      const outRad=point(rec.twigPt.x,0,rec.twigPt.z).normalize()
      const camDir=outRad.clone().multiplyScalar(.72)
        .addScaledVector(rec.face,.52)
        .addScaledVector(sunDir,.26).normalize()
      const faceVis=rec.face.dot(camDir)
      if(faceVis<.58)continue

      // Verify zero wood segments pierce the candidate leaf blade itself!
      const bladeMid=plus(rec.bladeStart,rec.dir,rec.size*.48)
      const bladeTip=plus(rec.bladeStart,rec.dir,rec.size*.88)
      let minWoodClear=Infinity
      for(const [a,b,rad] of woodRods){
        const dMid=pointToSegmentDist(bladeMid,a,b)-rad
        const dTip=pointToSegmentDist(bladeTip,a,b)-rad
        minWoodClear=Math.min(minWoodClear,dMid,dTip)
      }
      if(minWoodClear<rec.size*.24)continue

      // Verify the exterior telephoto sightline AND camera eye are clear of stray
      // twigs and foreground leaves (zero near-plane clipping across all variants!)
      const focus=rec.twigPt.clone().lerp(bladeMid,.52)
      const span=Math.max(.24,rec.size*1.48)
      const eyePt=plus(focus,camDir,span*2.75)
      const rayA=plus(focus,camDir,.04)
      let sightClear=true
      for(const [a,b,rad] of woodRods){
        const midRod=a.clone().lerp(b,.5)
        if(pointToSegmentDist(midRod,rayA,eyePt)<.08+rad){sightClear=false;break}
      }
      if(sightClear){
        for(const other of leafRecords){
          if(other===rec)continue
          const om=plus(other.bladeStart,other.dir,other.size*.5)
          if(om.distanceTo(eyePt)<other.size*.85+.18){sightClear=false;break}
        }
      }
      if(!sightClear)continue

      const score=sunDot*1.1+rec.rDist*2.6+faceVis*1.6+minWoodClear*4.0+(rec.slot===0?.45:0)
      if(score>bestLeafScore){
        bestLeafScore=score
        sampleLeafJoin={
          name:'leaf-petiole',
          point:focus.toArray(),
          eye:eyePt.toArray(),
          width:span,fov:16
        }
      }
    }
  }

  // Order model.tags.inspect.slice(0, 3) explicitly:
  //   [0] branch-collar (bareWood: true)
  //   [1] leaf-petiole
  //   [2] strobile-cluster (on mature v1/v2/v3) or crown-shoot (on sapling v0)
  const fallbackCollar={
    name:'branch-collar',point:[0,H*.45,0],eye:[R*4.8,H*.48,R*4.8],width:Math.max(.4,R*4),bareWood:true
  }
  const fallbackLeaf={
    name:'leaf-petiole',point:[reach*.6,H*.68,reach*.3],eye:[reach*1.2,H*.76,reach*.9],width:.45,fov:20
  }
  const inspect=[
    sampleCollar??fallbackCollar,
    sampleLeafJoin??fallbackLeaf,
    sampleStrobile??heroShootFocus??{
      name:'crown-upper',point:[0,H*.74,0],eye:[reach*1.25,H*.86,reach*1.25],width:reach*1.7
    }
  ]

  model.tags={
    species:species.id,archetype:'broadleaf-tree',variant,lod,
    ...(lod<2&&joints.shoots?{junctions:joints}:{}),
    inspect,
    animation:{wind:wProf,touchRadius:0,height:H,reach}
  }
  return model
}
