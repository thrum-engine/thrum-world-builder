// Salal, flush, patina and notch scans give four states of an alder blade.
// Resample across ten pairs of pleated veins and a doubly serrated margin.
import {join} from 'node:path'
import sharp from 'sharp'
import {sources as mitSources} from './files.mjs'
import {bleed} from './materials.mjs'
import {clamp,mix,ramp,noise,TAU} from './math.mjs'
import {spraySheet} from './leaf-cluster.mjs'

const byte=v=>clamp(Math.round(v),0,255)

// Compose a genuine 512x512 (2x2 of 256x256) photographic Red alder (Alnus rubra)
// leaf atlas strictly from MIT macro leaf scans (salal, flush, patina, notch).
// Strips source painted petioles cleanly, handles notch.png's interior without
// seams, carves organic asymmetric forward-pointing doubly-serrate (lobulate-
// dentate) alder margins, and impresses fine straight parallel pleated pinnate
// venation into each primary marginal lobe while preserving real photographic
// cuticle grain and reticulate micro-venation.
export async function alderAtlas(dir,file){
  const cell=256,W=cell*2
  const out=Buffer.alloc(W*W*4)

  const stages=[
    // 0: Mature rich Pacific Northwest riparian alder green
    {src:'salal',grade:[.85,1.05,1.06],warmth:.06,widthScale:.352,pleat:.105,asym:.018,seed:131,nibble:false},
    // 1: Fresh bright spring yellow-green terminal shoot flush
    {src:'flush',grade:[.94,1.16,.94],warmth:.04,widthScale:.332,pleat:.092,asym:-.015,seed:257,nibble:false},
    // 2: Sun-warmed late-summer leaf with subtle olive-gold mottling & weathered rims
    {src:'patina',grade:[.96,1.08,.93],warmth:.30,widthScale:.356,pleat:.110,asym:.018,seed:389,nibble:false},
    // 3: Weathered mature leaf with clean interior sampling + small authentic insect edge nibble
    {src:'notch',grade:[.88,1.06,1.13],warmth:.16,widthScale:.344,pleat:.102,asym:-.016,seed:521,nibble:true}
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
      const tipTaper=1-.25*Math.pow(t,3.8)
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
        if(y>=marginBot-5)edgePx=Math.max(edgePx,2.7-Math.abs(x+.5-cell*.5))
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
        cellBuf[d0+1]=byte((cg*.85+cr*.15)*shade)
        cellBuf[d0+2]=byte((cb*.76+cg*.24)*shade)
        cellBuf[d0+3]=alpha
      }
    }

    const bled=bleed(cellBuf,cell,12)
    for(let y=0;y<cell;y++){
      bled.copy(out,((oy+y)*W+ox)*4,y*cell*4,(y+1)*cell*4)
    }
  }

  return spraySheet(dir,file,out)
}
