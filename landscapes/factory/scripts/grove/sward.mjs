// A 2K sheet of six isolated, flattened blades is the source. It appears
// once in the library. Ship one 512² chart including all states of growth.
import {join} from 'node:path'
import sharp from 'sharp'
import {stations,fitPair} from './curve.mjs'
import {sources} from './files.mjs'
import {specimens} from './specimen-sheet.mjs'
import {rawImage} from './materials.mjs'
import {Model,limb} from './mesh.mjs'
import {random,point,UP,TAU,polar,plus,scale,blend,mix,ramp,clamp} from './math.mjs'

const shades=[
  [.107,.186,.041],[.154,.248,.053],[.166,.212,.038],[.215,.296,.073],
  [.086,.197,.041],[.135,.221,.073],[.273,.284,.064],[.398,.251,.083]
]
const species=[1,3,4,0,1,2,4,5]
const match=colour=>{
  const distance=rgb=>Math.hypot(...rgb.map((v,i)=>colour[i]-v))
  return shades.reduce((best,rgb,i)=>distance(rgb)<distance(shades[best])?i:best,0)
}
export async function bladeAtlas(dir){
  const found=specimens(await sharp(join(sources,'sedge.png')).raw().toBuffer({resolveWithObject:true}),6)
  const w=512,a=Buffer.alloc(w*w*3)
  for(const [index,tone] of shades.entries()){
    const sample=found[species[index]],flip=index===2||index===4
    // Keep detail and age from each source. Match the palette in linear
    // light against the middle of the blade, away from old tips and bases.
    const mean=[0,0,0]
    for(let i=0;i<32;i++)for(let y=0;y<32;y++){
      const c=sample.colour((i+.5)/32,.19+.42*(y+.5)/32)
      for(let l=0;l<3;l++)mean[l]+=(c[l]/255)**2.2/1024
    }
    const ink=[0,0,0]
    for(let j=0;j<w;j++)for(let i=0;i<64;i++){
      const u=clamp((i+.5-5)/54),t=clamp((499.5-j)/488)
      ink.fill(0)
      for(const x of [-.25,.25])for(const y of [-.375,-.125,.125,.375]){
        const v=clamp(u+x/54),s=clamp(t+y/488)
        const rgb=sample.colour(flip?1-v:v,.019+.967*(index===2?s*.866:s))
        for(let l=0;l<3;l++)ink[l]+=(rgb[l]/255)**2.2/8
      }
      const root=1-ramp(.056,.313+.043*Math.sin(37*u+index),t)
      const exposure=.196+.788*ramp(.012,.65,Math.sqrt(t))
      for(let l=0;l<3;l++){
        // Lift the dark channels gently. Preserve rust streaks instead
        // of mapping near-black values to the palette hue by division.
        const variation=(ink[l]+.037)/(mean[l]+.037)
        const pigment=.773*variation*tone[l]+.227*ink[l]
        const base=mix(pigment,[.143,.066,.021][l],root*.71)
        a[3*(index*64+i+j*w)+l]=Math.round(255*clamp(base*exposure)**(1/2.2))
      }
    }
  }
  await rawImage(a,w).png().toFile(join(dir,'culm.png'))
  return species.map(i=>found[i])
}

// Short creeping grass, open flower stems and a patch of leaning sedges.
// Each pair of tiers uses the same culms and blade tips. Growth leans in a
// common direction but the younger blades inside each sheaf stand upright.
export function sward(variant,level,profiles,fit){
  const m=new Model('tuft-'+variant+'-'+level)
  const prostrate=variant===6,straw=variant===7,rush=variant===8
  const low=variant===3||prostrate,seeded=variant===4||straw
  const bladePart=m.part('culm'),b=seeded?m.part('blade'):null
  const patches=prostrate?5:straw?4:rush?3:low?6:seeded?3:4
  const height=prostrate?.216:straw?.492:rush?.52:low?.164:seeded?.41:.388
  const base=prostrate?[.168,.282,.088]:straw?[.434,.278,.098]:rush?[.151,.249,.033]:low?[.142,.232,.037]:seeded?[.245,.309,.042]:[.112,.235,.061]
  const inspect=[]
  for(let j=0;j<patches;j++){
    const r=random('tiller',variant,j)
    const p=polar(j*2.39996,(low?.108:.079)*Math.sqrt(j/patches),low?-.023:-.028)
    p.z*=low?.45:.74
    const sway=r(-.69,.75)+(prostrate?.49*j:rush?.27*j:0)
    const age=j===0?1:low?r(.72,1.08):r(.5,1.14)
    const colour=blend(base,[.33,.217,.063],r(.03,seeded?.47:.19))
    const n=prostrate?7:rush?13:low?6:seeded?7:10
    for(let i=0;i<n;i++){
      const blade=random('leaf',variant,j,i)
      const side=i/(n-1),ageing=side*side
      const heading=blade(-1,1)*(.35+side*2.93)+sway
      const angle=heading+(i%2?.18:-.19)
      const root=plus(p,polar(angle,.00119+side*(low?.0029:.0043)))
      const h=height*age*blade(.82,1.21)*(seeded?.69:1)
      const flop=prostrate?.49+.39*side:rush?.045+.46*ageing:straw?.21+.5*ageing:low?.28+.36*side:seeded?.14+.48*ageing:.127+.66*ageing
      const run=h*(prostrate?.62+side*.73:rush?.067+.65*ageing:low?.68+side*.48:.11+.73*side)*blade(.73,1.15)
      const width=blade(rush?.0037:low?.0061:.0054,rush?.0075:seeded?.009:.0135)*.944
      const c=scale(blade()<(low?.096:.18)*ageing?[.466,.298,.092]:colour,blade(.63,1.35))
      const bent=blade(-.38,.38)*run
      fold(bladePart,root,angle,run,h,flop*h,width,c,blade(),!level,bent,low?.47:.87,profiles,fit)
      if(!i&&!j){
        const point=plus(root,polar(angle,run*.42,h*(.56-.31*flop)))
        inspect.push({name:'blade',point:point.toArray(),width:height*.63,pitch:16,yaw:121,requires:['culm']})
      }
    }
    if(!seeded)continue
    // A compact panicle follows the same bend as the end of its culm.
    const tip=polar(sway,r(.076,.186)*(straw?1.52:1),height*age*r(1.05,1.43))
    const top=plus(p,tip),end=plus(top,polar(sway,r(.037,.073),r(.047,.094)))
    const phase=r(),flex=t=>[t*t*.54,t*.74,t*.31,phase]
    const path=[p,plus(p,polar(sway,Math.hypot(tip.x,tip.z)*.29,tip.y*.54)),top,end]
    limb(b,path,[.00145,.00122,.00106,.00052],3,{color:[.381,.329,.082],wind:flex})
    for(let i=0;i<12;i++){
      const u=i/12,root=top.clone().lerp(end,u)
      const len=r(.017,.036)*(1-.38*u)
      const w=flex(2/3).map((a,k)=>mix(a,flex(1)[k],u))
      const col=scale([.68,.484,.194],r(.79,1.17))
      spikelet(b,root,2.4*i,len,.0046,col,w,!level)
    }
    if(!j)inspect.push({name:'seed',point:top.clone().lerp(end,.5).toArray(),width:.147,pitch:-13,yaw:-61,requires:['blade']})
  }
  inspect.push({name:'tillers',point:[0,.015,0],width:low?.173:.208,pitch:7,yaw:71,requires:['culm']},
    {name:'spread',point:[.035,height*.25,0],width:height*1.52,pitch:72,yaw:18,requires:['culm']})
  m.tags={growth:prostrate?'sprawling mat':straw?'bent straw':rush?'waterside rush':low?'creeping mat':seeded?'seed panicles':'bank sedge',variant,level,inspect}
  return m
}

// The centroid of the sheath starts in the same tuft as its siblings.
// Blades separate after emerging, open from a V and come to a single
// tip. Allocate more sections to curled, twisting or drooping blades.
function fold(m,p,angle,run,lift,fall,w,c,phase,fine,bend,live,profiles,fit){
  const n=polar(angle),s=polar(angle+TAU/4)
  const tile=match(c),specimen=profiles?.[tile]
  const gain=c.map((v,i)=>clamp(v/shades[tile][i],.44,1))
  const twist=2.46*(phase-.5)
  const sag=fall/lift
  // The heel remains narrow until it reaches the surface. The outer
  // leaves carry their weight beyond the shoulder before curling back.
  const forward=.089+.089*phase,hook=.31*sag
  const samples=24
  const blade=Array.from({length:samples+1},(_,i)=>{
    const t=i/samples,t2=t*t
    const h=lift*t-fall*t2*(.68+.32*t)
    const advance=run*(forward*t+(1-forward+hook)*t2-hook*t2*t)
    const a=plus(p,n,advance).addScaledVector(UP,h).addScaledVector(s,bend*t2)
    const tangent=polar(angle,run*(forward+2*(1-forward+hook)*t-3*hook*t2),
      lift-fall*t*(1.36+.96*t)).addScaledVector(s,2*bend*t).normalize()
    const out=point().crossVectors(s,tangent).normalize()
    const across=point().crossVectors(tangent,out).normalize()
      .applyAxisAngle(tangent,twist*(.16*t+.84*t2))
    const normal=point().crossVectors(across,tangent).normalize()
    const shape=specimen?.profile(t)
    const bladeWidth=mix(1-t**2.12,shape?.width??1-t**2,.46)
    const width=w*bladeWidth*(.414+.596*ramp(0,.224,t))
    const ridge=.198+.494*(1-t)**2
    const offset=i===samples?0:clamp(shape?.offset??0,-.076,.076)
    return {t,t2,a,normal,across,width:i===samples?0:width,ridge,offset}
  })
  const guides=[-1,1].map(side=>blade.map(({a,across,width,offset})=>plus(a,across,(offset+side*.5)*width)))
  const budget=fit??(fine?{distance:.00088,turn:.127,maxSpan:.25}:{distance:.0056,turn:.36,maxSpan:.5})
  const knots=stations(guides,budget)
  // Keep the entire stand. Reclaim a triangle in the buried heel if
  // the first span is short. Preserve the angle of the open V when
  // reducing its three samples to two by following both outer rails.
  const heel=!fine&&knots[1]*3<=samples
  const fitted=fine?null:fitPair(guides.map(rail=>rail.map((q,i)=>{
    if(!i&&heel)return p
    const {t,normal,ridge,width}=blade[i]
    return t<.42?q.clone().addScaledVector(normal,ridge*.36*width):q
  })),knots,.91)
  let last
  for(const i of knots){
    const {t,t2,a,normal,across,width,ridge,offset}=blade[i]
    const sections=i===samples||!i&&heel?0:fine&&t<.42?2:1
    const index=m.count
    for(let j=0;j<=sections;j++){
      const k=sections?2*j/sections-1:0
      const q=!i&&heel?p:i&&i<samples&&fitted?fitted.get(i)[j]:
        plus(a,across,(k*.5+offset)*width).addScaledVector(normal,sections===2?Math.abs(k)*ridge*.5*width:0)
      const N=plus(normal,across,-k*ridge*1.1).normalize()
      const v=live*ramp(.032,.36,t)
      m.vertex(q,N,(64*tile+32+27*k)/512,(500-488*t)/512,gain,[v*t2*.66,v*t*.73,v*t*.54,phase])
    }
    if(i){
      const size=index-last
      if(!sections){
        for(let j=0;j<size-1;j++)m.i.push(last+j,last+j+1,index)
      }else if(size===1){
        m.i.push(last,index+1,index)
      }else if(size===3&&sections===1){
        m.i.push(last,last+1,index,last+1,index+1,index,last+1,last+2,index+1)
      }else{
        for(let j=0;j<sections;j++)m.quad(last+j,last+j+1,index+j+1,index+j)
      }
    }
    last=index
  }
}

// A glume and its fine awn share one taper. Wind at the base is the
// interpolated motion of the real supporting culm in each representation.
function spikelet(m,p,a,len,width,colour,motion,near){
  const side=polar(a+TAU/4),axis=polar(a,.503,.948).normalize()
  const face=point().crossVectors(side,axis).normalize()
  const k=m.count,pointAt=(u,d,rise=0)=>plus(plus(p,axis,len*u),side,d*width).addScaledVector(face,rise*width)
  const add=(u,d,value,rise=0)=>m.vertex(pointAt(u,d,rise),plus(face,side,-d*.61).normalize(),
    .5+d,1-u,scale(colour,value),[motion[0],motion[1],motion[2]+.051*u,motion[3]])
  add(0,0,.62)
  if(!near){
    // One face per seed. The glume still grows from the exact sheath
    // and ends at its original awn, including its motion.
    m.vertex(pointAt(.39,-.72,.084),plus(face,side,.31).normalize(),0,.61,
      scale(colour,.89),[motion[0],motion[1],motion[2]+.051*.39,motion[3]])
    add(1,.078,1.24,.39)
    m.i.push(k,k+2,k+1)
    return
  }
  add(.39,-.5,.87,.084)
  add(.39,.5,1.02,.087)
  add(.74,-.146,1.11,.217)
  add(.74,.085,.99,.222)
  add(1,.078,1.24,.39)
  add(.398,.006,1.16,.413)
  m.i.push(k,k+2,k+6,k,k+6,k+1,k+1,k+6,k+3,k+6,k+2,k+4,k+6,k+4,k+3,k+3,k+4,k+5)
}



