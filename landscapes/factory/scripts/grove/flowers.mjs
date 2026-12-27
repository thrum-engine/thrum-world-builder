import {join} from 'node:path'
import sharp from 'sharp'
import {sources} from './files.mjs'
import {flowerDisc,pollen} from './flower-disc.mjs'
import {specimens,paint} from './specimen-sheet.mjs'
import {stations} from './curve.mjs'
import {Model,limb} from './mesh.mjs'
import {random,point,UP,TAU,polar,plus,scale,blend,mix,arr,walkPath,clamp,ramp,noise} from './math.mjs'
import {rawImage} from './materials.mjs'

// One material and one draw per tier. A detached specimen provides the
// lupine banner and leaf. Keep separate pigment for wings and fleabane.
export async function flowerMap(dir){
  const atlas=await sharp(join(sources,'lupine.png')).raw().toBuffer({resolveWithObject:true})
  const [banner,leaflet]=specimens(atlas,2)
  const n=512,data=Buffer.alloc(n*n*3)
  paint(data,n,0,0,banner,1.14)
  paint(data,n,1,0,leaflet,1.23)
  for(let j=n/2;j<n;j++)for(let i=0;i<n;i++){
    const x=(i%(n/2))*4/n-1,y=j*2/n-1,q=Math.abs(x)
    const cell=noise(x*69,y*171,71)
    const path=(y+.197*q+.042*q*q+.013*noise(x*15,y*1.1,29))*15
    const stripe=(1-Math.abs(Math.sin(path*Math.PI)))**4
    const fibres=noise(x*32+Math.cos(y*7+x*3),y*6,7)
    const cord=noise(x*4+y*1.1,y*3,45)
    const ribs=Math.cos(41*x+Math.sin(y*4+.97*x)*1.8+1.6*cord)
    if(i<n/2){
      const throat=1-y
      const vein=Math.exp(-(((x+.015*Math.sin(y*7))/.048)**2))
      const [r,g,b]=banner.colour(.5+x*(.25+.22*y),.19+.78*throat)
      const t=clamp(.24+r*.0016+.0011*b+.0009*g)
      const c=(201+21*fibres+17*cell+6*ribs+9*cord+13*stripe)*(1-.32*vein)
      const gain=.63+.635*t+.051*Math.sin(x*5+.45)
      data.fill(clamp(Math.round(c*gain),0,255),3*(j*n+i),3*(j*n+i+1))
    }
  }
  pollen(data,n)
  // A reserved neutral strip keeps the stems green when vertex colour
  // is supported directly, with no material split at either side.
  for(let j=0;j<n;j++)for(let x=n/2-5;x<n/2+5;x++)
    data.fill(239,3*(j*n+x),3*(j*n+x+1))
  await rawImage(data,n).png().toFile(join(dir,'florets.png'))
  return {banner,leaflet}
}

function stem(m,...args){
  const first=m.count
  limb(m,...args)
  for(let i=first;i<m.count;i++){
    m.uv[2*i]=.496+.008*m.uv[2*i]
    m.uv[2*i+1]*=.008
  }
}

const leaf=[.074,.211,.041],green=[.151,.249,.056]
function blade(m,p,run,side,width,color,wind,rows,cols,options={}){
  const {curl=0,cup=0,base=color,folio=false,roll=0,scan,knots}=options
  const forward=run.clone().normalize(),normal=point().crossVectors(side,forward).normalize()
  const across=point().crossVectors(forward,normal).normalize()
  const length=run.length()
  if(options.fan){
    const t=.921
    const tip=plus(plus(p,run,t),normal,curl*t*t)
    const axis=across.clone().applyAxisAngle(forward,roll*t)
    const N=normal.clone().applyAxisAngle(forward,roll*t)
    const n=plus(N,forward,-1.48*curl/length).normalize()
    const first=options.hub??m.vertex(p,normal,.75,.48,scale(base,.84),wind),edge=m.count
    for(const v of [1,-1]){
      const q=plus(tip,axis,v*width*.526).addScaledVector(N,cup*.44)
      m.vertex(q,n,.75+v*.21,.064,color,[wind[0],wind[1],.12*t,wind[3]])
    }
    m.i.push(first,edge,edge+1)
    return
  }
  // A far leaf keeps the same insertion, curve and tip. Use the
  // broadest part of the specimen to carry its projected area.
  if(options.kite){
    const ids=[],shoulder=folio?.566:.606
    for(const [t,v] of [[0,0],[shoulder,1],[1,0],[shoulder,-1]]){
      if(t===0&&options.hub!=null){ids.push(options.hub);continue}
      const shape=scan?.profile(t)
      const mid=plus(plus(p,run,t),normal,curl*t*t)
      if(shape)mid.addScaledVector(across,width*(shape.offset-(1-t)*scan.profile(0).offset))
      const axis=across.clone().applyAxisAngle(forward,roll*t)
      const N=normal.clone().applyAxisAngle(forward,roll*t)
      const q=plus(mid,axis,v*width*.5).addScaledVector(N,cup*Math.abs(v)*.52)
      const n=plus(plus(N,forward,-2*t*curl/length),axis,-cup*v*3/width).normalize()
      const motion=[wind[0],wind[1],t*(folio?.12:.033),wind[3]]
      ids.push(m.vertex(q,n,(folio?.75:.25)+v*.23,(scan?.48:.98)-.46*t,scale(blend(base,color,t),.81+.19*t),motion))
    }
    m.i.push(ids[0],ids[1],ids[3],ids[1],ids[2],ids[3])
    return
  }
  for(let i=0;i<=rows;i++){
    const t=knots?.[i]??i/rows,shape=scan?.profile(t)
    const s=rows===1?1:shape?Math.max(rows<4?.19:.07,shape.width):.076+.926*Math.sin(.049+t*2.99)**(folio?.79:.54)
    const cen=plus(plus(p,run,t),normal,curl*t*t)
    if(scan&&rows>1)cen.addScaledVector(across,width*(shape.offset-(1-t)*scan.profile(0).offset))
    const axis=across.clone().applyAxisAngle(forward,roll*t)
    const N=normal.clone().applyAxisAngle(forward,roll*t)
    const tint=blend(base,color,ramp(.1,.76,t))
    for(let j=0;j<=cols;j++){
      const u=j/cols,v=2*u-1
      const q=plus(cen,axis,v*s*width*.5).addScaledVector(N,cup*v*v*s*(i?cols===1?.44:1:0))
      const n=plus(plus(N,forward,-2*t*curl/length),axis,-cup*v*3/width).normalize()
      const motion=[wind[0],wind[1],t*(folio?.12:.033),wind[3]]
      m.vertex(q,n,(folio?.52:.02)+u*.46,(scan?.48:.98)-(scan&&folio?.45:.46)*t,scale(tint,(.77+.23*t)*(1-.078*v*v)),motion)
      const b=m.count-1
      if(i&&j)m.quad(b-cols-2,b-cols-1,b,b-1)
    }
  }
}

// The folded lower surface closes over an upturned keel. It shares the
// claw and bend of the banner, unlike two independent rectangular wings.
// https://burkeherbarium.org/imagecollection/taxon.php?Taxon=Lupinus+polyphyllus
// https://tahoe.ucdavis.edu/sites/g/files/dgvnsk4286/files/inline-files/Docent%20Manual%20Chapter%203_complete.pdf#page=38
function wings(m,p,reach,side,size,pigment,w,age){
  const up=point().crossVectors(side,reach).normalize()
  const path=[[0,.056],[.24,.168],[.57,.246],[.832,.196],[1,.015]]
  for(const [i,[t,r]] of path.entries()){
    const show=.74+.26*age
    const spine=plus(plus(p,reach,t*size),up,size*(.58*t*t-.47*t)*show)
    const axis=plus(reach,up,(1.16*t-.47)*show).normalize()
    const out=point().crossVectors(side,axis)
    for(let k=0;k<5;k++){
      const a=(k-2)*1.104
      const x=Math.sin(a),y=-Math.cos(a)
      const q=!i&&k===2?p:plus(plus(spine,side,x*r*size),out,y*r*size*.85)
      // Winding follows the lower cup. Normals vary smoothly over the
      // crest and the taper without adding a separate shell or draw.
      const slope=(path[Math.min(4,i+1)][1]-path[Math.max(0,i-1)][1])/
        (path[Math.min(4,i+1)][0]-path[Math.max(0,i-1)][0])
      const normal=side.clone().multiplyScalar(x).addScaledVector(out,y).addScaledVector(axis,-slope).normalize()
      const v=.033*t
      const pale=(k===2?.064:k===0||k===4?.19:.032)*(.22+.78*t*t)
      const tint=blend(scale(pigment,.55+.55*t),[.83,.723,.984],pale)
      m.vertex(q,normal,.02+.46*k/4,.98-.46*t,tint,[w[0],w[1],v,w[3]])
      const j=m.count-1
      if(i&&k)m.quad(j-6,j-1,j,j-5)
    }
  }
}

function lupine(m,path,sway,id,level,inspect,study){
  const close=level===0,mid=level===1
  const count=52
  const angle0=id*2.4
  for(let j=0;j<count;j++){
    // All tiers share the same flowering nodes, opening order and hue.
    // Thin the youngest spikes only after fixing positions on the raceme.
    if(level>=2&&j%3===1)continue
    // Keep an interleaved set of the remaining nodes, including both
    // ends. The last visible petals carry the width of adjacent wings.
    if(level===3&&j%6===5&&j!==count-1)continue
    const f=random('lupine',id,j)
    const t=j/count,ang=angle0+2.4*j+f(-.19,.19)
    const station=.605+.395*t
    const base=walkPath(path,station),w=sway(station)
    const age=1-ramp(.61,1,t)
    const reach=polar(ang,1,f(.12,.27)+.76*(1-age)).normalize()
    const size=f(.012,.0167)*(.48+.52*age)*(close?1:mid?1.018:1.147)
    const p=plus(base,reach,size*.36)
    const side=polar(ang+Math.PI*.5)
    const violet=scale(blend([.121,.044,.381],[.29,.214,.682],t),f(.64,1.12))
    if(close)stem(m,[base,p],[.00079,.00161],4,
      {color:v=>blend(green,[.207,.13,.203],v),wind:()=>w,cap:true,pith:true})
    const lift=plus(plus(reach,UP,.74+age*.53),side,f(-.24,.24)).normalize().multiplyScalar(size)
    const banner=close?p:base
    const standard=study?scale(blend([.72,.69,.98],[.99,.92,1],t),f(.74,1.06)):blend(violet,[.91,.73,.96],.35)
    if(!close)lift.addScaledVector(reach,size*.36)
    if(level===3){
      // In projection one diagonal flap per corolla keeps its station
      // along the spike. The staggered normals keep a volume on turns.
      const span=size*1.36
      const tip=reach.clone().multiplyScalar(size*1.35).addScaledVector(side,-.54*span)
      const upper=plus(lift.clone().multiplyScalar(1.04),side,.51*span)
      const n=point().crossVectors(tip,upper).normalize()
      const v=m.vertex(base,n,.25,.48,standard,w)
      const wt=[w[0],w[1],.033,w[3]]
      m.vertex(plus(base,tip),n,.028,.331,standard,wt)
      m.vertex(plus(base,upper),n,.472,.054,standard,wt)
      m.i.push(v,v+1,v+2)
      continue
    }
    blade(m,banner,lift,side,size*(close?.93:mid?.97:1.19),standard,w,close?6:mid?2:1,close?2:1,
      {base:standard,curl:-size*.325,cup:size*.155,roll:f(-.36,.36),scan:study?.banner,
        kite:!close,knots:close?[0,.139,.256,.49,.745,.91,1]:null})
    if(close)wings(m,p,reach,side,size,violet,w,age)
    else{
      // A single tapered keel still grows out of the same living node.
      blade(m,base,plus(reach,UP,.076).multiplyScalar(size*1.36),side,size*(mid?.59:.77),violet,w,2,1,
        {base:[.122,.048,.327],kite:true,curl:size*.076,cup:size*.091})
    }
    if(!id&&j===18){
      const q=plus(p,reach,size*.51)
      inspect.push({name:'banner',point:q.toArray(),eye:plus(q,polar(ang+.33,.076,.028)).toArray(),width:.064,requires:['petal']},
        {name:'flower-neck',point:p.toArray(),eye:plus(p,polar(ang+.75,.09,-.054)).toArray(),width:.065,tolerance:.005,search:true,requires:['petal']})
    }
  }
}

// White fleabane. Use the small, numerous rays and overlapping tiers of
// bracts as the form cue. Each reduction samples the original set of rays.
// https://burkeherbarium.org/imagecollection/taxon.php?Taxon=Erigeron+philadelphicus
function fleabane(m,path,sway,id,level,inspect,study){
  const r=random('ray florets',id),close=!level,mid=level===1
  const p=path.at(-1),scaleHead=r(.88,1.14),wind=sway(1)
  const angle=id*2.4,N=polar(angle,r(.14,.5),1).normalize()
  const east=point().crossVectors(N,UP).normalize(),north=point().crossVectors(N,east)
  const at=t=>plus(east.clone().multiplyScalar(Math.cos(t)),north,Math.sin(t))
  const R=.00554*scaleHead,head=plus(p,N,.0045)
  if(level===3){
    const count=8,tip=plus(p,N,.0038),joint=m.vertex(p,N,.75,.75,[1,.96,.78],wind)
    const ray=m.vertex(p,N,.25,.84,[1,.967,.95],wind)
    for(let i=0;i<count;i++){
      const dir=at(TAU*i/count),radius=scaleHead*(i%2?.0105:.0123)
      m.vertex(plus(tip,dir,radius),N,.25+.225*Math.cos(TAU*i/count),.741+.205*Math.sin(TAU*i/count),[1,.925,.934],wind)
      const k=ray+1+i,q=ray+1+(i+1)%count
      m.i.push(ray,k,q)
    }
    // The conical yellow centre and white rays share the stem hub.
    const radial=m.count
    for(let i=0;i<count;i++){
      const t=TAU*i/count
      m.vertex(plus(plus(tip,at(t),R),N,.0011),N,.75+.223*Math.cos(t),.75-.223*Math.sin(t),[1,.96,.75],wind)
      m.i.push(joint,radial+i,radial+(i+1)%count)
    }
    return
  }
  if(close)for(let k=0;k<37;k++){
    const f=random('phyllary',id,k),inner=k%2
    const a=TAU*k/37,axis=at(a)
    const start=plus(plus(p,N,inner?.00082:-.00086),axis,R*(inner?.56:.19))
    const run=plus(axis.clone().multiplyScalar(R*(inner?.58:.965)),N,f(.00302,.00381)+(inner?0:.00025))
    const side=point().crossVectors(axis,N)
    blade(m,start,run,side,inner?.00159:.0023,scale([.827,.859,.461],f(.81,1.08)),wind,3,1,
      {folio:true,scan:study?.leaflet,curl:f(.00048,.00097),base:[.55,.723,.39],roll:f(-.19,.25)})
  }
  flowerDisc(m,head,N,at,R,wind,level,id)
  const count=162
  for(let i=0;i<count;i+=close?1:mid?3:12){
    const f=random('fleabane',id,i),whorl=i%3
    const a=TAU*(i+f(-.27,.27))/count,axis=at(a)
    const offset=close?.836:mid?.775:.673
    const start=plus(plus(p,N,.00384+whorl*.00031),axis,R*(offset-.045*whorl))
    const length=f(.0067,.00993)*scaleHead*(1-.062*whorl)+R*(.94-offset)
    const flap=f(-.19,.21)+.096*whorl+.094*Math.sin(3*a+angle)
    const run=plus(axis,N,flap).multiplyScalar(length)
    const across=point().crossVectors(axis,N)
    const white=scale([1,.937,.94],f(.82,1.18))
    blade(m,start,run,across,close?f(.00041,.0006):mid?.00149:.0042,white,wind,close?2:1,1,
      {curl:f(-.00167,.0017),base:[.81,.685,.61],roll:f(-.61,.64)})
  }
  if(!id)inspect.push({name:'disc',point:head.toArray(),eye:plus(plus(head,N,.067),east,.019).toArray(),width:.041,requires:['petal']},
    {name:'flower-neck',point:p.toArray(),eye:plus(plus(p,N,-.039),east,.044).toArray(),width:.039,requires:['petal']})
}

// Preserve the original parameter along the stalk, even when removing
// intermediate rings. The buds must still sit on the rendered axis with
// the same interpolated motion when the stem bends.
export function flowerStem(rail,phase,level){
  const n=rail.length-1
  // Bracket lateral bend to either side as well as the rest pose.
  const side=rail.at(-1).clone().sub(rail[0]).setY(0).normalize()
  const guide=g=>rail.map((p,i)=>plus(p,side,g*(i/n)**2))
  const keys=level>=2?stations([rail,guide(.024),guide(-.024)],{distance:level===2?.0034:.0044,turn:.145,maxSpan:.6}):rail.map((_,i)=>i)
  const bracket=u=>{
    const j=keys.findIndex((k,i)=>i>0&&k>=u)
    const a=keys[j-1],b=keys[j]
    return [a,b,(u-a)/(b-a)]
  }
  const path=rail.map((q,i)=>{
    if(keys.includes(i))return q
    const [a,b,x]=bracket(i)
    return rail[a].clone().lerp(rail[b],x)
  })
  const sway=t=>{
    const [a,b,x]=bracket(t*n)
    return [.68*mix((a/n)**2,(b/n)**2,x),.4*t,0,phase]
  }
  return {path,sway,keys}
}

export function flower(variant,level,study){
  const model=new Model('flower-'+variant+'-'+level),inspect=[]
  const m=model.part('petal'),purple=variant===0
  const count=purple?3:5,close=!level,mid=level===1
  for(let i=0;i<count;i++){
    const r=random('bloom',variant,i),a=i*2.4
    const h=r(.31,.56)*(purple?1.38:.76),length=r(.02,.18)
    const start=polar(a,r(.005,.074),-.018),phase=r()
    const rail=arr(6,k=>plus(start,polar(a,length*Math.sin(k*.31),h*.2*k)))
    const {path,sway,keys}=flowerStem(rail,phase,level)
    const min=(close?0:mid?.00148:.00283)*(purple?1:.73)
    const widths=keys.map(j=>Math.hypot((purple?.0032:.0024)*(1-.125*j),min))
    stem(m,keys.map(j=>path[j]),widths,close?6:3,{color:green,wind:(t,p,j)=>sway(keys[j]/5),cap:!purple&&level===3,pith:true})
    // A reduction changes sampling, never the number of random draws
    // that defines the next leaf. Preserve all shoots even at a distance.
    const n=purple?5:12
    for(let j=0;j<n;j++){
      const u=(j+.37)/n,t=u*(purple?.435:.9)
      const p=walkPath(path,t),wind=sway(t),angle=j*2.4+a
      const end=purple?plus(p,polar(angle,.036+.057*(1-u),.018+r(0,.044))):p
      if(purple&&level===3){
        const d=polar(angle+TAU/4),N=point().crossVectors(d,end.clone().sub(p)).normalize()
        const k=m.vertex(plus(p,d,-.00266),N,.497,.01,green,wind)
        m.vertex(plus(p,d,.00266),N,.503,.01,green,wind)
        m.vertex(end,N,.5,.005,green,wind)
        m.i.push(k,k+1,k+2)
      }else if(purple)stem(m,[p,end],[.00154,.00081],3,{color:green,wind:()=>wind})
      const fingers=purple?9:1
      // The nine fingers of a palmate leaf meet the petiole at the
      // same spot and carry its wind. Share their base at a distance.
      const baseV=(level===3||study) ? .48 : .98
      const hub=purple&&level>=2?m.vertex(end,UP,.75,baseV,
        scale(study?[.64,.765,.885]:leaf,(study?.86:1.24)*.71*(level===3?.84:.81)),wind):undefined
      for(let f=0;f<fingers;f++){
        const heading=angle+f*TAU/fingers
        const l=(.094-.041*u)*r(.74,1.13)
        const lift=l*(purple?r(.13,.74):r(.18,.61))
        const dir=polar(heading,l,lift)
        const tint=study?scale(purple?[.64,.765,.885]:[.48,.61,.53],r(.64,1.08)):scale(leaf,r(.9,1.57))
        blade(m,end,dir,polar(heading+TAU/4),l*(close?.255:mid?.267:.335),tint,wind,
          close?5:mid?3:1,close?2:1,{folio:true,hub,fan:level===3,kite:level===2,cup:l*.031,curl:-l*r(.21,.71),
            base:scale(tint,.71),roll:r(-.41,.46),scan:study?.leaflet})
      }
      if(!i&&j===n-2)inspect.push({name:'leaves',point:end.toArray(),width:.157,tolerance:.027,search:true,eye:plus(end,polar(angle,.14,.164)).toArray(),requires:['petal']})
    }
    const grow=purple?lupine:fleabane
    grow(m,path,sway,i,level,inspect,study)
  }
  model.tags={growth:purple?'large-leaved lupine study':'white fleabane study',variant,level,inspect}
  return model
}

