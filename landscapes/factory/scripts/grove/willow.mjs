// A damp-gravel pioneer. Crowded coppice shoots give way to a few taller,
// arching stems. A common skeleton carries all three geometry tiers.
import {Model,limb} from './mesh.mjs'
import {growStem,junctionStats} from './shoot-junction.mjs'
import {settle} from './posture.mjs'
import {point,arr,UP,random,scale,blend,clamp,mix,plus,polar,walkPath,TAU} from './math.mjs'
import {join} from 'node:path'
import {rawImage} from './materials.mjs'
import {leaf,broadleaf} from './broadleaf.mjs'
import {vista} from './atlas.mjs'


const forms=[
  {height:.67,canes:7,reach:.6,habit:'low recoloniser'},
  {height:1.32,canes:9,reach:.49,habit:'open shrub'},
  {height:1.86,canes:8,reach:.38,habit:'arching stem'},
  {height:1.03,canes:8,reach:.76,habit:'wind swept'}
]
const wood=[.139,.091,.068],gold=[.289,.198,.051]
// Roll a patch of young bark round the branch. Keep enough contrast in
// the broad flaking skin to survive a narrow atlas strip, then add narrow
// axial fibres and the transverse openings that identify a shoot up close.
// Every field repeats in both axes. Lenticels may wrap across the seam.
export async function caneMap(dir){
  const n=256,raw=Buffer.alloc(n*n*3),r=random('cane skin',2)
  const byte=v=>Math.min(255,Math.max(0,Math.round(v)))
  function field(nx,ny){
    const values=Float32Array.from({length:nx*ny},()=>r(-1,1))
    return (u,v)=>{
      const x=nx*(u-Math.floor(u)),y=ny*(v-Math.floor(v))
      const i=Math.floor(x),j=Math.floor(y),f=x-i,g=y-j
      const a=i,b=(i+1)%nx,c=nx*j,d=nx*((j+1)%ny),t=f*f*(3-2*f)
      return mix(mix(values[a+c],values[b+c],t),mix(values[a+d],values[b+d],t),g*g*(3-2*g))
    }
  }
  const growth=field(6,3),grain=field(29,7),cord=field(81,11)
  const curl=field(14,7),sap=field(9,8),pore=field(47,64)
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    const u=x/n,v=y/n
    const a=u+.019*growth(u,v)+.007*sap(u,v)+.0018*pore(u,v)
    const b=v+.011*curl(u,v)+.003*grain(u,v)
    const film=grain(a,b),streak=cord(a,b)
    const peel=clamp(2.24*(growth(a,b)+.49*curl(a,b)+.26*film+.17*pore(a,b)+.28))
    const crack=clamp((-film-.45)*5)*clamp(2.4*(.36+sap(a,b)-.36*streak))
    const value=164+peel*54-77*crack+27*streak+33*film+17*pore(a,b)+r(-14,14)
    const i=3*(y*n+x)
    raw[i]=byte(value+10-9*peel)
    raw[i+1]=byte(value-7+10*peel)
    raw[i+2]=byte(value-25+24*peel)
  }
  for(let i=0;i<116;i++){
    const x=Math.floor(r(0,n)),y=Math.floor(r(0,n)),w=r(3,10),h=r(.79,1.81)
    const skew=r(-.24,.24),rise=r(.24,1.4)
    for(let k=-Math.ceil(w*1.35);k<=w*1.35;k++){
      const d=k/w,base=k*skew-rise*d*d+r(-.18,.18)
      for(let j=Math.floor(base)-4;j<=base+5;j++){
        const key=3*(((y+j+n)%n)*n+(x+k+n)%n)
        const z=(j-base)/h
        const lip=clamp(2.6*(1.09-d*d-z*z))
        const hollow=clamp(2*(1.13-d*d-(z-.97)**2))*(1-lip)
        const fleck=clamp(1.7*(1.59-d*d-z*z))*(1-lip)
        for(let l=0;l<3;l++)raw[key+l]=byte(mix(raw[key+l]*(1-.53*hollow)-fleck*19,255-l*8,lip))
      }
    }
  }
  await rawImage(raw,n).png().toFile(join(dir,'cane.png'))
}

function blade(m,shape,point0,dir,face,across,color,w,turn,curl,fold,lod){
  if(lod===0)return leaf(m,shape,point0,dir,across,face,color,w,curl,fold,turn)
  const half=dir.length()*.5
  const rows=lod===1?[0,3,6]:[0,6]
  // Transparent gutters keep the curved tip when the midrib is reduced.
  const pad=lod===1?.108:.038
  const um=Math.min(...shape.map(r=>r.samples[0].u))-pad
  const ux=Math.max(...shape.map(r=>r.samples[2].u))+pad
  const span=shape[0].v-shape.at(-1).v
  for(const i of rows){
    const row=shape[i],t=row.t
    const spine=plus(point0,dir,t).addScaledVector(face,half*2*curl*t*t)
    const side=across.clone().applyAxisAngle(dir.clone().normalize(),turn*t)
    for(const sign of [-1,1]){
      const u=sign===1?ux:um
      const x=(u-row.samples[1].u)/span
      const p=plus(spine,side,half*2*x)
      const n=plus(face,dir,-curl*t/half).normalize()
      m.vertex(p,n,u,row.v,scale(color,.78+.22*t),[w[0],w[1],w[2]+t*.19,w[3]])
    }
    const j=m.count-1
    if(i)m.quad(j-3,j-2,j,j-1)
  }
}
export function growWillow(id,level,shape){
  const tree=new Model('willow-'+id+'-'+level)
  const stem=tree.part('cane'),leaves=tree.part('willow')
  const {height:H,canes,reach,habit}=forms[id]
  const rng=(...scope)=>random('sitchensis',id,...scope)
  const inspect=[]
  const drift=id===3?0:rng('bank')(0,TAU)
  const topBuds=[],joints=junctionStats()
  const stool=arr(3,i=>polar(drift+i*TAU/3,rng('stool',i)(.028,.138),-.138))
  for(let i=0;i<canes;i++){
    const r=rng(i),angle=drift+i*2.399963+r(-.25,.25)
    const span=H*reach*r(.31,1.08)
    const rise=H*r(.64,1.22)*(1-.31*span/H)
    const phase=r(),lean=H*(id===3?.46:.084)
    const twist=r(-.67,.61),rebound=r(.14,.46)
    const root=plus(stool[i%stool.length],polar(angle,r(.01,.05)))
    const sweep=r(-.18,.24),crook=r(-.067,.091),bend=r(3.9,6.7)
    const tangle=r(.16,.44),pale=r(.62,1.39)
    const segments=level===0?10:level===1?6:4
    function spine(t){
      const bow=t*t*(3-2*t)
      const xy=polar(angle+twist*t,span*(t*.51+bow*.49),rise*t+.07*span*Math.sin(t*4.3))
      return plus(root,xy).add(polar(drift,lean*t*t)).add(polar(angle+1.51,
        span*(sweep*Math.sin(5.3*t)*t+crook*Math.sin(bend*t)+tangle*(t-bow))))
    }
    const path=arr(segments+1,k=>spine(k/segments))
    const grown=level?arr(11,k=>spine(k/10)):path
    const radius=.0058+H*r(.0029,.0085)
    const flex=(t,u=0)=>[.66*t*t,clamp(.17*t+.41*u*u),0,phase]
    const radii=path.map((_,k)=>radius*mix(1,.123,k/segments)**1.39)
    const cane=t=>scale(blend(wood,gold,t*t),pale*(.4+.68*clamp(t*2.4)))
    const heads=4+Math.floor(H*2.51+r(.4,2.3)),sprouts=[]
    for(let j=0;j<heads;j++){
      const s=rng(i,'sprout',j),top=j===heads-1
      const u=top?1:mix(s(.18,.44),.957,j/(heads-1))
      const origin=walkPath(path,u),delta=walkPath(grown,u).sub(origin)
      const az=angle+j*2.4+s(-.29,.29)
      const d=polar(az,s(.093,.294),s(.074,.262)).multiplyScalar(.73+.32*H)
      const k=top?.54:s(-.03,.25)
      if(top)d.lerp(path.at(-1).clone().sub(path.at(-2)).normalize().multiplyScalar(.236),.74)
      const steps=level===0?5:level===1?3:2
      const spray=arr(steps+1,knot=>{
        const f=knot/steps
        const p=plus(origin,d,f).add(polar(az+.44,.031*f*(1-f),rebound*d.length()*f*(f-.68)))
        // Root in the coarser parent but recover the original bud after
        // the first internode. Keep the final tip and growing direction.
        return knot?p.add(delta):p
      })
      const thickness=Math.min(radii[Math.floor(u*segments)]*.89,.0017+H*.0011)
      const radius0=Math.max(.0014,thickness)
      const strand=spray.map((_,k)=>radius0*(1-.82*k/steps))
      const brush=t=>blend(wood,gold,.44+.5*t)
      if(top){
        // Keep the entire leader continuous. The last internode used to
        // close against a separate, often larger open tube.
        const widths=[...radii,...strand.slice(1)]
        widths[segments]=Math.min(widths[segments-1],Math.max(strand[0],radii.at(-1)))
        const host=growStem(stem,[...path,...spray.slice(1)],widths,[7,4,3][level],{
          color:(t,p,k)=>k<=segments?cane(k/segments):brush((k-segments)/steps),
          wind:(t,p,k)=>k<=segments?flex(k/segments):flex(1,(k-segments)/steps),
          tile:.126,repeats:1,u:phase,flute:(t,n,a,i)=>1+.073*Math.cos(3*a+phase+i/segments*11)},
          {support:true})
        for(const q of sprouts)growStem(stem,q.path,q.width,level===0?4:3,q.skin,
          {parent:host,detail:level===0&&q.width[0]>.0021,report:joints})
      }else sprouts.push({path:spray,width:strand,skin:{color:brush,wind:t=>flex(u,t),tile:.026,taperUV:true}})
      const count=Math.floor(s(9,15)),bias=s(.33,.9)
      const mature=blend([.48,.69,.66],[.98,.93,.54],s(.05,.81))
      const cool=s()<.14
      for(let n=0;n<count;n++){
        const f=rng(i,j,n),bud=n===count-1
        const t=bud?1:.13+(n+f(-.19,.25))*.856/(count-1)
        const start=walkPath(spray,t)
        const tang=walkPath(spray,t+.01).sub(walkPath(spray,t-.01)).normalize()
        const side=polar(az+1.58+(n%2)*Math.PI+t*bias+f(-.66,.66))
        const dir=plus(side,tang,f(.26,1.08)).addScaledVector(UP,k+f(-.58,.22))
        if(bud)dir.copy(tang).addScaledVector(side,.29)
        dir.normalize()
        let across=point().crossVectors(dir,UP)
        if(across.length()<.05)across.crossVectors(dir,point(1,0,0))
        across.normalize().applyAxisAngle(dir,f(-.93,.89))
        const face=point().crossVectors(across,dir).normalize()
        const length=f(.056,.097)*(bud?.74:1)*(.87+.16*H)
        const flexion=flex(u,t)
        const end=plus(start,dir,length*.126)
        if(level===0){
          const root=bud?walkPath(spray,.988):start
          limb(stem,[root,plus(end,dir,.0015)],[bud?strand.at(-1)*.52:.00063,.00042],3,
            {color:gold,wind:t=>bud&&!t?flex(u,.988):flexion})
        }
        const yellow=f()<.078
        const pigment=yellow?[1,.56,.14]:cool?[.61,.91,1]:blend(mature,[.91,1,.62],.39*t)
        const tone=scale(pigment,(.46+.47*u+.21*t)*f(.77,1.13))
        const base=level?start:end
        const delta=dir.multiplyScalar(length*(level===0?1:level===1?1.12:1.17))
        blade(leaves,shape,base,delta,face,across,tone,flexion,f(-.45,.42),f(-.31,.08),f(.08,.26),level)
        if(top&&n===count-3)topBuds.push({end,face,mid:plus(end,delta,.42),length,origin})
      }
    }
  }
  topBuds.sort((a,b)=>b.mid.y-a.mid.y)
  const {end,face,mid,length,origin}=topBuds[0]
  if(level===0)inspect.push(
    {name:'leaf',point:mid.toArray(),eye:plus(mid,face,length*1.08).toArray(),width:.12,requires:['willow'],search:true,tolerance:.017},
    {name:'petiole',point:end.toArray(),eye:plus(end,face,-.087).toArray(),width:.047,requires:['willow','cane'],search:true,tolerance:.011},
    {name:'fork',point:origin.toArray(),width:.128,pitch:-48,yaw:171,requires:['cane'],search:true,tolerance:.026},
    {name:'stool',point:[0,.048,0],width:Math.min(.62,H*.46),pitch:14,yaw:48,requires:['cane'],search:true,tolerance:.096})
  tree.tags={growth:habit,junctions:joints,variant:id,level,inspect}
  return tree
}
export async function willowStand(dir,ids){
  await caneMap(dir)
  const blade=await broadleaf(dir,'willow')
  const family=ids.map(id=>[0,1,2].map(level=>growWillow(id,level,blade)))
  await settle(dir,family,'willow')
  const distant=await vista(dir,family.map(a=>a[0]),1024,'willowfall')
  return family.map((tiers,i)=>[...tiers,distant[i]])
}
