// Douglas fir cones. Scales overlap toward the apex. A pale bract protrudes
// from behind each, with two short teeth flanking the longer central one.
// The silhouette, attachment point and resting plane survive the reduction.
import {Model,limb} from './mesh.mjs'
import {arr,plus,point,random,scale} from './math.mjs'

const large=[[-.284,.00],[.277,.004],[.816,.287],[.993,.679],[.901,.839],[.49,.973],
  [.08,1.],[-.51,.97],[-.91,.854],[-1,.64],[-.766,.317]]
const simple=[[-.27,.016],[.27,.005],[1,.656],[.51,.958],[-.209,.996],[-.94,.701]]
const tooth=[[-.49,0],[.5,.008],[1,.364],[.096,1],[-.95,.36]]
const long=point(1,0,0)
// A folded, double convex shell avoids a stack of one-sided black cards.
// UV islands for the scale, the lighter papery bract and the stalk are
// shared by every flake, including the underside of an open cone.
function flake(m,rim,p,D,T,W,gauge,tint,bract,cup,seed){
  const n=T.clone().cross(D).normalize()
  const profile=(u,v,k=0)=>plus(plus(plus(p,D,v),T,W*u),n,gauge*k-cup*u*u)
  const coords=(u,v)=>[.5+.422*u+seed*.025,(bract?.965:.658)-v*(bract?.225:.609)]
  const ring=rim.map(([u,v])=>({q:profile(u,v),uv:coords(u,v)}))
  for(const sign of [-1,1]){
    const face=n.clone().multiplyScalar(sign),t=bract?.37:.56
    const dye=scale(tint,sign>0?1:.69)
    const hub=m.vertex(profile(0,t,sign>0?1:-.43),face,...coords(0,t),dye)
    for(let i=0;i<rim.length;i++){
      const {q,uv}=ring[i],[u,v]=rim[i]
      const bend=plus(plus(face,T,u*(sign*cup+gauge*.51)/W),D,(v-t)*gauge/(D.lengthSq()*.39))
      m.vertex(q,bend.normalize(),...uv,scale(dye,.79+.2*v))
    }
    for(let j=0;j<rim.length;j++){
      const a=hub+1+j,b=hub+1+(j+1)%rim.length
      if(sign>0)m.i.push(hub,a,b)
      else m.i.push(hub,b,a)
    }
  }
}

export function cone(level){
  const model=new Model('litter-0-'+level)
  const m=model.part('cone')
  const core=t=>point(-.048+t*.087,.0187-.0027*t+.0013*Math.sin(5.2*t),.0026*Math.sin(t*5))
  const width=t=>.00324+.0093*Math.sin(t*Math.PI)**.62*(1.12-.54*t)
  const trunk=arr(level?6:11,i=>core(i/(level?5:10)))
  limb(m,trunk,trunk.map((q,i)=>width(i/(trunk.length-1))),level?5:8,{tile:.038,
    cap:'both',color:[.53,.39,.29]})
  for(let i=0;i<m.uv.length;i+=2){
    m.uv[i]=.008+.017*m.uv[i]
    m.uv[i+1]=.55+.21*m.uv[i+1]
  }
  const count=level?31:53,inspect=[]
  for(let k=0;k<count;k++){
    const r=random('bract',k),t=.046+.902*k/count
    const angle=k*2.39996323+.29+r(-.06,.06)
    const R=point(0,Math.cos(angle),Math.sin(angle)),T=long.clone().cross(R)
    const u=Math.sin(t*Math.PI)**.67
    const length=(.0117+.0066*u)*r(.931,1.032)*(level?1.13:1)
    const flare=(.00345+(.0102-.0048*t)*u)*r(.892,1.17)
    const reach=plus(plus(point(),R,flare),long,length)
    const W=(.00483+.00526*u)*r(.907,1.07)*(level?1.22:1)
    const start=plus(core(t),R,width(t)*.648)
    const value=r(.72,1.12),tint=scale([.899,.831,.747],value)
    const offset=r(-1,1)
    flake(m,level?simple:large,start,reach,T,W,.00127,tint,false,.00258*u,offset)
    if(level)continue
    // The base of the three-pronged bract enters the upper face just
    // above the woody axis. Side prongs diverge from the same strand.
    const tip=plus(plus(start,reach,.625),R,.00063)
    const colour=scale([.996,.961,.895],r(.87,1.12))
    for(const side of [0,-1,1]){
      const root=plus(plus(tip,T,side*W*.083),reach,side?.168:0)
      const D=plus(plus(plus(point(),long,length*(side?.432:.844)),R,flare*(side?.166:.379)),T,side*.353*W)
      flake(m,tooth,root,D,T,(side?.131:.174)*W,.000219,colour,true,.00017,offset)
    }
    if(!inspect.length&&t>.39&&R.y>.83)inspect.push({name:'bract',point:tip.toArray(),width:.047,yaw:147,pitch:34,requires:['cone']})
  }
  let bottom=Infinity
  for(let i=1;i<m.p.length;i+=3)bottom=Math.min(bottom,m.p[i])
  for(let i=1;i<m.p.length;i+=3)m.p[i]-=bottom
  for(const d of inspect)d.point[1]-=bottom
  inspect.push({name:'base',point:plus(core(.115),point(0,-bottom,0)).toArray(),width:.075,yaw:257,pitch:-16,requires:['cone']})
  model.tags={growth:'cone',level,variant:0,inspect,scales:count,shells:1+count*(level?1:4)}
  return model
}
