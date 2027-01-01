// A hand that lies on the body lies on what is worn there. A clip knows only the skin, because clothes come and go; how far a shirt stands off it is known only
// here. So a hand that would be in the cloth is lifted out of it with the whole arm and tilted until it lies flat, and each finger gives way by itself for what is
// left. What a clip has in the air, or on bare skin, stays as it is. Clothes are taken as they were drawn last, `{at, faces: four numbers a point, parts: [[first, last]]}`.

const FINGERS=['Thumb','Index','Middle','Ring','Pinky'],clamp=(x,a,b)=>Math.min(b,Math.max(a,x))
const TIP=.0075,PALM=.011     // metres from a finger's end and from a knuckle to the skin under them
const FAR=.05,LIFT=.03,TILT=.35 // beyond that it is another fold or another garment; a hand comes out so far at most, and turns so far

export class Hands{
  constructor(T,skeleton){
    const by=new Map(skeleton.bones.map(b=>[b.name,b])),V=()=>new T.Vector3(),Q=()=>new T.Quaternion()
    this.sides=['Left','Right'].map(s=>({
      s,arm:by.get(s+'Arm'),fore:by.get(s+'ForeArm'),hand:by.get(s+'Hand'),off:V(),tilt:V(),near:[],look:0,
      fingers:FINGERS.map(f=>({b:[1,2,3,4].map(k=>by.get(s+'Hand'+f+k)).filter(Boolean),up:0,axis:V(),out:V(),l:-1}))
    })).filter(h=>h.arm&&h.fore&&h.hand&&h.fingers.every(f=>f.b.length>2))
    for(const h of this.sides)h.points=[...[1,2,4].map(k=>({b:h.fingers[k].b[0],thick:PALM,w:1})),...h.fingers.map(f=>({b:f.b[3]??f.b[2],thick:TIP,w:.4,f}))].map(p=>({...p,n:V(),r:V(),l:-1}))
    this.t=0;this.deep=[0,0] // deep: how far each hand had to come out, metres, for whoever looks
    this.tmp={a:V(),b:V(),c:V(),d:V(),n:V(),x:V(),y:V(),z:V(),p:Q(),q:Q(),r:Q(),u:Q()}
  }
  // How deep a place is in the cloth, and which way is out.
  lack(near,X,N,m,thick,out){
    let best=FAR*FAR,k=-1
    for(const p of near){const d=(X[p]-m[12])**2+(X[p+1]-m[13])**2+(X[p+2]-m[14])**2;if(d<best){best=d;k=p}}
    if(k<0)return -1
    out.set(N[k],N[k+1],N[k+2]);const l=out.length()||1;out.divideScalar(l)
    return thick-(m[12]-X[k])*out.x-(m[13]-X[k+1])*out.y-(m[14]-X[k+2])*out.z
  }
  // The smallest lift and tilt of the hand after which its knuckles lie on the cloth and its finger ends nearly do. Into `shift` (metres) and `turn` (axis times angle).
  settle(h,shift,turn){
    const {tmp}=this,P=h.points.filter(p=>p.l>-.004),n=tmp.n.set(0,0,0)
    shift.set(0,0,0);turn.set(0,0,0)
    if(!P.some(p=>p.l>0))return
    for(const p of P)n.addScaledVector(p.n,Math.max(p.l,.001));n.normalize()
    const e1=tmp.y.copy(Math.abs(n.y)<.8?tmp.a.set(0,1,0):tmp.a.set(1,0,0)).cross(n).normalize(),e2=tmp.z.crossVectors(n,e1)
    const J=P.map(p=>[p.n.dot(n),tmp.a.crossVectors(e1,p.r).dot(p.n),tmp.a.crossVectors(e2,p.r).dot(p.n)]);let s=[0,0,0]
    for(let i=0;i<6;i++){
      const A=[[.05,0,0],[0,.05*.0025,0],[0,0,.05*.0025]],g=[0,0,0] // lifting by a centimetre costs what tilting by a fifth of a radian does
      P.forEach((p,k)=>{const j=J[k],e=p.l-j[0]*s[0]-j[1]*s[1]-j[2]*s[2],w=e>0?p.w:.12*p.w;for(let a=0;a<3;a++){g[a]+=w*j[a]*p.l;for(let b=0;b<3;b++)A[a][b]+=w*j[a]*j[b]}})
      s=solve3(A,g)
    }
    shift.copy(n).multiplyScalar(clamp(s[0],0,LIFT));turn.copy(e1).multiplyScalar(s[1]).addScaledVector(e2,s[2]);if(turn.length()>TILT)turn.setLength(TILT)
  }
  // own: how much of the arms is the clip's.
  step(dt,cloth,own=1){
    if(!(dt>0))return
    this.t+=dt
    const {tmp}=this,on=cloth?.at&&own>.01
    this.sides.forEach((h,i)=>{
      if(!on&&!h.off.lengthSq()&&!h.tilt.lengthSq()&&h.fingers.every(f=>!f.up)){this.deep[i]=0;return}
      h.arm.updateWorldMatrix(true,true)
      const m=h.hand.matrixWorld.elements,{at:X,faces:N}=cloth??{},shift=tmp.x.set(0,0,0),turn=tmp.b.set(0,0,0)
      for(const p of h.points)p.l=-1
      if(on){
        if(this.t>=h.look){h.look=this.t+.12;h.near=[];for(const [from,to] of cloth.parts)for(let p=4*from;p<4*to;p+=4)if((X[p]-m[12])**2+(X[p+1]-m[13])**2+(X[p+2]-m[14])**2<.05)h.near.push(p)}
        for(const p of h.points){const e=p.b.matrixWorld.elements;p.l=this.lack(h.near,X,N,e,p.thick,p.n);p.r.set(e[12]-m[12],e[13]-m[13],e[14]-m[14])}
        this.settle(h,shift,turn);shift.multiplyScalar(own);turn.multiplyScalar(own)
      }
      const more=shift.lengthSq()>h.off.lengthSq(),soon=1-Math.exp(-dt/(more?.035:.16))
      h.off.lerp(shift,soon);h.tilt.lerp(turn,soon)
      if(h.off.lengthSq()<1e-9&&h.tilt.lengthSq()<1e-7&&!shift.lengthSq()){h.off.set(0,0,0);h.tilt.set(0,0,0)}
      this.deep[i]=h.off.length()
      if(h.off.lengthSq()||h.tilt.lengthSq())this.carry(h)
      for(const p of h.points){
        const {f}=p;if(!f)continue
        const came=p.l>-1?h.off.dot(p.n)+tmp.a.crossVectors(h.tilt,p.r).dot(p.n):0,left=p.l>0?clamp(p.l-came,0,.025)*own:0
        f.up+=(left-f.up)*(1-Math.exp(-dt/(left>f.up?.035:.16)));if(p.l>0)f.axis.copy(p.n);if(f.up<2e-4){f.up=0;continue}
        // the finger straightens from its first two joints
        const end=f.b.at(-1);h.hand.updateWorldMatrix(false,true)
        for(const [k,share] of [[0,.6],[1,.4]]){
          const b=f.b[k],e=b.matrixWorld.elements,g=end.matrixWorld.elements,r=tmp.a.set(g[12]-e[12],g[13]-e[13],g[14]-e[14]),long=r.length();if(long<.005)continue
          const axis=tmp.c.copy(r).cross(f.axis),s=axis.length();if(s<1e-4)continue
          this.turn(b,axis.divideScalar(s),Math.min(.5,share*f.up/long))
        }
      }
    })
  }
  // Turns a bone about an axis of the room.
  turn(b,axis,angle){const {tmp}=this,P=b.parent.getWorldQuaternion(tmp.p),W=tmp.q.copy(P).multiply(b.quaternion).premultiply(tmp.r.setFromAxisAngle(axis,angle));b.quaternion.copy(P.invert().multiply(W))}
  // Takes the wrist along by h.off: the elbow opens or closes, then the whole arm swings. The hand keeps its turn in the room but for h.tilt.
  // A planted prop can be just out of reach when the feet settle. In
  // clavicle space find the closest shoulder on its arc from which the
  // wrist can reach the original target. Keep the elbow plane and hand
  // orientation in world space. A free hand never drives the shoulder.
  extend(h,goal,S,reach){
    const shoulder=h.arm.parent
    if(shoulder.name!==h.s+'Shoulder'||goal.lengthSq()<=reach*reach)return
    const a=h.arm.position,b=shoulder.worldToLocal(goal.clone().add(S))
    const l=a.length(),r=b.length()
    if(!l||!r)return
    const axis=this.tmp.x.crossVectors(a,b)
    if(axis.lengthSq()<1e-16)return
    const want=(l*l+r*r-reach*reach)/(2*l*r)
    if(want>1)return // no intersection
    const angle=Math.acos(clamp(a.dot(b)/(l*r),-1,1))-Math.acos(clamp(want,-1,1))
    if(angle<=0)return
    shoulder.quaternion.multiply(this.tmp.q.setFromAxisAngle(axis.normalize(),angle))
    shoulder.updateWorldMatrix(false,false)
    goal.add(S)
    h.arm.getWorldPosition(S)
    goal.sub(S)
  }
  carry(h,grounded=false){
    const {tmp}=this,P=h.arm.parent.getWorldQuaternion(tmp.p).clone(),U=P.clone().multiply(h.arm.quaternion),F=U.clone().multiply(h.fore.quaternion),H=F.clone().multiply(h.hand.quaternion)
    const S=h.arm.getWorldPosition(tmp.a),E=h.fore.getWorldPosition(tmp.b),W=h.hand.getWorldPosition(tmp.c),goal=tmp.d.copy(W).add(h.off).sub(S),u=E.clone().sub(S),f=W.clone().sub(E),l1=u.length(),l2=f.length()
    const n=tmp.n.crossVectors(u,f),bent=n.length()/(l1*l2),bend=tmp.r.identity()
    if(grounded){
      this.extend(h,goal,S,bent>.12?(l1+l2)*.9995:W.distanceTo(S))
      h.arm.parent.getWorldQuaternion(P)
    }
    const d=clamp(goal.length(),Math.abs(l1-l2)+.01,(l1+l2)*.9995)
    if(bent>.12){const is=Math.atan2(bent,u.dot(f)/(l1*l2)),to=Math.acos(clamp((d*d-l1*l1-l2*l2)/(2*l1*l2),-1,1));bend.setFromAxisAngle(n.normalize(),to-is)}
    const reach=f.applyQuaternion(bend).add(u).normalize(),swing=tmp.u.setFromUnitVectors(reach,goal.normalize()),U2=swing.clone().multiply(U),F2=swing.clone().multiply(bend).multiply(F)
    const a=h.tilt.length();if(a>1e-5)H.premultiply(tmp.q.setFromAxisAngle(tmp.x.copy(h.tilt).divideScalar(a),a))
    h.arm.quaternion.copy(P.invert().multiply(U2));h.fore.quaternion.copy(U2.clone().invert().multiply(F2));h.hand.quaternion.copy(F2.invert().multiply(H))
    h.arm.updateWorldMatrix(false,true)
  }
}

function solve3(A,b){
  const [[a,d,e],[,f,g],[,,h]]=A,c00=f*h-g*g,c01=e*g-d*h,c02=d*g-e*f,D=a*c00+d*c01+e*c02
  return [(c00*b[0]+c01*b[1]+c02*b[2])/D,(c01*b[0]+(a*h-e*e)*b[1]+(d*e-a*g)*b[2])/D,(c02*b[0]+(d*e-a*g)*b[1]+(a*f-d*d)*b[2])/D]
}
