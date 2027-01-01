// The skeleton as numbers, for any character: where its joints rest, how long its limbs are, and how to turn them by angles that mean the same on everybody.
//
// Bones rest aligned with the world: x is the character's left, y up, z forward. Every part of a limb has a frame: along it, and towards the thumb
// or the toes. Poses are written for a limb hanging straight down with the thumb forward; `rest` holds how this body's resting limb differs from that.

const RAD=Math.PI/180
export const SIDES=['Left','Right'],FINGERS=['Thumb','Index','Middle','Ring','Pinky']
export const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),mix=(a,b,t)=>a+(b-a)*t,ease=(a,b,x)=>{const t=clamp((x-a)/(b-a));return t*t*(3-2*t)}

// An arm in 9 angles (degrees) and 20 more for its fingers. Plus is: forward, away from the body, turned inward, elbow bent, palm to the back,
// hand bent to the palm, hand bent to the thumb, shoulder up, shoulder forward. Fingers: three joints and the spread; the thumb: across the palm, to the index, two joints.
export const ARM=['flex','out','turn','elbow','palm','wrist','side','lift','fore'],ANGLES=ARM.length+20
export const armOf=(o={},fingers)=>{const v=new Float32Array(ANGLES);ARM.forEach((k,i)=>{v[i]=o[k]??0});if(fingers)v.set(fingers,ARM.length);return v}

export class Rig{
  constructor(T,bones,pivots){
    this.T=T
    const at=this.at={},index=this.index={}
    bones.forEach((b,i)=>{at[b.name]=new T.Vector3(...pivots[i]);index[b.name]=i})
    this.bones=Object.fromEntries(bones.map(b=>[b.name,b]))
    const V=(a,b)=>at[b].clone().sub(at[a]),X=new T.Vector3(1,0,0),Z=new T.Vector3(0,0,1)
    this.arms=SIDES.map((S,i)=>{
      const s=i?-1:1,H=S+'Hand',upper=V(S+'Arm',S+'ForeArm'),fore=V(S+'ForeArm',H),hand=V(H,H+'Middle1'),thumb=V(H+'Pinky1',H+'Index1')
      const palm=new T.Vector3().crossVectors(hand,thumb).multiplyScalar(s).normalize() // points out of the palm
      const own={s,S,upper:upper.length(),fore:fore.length(),hand:hand.length(),palm,rest:{
        upper:this.frame(upper,fore).invert(),fore:this.frame(fore,thumb).invert(),hand:this.frame(hand,thumb).invert()}}
      own.fingers=FINGERS.map(f=>{
        const J=[1,2,3,4].map(k=>H+f+k),d=[V(J[0],J[1]),V(J[1],J[2]),V(J[2],J[3])]
        if(f!=='Thumb'){const a=new T.Vector3().crossVectors(d[0],palm).normalize();return {J,axes:[a,a,a],spread:palm.clone().multiplyScalar(s)}}
        // The thumb bends towards the little finger and a little into the palm, not towards the palm like the others.
        const over=thumb.clone().normalize().multiplyScalar(-.8).addScaledVector(palm,.6)
        return {J,across:new T.Vector3().crossVectors(d[0],palm).normalize(),close:new T.Vector3().crossVectors(d[0],hand).normalize(),axes:[null,...[1,2].map(k=>new T.Vector3().crossVectors(d[k],over).normalize())]}
      })
      return own
    })
    this.legs=SIDES.map((S,i)=>{
      const thigh=V(S+'UpLeg',S+'Leg'),shin=V(S+'Leg',S+'Foot')
      return {s:i?-1:1,S,thigh:thigh.length(),shin:shin.length(),long:thigh.length()+shin.length(),rest:{thigh:this.frame(thigh,Z).invert(),shin:this.frame(shin,Z).invert()},toe:V(S+'Foot',S+'ToeBase'),hip:V('Hips',S+'UpLeg'),ankle:at[S+'Foot'].clone()}
    })
    this.tall=at.Head.y;this.wide=at.LeftArm.x-at.RightArm.x
    this.X=X;this.Z=Z
    Object.assign(this,{q:Array.from({length:8},()=>new T.Quaternion()),v:Array.from({length:12},()=>new T.Vector3()),E:new T.Euler(),M:new T.Matrix4()})
  }

  // The turn that takes a limb hanging down with its front forward to one that points `along` with its front towards `front`.
  frame(along,front,out=new this.T.Quaternion()){
    const {T}=this,a=(this.f1??=new T.Vector3()).copy(along).normalize(),f=(this.f2??=new T.Vector3()).copy(front).addScaledVector(a,-a.dot(front)).normalize(),c=(this.f3??=new T.Vector3()).crossVectors(a,f)
    return out.setFromRotationMatrix((this.fM??=new T.Matrix4()).makeBasis(c.negate(),a.negate(),f))
  }

  // Which way a hand must be turned for its fingers to point one way and its palm to face another.
  grip(i,fingers,palm,out=new this.T.Quaternion()){
    const n=(this.g1??=new this.T.Vector3()),p=(this.g2??=new this.T.Vector3()).copy(palm)
    this.arms[i].s>0?n.crossVectors(p,fingers):n.crossVectors(fingers,p)
    return this.frame(fingers,n,out)
  }

  // How the upper arm is turned against `base` for the first three angles in a.
  upper(i,a,out){
    const {s}=this.arms[i],{E}=this,[q]=this.q
    return out.setFromEuler(E.set(0,0,s*a[1]*RAD)).multiply(q.setFromEuler(E.set(-a[0]*RAD,0,0))).multiply(q.setFromEuler(E.set(0,-s*a[2]*RAD,0)))
  }
  // Three turns, all inside `base`: upper arm, forearm, hand, for the nine angles in a. The upper arm may be given as a turn instead.
  // carry: degrees by which the forearm stands further out than the upper arm.
  armTurns(i,a,base,out,upper=null,carry=0){
    const {s}=this.arms[i],{E}=this,[q]=this.q
    out.upper.copy(base).multiply(upper??this.upper(i,a,this.up1??=new this.T.Quaternion()))
    out.fore.copy(out.upper).multiply(q.setFromEuler(E.set(0,0,s*carry*RAD))).multiply(q.setFromEuler(E.set(-a[3]*RAD,0,0))).multiply(q.setFromEuler(E.set(0,-s*a[4]*RAD,0)))
    out.hand.copy(out.fore).multiply(q.setFromEuler(E.set(0,0,-s*a[5]*RAD))).multiply(q.setFromEuler(E.set(-a[6]*RAD,0,0)))
    return out
  }

  // The nine angles that bring the wrist to a place and the hand to a turn, with the elbow towards `pole`. How far it misses is returned in mm.
  // The last twentieth of an arm is given out sparingly: an elbow that has to be quite straight one moment and not the next would jerk. exact: for reading a pose that is there already,
  // with `pole` from the shoulder to the elbow in metres. An arm that hangs quite straight does not tell where its elbow points; it is taken to point back, where it goes when it bends.
  reach(i,shoulder,wrist,hand,pole,base,a,exact=false){
    const arm=this.arms[i],{s}=arm,{v,E}=this,[,back,S,F]=this.q
    back.copy(base).invert()
    const to=v[0].copy(wrist).sub(shoulder).applyQuaternion(back),far=to.length(),full=arm.upper+arm.fore,near=.955*full,d=exact?clamp(far,Math.abs(arm.upper-arm.fore)+.01,.9998*full):far>near?.9985*full-.0435*full*Math.exp((near-far)/(.0435*full)):Math.max(far,Math.abs(arm.upper-arm.fore)+.01),u=v[1].copy(to).divideScalar(far||1)
    const x=(arm.upper**2+d*d-arm.fore**2)/(2*d),y=Math.sqrt(Math.max(0,arm.upper**2-x*x)),p=v[2].copy(pole).applyQuaternion(back)
    p.addScaledVector(u,-p.dot(u));if(exact){const l=p.length(),b=v[3].set(s*.24,0,-.97);p.addScaledVector(b.addScaledVector(u,-b.dot(u)),.03*Math.exp(-l*l/2.25e-4))}p.normalize()
    const up=v[3].copy(u).multiplyScalar(x).addScaledVector(p,y),low=v[4].copy(u).multiplyScalar(d).sub(up)
    up.normalize();low.normalize()
    a[0]=Math.asin(clamp(up.z,-1,1))/RAD;a[1]=Math.atan2(s*up.x,-up.y)/RAD
    S.setFromEuler(E.set(0,0,s*a[1]*RAD)).multiply(F.setFromEuler(E.set(-a[0]*RAD,0,0)))
    const n=v[5].copy(low).addScaledVector(up,-low.dot(up)).applyQuaternion(F.copy(S).invert())
    const turn=Math.atan2(n.x,n.z);a[2]=-s*turn/RAD;a[3]=Math.acos(clamp(up.dot(low),-1,1))/RAD
    S.multiply(F.setFromEuler(E.set(0,turn,0))).multiply(F.setFromEuler(E.set(-a[3]*RAD,0,0)))
    F.copy(S).invert().multiply(back).multiply(hand)
    E.setFromQuaternion(F,'YZX')
    a[4]=exact?-s*E.y/RAD:clamp(-s*E.y/RAD,-88,88);a[5]=clamp(-s*E.z/RAD,-65,70);a[6]=clamp(-E.x/RAD,-34,24);E.order='XYZ'
    return Math.abs(far-d)*1000
  }

  // A leg from hip to ankle, the knee towards `front`. Turns for thigh and shin.
  leg(i,hip,ankle,front,out){
    const L=this.legs[i],{v}=this,to=v[0].copy(ankle).sub(hip),d=clamp(to.length(),Math.abs(L.thigh-L.shin)+.01,L.long*.9998),u=v[1].copy(to).normalize()
    const x=(L.thigh**2+d*d-L.shin**2)/(2*d),y=Math.sqrt(Math.max(0,L.thigh**2-x*x)),p=v[2].copy(front).addScaledVector(u,-u.dot(front)).normalize()
    const up=v[3].copy(u).multiplyScalar(x).addScaledVector(p,y),low=v[4].copy(u).multiplyScalar(d).sub(up)
    this.frame(up,front,out.thigh);this.frame(low,front,out.shin)
    return Math.acos(clamp(up.normalize().dot(low.normalize()),-1,1))/RAD
  }

  // Finger joints relative to the hand, from the 20 numbers behind the nine.
  fingers(i,a,put){
    const {T}=this,q=this.q[0],r=this.q[1]
    this.arms[i].fingers.forEach((f,k)=>{
      const o=ARM.length+4*k
      if(f.across){
        put(f.J[0],r.setFromAxisAngle(f.across,a[o]*RAD).multiply(q.setFromAxisAngle(f.close,a[o+1]*RAD)))
        put(f.J[1],r.setFromAxisAngle(f.axes[1],a[o+2]*RAD));put(f.J[2],r.setFromAxisAngle(f.axes[2],a[o+3]*RAD))
        return
      }
      put(f.J[0],r.setFromAxisAngle(f.spread,a[o+3]*RAD).multiply(q.setFromAxisAngle(f.axes[0],a[o]*RAD)))
      put(f.J[1],r.setFromAxisAngle(f.axes[1],a[o+1]*RAD));put(f.J[2],r.setFromAxisAngle(f.axes[2],a[o+2]*RAD))
    })
  }
}
