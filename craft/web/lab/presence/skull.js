// A head track has six degrees of freedom. Sample the rigid patch on
// the face at lip time and let the spine and neck put it there. Units
// are metres on the bound rig. No translations on rotational joints.
const RAD=Math.PI/180
const CHAIN=['Spine','Spine1','Spine2','Neck','Head']

// An uninterrupted change of speaker pose can contain the tail of one
// line and the start of another. Both are in the same rig coordinates.
export function addSkull(track,t,weight,out){
  if(!track?.rows?.length||!(weight>0))return
  const {rows,anchor,first}=track
  let i=0,j=rows.length-1
  while(j-i>1){
    const k=(i+j)>>1
    if(rows[k][0]<t)i=k
    else j=k
  }
  const a=rows[i],b=rows[j]
  const u=b[0]>a[0]?Math.min(1,Math.max(0,(t-a[0])/(b[0]-a[0]))):0
  out[0]+=weight
  for(let k=0;k<3;k++){
    out[k+1]+=weight*(a[k+1]+u*(b[k+1]-a[k+1]))
    out[k+4]+=weight*anchor[k]
    out[k+7]+=weight*first[k]
  }
}

export class Skull{
  constructor(T){
    const V=()=>new T.Vector3(),Q=()=>new T.Quaternion()
    this.heading=Q()
    this.up=V().set(0,1,0)
    this.open=Q()
    this.euler=new T.Euler(0,0,0,'YXZ')
    this.point=V()
    this.arm=V()
    this.reach=V()
    this.base=V()
    this.held=false
    this.goal=V()
    this.force=V()
    this.axes=CHAIN.slice(1).map(V)
    this.part=Q()
    this.sum=Q()
    this.system=new T.Matrix3()
  }

  follow(body,track,mix,heading,collar){
    if(!(track?.[0]>0&&mix>0)){this.held=false;return}
    const {w,rig}=body,{Head}=w
    const weight=1/track[0]
    this.heading.setFromAxisAngle(this.up,heading)
    const first=this.open.setFromEuler(this.euler.set(-track[7]*weight*RAD,heading+track[8]*weight*RAD,-track[9]*weight*RAD))
    const offset=this.arm.fromArray(track,4).multiplyScalar(weight).sub(rig.at.Head)
    const motion=this.reach.fromArray(track,1).multiplyScalar(weight).applyQuaternion(this.heading)
    // At onset, keep the current stance. A nod already moves the face
    // around its anatomical pivot. Remove that arc exactly once.
    if(!this.held){
      this.base.copy(Head.p)
      this.held=true
    }
    const goal=this.goal.copy(this.base).add(motion)
      .add(this.point.copy(offset).applyQuaternion(first))
      .sub(offset.applyQuaternion(Head.q))
    goal.lerp(Head.p,1-Math.min(1,mix))
    this.reachFor(body,collar)
  }

  reachFor(body,collar=0){
    // Damped least squares in the three coordinates of the goal.
    // J_i is the cross product with the remaining lever to the skull.
    // Integrate small local rotations forward down the chain. Retain
    // the measured skull orientation and every bone length. A visible
    // shoulder line constrains the thorax independently of the face.
    const {w,offset}=body,{Head}=w
    const radius=offset.Head.length()
    if(!(radius>0))return
    const damping=radius*radius
    const {force,system,part,sum,point,axes}=this
    for(let step=0;step<3;step++){
      force.copy(this.goal).sub(Head.p)
      if(force.lengthSq()<1e-12)return
      let xx=damping,yy=damping,zz=damping,xy=0,xz=0,yz=0
      for(let i=0;i<axes.length;i++){
        const {x,y,z}=axes[i].copy(Head.p).sub(w[CHAIN[i]].p)
        const weight=i===axes.length-1?1:1-collar
        xx+=weight*(y*y+z*z);yy+=weight*(x*x+z*z);zz+=weight*(x*x+y*y)
        xy-=weight*x*y;xz-=weight*x*z;yz-=weight*y*z
      }
      force.applyMatrix3(system.set(xx,xy,xz,xy,yy,yz,xz,yz,zz).invert())
      sum.identity()
      for(let i=0;i<axes.length;i++){
        const axis=point.crossVectors(axes[i],force),size=axis.length()
        const weight=i===axes.length-1?1:1-collar
        if(size>0){
          // A distant/unreachable goal must never fold the spine.
          const angle=Math.min(size*weight,Math.PI/90)
          sum.multiply(part.setFromAxisAngle(axis.divideScalar(size),angle))
        }
        w[CHAIN[i]].q.premultiply(sum).normalize()
        body.place(CHAIN[i+1])
      }
    }
  }
}
