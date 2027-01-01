// Where the skin under a foot is lowest, for any turn of ankle and toes: a few dozen points of the resting sole, each on foot and toes by its own skin weights.
export class Tread{
  // surface: position, skinIndex, skinWeight of the resting body, whose bones all rest with the world's own axes
  constructor(T,skeleton,{position:P,skinIndex:J,skinWeight:W}){
    const names=skeleton.bones.map(b=>b.name),rest=n=>new T.Vector3().setFromMatrixPosition(skeleton.boneInverses[names.indexOf(n)].clone().invert())
    this.feet=['Left','Right'].map(s=>{
      const f=names.indexOf(s+'Foot'),t=names.indexOf(s+'ToeBase'),A=rest(s+'Foot'),B=rest(s+'ToeBase'),cell=new Map()
      let low=9
      const mine=v=>P[3*v]>0===A.x>0&&P[3*v+1]<A.y
      for(let v=0;v<P.length/3;v++)if(mine(v)&&P[3*v+1]<low)low=P[3*v+1]
      for(let v=0;v<P.length/3;v++){ // of every square centimetre or so the lowest
        if(!mine(v)||P[3*v+1]>low+.022)continue
        const k=Math.round(P[3*v]/.012)+' '+Math.round(P[3*v+2]/.012),o=cell.get(k)
        if(o==null||P[3*v+1]<P[3*o+1])cell.set(k,v)
      }
      const at=new Float32Array(7*cell.size);let n=0
      for(const v of cell.values()){
        let a=0,b=0;for(let k=0;k<4;k++){const w=W[4*v+k];if(J[4*v+k]===t)b+=w;else if(J[4*v+k]===f)a+=w}
        at.set([P[3*v]-A.x,P[3*v+1]-A.y,P[3*v+2]-A.z,P[3*v]-B.x,P[3*v+1]-B.y,P[3*v+2]-B.z,a+b?b/(a+b):0],7*n++)
      }
      return {at,n,toe:B.sub(A)}
    })
    this.q=new T.Quaternion()
  }
  // Foot 0 is the left one. y: height of the ankle; q: how the foot is turned; t: the toes against the foot.
  low(i,y,q,t){
    const {at,n,toe}=this.feet[i],r=this.q.copy(q).multiply(t)
    const a=2*(q.x*q.y+q.w*q.z),b=1-2*(q.x*q.x+q.z*q.z),c=2*(q.y*q.z-q.w*q.x),d=2*(r.x*r.y+r.w*r.z),e=1-2*(r.x*r.x+r.z*r.z),f=2*(r.y*r.z-r.w*r.x),h=a*toe.x+b*toe.y+c*toe.z
    let least=9
    for(let k=0;k<7*n;k+=7){const w=at[k+6],v=(1-w)*(a*at[k]+b*at[k+1]+c*at[k+2])+w*(h+d*at[k+3]+e*at[k+4]+f*at[k+5]);if(v<least)least=v}
    return y+least
  }
}
