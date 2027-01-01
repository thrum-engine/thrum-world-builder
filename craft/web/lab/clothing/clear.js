// The body as the clothes meet it: as it stands, but with each arm turned at the shoulder until it is clear of the trunk and the thighs.
//
// A skeleton lets an arm sink into the chest, by 26 mm on Ciara as she stands and by 40 and more in a filmed walk. Flesh would give way there. Cloth
// between the two has no right place: both push it in turn, and it climbs or tears. So it meets an arm that hangs a few degrees further out, and
// is drawn on the real one. It goes from the solver to the picture by way of the body's resting space, which is the same for both.
//
// Also useful to whoever moves the body: `turn` says where the arms could be so that nothing passes through anything.

const REACH=.025  // metres over which the surface between the trunk's points is evened out; they are 35 mm apart
const AWAY=.007   // metres left between arm and trunk, for a sleeve and a shirt
const EDGE=.03    // metres beside the nearest of the trunk's points beyond which there is no trunk to keep clear of
const ROUNDS=3,MOST=.6
const LAG=.06     // seconds in which the turn follows. Which part of the trunk is nearest may change from one frame to the next, and an arm does not jump

export class Clear{
  // `tables`: skinRest, skinBone, skinWeight, and `side`, the rows of the skin that stand for the trunk and the thighs, with the way out of each in `sideOut`.
  // `arms`: for each arm its shoulder's joint and place, the joints that go with it, and where it is felt: joint, place and radius in the resting pose.
  constructor({skinRest:X,skinBone:B,skinWeight:W,side,sideOut:N},arms){
    const n=this.n=side.length,put=(from,wide,k)=>{const a=new Float64Array(k*n);side.forEach((s,i)=>{for(let j=0;j<k;j++)a[k*i+j]=from[wide*s+j]});return a}
    this.x=put(X,4,3);this.w=put(W,4,4);this.b=Int32Array.from(put(B,4,4),j=>16*j);this.o=Float64Array.from(N)
    this.at=new Float64Array(3*n);this.out=new Float64Array(3*n);this.d=new Float64Array(n);this.near=new Int32Array(n)
    this.arms=arms.map(a=>({...a,q:new Float64Array(3*a.feel.length),r:Float64Array.from(a.feel,f=>f.r+AWAY),a:new Float64Array(5*a.feel.length)}))
    this.angle=arms.map(()=>0);this.by=arms.map(()=>[0,0,0])
    this.found=new Float64Array(4)
  }

  // Joints as drawn in, joints as the clothes meet them out: 16 numbers a joint, resting space to world. `dt`: seconds since the last call, or
  // nothing if the body has just been put here.
  turn(J,to,dt=Infinity){
    to.set(J)
    const {n,x,o,b,w,at,out}=this
    for(let i=0;i<n;i++)for(let k=0;k<3;k++){
      let p=0,m=0
      for(let a=4*i;a<4*i+4;a++){
        const v=w[a]
        if(!v)continue
        const j=b[a]+k
        p+=v*(J[j]*x[3*i]+J[j+4]*x[3*i+1]+J[j+8]*x[3*i+2]+J[j+12]);m+=v*(J[j]*o[3*i]+J[j+4]*o[3*i+1]+J[j+8]*o[3*i+2])
      }
      at[3*i+k]=p;out[3*i+k]=m
    }
    const step=1-Math.exp(-dt/LAG)
    this.arms.forEach((arm,k)=>{
      const by=this.by[k],goal=this.free(arm,J)
      for(let i=0;i<3;i++)by[i]+=(goal[i]-by[i])*step
      const angle=this.angle[k]=Math.hypot(...by)
      if(angle>1e-5)apply(around(by,angle),arm,J,to)
    })
    return to
  }

  // The smallest turn, as an axis times an angle, after which every place on the arm is clear.
  free({joint,at:pivot,feel,q,r,a},J){
    const n=feel.length,put=(j,p,o,k)=>{const m=16*j;for(let i=0;i<3;i++)o[k+i]=J[m+i]*p[0]+J[m+4+i]*p[1]+J[m+8+i]*p[2]+J[m+12+i]},c=[0,0,0]
    put(joint,pivot,c,0)
    const lo=[9e9,9e9,9e9],hi=[-9e9,-9e9,-9e9]
    for(let j=0;j<n;j++){put(feel[j].joint,feel[j].at,q,3*j);for(let i=0;i<3;i++){lo[i]=Math.min(lo[i],q[3*j+i]);hi[i]=Math.max(hi[i],q[3*j+i])}}
    // Only those of the trunk's points that are anywhere near.
    const {at,near,found}=this
    let m=0
    for(let i=0;i<3;i++){lo[i]-=.12;hi[i]+=.12}
    for(let i=0;i<this.n;i++){const k=3*i;if(at[k]>lo[0]&&at[k]<hi[0]&&at[k+1]>lo[1]&&at[k+1]<hi[1]&&at[k+2]>lo[2]&&at[k+2]<hi[2])near[m++]=i}
    const all=[0,0,0],push=new Float64Array(n),t=[0,0,0]
    if(!m)return all
    let R=null,whole=0
    for(let round=0;round<ROUNDS;round++){
      // What each place still lacks, and the turn (an axis times an angle) that would give it that.
      let any=false
      for(let j=0;j<n;j++){
        if(round&&a[5*j+4]<-.04)continue // far enough away to stay clear
        this.surface(q[3*j],q[3*j+1],q[3*j+2],m)
        const x=q[3*j]-c[0],y=q[3*j+1]-c[1],z=q[3*j+2]-c[2],f=found[0],u=found[1],v=found[2],w=found[3],o=5*j
        a[o]=y*w-z*v;a[o+1]=z*u-x*w;a[o+2]=x*v-y*u
        a[o+3]=a[o]*a[o]+a[o+1]*a[o+1]+a[o+2]*a[o+2]+1e-6
        a[o+4]=r[j]-f
        any||=a[o+4]>1e-3
      }
      if(!any)break
      // The smallest turn that serves them all.
      push.fill(0);t.fill(0)
      for(let k=0;k<10;k++)for(let j=0;j<n;j++){
        const o=5*j,more=Math.max(-push[j],(a[o+4]-t[0]*a[o]-t[1]*a[o+1]-t[2]*a[o+2])/a[o+3])
        push[j]+=more;t[0]+=more*a[o];t[1]+=more*a[o+1];t[2]+=more*a[o+2]
      }
      const l=Math.hypot(t[0],t[1],t[2]),angle=Math.min(l,MOST-whole)
      if(l<1e-6||angle<=0)break
      const M=around(t,l,angle)
      for(let k=0;k<3*n;k+=3){const g=q[k]-c[0],h=q[k+1]-c[1],e=q[k+2]-c[2];for(let i=0;i<3;i++)q[k+i]=c[i]+M[3*i]*g+M[3*i+1]*h+M[3*i+2]*e}
      R=R?[0,1,2,3,4,5,6,7,8].map(k=>{const i=3*(k/3|0),j=k%3;return M[i]*R[j]+M[i+1]*R[j+3]+M[i+2]*R[j+6]}):M
      whole+=angle
    }
    if(!R)return all
    // Back from a matrix to an axis times an angle; it is always well under a quarter turn.
    const x=(R[7]-R[5])/2,y=(R[2]-R[6])/2,z=(R[3]-R[1])/2,s=Math.hypot(x,y,z),k=s>1e-9?Math.asin(Math.min(1,s))/s:1
    all[0]=x*k;all[1]=y*k;all[2]=z*k
    return all
  }

  // How far a place is outside the trunk, and which way is out, into `found`: planes through the trunk's points, evened out by nearness.
  surface(x,y,z,m){
    const {at,out,d,near,found}=this
    let least=9e9
    for(let e=0;e<m;e++){const k=3*near[e],u=x-at[k],v=y-at[k+1],w=z-at[k+2],l=u*u+v*v+w*w;d[e]=l;if(l<least)least=l}
    let sum=0,f=0,a=0,b=0,c=0
    const most=least+9*REACH*REACH,sharp=-1/(2*REACH*REACH)
    for(let e=0;e<m;e++){
      if(d[e]>most)continue
      const k=3*near[e],w=Math.exp((d[e]-least)*sharp)
      sum+=w;f+=w*((x-at[k])*out[k]+(y-at[k+1])*out[k+1]+(z-at[k+2])*out[k+2]);a+=w*out[k];b+=w*out[k+1];c+=w*out[k+2]
    }
    const l=Math.hypot(a,b,c)||1
    f/=sum
    // Beside the last of the points, as over a shoulder, the planes go on but the trunk does not.
    const aside=Math.sqrt(Math.max(0,least-f*f))
    if(aside>EDGE)f+=4*(aside-EDGE)
    f=Math.min(f,Math.sqrt(least)) // and nothing is further away than the nearest of them: planes alone let an arm sink in behind the ribs before they say so
    found[0]=f;found[1]=a/l;found[2]=b/l;found[3]=c/l
  }
}

// The matrix of a turn around an axis of length `l`.
function around(t,l,angle=l){
  const x=t[0]/l,y=t[1]/l,z=t[2]/l,s=Math.sin(angle),c=Math.cos(angle),u=1-c
  return [c+x*x*u,x*y*u-z*s,x*z*u+y*s, y*x*u+z*s,c+y*y*u,y*z*u-x*s, z*x*u-y*s,z*y*u+x*s,c+z*z*u]
}

// Turns an arm, with all that hangs on it, around its shoulder.
function apply(R,{joint,at:p,joints},J,to){
  const m=16*joint,c=[0,1,2].map(i=>J[m+i]*p[0]+J[m+4+i]*p[1]+J[m+8+i]*p[2]+J[m+12+i])
  for(const j of joints)for(let m=16*j,e=0;e<4;e++,m+=4){
    const o=e===3?1:0,x=J[m]-o*c[0],y=J[m+1]-o*c[1],z=J[m+2]-o*c[2]
    for(let i=0;i<3;i++)to[m+i]=o*c[i]+R[3*i]*x+R[3*i+1]*y+R[3*i+2]*z
  }
}
