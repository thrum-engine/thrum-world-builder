// Soft flesh. Each tetrahedron resists being sheared and squashed (solved as compliant constraints),
// and each node is drawn to where the skeleton alone would put it, weakly where the flesh is deep and hard where bone is near.
// The sculpt already sags as it does standing up, so gravity is not added again: only movement and touch disturb it.

const TYPES={f4:Float32Array,u4:Uint32Array}

export function readFlesh(head,buffer){
  const out={count:head.nodes}
  for(const k of ['rest','move','joints','weights','tets'])
    out[k]=new TYPES[head[k].type](buffer,head[k].offset,head[k].count)
  return out
}

export class Flesh{
  constructor(data,{stiffness=2600,bulk=60000,density=1000,hold=26,damping=4.5,substeps=4}={}){
    const n=this.count=data.count
    this.data=data
    this.substeps=substeps
    this.damping=damping
    this.x=new Float64Array(data.rest)
    this.prev=new Float64Array(this.x)
    this.v=new Float64Array(3*n)
    this.goal=new Float64Array(this.x)
    this.target=new Float64Array(this.x.length)
    this.local=new Float64Array(this.x.length)
    this.axes=new Float64Array(9*n)
    for(let i=0;i<9*n;i+=9)this.axes[i]=this.axes[i+4]=this.axes[i+8]=1
    this.shift=new Float32Array(4*n)
    this.mass=new Float64Array(n)
    const T=this.tets=data.tets,m=this.m=T.length/4
    this.inv=new Float64Array(9*m)
    this.volume=new Float64Array(m)
    const r=data.rest
    for(let t=0;t<m;t++){
      const a=3*T[4*t],b=3*T[4*t+1],c=3*T[4*t+2],d=3*T[4*t+3]
      const M=[r[b]-r[a],r[c]-r[a],r[d]-r[a],r[b+1]-r[a+1],r[c+1]-r[a+1],r[d+1]-r[a+1],r[b+2]-r[a+2],r[c+2]-r[a+2],r[d+2]-r[a+2]]
      const det=M[0]*(M[4]*M[8]-M[5]*M[7])-M[1]*(M[3]*M[8]-M[5]*M[6])+M[2]*(M[3]*M[7]-M[4]*M[6])
      if(!(det>0))throw new Error('Flesh has an inverted tetrahedron')
      const q=1/det
      this.inv.set([(M[4]*M[8]-M[5]*M[7])*q,(M[2]*M[7]-M[1]*M[8])*q,(M[1]*M[5]-M[2]*M[4])*q,
        (M[5]*M[6]-M[3]*M[8])*q,(M[0]*M[8]-M[2]*M[6])*q,(M[2]*M[3]-M[0]*M[5])*q,
        (M[3]*M[7]-M[4]*M[6])*q,(M[1]*M[6]-M[0]*M[7])*q,(M[0]*M[4]-M[1]*M[3])*q],9*t)
      const vol=this.volume[t]=det/6
      for(let k=0;k<4;k++)this.mass[T[4*t+k]]+=vol*density/4
    }
    this.w=new Float64Array(n)
    this.pull=new Float64Array(n)
    for(let i=0;i<n;i++){
      const move=data.move[i]
      this.w[i]=move>0?1/this.mass[i]:0
      // Natural frequency of the tether in radians a second: about 4 Hz in deep flesh, rising quickly toward bone.
      const omega=hold/Math.max(.12,move)
      this.pull[i]=omega*omega
    }
    this.soft=1/(2*stiffness)
    this.firm=1/bulk
    this.poke=null
  }

  // Joint matrices are column-major, one after another, mapping rest space to world space.
  aim(matrices){
    const {rest,joints,weights}=this.data,g=this.goal
    for(let i=0;i<this.count;i++){
      const x=rest[3*i],y=rest[3*i+1],z=rest[3*i+2]
      let a=0,b=0,c=0,xx=0,xy=0,xz=0,yx=0,yy=0,yz=0,strongest=0,major=0,total=0
      for(let k=0;k<4;k++){
        const w=weights[4*i+k]
        if(!w)continue
        const o=16*joints[4*i+k]
        total+=w
        if(w>strongest){strongest=w;major=o}
        xx+=w*matrices[o];xy+=w*matrices[o+1];xz+=w*matrices[o+2]
        yx+=w*matrices[o+4];yy+=w*matrices[o+5];yz+=w*matrices[o+6]
        a+=w*(matrices[o]*x+matrices[o+4]*y+matrices[o+8]*z+matrices[o+12])
        b+=w*(matrices[o+1]*x+matrices[o+5]*y+matrices[o+9]*z+matrices[o+13])
        c+=w*(matrices[o+2]*x+matrices[o+6]*y+matrices[o+10]*z+matrices[o+14])
      }
      // Rounded weights still describe a point, including after a translation.
      const unit=total>0?1/total:0
      g[3*i]=unit*a;g[3*i+1]=unit*b;g[3*i+2]=unit*c
      // An orthonormal frame for displacements. The blended transform can
      // lose rank at a half turn. The strongest bone still has an orientation.
      const R=this.axes,r=9*i
      const zx=xy*yz-xz*yy,zy=xz*yx-xx*yz,zz=xx*yy-xy*yx
      const sx=Math.sqrt(xx*xx+xy*xy+xz*xz),sz=Math.sqrt(zx*zx+zy*zy+zz*zz)
      if(sz<1e-6||sx<1e-6){
        for(let j=0;j<3;j++)for(let k=0;k<3;k++)R[r+3*j+k]=matrices[major+4*j+k]
      }else{
        R[r]=xx/sx;R[r+1]=xy/sx;R[r+2]=xz/sx
        R[r+6]=zx/sz;R[r+7]=zy/sz;R[r+8]=zz/sz
        R[r+3]=(zy*xz-zz*xy)/(sx*sz)
        R[r+4]=(zz*xx-zx*xz)/(sx*sz)
        R[r+5]=(zx*xy-zy*xx)/(sx*sz)
      }
    }
  }

  settle(){
    this.x.set(this.goal);this.prev.set(this.goal);this.v.fill(0);this.old=null
    this.publish()
  }

  step(dt){
    if(!(dt>0))return // two frames can carry the same time, and speed is distance over time
    dt=Math.min(dt,1/20)
    const n=this.count,h=dt/this.substeps,{x,v,prev,w,goal,pull}=this
    const from=this.old??(this.old=new Float64Array(goal))
    const drag=Math.exp(-this.damping*h)
    for(let s=1;s<=this.substeps;s++){
      const f=s/this.substeps
      for(let i=0;i<n;i++){
        const o=3*i
        for(let k=o;k<o+3;k++){
          prev[k]=x[k]
          const target=this.target[k]=from[k]+(goal[k]-from[k])*f
          if(w[i]===0){x[k]=target;continue}
          // Implicit spring to the skeleton, stable at any stiffness.
          const p=pull[i]
          v[k]=(v[k]*drag+h*p*(target-x[k]))/(1+h*h*p)
          x[k]+=h*v[k]
        }
      }
      if(this.poke)this.press()
      this.solve(h)
      for(let i=0;i<n;i++)if(w[i])for(let k=3*i;k<3*i+3;k++)v[k]=(x[k]-prev[k])/h
    }
    from.set(goal)
    this.publish()
  }

  press(){
    const {point,radius}=this.poke,{x,w}=this
    for(let i=0;i<this.count;i++){
      if(!w[i])continue
      const o=3*i,a=x[o]-point[0],b=x[o+1]-point[1],c=x[o+2]-point[2],d=Math.hypot(a,b,c)
      if(d<radius&&d>1e-6){const k=(radius-d)/d;x[o]+=a*k;x[o+1]+=b*k;x[o+2]+=c*k}
    }
  }

  // A skinning pose can close the gap between the ribs and the arm. A
  // coarse cell spanning that fold must not push them back to their bind
  // positions. Solve the elastic part of the motion in material coordinates
  // and integrate inertia and contact in world coordinates.
  solve(h){
    const {x,target:g,local:u,axes:R,data:{rest:p}}=this
    for(let i=0,j=0;i<x.length;i+=3,j+=9){
      const a=x[i]-g[i],b=x[i+1]-g[i+1],c=x[i+2]-g[i+2]
      u[i]=p[i]+R[j]*a+R[j+1]*b+R[j+2]*c
      u[i+1]=p[i+1]+R[j+3]*a+R[j+4]*b+R[j+5]*c
      u[i+2]=p[i+2]+R[j+6]*a+R[j+7]*b+R[j+8]*c
    }
    this.strain(h,u)
    for(let i=0,j=0;i<x.length;i+=3,j+=9){
      const a=u[i]-p[i],b=u[i+1]-p[i+1],c=u[i+2]-p[i+2]
      x[i]=g[i]+R[j]*a+R[j+3]*b+R[j+6]*c
      x[i+1]=g[i+1]+R[j+1]*a+R[j+4]*b+R[j+7]*c
      x[i+2]=g[i+2]+R[j+2]*a+R[j+5]*b+R[j+8]*c
    }
  }

  strain(h,x){
    const {tets:T,w,inv:Q,volume}=this,hh=h*h
    for(let t=0;t<this.m;t++){
      const i0=T[4*t],i1=T[4*t+1],i2=T[4*t+2],i3=T[4*t+3],w0=w[i0],w1=w[i1],w2=w[i2],w3=w[i3]
      if(w0+w1+w2+w3===0)continue
      const a=3*i0,b=3*i1,c=3*i2,d=3*i3,o=9*t
      const q0=Q[o],q1=Q[o+1],q2=Q[o+2],q3=Q[o+3],q4=Q[o+4],q5=Q[o+5],q6=Q[o+6],q7=Q[o+7],q8=Q[o+8]
      for(let pass=0;pass<2;pass++){
        const e0=x[b]-x[a],e1=x[c]-x[a],e2=x[d]-x[a],e3=x[b+1]-x[a+1],e4=x[c+1]-x[a+1],e5=x[d+1]-x[a+1],e6=x[b+2]-x[a+2],e7=x[c+2]-x[a+2],e8=x[d+2]-x[a+2]
        const f0=e0*q0+e1*q3+e2*q6,f1=e0*q1+e1*q4+e2*q7,f2=e0*q2+e1*q5+e2*q8
        const f3=e3*q0+e4*q3+e5*q6,f4=e3*q1+e4*q4+e5*q7,f5=e3*q2+e4*q5+e5*q8
        const f6=e6*q0+e7*q3+e8*q6,f7=e6*q1+e7*q4+e8*q7,f8=e6*q2+e7*q5+e8*q8
        let p0,p1,p2,p3,p4,p5,p6,p7,p8,C,alpha
        if(pass===0){
          // Green strain: zero at rest, first order in shear, blind to rotation.
          const g0=.5*(f0*f0+f3*f3+f6*f6-1),g1=.5*(f1*f1+f4*f4+f7*f7-1),g2=.5*(f2*f2+f5*f5+f8*f8-1)
          const g3=.5*(f0*f1+f3*f4+f6*f7),g4=.5*(f0*f2+f3*f5+f6*f8),g5=.5*(f1*f2+f4*f5+f7*f8)
          C=Math.sqrt(g0*g0+g1*g1+g2*g2+2*(g3*g3+g4*g4+g5*g5))
          if(C<1e-7)continue
          const r=1/C
          alpha=this.soft/volume[t]/hh
          p0=(f0*g0+f1*g3+f2*g4)*r;p1=(f0*g3+f1*g1+f2*g5)*r;p2=(f0*g4+f1*g5+f2*g2)*r
          p3=(f3*g0+f4*g3+f5*g4)*r;p4=(f3*g3+f4*g1+f5*g5)*r;p5=(f3*g4+f4*g5+f5*g2)*r
          p6=(f6*g0+f7*g3+f8*g4)*r;p7=(f6*g3+f7*g1+f8*g5)*r;p8=(f6*g4+f7*g5+f8*g2)*r
        }else{
          p0=f4*f8-f5*f7;p1=f5*f6-f3*f8;p2=f3*f7-f4*f6
          p3=f2*f7-f1*f8;p4=f0*f8-f2*f6;p5=f1*f6-f0*f7
          p6=f1*f5-f2*f4;p7=f2*f3-f0*f5;p8=f0*f4-f1*f3
          C=f0*p0+f1*p1+f2*p2-1;alpha=this.firm/volume[t]/hh
        }
        const bx=p0*q0+p1*q1+p2*q2,by=p3*q0+p4*q1+p5*q2,bz=p6*q0+p7*q1+p8*q2
        const cx=p0*q3+p1*q4+p2*q5,cy=p3*q3+p4*q4+p5*q5,cz=p6*q3+p7*q4+p8*q5
        const dx=p0*q6+p1*q7+p2*q8,dy=p3*q6+p4*q7+p5*q8,dz=p6*q6+p7*q7+p8*q8
        const ax=-bx-cx-dx,ay=-by-cy-dy,az=-bz-cz-dz
        const sum=w0*(ax*ax+ay*ay+az*az)+w1*(bx*bx+by*by+bz*bz)+w2*(cx*cx+cy*cy+cz*cz)+w3*(dx*dx+dy*dy+dz*dz)
        const L=-C/(sum+alpha)
        x[a]+=L*w0*ax;x[a+1]+=L*w0*ay;x[a+2]+=L*w0*az
        x[b]+=L*w1*bx;x[b+1]+=L*w1*by;x[b+2]+=L*w1*bz
        x[c]+=L*w2*cx;x[c+1]+=L*w2*cy;x[c+2]+=L*w2*cz
        x[d]+=L*w3*dx;x[d+1]+=L*w3*dy;x[d+2]+=L*w3*dz
      }
    }
  }

  // Displacement from the skeleton's pose, one texel per node.
  publish(){
    const {x,goal,shift}=this
    for(let i=0;i<this.count;i++)for(let k=0;k<3;k++)shift[4*i+k]=x[3*i+k]-goal[3*i+k]
  }

  // Smallest volume of any tetrahedron, relative to rest. At or below zero the flesh has turned inside out.
  squeeze(){
    let low=Infinity
    const {tets:T,x,inv:Q}=this
    for(let t=0;t<this.m;t++){
      const a=3*T[4*t],b=3*T[4*t+1],c=3*T[4*t+2],d=3*T[4*t+3]
      const e=[0,1,2].map(k=>[x[b+k]-x[a+k],x[c+k]-x[a+k],x[d+k]-x[a+k]])
      const det=e[0][0]*(e[1][1]*e[2][2]-e[1][2]*e[2][1])-e[0][1]*(e[1][0]*e[2][2]-e[1][2]*e[2][0])+e[0][2]*(e[1][0]*e[2][1]-e[1][1]*e[2][0])
      low=Math.min(low,det/(6*this.volume[t]))
    }
    return low
  }
}
