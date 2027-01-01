// Does anything pass through a tooth? Reads the skin back from the graphics card as it is drawn this frame and tests it against the tooth
// triangles themselves, not against the smoothed map that did the pushing. Distances are along the horizontal, outward from the middle of
// the mouth, in the resting body's axes.

const mm=x=>+(1e3*x).toFixed(2)

// Triangles sorted into cells by angle and height, for rays that leave the axis horizontally.
class Wall{
  constructor(X,index,keep,axis){
    Object.assign(this,{axis,A:360,step:.0005,cells:new Map(),X,index})
    for(let t=0;t<index.length;t+=3){
      if(!keep(index[t],index[t+1],index[t+2]))continue
      let lo=9,hi=-9,a0=9,a1=-9,first=null
      for(let k=0;k<3;k++){const i=3*index[t+k],y=X[i+1];lo=Math.min(lo,y);hi=Math.max(hi,y);let a=Math.atan2(X[i]-axis[0],X[i+2]-axis[1]);first??=a;if(a-first>Math.PI)a-=2*Math.PI;if(a-first<-Math.PI)a+=2*Math.PI;a0=Math.min(a0,a);a1=Math.max(a1,a)}
      for(let i=Math.floor(this.turn(a0));i<=Math.floor(this.turn(a1));i++)for(let j=Math.floor(lo/this.step);j<=Math.floor(hi/this.step);j++){const c=this.cell(i,j);(this.cells.get(c)??this.cells.set(c,[]).get(c)).push(t)}
    }
  }
  turn(a){return (a/Math.PI+1)/2*this.A}
  cell(i,j){return ((i%this.A+this.A)%this.A)*100000+j}
  // Farthest crossing of the ray through this point, measured from the axis, or with `near` the first one; -1 for none.
  far(x,y,z,near=false){
    const {axis,X,index}=this,dx=x-axis[0],dz=z-axis[1],r=Math.hypot(dx,dz),s=dx/r,c=dz/r,list=this.cells.get(this.cell(Math.floor(this.turn(Math.atan2(dx,dz))),Math.floor(y/this.step)))
    if(!list)return -1
    let best=near?9:-1
    for(const t of list){
      const p=k=>{const i=3*index[t+k],a=X[i]-axis[0],b=X[i+2]-axis[1];return [a*c-b*s,X[i+1]-y,a*s+b*c]},[P,Q,R]=[p(0),p(1),p(2)]
      const area=(Q[0]-P[0])*(R[1]-P[1])-(R[0]-P[0])*(Q[1]-P[1]);if(Math.abs(area)<1e-14)continue
      const u=(Q[0]*R[1]-R[0]*Q[1])/area,v=(R[0]*P[1]-P[0]*R[1])/area,w=1-u-v
      if(u<0||v<0||w<0)continue
      const d=u*P[2]+v*Q[2]+w*R[2];if(d>0)best=near?Math.min(best,d):Math.max(best,d)
    }
    return best===9?-1:best
  }
}

// Lowest or highest sheet of a row over the floor plan.
class Sheet{
  constructor(X,index,keep,sign){
    Object.assign(this,{X,index,sign,step:.0008,cells:new Map()})
    for(let t=0;t<index.length;t+=3){
      if(!keep(index[t],index[t+1],index[t+2]))continue
      const x=[0,1,2].map(k=>X[3*index[t+k]]),z=[0,1,2].map(k=>X[3*index[t+k]+2]),f=v=>Math.floor(v/this.step)
      for(let i=f(Math.min(...x));i<=f(Math.max(...x));i++)for(let j=f(Math.min(...z));j<=f(Math.max(...z));j++){const c=i*100003+j;(this.cells.get(c)??this.cells.set(c,[]).get(c)).push(t)}
    }
  }
  at(x,z){
    const {X,index,sign}=this,list=this.cells.get(Math.floor(x/this.step)*100003+Math.floor(z/this.step));let best=null
    if(list)for(const t of list){
      const p=k=>{const i=3*index[t+k];return [X[i]-x,X[i+2]-z,X[i+1]]},[P,Q,R]=[p(0),p(1),p(2)],area=(Q[0]-P[0])*(R[1]-P[1])-(R[0]-P[0])*(Q[1]-P[1]);if(Math.abs(area)<1e-14)continue
      const u=(Q[0]*R[1]-R[0]*Q[1])/area,v=(R[0]*P[1]-P[0]*R[1])/area,w=1-u-v
      if(u<0||v<0||w<0)continue
      const y=u*P[2]+v*Q[2]+w*R[2];if(best===null||sign*(y-best)<0)best=y
    }
    return best
  }
}

export function posedTeeth({data,jaw},T){
  const p=new T.Vector3(),move=q=>{const X=new Float32Array(q.length);for(let i=0;i<q.length;i+=3)p.fromArray(q,i).applyMatrix3(jaw.turn).add(jaw.move).toArray(X,i);return X}
  return {upper:data.upper_position,lower:move(data.lower_position)}
}

// How far the lip step moves skin that is not lining, compared with the face alone: greatest shift, and the sharpest change between
// neighbours, which is what a fold or a bump looks like in numbers.
export function added(stage,part){
  const {lips,face}=part,W=512,H=lips.high,read=t=>{const b=new Float32Array(4*W*H);stage.renderer.readRenderTargetPixels(t,0,0,W,H,b);return b},a=read(face.move),b=read(lips.target),R=face.rest,ix=stage.body.geometry.index.array
  const d=v=>{const o=4*v;return Math.hypot(b[o]-a[o],b[o+1]-a[o+1],b[o+2]-a[o+2])},at=v=>[...R.slice(4*v,4*v+3)].map(mm);let most=0,where=null,steep=0,there=null
  for(let v=0;v<R.length/4;v++)if(lips.ink[4*v]<3){const x=d(v);if(x>most){most=x;where=at(v)}}
  for(let t=0;t<ix.length;t+=3)for(let k=0;k<3;k++){const i=ix[t+k],j=ix[t+(k+1)%3];if(lips.ink[4*i]>2||lips.ink[4*j]>2)continue
    const p=4*i,q=4*j,l=Math.hypot(R[p]-R[q],R[p+1]-R[q+1],R[p+2]-R[q+2]);if(l<4e-4)continue
    const s=Math.hypot(b[p]-a[p]-b[q]+a[q],b[p+1]-a[p+1]-b[q+1]+a[q+1],b[p+2]-a[p+2]-b[q+2]+a[q+2])/l;if(s>steep){steep=s;there=at(i)}}
  return {most:mm(most),where,steep:+steep.toFixed(2),there}
}

export function check(stage,part,T){
  const {lips,jaw,data,face}=part,{axis}=lips,W=512,H=lips.high,R=face.rest,buf=new Float32Array(4*W*H)
  stage.renderer.readRenderTargetPixels(part.settings.contact?lips.target:face.move,0,0,W,H,buf)
  const A=new T.Matrix3(),p=new T.Vector3(),P=new Map(),e=jaw.turn.elements
  for(let v=0;v<R.length/4;v++){
    const o=4*v;if(lips.follow[o+3]<-.5)continue
    const w=R[o+3];for(let c=0;c<9;c++)A.elements[c]=w*e[c]+(c%4?0:1-w)
    p.set(R[o]+buf[o],R[o+1]+buf[o+1],R[o+2]+buf[o+2]).applyMatrix3(A).addScaledVector(jaw.move,w)
    P.set(v,[p.x,p.y,p.z,lips.ink[o]>2,lips.follow[o+3]<-.01])
  }
  const posed=posedTeeth(part,T),row=k=>{const tone=data[k+'_tone'],hard=(a,b,c)=>tone[4*a]>127&&tone[4*b]>127&&tone[4*c]>127;return [new Wall(posed[k],data[k+'_index'],hard,axis),new Wall(posed[k],data[k+'_index'],(a,b,c)=>!hard(a,b,c),axis)]}
  const [u,l]=[row('upper'),row('lower')],teeth=[u[0],l[0]],gums=[u[1],l[1]]
  const none=()=>({deep:0,count:0,where:null}),out={lipInTooth:none(),liningInTooth:none(),liningInGum:none(),lipInGum:none()},ix=stage.body.geometry.index.array
  let n=0,nearest=1
  for(let t=0;t<ix.length;t+=3){
    const a=P.get(ix[t]),b=P.get(ix[t+1]),c=P.get(ix[t+2]);if(!a||!b||!c)continue
    const lining=a[3]&&b[3]&&c[3]
    for(const [i,j,k] of [[1,0,0],[.5,.5,0],[0,.5,.5],[.5,0,.5],[1/3,1/3,1/3]]){
      const x=i*a[0]+j*b[0]+k*c[0],y=i*a[1]+j*b[1]+k*c[1],z=i*a[2]+j*b[2]+k*c[2],r=Math.hypot(x-axis[0],z-axis[1])
      if(lining&&(a[4]||b[4]||c[4]))continue // roof, floor and throat of the lining lie behind the palate and under the tongue, out of sight
      n++
      for(const [walls,kind] of [[teeth,'Tooth'],[gums,'Gum']]){
        const d=Math.max(walls[0].far(x,y,z),walls[1].far(x,y,z))
        if(d<0)continue
        const deep=d-r,o=out[(lining?'lining':'lip')+'In'+kind]
        if(deep>0){o.count++;if(deep>o.deep){o.deep=deep;o.where=[x,y,z].map(mm)}}else if(kind==='Tooth')nearest=Math.min(nearest,-deep)
      }
    }
  }
  // Teeth against teeth: how far the lower row could still rise.
  const hard=k=>{const tone=data[k+'_tone'];return (a,b,c)=>tone[4*a]>200&&tone[4*b]>200&&tone[4*c]>200},top=new Sheet(posed.upper,data.upper_index,hard('upper'),1),low=new Sheet(posed.lower,data.lower_index,hard('lower'),-1);let gap=1
  for(let i=0;i<posed.lower.length;i+=3)if(data.lower_tone[4*i/3]>200){const y=top.at(posed.lower[i],posed.lower[i+2]);if(y!==null)gap=Math.min(gap,y-posed.lower[i+1])}
  for(let i=0;i<posed.upper.length;i+=3)if(data.upper_tone[4*i/3]>200){const y=low.at(posed.upper[i],posed.upper[i+2]);if(y!==null)gap=Math.min(gap,posed.upper[i+1]-y)}
  for(const o of Object.values(out))o.deep=mm(o.deep)
  // The lower lip and the upper front teeth, in any direction: what f and v need.
  const front=[],Q=posed.upper;for(let i=0;i<Q.length;i+=3)if(data.upper_tone[4*i/3]>200&&Math.abs(Q[i]-axis[0])<.009&&Q[i+2]>axis[1]+.03)front.push(Q[i],Q[i+1],Q[i+2])
  let touch=1;for(const [v,a] of P)if(lips.follow[4*v+2]>.6&&Math.abs(a[0]-axis[0])<.008)for(let i=0;i<front.length;i+=3)touch=Math.min(touch,(a[0]-front[i])**2+(a[1]-front[i+1])**2+(a[2]-front[i+2])**2)
  const names=['open','forward','side'],J=[jaw.open,1e3*jaw.forward,1e3*jaw.side].map(x=>+x.toFixed(2))
  return {samples:n,...out,nearest:mm(nearest),teethApart:gap===1?null:mm(gap),jaw:J,lipsApart:mm(lips.open),lipToTeeth:mm(Math.sqrt(touch)),names}
}


// The tongue as the shader bends it, point by point, in the skull's axes.
export function posedTongue({data,jaw,tongue},T){
  const {tongue_position:X}=data,K=tongue.rest.length,[z0,z1]=tongue.places.ends,[ax,az]=tongue.axis,top=tongue.places.edge[0],low=tongue.places.low_edge,out=new Float32Array(X.length),back0=new T.Vector3(),p=new T.Vector3(),w=new T.Vector3(),back=new T.Matrix3().copy(jaw.turn).transpose()
  const clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),smooth=(a,b,x)=>{const t=clamp((x-a)/(b-a),0,1);return t*t*(3-2*t)},soft=(o,e)=>o<-e?0:o>e?o:(o+e)**2/(4*e)
  const line=(L,s)=>{const t=clamp(s,0,1)*(K-1),i=Math.min(t|0,K-2),f=t-i,a=L[i],b=L[i+1],A=L[Math.max(i-1,0)],B=L[Math.min(i+2,K-1)],r=[]
    for(const k of ['x','y']){const m=i===0?b[k]-a[k]:.5*(b[k]-A[k]),n=i===K-2?b[k]-a[k]:.5*(B[k]-a[k]),h=f*f,q=h*f;r.push((2*q-3*h+1)*a[k]+(q-2*h+f)*m+(3*h-2*q)*b[k]+(q-h)*n,(6*h-6*f)*a[k]+(3*h-4*f+1)*m+(6*f-6*h)*b[k]+(3*h-2*f)*n)}
    return [r[0],r[2],r[1],r[3]]}
  const g=tongue.grid,roof=(x,z)=>{const [a,b,m]=g.x,[c,d,n]=g.z,u=clamp((x-a)/(b-a)*(m-1),0,m-1.001),v=clamp((z-c)/(d-c)*(n-1),0,n-1.001),i=u|0,j=v|0,f=u-i,h=v-j,P=data.palate,q=(y,x)=>P[y*m+x];return (1-h)*((1-f)*q(j,i)+f*q(j,i+1))+h*((1-f)*q(j+1,i)+f*q(j+1,i+1))}
  const rows=data.about.arrays.wall.shape.length>1?2:1,wall=(d,past)=>{const n=data.wall.length/rows,t=clamp((d+132)/264*(n-1),0,n-1.001),i=t|0,at=o=>data.wall[o+i]*(1-t+i)+data.wall[o+i+1]*(t-i),v=rows>1?smooth(.003,.007,past):0;return at(0)*(1-v)+(v?at(n)*v:0)}
  let above=-1
  for(let i=0;i<X.length;i+=3){
    p.fromArray(X,i);const s=(p.z-z0)/(z1-z0),[a0,a1,d0,d1]=line(tongue.rest,s),[b0,b1,e0,e1]=line(tongue.now,s),ld=Math.hypot(d0,d1),le=Math.hypot(e0,e1),thin=1/Math.sqrt(clamp(le/Math.max(ld,1e-6),.6,2.2)),c=(d0*e0+d1*e1)/(ld*le),q=(d0*e1-d1*e0)/(ld*le),h=(p.y-a0)*thin
    const t_=clamp(s,0,1)*(K-1),i_=Math.min(t_|0,K-2),free=tongue.uniforms.tongueFree.value,border=smooth(.45,1.05,Math.abs(p.x-ax)/(tongue.half[i_]+(tongue.half[i_+1]-tongue.half[i_])*(t_-i_))),under=Math.max(smooth(.0035,.0105,a0-p.y),border*((1-smooth(.5,.75,s))*(1-free)+free))
    back0.copy(p);p.set(ax+(p.x-ax)*thin,b0+c*h,b1+q*h).lerp(back0,under);w.copy(p).applyMatrix3(jaw.turn).add(jaw.move)
    for(let k=0;k<2;k++){
      const r=k?w:p,x=r.x-ax,z=r.z-az,far=Math.hypot(x,z),on=k?smooth(-.0008,.0012,r.y-top):1-smooth(-.0008,.0012,r.y-low),push=on*soft(far-(wall(Math.atan2(x,z)*180/Math.PI,k?r.y-top:low-r.y)-.0008),.0008)
      if(far>.004&&z>-.02){r.x-=x/far*push;r.z-=z/far*push}
      if(!k)w.copy(p).applyMatrix3(jaw.turn).add(jaw.move)
    }
    const y=roof(w.x,w.z);w.y-=soft(w.y-(y-.0003),.0006);above=Math.max(above,w.y-y);w.toArray(out,i)
  }
  return {points:out,abovePalate:above}
}

// Tongue points that lie inside a tooth, and how close its tip comes to the places it should reach.
export function checkTongue(part,T){
  const {data,lips:{axis}}=part,posed=posedTeeth(part,T),{points:P,abovePalate}=posedTongue(part,T),out={inTooth:0,count:0,where:null,abovePalate:mm(abovePalate)}
  for(const k of ['upper','lower']){
    const tone=data[k+'_tone'],W=new Wall(posed[k],data[k+'_index'],(a,b,c)=>tone[4*a]>127&&tone[4*b]>127&&tone[4*c]>127,axis)
    for(let i=0;i<P.length;i+=3){const r=Math.hypot(P[i]-axis[0],P[i+2]-axis[1]),n=W.far(P[i],P[i+1],P[i+2],true),f=W.far(P[i],P[i+1],P[i+2]);if(n<0||r<n||r>f)continue;const d=Math.min(r-n,f-r);out.count++;if(d>out.inTooth){out.inTooth=d;out.where=[P[i],P[i+1],P[i+2]].map(mm)}}
  }
  out.inTooth=mm(out.inTooth)
  const {ridge,edge}=part.tongue.places,near=(y,z,wide)=>{let b=1;for(let i=0;i<P.length;i+=3)if(Math.abs(P[i]-axis[0])<wide)b=Math.min(b,Math.hypot(P[i+1]-y,P[i+2]-z));return mm(b)}
  out.toRidge=near(ridge[0],ridge[1],.004);out.toEdge=near(edge[0],edge[1],.004)
  return out
}
