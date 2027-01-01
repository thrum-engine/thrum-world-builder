// Where the skin is right now, on the CPU: what a pointer is over, where a drop lands, and how it runs from triangle to triangle.
// Vertices are posed only when something asks for them, and at most once a frame.
// Pure arrays in and out, so it runs in Node as well.

const LEAF=16

export class Surface{
  // Bones are column-major matrices from rest to world, one after another; bend is a list of [strength, offsets] per live expression.
  constructor({position,normal,uv,index,skinIndex,skinWeight,fleshNode,fleshWeight}){
    Object.assign(this,{position,normal,uv,index,skinIndex,skinWeight,fleshNode,fleshWeight})
    this.count=position.length/3
    this.tris=index.length/3
    this.p=new Float32Array(position)
    this.seen=new Uint32Array(this.count)
    this.frame=1
    this.bones=null
    this.bend=[]
    this.shift=null
    this.extra=null // (vertex, array, offset) adds what the stage itself does to the skin
    this.face=null  // (vertex, d) adds to d what an expression feature does to the resting face, before the bones
    this.hit={tri:-1,b1:0,b2:0,t:0,x:0,y:0,z:0,nx:0,ny:0,nz:0}
  }

  moved(){this.frame++}

  // Posed position of a vertex lands in this.p; returns its offset there.
  pose(v){
    const o=3*v
    if(this.seen[v]===this.frame)return o
    this.seen[v]=this.frame
    const {position:R,p,bones:B}=this
    let x=R[o],y=R[o+1],z=R[o+2]
    const bend=this.bend
    for(let i=0;i<bend.length;i++){const k=bend[i][0],d=bend[i][1];x+=k*d[o];y+=k*d[o+1];z+=k*d[o+2]}
    if(this.face){const d=this.d??=[0,0,0];d[0]=d[1]=d[2]=0;this.face(v,d);x+=d[0];y+=d[1];z+=d[2]}
    if(B){
      const J=this.skinIndex,W=this.skinWeight,q=4*v
      let a=0,b=0,c=0
      for(let k=q;k<q+4;k++){
        const w=W[k]
        if(w===0)continue
        const m=16*J[k]
        a+=w*(B[m]*x+B[m+4]*y+B[m+8]*z+B[m+12])
        b+=w*(B[m+1]*x+B[m+5]*y+B[m+9]*z+B[m+13])
        c+=w*(B[m+2]*x+B[m+6]*y+B[m+10]*z+B[m+14])
      }
      x=a;y=b;z=c
      const S=this.shift
      if(S){
        const F=this.fleshNode,G=this.fleshWeight
        if(G[q]+G[q+1]+G[q+2]+G[q+3]>.5)for(let k=q;k<q+4;k++){const g=G[k];if(g){const n=4*F[k];x+=g*S[n];y+=g*S[n+1];z+=g*S[n+2]}}
      }
    }
    p[o]=x;p[o+1]=y;p[o+2]=z
    this.extra?.(v,p,o)
    return o
  }

  // The same without what features add, for many quick questions whose answer may be a few millimetres off. Lands in this.b.
  bare(v){
    const o=3*v,seen=this.seenB??=new Uint32Array(this.count),b=this.b??=new Float32Array(3*this.count)
    if(seen[v]===this.frame)return o
    seen[v]=this.frame
    const {position:R,bones:B,bend}=this
    let x=R[o],y=R[o+1],z=R[o+2]
    for(let i=0;i<bend.length;i++){const k=bend[i][0],d=bend[i][1];x+=k*d[o];y+=k*d[o+1];z+=k*d[o+2]}
    if(B){
      const J=this.skinIndex,W=this.skinWeight
      let p=0,q=0,r=0
      for(let k=4*v;k<4*v+4;k++){const w=W[k];if(w===0)continue;const m=16*J[k];p+=w*(B[m]*x+B[m+4]*y+B[m+8]*z+B[m+12]);q+=w*(B[m+1]*x+B[m+5]*y+B[m+9]*z+B[m+13]);r+=w*(B[m+2]*x+B[m+6]*y+B[m+10]*z+B[m+14])}
      x=p;y=q;z=r
    }
    b[o]=x;b[o+1]=y;b[o+2]=z
    return o
  }

  // Skinned rest normal, good enough for direction.
  facing(v,out){
    const {normal:N,bones:B}=this,o=3*v,x=N[o],y=N[o+1],z=N[o+2]
    let a=x,b=y,c=z
    if(B){
      const J=this.skinIndex,W=this.skinWeight
      a=b=c=0
      for(let k=4*v;k<4*v+4;k++){
        const w=W[k],m=16*J[k]
        a+=w*(B[m]*x+B[m+4]*y+B[m+8]*z);b+=w*(B[m+1]*x+B[m+5]*y+B[m+9]*z);c+=w*(B[m+2]*x+B[m+6]*y+B[m+10]*z)
      }
    }
    const l=Math.hypot(a,b,c)||1
    out[0]=a/l;out[1]=b/l;out[2]=c/l
    return out
  }

  // A tree of boxes over all triangles, sorted by where they lie on the resting body, sixteen to a leaf. Each leaf rides on the blend of bones
  // its own vertices have, which leaves little to allow for; the boxes above are refitted once in every frame that asks.
  build(){
    const {position:R,index:I,skinIndex:J,skinWeight:W,tris}=this,key=new Float64Array(tris),lo=[9,9,9],hi=[-9,-9,-9]
    for(let i=0;i<R.length;i++){const d=i%3;if(R[i]<lo[d])lo[d]=R[i];if(R[i]>hi[d])hi[d]=R[i]}
    const size=Math.max(hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2])/1023,weave=x=>{x=(x|x<<16)&0x030000FF;x=(x|x<<8)&0x0300F00F;x=(x|x<<4)&0x030C30C3;return (x|x<<2)&0x09249249}
    for(let t=0;t<tris;t++){
      const a=3*I[3*t],b=3*I[3*t+1],c=3*I[3*t+2]
      key[t]=(weave(((R[a]+R[b]+R[c])/3-lo[0])/size|0)*4+weave(((R[a+1]+R[b+1]+R[c+1])/3-lo[1])/size|0)*2+weave(((R[a+2]+R[b+2]+R[c+2])/3-lo[2])/size|0))*1048576+t
    }
    key.sort()
    const list=new Uint32Array(tris),leaves=Math.ceil(tris/LEAF),n=this.count,face=new Float32Array(n)
    for(let i=0;i<tris;i++)list[i]=key[i]%1048576
    for(const d of this.shapes??[])for(let v=0;v<n;v++){const m=d[3*v]**2+d[3*v+1]**2+d[3*v+2]**2;if(m>face[v])face[v]=m}
    // Sixty-four places spread over whatever expressions move. Watching them tells how far each part of the face has moved, whoever moves it.
    const some=[],probe=[],most=[]
    for(let v=0;v<n;v+=7)if(face[v]>2e-6)some.push(v)
    if(some.length){
      const gap=new Float32Array(some.length).fill(9)
      for(let v=some[0];probe.length<64;){
        probe.push(v);most.push(Math.sqrt(face[v]))
        let far=0,next=-1
        some.forEach((w,k)=>{const d=(R[3*v]-R[3*w])**2+(R[3*v+1]-R[3*w+1])**2+(R[3*v+2]-R[3*w+2])**2;if(d<gap[k])gap[k]=d;if(gap[k]>far){far=gap[k];next=w}})
        if(next<0)break
        v=next
      }
    }
    let wide=1;while(wide<leaves)wide*=2
    // Per leaf: a middle, its half size, what the blend leaves unexplained, the largest expression, and up to four bones with their shares.
    const mid=new Float32Array(3*leaves),half=new Float32Array(leaves),slack=new Float32Array(leaves),lively=new Float32Array(leaves),near=new Uint8Array(3*leaves),who=new Uint8Array(4*leaves),how=new Float32Array(4*leaves),sum=new Float32Array(256),used=[]
    for(let l=0;l<leaves;l++){
      const end=Math.min(tris,(l+1)*LEAF)
      let ax=9,ay=9,az=9,bx=-9,by=-9,bz=-9,f=0,off=0
      for(let i=l*LEAF;i<end;i++)for(let k=0;k<3;k++){
        const v=I[3*list[i]+k],x=R[3*v],y=R[3*v+1],z=R[3*v+2]
        if(x<ax)ax=x;if(x>bx)bx=x;if(y<ay)ay=y;if(y>by)by=y;if(z<az)az=z;if(z>bz)bz=z
        if(face[v]>f)f=face[v]
        for(let q=4*v;q<4*v+4;q++){const w=W[q],b=J[q];if(w>0){if(!sum[b])used.push(b);sum[b]+=w}}
      }
      used.sort((a,b)=>sum[b]-sum[a])
      let all=0;for(let k=0;k<4&&k<used.length;k++)all+=sum[used[k]]
      for(const b of used.slice(4))sum[b]=0
      for(let k=0;k<4&&k<used.length;k++){who[4*l+k]=used[k];sum[used[k]]=how[4*l+k]=sum[used[k]]/all}
      for(let i=l*LEAF;i<end;i++)for(let k=0;k<3;k++){ // half the sum of differences in share
        let have=0,over=0;const v=4*I[3*list[i]+k]
        for(let q=v;q<v+4;q++){const o=sum[J[q]];have+=Math.min(o,W[q]);over+=W[q]}
        if(over-have>off)off=over-have
      }
      for(const b of used)sum[b]=0
      used.length=0
      mid[3*l]=(ax+bx)/2;mid[3*l+1]=(ay+by)/2;mid[3*l+2]=(az+bz)/2
      half[l]=Math.hypot(bx-ax,by-ay,bz-az)/2;slack[l]=2*off;lively[l]=Math.sqrt(f)
      if(f>0&&probe.length){
        const d=[9,9,9],w=[0,0,0]
        for(let k=0;k<probe.length;k++){const v=3*probe[k],q=(R[v]-mid[3*l])**2+(R[v+1]-mid[3*l+1])**2+(R[v+2]-mid[3*l+2])**2;if(q<d[2]){let s=2;while(s&&q<d[s-1]){d[s]=d[s-1];w[s]=w[s-1];s--}d[s]=q;w[s]=k}}
        near.set(w,3*l)
      }
    }
    Object.assign(this,{list,wide,leaves,mid,half,slack,lively,near,who,how,probe:Uint32Array.from(probe),most:Float32Array.from(most),ready:true,fitted:0,stack:new Uint32Array(64),box:new Float32Array(12*wide)})
    return this
  }

  // Everything that can be worked out ahead, as plain arrays to send from a worker.
  prepare(){
    this.build();this.links();this.ring();this.twins()
    const {list,wide,leaves,mid,half,slack,lively,near,who,how,probe,most,same,across,around:{first,next},pairs:{copies,copyOf}}=this
    return {list,wide,leaves,mid,half,slack,lively,near,who,how,probe,most,same,across,first,next,copies,copyOf}
  }

  // Take over what a worker prepared from the same arrays.
  adopt({first,next,copies,copyOf,...rest}){
    if(!this.ready)Object.assign(this,rest,{ready:true,fitted:0,stack:new Uint32Array(64),box:new Float32Array(12*rest.wide)})
    this.same??=rest.same;this.across??=rest.across;this.around??={first,next};this.pairs??={copies,copyOf}
  }

  // Room for what moves the skin beyond bones and expressions, in metres, goes in this.loose. The quick search looks at the bare skin, so it has
  // boxes of its own without that room: under tight clothes they are less than half the work.
  // Box k is six numbers, low corner then high corner; its children are 2k and 2k+1, leaves start at wide.
  refit(quick=false){
    const {bones:B,mid,half,slack,lively,near,who,how,wide,leaves}=this,box=quick?this.boxB??=new this.box.constructor(this.box.length):this.box
    const loose=quick?0:this.loose??0,moved=quick?this.bend.length?this.stir(true):null:this.face||this.bend.length?this.stir():null
    for(let l=0;l<leaves;l++){
      const x=mid[3*l],y=mid[3*l+1],z=mid[3*l+2],o=6*(wide+l)
      let a=x,b=y,c=z,r=half[l]+loose
      if(moved&&lively[l]>0)r+=lively[l]*Math.max(moved[near[3*l]],moved[near[3*l+1]],moved[near[3*l+2]])+.0004
      if(B){
        a=b=c=0
        // Vertices differ from the leaf's blend only by shares, so they stray by no more than those times how far its bones disagree here.
        let ax=1e9,ay=1e9,az=1e9,bx=-1e9,by=-1e9,bz=-1e9
        for(let i=4*l;i<4*l+4;i++){
          const w=how[i];if(!w)break
          const m=16*who[i],u=B[m]*x+B[m+4]*y+B[m+8]*z+B[m+12],v=B[m+1]*x+B[m+5]*y+B[m+9]*z+B[m+13],q=B[m+2]*x+B[m+6]*y+B[m+10]*z+B[m+14]
          a+=w*u;b+=w*v;c+=w*q
          if(u<ax)ax=u;if(u>bx)bx=u;if(v<ay)ay=v;if(v>by)by=v;if(q<az)az=q;if(q>bz)bz=q
        }
        r+=slack[l]*(half[l]+(bx-ax)+(by-ay)+(bz-az))+.0002
      }
      box[o]=a-r;box[o+1]=b-r;box[o+2]=c-r;box[o+3]=a+r;box[o+4]=b+r;box[o+5]=c+r
    }
    for(let l=leaves;l<wide;l++){const o=6*(wide+l);box[o]=box[o+1]=box[o+2]=1e9;box[o+3]=box[o+4]=box[o+5]=-1e9}
    for(let k=wide-1;k>0;k--){
      const o=6*k,x=12*k,y=x+6
      box[o]=box[x]<box[y]?box[x]:box[y];box[o+1]=box[x+1]<box[y+1]?box[x+1]:box[y+1];box[o+2]=box[x+2]<box[y+2]?box[x+2]:box[y+2]
      box[o+3]=box[x+3]>box[y+3]?box[x+3]:box[y+3];box[o+4]=box[x+4]>box[y+4]?box[x+4]:box[y+4];box[o+5]=box[x+5]>box[y+5]?box[x+5]:box[y+5]
    }
    this[quick?'fittedB':'fitted']=this.frame
  }

  // How far each watched place of the face has moved, as a share of the most it can, with some room.
  stir(quick=false){
    const d=this.d2??=[0,0,0],{probe,most}=this,out=this.share??=new Float32Array(Math.max(64,probe.length))
    for(let i=0;i<probe.length;i++){
      const o=3*probe[i]
      d[0]=d[1]=d[2]=0
      for(const [k,q] of this.bend){d[0]+=k*q[o];d[1]+=k*q[o+1];d[2]+=k*q[o+2]}
      if(!quick)this.face?.(probe[i],d)
      out[i]=Math.hypot(d[0],d[1],d[2])/most[i]*1.5+.06
    }
    return out
  }

  // First triangle a straight path meets from its front. Returns the shared this.hit, or null.
  // quick finds the triangle on the bare skin; where it is then given exactly.
  cast(ox,oy,oz,dx,dy,dz,far=1e3,quick=false){
    if(!this.ready)this.build()
    if(this[quick?'fittedB':'fitted']!==this.frame)this.refit(quick)
    if(quick)this.bare(0)
    const {list,index:I,hit,stack,wide,tris,frame}=this,box=quick?this.boxB:this.box,p=quick?this.b:this.p,seen=quick?this.seenB:this.seen,ix=1/(dx||1e-12),iy=1/(dy||1e-12),iz=1/(dz||1e-12)
    let best=far,found=-1,u1=0,u2=0,top=1
    stack[0]=1
    while(top){
      const k=stack[--top],o=6*k
      const x0=(box[o]-ox)*ix,x1=(box[o+3]-ox)*ix,y0=(box[o+1]-oy)*iy,y1=(box[o+4]-oy)*iy,z0=(box[o+2]-oz)*iz,z1=(box[o+5]-oz)*iz
      const near=Math.max(Math.min(x0,x1),Math.min(y0,y1),Math.min(z0,z1),0),end=Math.min(Math.max(x0,x1),Math.max(y0,y1),Math.max(z0,z1),best)
      if(near>end)continue
      if(k<wide){stack[top++]=2*k;stack[top++]=2*k+1;continue}
      const last=Math.min(tris,(k-wide+1)*LEAF)
      for(let i=(k-wide)*LEAF;i<last;i++){
        const t=list[i],va=I[3*t],vb=I[3*t+1],vc=I[3*t+2],a=3*va,b=3*vb,c=3*vc
        if(seen[va]!==frame)quick?this.bare(va):this.pose(va)
        if(seen[vb]!==frame)quick?this.bare(vb):this.pose(vb)
        if(seen[vc]!==frame)quick?this.bare(vc):this.pose(vc)
        const ax=p[a],ay=p[a+1],az=p[a+2],ex=p[b]-ax,ey=p[b+1]-ay,ez=p[b+2]-az,fx=p[c]-ax,fy=p[c+1]-ay,fz=p[c+2]-az
        const hx=dy*fz-dz*fy,hy=dz*fx-dx*fz,hz=dx*fy-dy*fx,det=ex*hx+ey*hy+ez*hz
        if(det<1e-14)continue // seen from behind, or edge on
        const sx=ox-ax,sy=oy-ay,sz=oz-az,u=sx*hx+sy*hy+sz*hz
        if(u<0||u>det)continue
        const wx=sy*ez-sz*ey,wy=sz*ex-sx*ez,wz=sx*ey-sy*ex,v=dx*wx+dy*wy+dz*wz
        if(v<0||u+v>det)continue
        const d=(fx*wx+fy*wy+fz*wz)/det
        if(d>=0&&d<best){best=d;found=t;u1=u/det;u2=v/det}
      }
    }
    if(found<0)return null
    hit.tri=found;hit.b1=u1;hit.b2=u2;hit.t=best
    return this.place(hit)
  }

  // World point and facing of {tri, b1, b2}, written into it.
  place(h,quick=false){
    const {index:I}=this,t=3*h.tri,a=quick?this.bare(I[t]):this.pose(I[t]),b=quick?this.bare(I[t+1]):this.pose(I[t+1]),c=quick?this.bare(I[t+2]):this.pose(I[t+2]),p=quick?this.b:this.p
    const ax=p[a],ay=p[a+1],az=p[a+2],ex=p[b]-ax,ey=p[b+1]-ay,ez=p[b+2]-az,fx=p[c]-ax,fy=p[c+1]-ay,fz=p[c+2]-az
    h.x=ax+h.b1*ex+h.b2*fx;h.y=ay+h.b1*ey+h.b2*fy;h.z=az+h.b1*ez+h.b2*fz
    const nx=ey*fz-ez*fy,ny=ez*fx-ex*fz,nz=ex*fy-ey*fx,l=Math.hypot(nx,ny,nz)||1
    h.nx=nx/l;h.ny=ny/l;h.nz=nz/l
    return h
  }

  // Shading normal: blended from the corners, so that it does not jump from triangle to triangle.
  smooth(h,out){
    const {index:I}=this,t=3*h.tri,s=this.scratch??=[0,1,2].map(()=>[0,0,0]),b0=1-h.b1-h.b2
    const [a,b,c]=[0,1,2].map(k=>this.facing(I[t+k],s[k]))
    const x=b0*a[0]+h.b1*b[0]+h.b2*c[0],y=b0*a[1]+h.b1*b[1]+h.b2*c[1],z=b0*a[2]+h.b1*b[2]+h.b2*c[2],l=Math.hypot(x,y,z)||1
    out[0]=x/l;out[1]=y/l;out[2]=z/l
    return out
  }

  uvAt(h,out){
    const {index:I,uv}=this,t=3*h.tri,a=2*I[t],b=2*I[t+1],c=2*I[t+2],b0=1-h.b1-h.b2
    out[0]=b0*uv[a]+h.b1*uv[b]+h.b2*uv[c];out[1]=b0*uv[a+1]+h.b1*uv[b+1]+h.b2*uv[c+1]
    return out
  }

  // One number per place on the skin, ignoring texture seams.
  weld(){
    if(this.same)return this.same
    const n=this.count,bits=new Uint32Array(this.position.buffer,this.position.byteOffset,3*n),size=1<<Math.ceil(Math.log2(2*n)),table=new Int32Array(size).fill(-1),same=new Uint32Array(n)
    for(let v=0;v<n;v++){
      const a=bits[3*v],b=bits[3*v+1],c=bits[3*v+2]
      let h=(Math.imul(a,73856093)^Math.imul(b,19349663)^Math.imul(c,83492791))>>>0
      h=(h^h>>>15)&size-1
      for(;;h=h+1&size-1){
        const w=table[h]
        if(w<0){table[h]=v;same[v]=v;break}
        if(bits[3*w]===a&&bits[3*w+1]===b&&bits[3*w+2]===c){same[v]=w;break}
      }
    }
    return this.same=same
  }

  // For each side of each triangle (corner k to k+1): the triangle across it, or -1.
  links(){
    if(this.across)return this.across
    const same=this.weld(),{index:I,tris}=this,m=3*tris,size=1<<Math.ceil(Math.log2(m*1.5)),table=new Int32Array(size).fill(-1),across=new Int32Array(m).fill(-1)
    for(let e=0;e<m;e++){
      const t=e-e%3,a=same[I[e]],b=same[I[t+(e+1)%3]],lo=Math.min(a,b),hi=Math.max(a,b)
      let h=(Math.imul(lo,73856093)^Math.imul(hi,19349663))>>>0
      h=(h^h>>>13)&size-1
      for(;;h=h+1&size-1){
        const o=table[h]
        if(o<0){table[h]=e;break}
        const u=o-o%3,c=same[I[o]],d=same[I[u+(o+1)%3]]
        if(Math.min(c,d)===lo&&Math.max(c,d)===hi){if(across[o]<0){across[o]=t/3;across[e]=u/3}break}
      }
    }
    return this.across=across
  }

  // Slide {tri, b1, b2} along a world vector, over the edges in its way. Returns false if it met the rim of the mesh.
  walk(h,dx,dy,dz){
    const {index:I,p}=this,across=this.links(),same=this.same
    for(let hop=0;hop<12;hop++){
      const t=3*h.tri,a=this.pose(I[t]),b=this.pose(I[t+1]),c=this.pose(I[t+2])
      const ex=p[b]-p[a],ey=p[b+1]-p[a+1],ez=p[b+2]-p[a+2],fx=p[c]-p[a],fy=p[c+1]-p[a+1],fz=p[c+2]-p[a+2]
      const ee=ex*ex+ey*ey+ez*ez,ff=fx*fx+fy*fy+fz*fz,ef=ex*fx+ey*fy+ez*fz,D=ee*ff-ef*ef
      if(!(D>1e-24))return false
      const de=dx*ex+dy*ey+dz*ez,df=dx*fx+dy*fy+dz*fz,s1=(ff*de-ef*df)/D,s2=(ee*df-ef*de)/D,b0=1-h.b1-h.b2,s0=-s1-s2
      // How far until one of the three weights runs out.
      let f=1,side=-1
      if(b0+s0<0&&s0<0){const q=b0/-s0;if(q<f){f=q;side=1}} // corner 0 runs out: across the edge from corner 1 to 2
      if(h.b1+s1<0&&s1<0){const q=h.b1/-s1;if(q<f){f=q;side=2}}
      if(h.b2+s2<0&&s2<0){const q=h.b2/-s2;if(q<f){f=q;side=0}}
      f=Math.max(0,f)
      h.b1+=f*s1;h.b2+=f*s2
      if(side<0)return true
      const next=across[t+side]
      if(next<0)return false
      // The same point on the edge, in the other triangle's corners.
      const w=[1-h.b1-h.b2,h.b1,h.b2],from=side,to=(side+1)%3,A=same[I[t+from]],C=same[I[t+to]],n=[0,0,0]
      for(let k=0;k<3;k++){const v=same[I[3*next+k]];if(v===A)n[k]=Math.max(0,w[from]);else if(v===C)n[k]=Math.max(0,w[to])}
      const sum=n[0]+n[1]+n[2]||1
      h.tri=next;h.b1=n[1]/sum;h.b2=n[2]/sum
      // What is left of the path turns with the surface.
      const left=1-f,len=Math.hypot(dx,dy,dz)*left
      if(len<1e-7)return true
      const q=3*next,A2=this.pose(I[q]),B2=this.pose(I[q+1]),C2=this.pose(I[q+2])
      const ux=p[B2]-p[A2],uy=p[B2+1]-p[A2+1],uz=p[B2+2]-p[A2+2],vx=p[C2]-p[A2],vy=p[C2+1]-p[A2+1],vz=p[C2+2]-p[A2+2]
      let nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx
      const l=Math.hypot(nx,ny,nz)||1;nx/=l;ny/=l;nz/=l
      const k=dx*nx+dy*ny+dz*nz
      dx-=k*nx;dy-=k*ny;dz-=k*nz
      const m=Math.hypot(dx,dy,dz)
      if(m<1e-9)return true
      dx*=len/m;dy*=len/m;dz*=len/m
      // Step a hair inside, so that rounding cannot send it straight back.
      h.b1=h.b1*.9998+.0000667;h.b2=h.b2*.9998+.0000667
    }
    return true
  }

  // Walk the resting surface. Two lips can be next to one another in space
  // but far apart along the skin. Calls each(vertex, distance, share of pull).
  spread(h,reach,each,allow=null){
    const {index:I,position:R}=this,same=this.weld(),{first,next}=this.ring(),t=3*h.tri,b0=1-h.b1-h.b2,c=[0,1,2].map(d=>b0*R[3*I[t]+d]+h.b1*R[3*I[t+1]+d]+h.b2*R[3*I[t+2]+d])
    const n=this.count,D=this.D??=new Float32Array(n),seen=this.S??=new Uint32Array(n),list=this.L??=new Uint32Array(n),K=this.K??=new Float32Array(1<<17),U=this.U??=new Uint32Array(1<<17),turn=this.turn=(this.turn??0)+1
    const [cx,cy,cz]=c,far=v=>Math.hypot(R[3*v]-cx,R[3*v+1]-cy,R[3*v+2]-cz)
    let found=0,size=0
    const push=(v,d)=>{
      if(size>=K.length)return
      if(seen[v]!==turn){seen[v]=turn;list[found++]=v}
      D[v]=d
      let i=size++
      while(i){const q=i-1>>1;if(K[q]<=d)break;K[i]=K[q];U[i]=U[q];i=q}
      K[i]=d;U[i]=v
    }
    const walk=(rate,within=false)=>{
      while(size){
        const d=K[0],v=U[0],k=K[--size],u=U[size]
        for(let i=0;;){let q=2*i+1;if(q>=size){K[i]=k;U[i]=u;break}if(q+1<size&&K[q+1]<K[q])q++;if(k<=K[q]){K[i]=k;U[i]=u;break}K[i]=K[q];U[i]=U[q];i=q}
        if(d>D[v])continue
        const x=R[3*v],y=R[3*v+1],z=R[3*v+2]
        for(let e=first[v];e<first[v+1];e++){
          const w=next[e],q=d+rate*Math.hypot(x-R[3*w],y-R[3*w+1],z-R[3*w+2])
          if(!within?q<reach&&(seen[w]!==turn||q<D[w]):seen[w]===turn&&q<D[w])push(w,q)
        }
      }
    }
    for(let k=0;k<3;k++){const v=same[I[t+k]];if(seen[v]!==turn)push(v,far(v))}
    walk(1)
    // The tightest neighbour limits the pull. Spread that limit back
    // over the contact patch by the allowed strain per metre of skin.
    // Avoid a step along the rim of a nostril or eyelid: its lining
    // cannot start a grip but it follows the attached surface.
    for(let i=0;i<found;i++){
      const v=list[i],d=Math.min(1,D[v]/reach),fall=(1-d*d)**3
      if(allow){
        const {give,soft}=allow
        const share=soft[v]?Math.min(fall,soft[v]/give):fall
        push(v,share)
      }else D[v]=fall
    }
    if(allow)walk(allow.strain/allow.most,true)
    // Every copy of a place on a texture seam moves with it.
    const {copies,copyOf}=this.twins()
    for(let i=0;i<found;i++){
      const v=list[i],s=far(v),share=D[v]
      if(s>=reach||share<=0)continue
      each(v,s,share)
      for(let e=copies[v];e<copies[v+1];e++)each(copyOf[e],s,share)
    }
    return c
  }

  // Neighbours along edges, between welded places.
  ring(){
    if(this.around)return this.around
    const same=this.weld(),{index:I,count:n}=this,first=new Uint32Array(n+1)
    // Interior edges get the reverse direction from the next triangle.
    // The edge of an open surface needs its other direction explicitly.
    const across=this.links()
    for(let e=0;e<I.length;e++){
      first[same[I[e]]+1]++
      if(across[e]<0)first[same[I[e-e%3+(e+1)%3]]+1]++
    }
    for(let v=0;v<n;v++)first[v+1]+=first[v]
    const at=first.slice(),next=new Uint32Array(first[n])
    for(let e=0;e<I.length;e+=3)for(let k=0;k<3;k++){
      const a=same[I[e+k]],b=same[I[e+(k+1)%3]]
      next[at[a]++]=b
      if(across[e+k]<0)next[at[b]++]=a
    }
    return this.around={first,next}
  }

  twins(){
    if(this.pairs)return this.pairs
    const same=this.weld(),n=this.count,copies=new Uint32Array(n+1)
    for(let v=0;v<n;v++)if(same[v]!==v)copies[same[v]+1]++
    for(let v=0;v<n;v++)copies[v+1]+=copies[v]
    const at=copies.slice(),copyOf=new Uint32Array(copies[n])
    for(let v=0;v<n;v++)if(same[v]!==v)copyOf[at[same[v]]++]=v
    return this.pairs={copies,copyOf}
  }
}
