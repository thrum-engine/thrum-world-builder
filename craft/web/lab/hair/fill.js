// Hair that hangs shares the room it has. Locks laid one by one crowd in some places and leave gaps beside them, and through those one would see the wall. So once the hair
// has come to rest, crowded points spread into the gaps next to them, a little at a time and whole pieces of a lock together, until the room between the body and the outline
// is filled evenly. The outline itself stays: nothing flows out of it, only its notches close.
// place: three numbers a point in millimetres, `points` in a row for each lock from root to tip; load: how much hair a point stands for; free: 0 to 1, how far it may move;
// solid(x,y,z): whether that is inside the body. Gives back how far each point moved.
// deep(x,y,z): how deep inside the measured room of the hair a place lies, millimetres, if there is one; then that is filled instead below the height `below`, and what hangs
// outside comes in, down to the height `floor`, where single hairs go on. Higher up, on the head, hair covers all the skin it grows on, `coat` millimetres deep at the least:
// skin(x,y,z) is the distance from the skin, hairy(x,y,z) how far the skin beneath a place is covered by hair in the pictures. There it moves along the skin only.
// away(x,y,z), in both: where nothing may lie, over an ear that is bare for one, the step that leads out of there, else null.
function out(x,count,points,away,times=3){
  const P=new Float32Array(3*points)
  for(let c=0;c<count;c++)for(let t=0;t<times;t++){
    let any=false;P.fill(0)
    for(let j=1;j<points;j++){const i=3*(c*points+j),v=away(x[i],x[i+1],x[i+2]);if(v){any=true;P[3*j]=v[0];P[3*j+1]=v[1];P[3*j+2]=v[2]}}
    if(!any)break
    // What lies beside it on the same strand goes along, so that no strand gets a corner there.
    for(let r=0;r<(t<times-1?3:0);r++)for(let a=0;a<3;a++){let was=0;for(let j=1;j<points;j++){const now=P[3*j+a],next=j<points-1?P[3*j+3+a]:now,s=.25*(was+next)+.5*now;was=now;P[3*j+a]=Math.abs(s)>Math.abs(now)?s:now}}
    for(let j=1;j<points;j++)for(let a=0;a<3;a++)x[3*(c*points+j)+a]+=P[3*j+a]
  }
}
// How far a height, millimetres from the middle of the head, is below where hair meets the shoulders. A picture may count for less there, by `below`.
export const hangs=y=>{const t=Math.max(0,Math.min(1,(-120-y)/30));return t*t*(3-2*t)}
export function fill({place,count,points,load,free,solid,away=null,deep=null,below=0,floor=-1e9,skin=null,hairy=null,coat=8,cell=3,rounds=24,notch=9,most=1.3,core=1,shell=10}){
  const N=count*points,low=[1e9,1e9,1e9],high=[-1e9,-1e9,-1e9],x=place.slice()
  for(let i=0;i<N;i++)if(free[i]>0)for(let a=0;a<3;a++){const v=x[3*i+a];if(v<low[a])low[a]=v;if(v>high[a])high[a]=v}
  const pad=Math.ceil(notch/cell)+3,size=low.map((v,a)=>Math.ceil((high[a]-v)/cell)+2*pad+2),[A,B,C]=size,S=A*B*C,step=[1,A,A*B],from=low.map(v=>v-pad*cell)
  const rho=new Float32Array(S),spare=new Float32Array(S),room=new Uint8Array(S),open=new Float32Array(S)
  const blur=(f,times)=>{for(let t=0;t<times;t++)for(let a=0;a<3;a++){
    const s=step[a];spare.set(f)
    for(let i=s;i<S-s;i++)f[i]=.25*(spare[i-s]+spare[i+s])+.5*spare[i]
  }}
  const pour=()=>{
    rho.fill(0)
    for(let i=0;i<N;i++){
      const w=load[i];if(!(w>0))continue
      const a=(x[3*i]-from[0])/cell,b=(x[3*i+1]-from[1])/cell,c=(x[3*i+2]-from[2])/cell,p=Math.floor(a),q=Math.floor(b),r=Math.floor(c)
      if(p<0||q<0||r<0||p>A-2||q>B-2||r>C-2)continue
      const u=a-p,v=b-q,m=c-r,o=p+A*(q+B*r)
      rho[o]+=w*(1-u)*(1-v)*(1-m);rho[o+1]+=w*u*(1-v)*(1-m);rho[o+A]+=w*(1-u)*v*(1-m);rho[o+A+1]+=w*u*v*(1-m)
      const h=o+A*B;rho[h]+=w*(1-u)*(1-v)*m;rho[h+1]+=w*u*(1-v)*m;rho[h+A]+=w*(1-u)*v*m;rho[h+A+1]+=w*u*v*m
    }
  }
  pour();blur(rho,2)
  // How thick hair usually is where it hangs.
  const at=i=>{const o=Math.round((x[3*i]-from[0])/cell)+A*(Math.round((x[3*i+1]-from[1])/cell)+B*Math.round((x[3*i+2]-from[2])/cell));return o>=0&&o<S?rho[o]:0}
  const some=[];for(let i=0;i<N;i+=7)if(free[i]>.5&&load[i]>0)some.push(at(i))
  if(some.length<50)return {moved:new Float32Array(3*N),usual:0}
  const usual=some.sort((a,b)=>a-b)[some.length>>1]
  // The room: wherever hair is, with the notches between closed.
  const R=Math.round(notch/cell),grow=(m,want)=>{for(let a=0;a<3;a++){const s=step[a],was=m.slice();for(let k=1;k<=R;k++)for(let i=k*s;i<S-k*s;i++)if(was[i-k*s]===want||was[i+k*s]===want)m[i]=want}}
  for(let i=0;i<S;i++)room[i]=rho[i]>.10*usual?1:0
  grow(room,1);grow(room,0)
  if(deep)for(let c=0,i=0;c<C;c++)for(let b=0;b<B;b++)for(let a=0;a<A;a++,i++)if(from[1]+b*cell<below)room[i]=deep(from[0]+a*cell,from[1]+b*cell,from[2]+c*cell)>-1?1:0
  if(hairy)for(let c=0,i=0;c<C;c++)for(let b=0;b<B;b++)if(from[1]+b*cell>=below)for(let a=0;a<A;a++){
    const x=from[0]+a*cell,y=from[1]+b*cell,z=from[2]+c*cell;i=a+A*(b+B*c)
    if(!room[i]){const h=skin(x,y,z);if(h>1&&h<coat&&hairy(x,y,z)>.5)room[i]=1}else if(skin(x,y,z)<coat&&hairy(x,y,z)<.3)room[i]=0
  }
  for(let c=0,i=0;c<C;c++)for(let b=0;b<B;b++)for(let a=0;a<A;a++,i++)if(room[i]&&solid?.(from[0]+a*cell,from[1]+b*cell,from[2]+c*cell))room[i]=0
  for(let i=0;i<S;i++)open[i]=room[i]
  // Deep inside, where nobody looks, hair may be sparser, `core` of what it is in the outer `shell` millimetres: so it lies where it is seen.
  if(deep&&core<1)for(let c=0,i=0;c<C;c++)for(let b=0;b<B;b++)for(let a=0;a<A;a++,i++)if(room[i]&&from[1]+b*cell<below){const d=deep(from[0]+a*cell,from[1]+b*cell,from[2]+c*cell),t=Math.max(0,Math.min(1,d/shell-.5));open[i]=1-(1-core)*t*t*(3-2*t)}
  blur(open,3)
  const D=new Float32Array(3*N),V=new Float32Array(3*N),read=(f,o,u,v,m)=>((f[o]*(1-u)+f[o+1]*u)*(1-v)+(f[o+A]*(1-u)+f[o+A+1]*u)*v)*(1-m)+((f[o+A*B]*(1-u)+f[o+A*B+1]*u)*(1-v)+(f[o+A*B+A]*(1-u)+f[o+A*B+A+1]*u)*v)*m
  // Whole pieces move, so that no lock gets a kink.
  const soft=(f,times)=>{for(let t=0;t<times;t++)for(let c=0;c<count;c++)for(let a=0;a<3;a++){
    let was=f[3*c*points+a]
    for(let j=0;j<points;j++){const i=3*(c*points+j)+a,now=f[i],next=j<points-1?f[i+3]:now;f[i]=.25*(was+next)+.5*now;was=now}
  }}
  for(let round=0;round<rounds;round++){
    pour()
    for(let i=0;i<S;i++)if(!room[i])rho[i]=0
    blur(rho,3)
    for(let i=0;i<S;i++)rho[i]=open[i]>.04?rho[i]/open[i]:0
    V.fill(0)
    for(let i=0;i<N;i++){
      const w=free[i];if(!(w>0))continue
      const a=(x[3*i]-from[0])/cell,b=(x[3*i+1]-from[1])/cell,c=(x[3*i+2]-from[2])/cell,p=Math.floor(a),q=Math.floor(b),r=Math.floor(c)
      if(p<1||q<1||r<1||p>A-3||q>B-3||r>C-3)continue
      const u=a-p,v=b-q,m=c-r,o=p+A*(q+B*r),here=read(rho,o,u,v,m)+.2*usual,g=k=>(read(rho,o+step[k],u,v,m)-read(rho,o-step[k],u,v,m))/(2*cell)
      let X=0,Y=0,Z=0
      if(open[o]>=.04){X=-2.2*g(0)/here;Y=-2.2*g(1)/here;Z=-2.2*g(2)/here}
      const under=deep&&x[3*i+1]>floor?Math.max(0,Math.min(1,(below+6-x[3*i+1])/25)):0
      if(under>0){
        const e=x[3*i],f=x[3*i+1],h=x[3*i+2],d=deep(e,f,h)
        if(d<1){const p=deep(e+3,f,h)-deep(e-3,f,h),q=deep(e,f+3,h)-deep(e,f-3,h),r=deep(e,f,h+3)-deep(e,f,h-3),l=Math.hypot(p,q,r)||1,k=under*.3*Math.min(6,1-d)/l;X+=p*k;Y+=.3*q*k;Z+=r*k}
      }
      if(hairy&&x[3*i+1]>below-10){
        const e=x[3*i],f=x[3*i+1],h=x[3*i+2],p=skin(e+4,f,h)-skin(e-4,f,h),q=skin(e,f+4,h)-skin(e,f-4,h),r=skin(e,f,h+4)-skin(e,f,h-4),l=p*p+q*q+r*r||1,o=Math.min(1,(x[3*i+1]-below+10)/15)*(X*p+Y*q+Z*r)/l
        X-=o*p;Y-=o*q;Z-=o*r
      }
      const far=Math.hypot(X,Y,Z),k=w*Math.min(1,most/Math.max(1e-6,far))
      V[3*i]=X*k;V[3*i+1]=Y*k;V[3*i+2]=Z*k
    }
    soft(V,5)
    for(let i=0;i<3*N;i++){D[i]+=V[i];x[i]=place[i]+D[i]}
    if(away&&(round%4===3||round===rounds-1)){out(x,count,points,away);for(let i=0;i<3*N;i++)D[i]=x[i]-place[i]}
  }
  return {moved:D,usual,size}
}

// Combed hair lies on a head in layers: what grows nearer the parting or the hairline has come further and lies over what grows below it, all the way down. So at every place
// the hair is as high above the skin as there is hair under it, counted by how far each has come from its root: a lock starts on the skin and rises evenly to the top as new
// hair begins beneath it. How thick all of it is together there stays as it was, evened out over a few centimetres.
// place: as above; along: how far each point is from its root; skin(x,y,z): distance from the skin; bare(x,y,z): 0 to 1, how much of its thickness hair may have there, less at a parting.
export function layer({place,count,points,along,load,on,skin,bare,cell=7,step=8,even=.95,jitter=.8,high:asked=null}){
  const N=count*points,A=34,S=A*A*A,BINS=40,HIGH=38,far=-A*cell/2,rows=new Float32Array(S*BINS),tall=new Float32Array(S*HIGH),total=new Float32Array(S),norm=new Float32Array(3*S)
  const foot=new Float32Array(3*N),out=new Float32Array(3*N),high=new Float32Array(N),mine=new Float32Array(N),D=new Float32Array(3*N)
  const corners=(i,f)=>{
    const a=(foot[3*i]-far)/cell,b=(foot[3*i+1]-far)/cell,c=(foot[3*i+2]-far)/cell,p=Math.floor(a),q=Math.floor(b),r=Math.floor(c)
    if(p<0||q<0||r<0||p>A-2||q>A-2||r>A-2)return false
    const u=a-p,v=b-q,m=c-r,o=p+A*(q+A*r)
    for(let k=0;k<8;k++)f(o+(k&1)+(k&2?A:0)+(k&4?A*A:0),(k&1?u:1-u)*(k&2?v:1-v)*(k&4?m:1-m))
    return true
  }
  for(let i=0;i<N;i++){
    if(!(on[i]>0))continue
    const x=place[3*i],y=place[3*i+1],z=place[3*i+2],h=skin(x,y,z)
    let X=skin(x+4,y,z)-skin(x-4,y,z),Y=skin(x,y+4,z)-skin(x,y-4,z),Z=skin(x,y,z+4)-skin(x,y,z-4);const l=Math.hypot(X,Y,Z)
    if(!(l>1)){const r=Math.hypot(x,y,z);X=x/r;Y=y/r;Z=z/r}else{X/=l;Y/=l;Z/=l}
    high[i]=h;out[3*i]=X;out[3*i+1]=Y;out[3*i+2]=Z;foot[3*i]=x-X*h;foot[3*i+1]=y-Y*h;foot[3*i+2]=z-Z*h
    const t=1-Math.max(0,Math.min(1,(h-24)/9));mine[i]=on[i]*t
    const w=load[i]*mine[i];if(!(w>0))continue
    const b=Math.min(BINS-1.001,Math.max(0,along[i]/step)),j=Math.floor(b),f=b-j,g=Math.min(HIGH-1,Math.max(0,Math.round(h)))
    corners(i,(o,k)=>{rows[o*BINS+j]+=w*k*(1-f);rows[o*BINS+j+1]+=w*k*f;tall[o*HIGH+g]+=w*k;total[o]+=w*k;norm[3*o]+=w*k*X;norm[3*o+1]+=w*k*Y;norm[3*o+2]+=w*k*Z})
  }
  const blur=(f,wide,times)=>{const spare=new Float32Array(f.length);for(let t=0;t<times;t++)for(const s of [1,A,A*A]){spare.set(f);const q=s*wide;for(let i=q;i<f.length-q;i++)f[i]=.25*(spare[i-q]+spare[i+q])+.5*spare[i]}}
  blur(rows,BINS,1);blur(tall,HIGH,1)
  const T_=new Float32Array(S),W_=new Float32Array(S)
  for(let o=0;o<S;o++){
    let sum=0;for(let b=0;b<BINS;b++){const v=rows[o*BINS+b];rows[o*BINS+b]=sum+.5*v;sum+=v}
    total[o]=sum
    let all=0;for(let b=0;b<HIGH;b++)all+=tall[o*HIGH+b]
    if(!(all>0))continue
    let part=0,b=0;for(;b<HIGH-1&&part+tall[o*HIGH+b]<even*all;b++)part+=tall[o*HIGH+b]
    T_[o]=(b-.5+(even*all-part)/Math.max(1e-9,tall[o*HIGH+b]))*all;W_[o]=all
  }
  // Or as thick as is asked for: high(x,y,z,normal,now), a place on the skin, gives millimetres.
  if(asked)for(let o=0;o<S;o++){
    if(!(W_[o]>0))continue
    const l=Math.hypot(norm[3*o],norm[3*o+1],norm[3*o+2]);if(!(l>0))continue
    const n=[norm[3*o]/l,norm[3*o+1]/l,norm[3*o+2]/l],x=far+cell*(o%A),y=far+cell*(Math.floor(o/A)%A),z=far+cell*Math.floor(o/A/A),h=skin(x,y,z);T_[o]=asked(x-n[0]*h,y-n[1]*h,z-n[2]*h,n,T_[o]/W_[o])*W_[o]
  }
  blur(T_,1,3);blur(W_,1,3)
  for(let i=0;i<N;i++){
    if(!(mine[i]>0))continue
    const b=Math.min(BINS-1.001,Math.max(0,along[i]/step)),j=Math.floor(b),f=b-j
    let under=0,all=0,T=0,W=0
    if(!corners(i,(o,k)=>{under+=k*(rows[o*BINS+j]*(1-f)+rows[o*BINS+j+1]*f);all+=k*total[o];T+=k*T_[o];W+=k*W_[o]})||!(all>0)||!(W>0))continue
    const c=Math.floor(i/points),shake=jitter*(((c*7919)%1009)/1009-.5)*Math.min(1,along[i]/15)
    const goal=T/W*bare(place[3*i],place[3*i+1],place[3*i+2])*Math.min(1,under/all)+shake,k=mine[i]*(goal-high[i])
    D[3*i]=out[3*i]*k;D[3*i+1]=out[3*i+1]*k;D[3*i+2]=out[3*i+2]*k
  }
  for(let t=0;t<4;t++)for(let c=0;c<count;c++)for(let a=0;a<3;a++){
    let was=0
    for(let j=1;j<points;j++){const i=3*(c*points+j)+a,now=D[i],next=j<points-1?D[i+3]:now;D[i]=.25*(was+next)+.5*now;was=now}
  }
  return D
}

// Hair lies the way it does in the pictures. What a stroke in a picture tells of a strand in space is a plane that holds it, the one through the stroke and the camera. Two pictures
// from different sides together tell its direction; where only one sees a place, how far the strand comes toward that camera stays as it was. These planes are gathered in a grid,
// so that what lies side by side runs side by side and what lies beneath goes along, and every strand is then drawn through the grid from its root, held near the place where it hung.
// Pictures of the same hair differ in every wave, and the mean of two of them would be straight hair. So each place takes its waves from the picture that faces it, by `sharp`, and
// from those that only graze it no more than that one cannot see, by `graze`.
// place: as above; lines: for each picture its camera {right,up,toward,near,centre,left,top,cell,wide,high,at} and map: three bytes a cell, cosine and sine of twice the angle
// weighted by how sure it is, and the share of hair; middle: middle of the head in metres; reach: millimetres after which a strand comes back to where it hung; trust: how much a
// picture counts at all.
export function follow({place,count,points,load,along,lines,map,middle,rounds=5,reach=60,keep=.05,cell=4,rooted=3,sharp=8,graze=.2,ease=1,firm=.01,under=.5,more=1.5,away=null,only=null,trust=()=>1,below=()=>1}){
  const N=count*points,low=[1e9,1e9,1e9],high=[-1e9,-1e9,-1e9],x=place.slice()
  for(let i=0;i<N;i++)for(let a=0;a<3;a++){const v=x[3*i+a];if(v<low[a])low[a]=v;if(v>high[a])high[a]=v}
  const pad=5,size=low.map((v,a)=>Math.ceil((high[a]-v)/cell)+2*pad+2),[A,B,C]=size,S=A*B*C,step=[1,A,A*B],from=low.map(v=>v-pad*cell),spare=new Float32Array(S)
  const blur=(f,times)=>{for(let t=0;t<times;t++)for(let a=0;a<3;a++){const s=step[a];spare.set(f);for(let i=s;i<S-s;i++)f[i]=.25*(spare[i-s]+spare[i+s])+.5*spare[i]}}
  const views=lines.filter(v=>(!only||only.includes(v.name))&&trust(v.name)>0).map(v=>{
    const c=v.centre.map((q,a)=>1e3*(q-middle[a])),near=v.near/1e3,cam=c.map((q,a)=>q+v.toward[a]/near)
    return {...v,c,near,cam,w:trust(v.name),less:below(v.name),data:map.subarray(v.at,v.at+3*v.wide*v.high),depth:new Float32Array(v.wide*v.high)}
  })
  const long=new Float32Array(N);for(let i=0;i<N;i++)if(i%points<points-1)long[i]=Math.hypot(x[3*i+3]-x[3*i],x[3*i+4]-x[3*i+1],x[3*i+5]-x[3*i+2])
  // Seven numbers of the pictures, the planes' normals squared (six) and their weight, then the strands' own direction and weight; the first seven once more, spread wide.
  const T=new Float32Array(3*N),F=Array.from({length:11},()=>new Float32Array(S)),W=Array.from({length:7},()=>new Float32Array(S)),D=new Float32Array(3*N),seen=new Float32Array(N)
  const cellOf=(X,Y,Z)=>{const a=(X-from[0])/cell,b=(Y-from[1])/cell,c=(Z-from[2])/cell,p=Math.floor(a),q=Math.floor(b),r=Math.floor(c);if(p<0||q<0||r<0||p>A-2||q>B-2||r>C-2)return null;return [p+A*(q+B*r),a-p,b-q,c-r]}
  const put=(f,o,u,v,m,w)=>{f[o]+=w*(1-u)*(1-v)*(1-m);f[o+1]+=w*u*(1-v)*(1-m);f[o+A]+=w*(1-u)*v*(1-m);f[o+A+1]+=w*u*v*(1-m);const h=o+A*B;f[h]+=w*(1-u)*(1-v)*m;f[h+1]+=w*u*(1-v)*m;f[h+A]+=w*(1-u)*v*m;f[h+A+1]+=w*u*v*m}
  const get=(f,o,u,v,m)=>((f[o]*(1-u)+f[o+1]*u)*(1-v)+(f[o+A]*(1-u)+f[o+A+1]*u)*v)*(1-m)+((f[o+A*B]*(1-u)+f[o+A*B+1]*u)*(1-v)+(f[o+A*B+A]*(1-u)+f[o+A*B+A+1]*u)*v)*m
  const report=[]
  for(let round=0;round<rounds;round++){
    for(let c=0;c<count;c++)for(let j=0;j<points;j++){
      const i=c*points+j,a=j>0?i-1:i,b=j<points-1?i+1:i;let X=x[3*b]-x[3*a],Y=x[3*b+1]-x[3*a+1],Z=x[3*b+2]-x[3*a+2];const l=Math.hypot(X,Y,Z)||1
      T[3*i]=X/l;T[3*i+1]=Y/l;T[3*i+2]=Z/l
    }
    for(const f of F)f.fill(0)
    seen.fill(0)
    let miss=0,told=0
    for(const v of views){
      const {right:r,up:u,toward:t,c,near,cam,data,depth,wide,high:tall,left,top}=v
      // The nearest hair at each place of the picture.
      depth.fill(-1e9)
      const spot=i=>{const X=x[3*i]-c[0],Y=x[3*i+1]-c[1],Z=x[3*i+2]-c[2],z=X*t[0]+Y*t[1]+Z*t[2],m=1/(1-near*z);return [((X*r[0]+Y*r[1]+Z*r[2])*m-left)/v.cell,(top-(X*u[0]+Y*u[1]+Z*u[2])*m)/v.cell,z]}
      for(let i=0;i<N;i++){
        if(!(load[i]>0))continue
        const [a,b,z]=spot(i),p=Math.round(a),q=Math.round(b)
        if(p<1||q<1||p>wide-2||q>tall-2)continue
        for(let e=-1;e<2;e++)for(let g=-1;g<2;g++){const o=(q+e)*wide+p+g;if(z>depth[o])depth[o]=z}
      }
      for(let i=0;i<N;i++){
        if(!(load[i]>0))continue
        const [a,b,z]=spot(i),p=Math.floor(a),q=Math.floor(b)
        if(p<0||q<0||p>wide-2||q>tall-2)continue
        const back=depth[Math.round(b)*wide+Math.round(a)]-z,sees=Math.exp(-Math.max(0,back-2)/6)
        if(sees<.05)continue
        // How squarely it looks at the place: out from the middle of the head, level below it.
        const X=x[3*i],Y=x[3*i+1],Z=x[3*i+2],h=Math.max(0,Y),l=Math.hypot(X,h,Z)||1,square=(X*t[0]+h*t[1]+Z*t[2])/l
        if(square<-.35)continue
        const f=a-p,g=b-q,o=3*(q*wide+p),n=o+3*wide,k=(e)=>((data[o+e]*(1-f)+data[o+3+e]*f)*(1-g)+(data[n+e]*(1-f)+data[n+3+e]*f)*g)/127
        const C2=k(0),S2=k(1),sure=Math.hypot(C2,S2)
        if(sure<.08)continue
        const turn=.5*Math.atan2(S2,C2),cs=Math.cos(turn),sn=Math.sin(turn),dx=cs*r[0]+sn*u[0],dy=cs*r[1]+sn*u[1],dz=cs*r[2]+sn*u[2]
        let vx=cam[0]-X,vy=cam[1]-Y,vz=cam[2]-Z;const vl=Math.hypot(vx,vy,vz);vx/=vl;vy/=vl;vz/=vl
        let nx=vy*dz-vz*dy,ny=vz*dx-vx*dz,nz=vx*dy-vy*dx;const nl=Math.hypot(nx,ny,nz)||1;nx/=nl;ny/=nl;nz/=nl
        const tx=T[3*i],ty=T[3*i+1],tz=T[3*i+2],off=tx*nx+ty*ny+tz*nz,gl=Math.sqrt(Math.max(0,1-off*off))
        const w=v.w*(1+(v.less-1)*hangs(x[3*i+1]))*load[i]*sees*(Math.max(0,square)**sharp+graze*Math.min(1,Math.max(0,(square+.35)/.35)))*Math.min(1,1.6*sure)*Math.min(1,Math.max(0,(gl-.25)/.35))
        if(!(w>0))continue
        const w3=load[i]*sees*Math.max(0,square)**3;miss+=w3*Math.acos(Math.min(1,gl));told+=w3;seen[i]=Math.max(seen[i],sees*Math.min(1,2*Math.max(0,square))*Math.min(1,1.6*sure))
        const at=cellOf(X,Y,Z);if(!at)continue
        put(F[0],...at,w*nx*nx);put(F[1],...at,w*ny*ny);put(F[2],...at,w*nz*nz);put(F[3],...at,w*nx*ny);put(F[4],...at,w*ny*nz);put(F[5],...at,w*nx*nz);put(F[6],...at,w)
      }
    }
    report.push(+(57.3*miss/told).toFixed(1))
    for(let i=0;i<N;i++){const w=load[i];if(!(w>0))continue;const at=cellOf(x[3*i],x[3*i+1],x[3*i+2]);if(!at)continue;put(F[7],...at,w*T[3*i]);put(F[8],...at,w*T[3*i+1]);put(F[9],...at,w*T[3*i+2]);put(F[10],...at,w)}
    for(const f of F)blur(f,1)
    for(let a=0;a<7;a++){W[a].set(F[a]);blur(W[a],10)}
    let usual=0,cells=0;for(let i=0;i<S;i++)if(F[10][i]>0){usual+=F[10][i];cells++}
    usual/=cells||1
    for(let c=0;c<count;c++){
      // Forward and back through one strand.
      const up=new Float64Array(points),right=[new Float64Array(points),new Float64Array(points),new Float64Array(points)],v=[]
      for(let j=0;j<points-1;j++){
        const i=c*points+j,X=.5*(x[3*i]+x[3*i+3]),Y=.5*(x[3*i+1]+x[3*i+4]),Z=.5*(x[3*i+2]+x[3*i+5]),at=cellOf(X,Y,Z)
        let tx=x[3*i+3]-x[3*i],ty=x[3*i+4]-x[3*i+1],tz=x[3*i+5]-x[3*i+2];const l=Math.hypot(tx,ty,tz)||1;tx/=l;ty/=l;tz/=l
        let ax=tx,ay=ty,az=tz
        if(at){
          const own=get(F[10],...at)+1e-6,fine=get(F[6],...at),wide=get(W[6],...at),s1=(.25+.75*Math.min(1,seen[i]+seen[i+1]))*fine/(fine+.02*own),k1=s1/Math.max(1e-9,fine),k2=under*(1-s1)*wide/(wide+.02*usual)/Math.max(1e-9,wide),wq=[0,1,2,3,4,5].map(a=>get(W[a],...at)),q=wq.map((w,a)=>k1*get(F[a],...at)+k2*w)
          // The direction nearest to that of its neighbours that lies in the planes.
          const o=[7,8,9].map(a=>get(F[a],...at)/own),ol=Math.hypot(...o)||1,r0=o[0]/ol,r1=o[1]/ol,r2=o[2]/ol
          const within=(q,e_)=>{
            const a=q[0]+e_,b=q[1]+e_,e=q[2]+e_,d=q[3],f=q[4],g=q[5],c0=b*e-f*f,c1=g*f-d*e,c2=d*f-g*b,det=a*c0+d*c1+g*c2||1e-12
            const v=[(c0*r0+c1*r1+c2*r2)/det,(c1*r0+(a*e-g*g)*r1+(d*g-a*f)*r2)/det,(c2*r0+(d*g-a*f)*r1+(a*b-d*d)*r2)/det],m=Math.hypot(...v);return m>1e-9?v.map(x=>x/m):null
          }
          let V=within(q,firm)
          if(V){
            // What lies in the grid is the mean of all that goes through there, and so its waves are lower than those one sees: they are raised again about their course.
            const M=more!==1&&wide>1e-9?within(wq.map(w=>w/wide),.05):null
            if(M&&M[0]*V[0]+M[1]*V[1]+M[2]*V[2]>.6){V=V.map((x,a)=>M[a]+more*(x-M[a]));const n=Math.hypot(...V);V=V.map(x=>x/n)}
            const s=(1-keep)*Math.min(1,along[i]/rooted);ax=tx+(V[0]-tx)*s;ay=ty+(V[1]-ty)*s;az=tz+(V[2]-tz)*s;const n=Math.hypot(ax,ay,az)||1;ax/=n;ay/=n;az/=n
          }
        }
        v.push([ax*long[i],ay*long[i],az*long[i]])
      }
      // A strand bends over a few millimetres, not at a corner.
      for(let t=0;t<Math.round((ease/Math.max(1,long[c*points]))**2*2);t++)for(let a=0;a<3;a++){let was=v[0][a];for(let j=0;j<points-1;j++){const now=v[j][a],next=j<points-2?v[j+1][a]:now;v[j][a]=.25*(was+next)+.5*now;was=now}}
      for(let j=1;j<points;j++){
        const i=c*points+j,mu=(long[i-1]/reach)**2,last=j===points-1,b=(last?1:2)+mu-(j>1?up[j-1]:0)
        up[j]=last?0:1/b
        for(let a=0;a<3;a++){
          let y=mu*place[3*i+a]+v[j-1][a]-(last?0:v[j][a])
          y+=j===1?place[3*(i-1)+a]:right[a][j-1]
          right[a][j]=y/b
        }
      }
      for(let a=0;a<3;a++){let q=right[a][points-1];const e=c*points;x[3*(e+points-1)+a]=q;for(let j=points-2;j>0;j--){q=right[a][j]+up[j]*q;x[3*(e+j)+a]=q}}
    }
    if(away)out(x,count,points,away)
  }
  for(let i=0;i<3*N;i++)D[i]=x[i]-place[i]
  return {moved:D,report,size}
}

// Exact distance, in cells, from every cell to the nearest one that is set, and which one that is.
function nearest(set,W,H){
  const n=W*H,far=1e9,g=new Float64Array(n),up=new Int32Array(n),dist=new Float32Array(n),at=new Int32Array(n).fill(-1)
  for(let x=0;x<W;x++){
    let last=-1;for(let y=0;y<H;y++){const o=y*W+x;if(set[o])last=y;g[o]=last<0?far:y-last;up[o]=last}
    last=-1;for(let y=H-1;y>=0;y--){const o=y*W+x;if(set[o])last=y;if(last>=0&&last-y<g[o]){g[o]=last-y;up[o]=last}}
  }
  const v=new Int32Array(W),z=new Float64Array(W+1)
  for(let y=0;y<H;y++){
    const f=x=>{const d=g[y*W+x];return d*d};let k=-1
    for(let x=0;x<W;x++){
      if(g[y*W+x]>=far)continue
      let s=-Infinity
      while(k>=0){s=((f(x)+x*x)-(f(v[k])+v[k]*v[k]))/(2*x-2*v[k]);if(s<=z[k])k--;else break}
      k++;v[k]=x;z[k]=k?s:-Infinity;z[k+1]=Infinity
    }
    if(k<0){for(let x=0;x<W;x++)dist[y*W+x]=far;continue}
    for(let x=0,i=0;x<W;x++){while(i<k&&z[i+1]<x)i++;const o=y*W+x,a=v[i];dist[o]=Math.sqrt((x-a)**2+f(a));at[o]=up[y*W+a]*W+a}
  }
  return {dist,at}
}

// Hair covers in every picture what it covers there, no more and no less. What lies over a place that a picture shows bare moves to the nearest hair in that picture, and hair
// beside a place that lacks it moves over. Seen from one side only two directions are known, so all pictures take turns, by `trust`; what they disagree on comes to rest between.
// `bear`, for each point: how large a share of the pictures may speak against it beyond the usual 8 per cent.
// place, lines, map, middle: as in `follow`; seen(view): how near the body comes to that camera in every cell of the picture, millimetres, for what it hides.
export function match({place,count,points,load,along,lines,map,middle,seen,away=null,trust=()=>1,rounds=10,step=.6,cell=6,thin=.3,rooted=[6,45],most=5,only=null,reach=40,below=()=>1,bear=null}){
  const N=count*points,x=place.slice(),D=new Float32Array(3*N),report=[]
  const views=lines.filter(v=>(!only||only.includes(v.name))&&trust(v.name)>0).map(v=>{
    const W=v.wide,H=v.high,n=W*H,hair=new Uint8Array(n);for(let o=0;o<n;o++)hair[o]=map[v.at+3*o+2]>63?1:0
    return {...v,c:v.centre.map((q,a)=>1e3*(q-middle[a])),near:v.near/1e3,W,H,hair,home:nearest(hair,W,H),body:seen(v),w:trust(v.name),less:below(v.name),spot:new Int32Array(N),rho:new Float32Array(n),front:v.toward[2]>.96}
  }).sort((a,b)=>b.front-a.front)
  const low=[1e9,1e9,1e9],high=[-1e9,-1e9,-1e9];for(let i=0;i<N;i++)for(let a=0;a<3;a++){const q=x[3*i+a];if(q<low[a])low[a]=q;if(q>high[a])high[a]=q}
  const pad=6,size=low.map((q,a)=>Math.ceil((high[a]-q)/cell)+2*pad+2),[A,B,C]=size,S=A*B*C,from=low.map(q=>q-pad*cell),g3=[1,A,A*B],spare=new Float32Array(S)
  const blur3=f=>{for(let a=0;a<3;a++){const s=g3[a];spare.set(f);for(let i=s;i<S-s;i++)f[i]=.25*(spare[i-s]+spare[i+s])+.5*spare[i]}}
  const soft=(f,W,H,times)=>{const t_=new Float32Array(W*H);for(let k=0;k<times;k++){t_.set(f);for(let y=1;y<H-1;y++)for(let X=1;X<W-1;X++){const o=y*W+X;f[o]=.25*t_[o]+.125*(t_[o-1]+t_[o+1]+t_[o-W]+t_[o+W])+.0625*(t_[o-W-1]+t_[o-W+1]+t_[o+W-1]+t_[o+W+1])}}}
  for(let round=0;round<rounds;round++){
    // What is not wanted where it lies: pictures that are content with the place speak for it, and one alone against all others is wrong itself. What is wanted elsewhere: only who lacks something speaks.
    const V=new Float32Array(3*N),Q=new Float32Array(N),P=new Float32Array(3*N),no=new Float32Array(N),all=new Float32Array(N),settled=new Float32Array(N);let lacks=0,over=0,hers=0
    for(const v of views){
      const {W,H,c,near,right:r,up:u,toward:t,hair,home,body,rho,spot}=v,n=W*H,px=new Float32Array(N),py=new Float32Array(N)
      rho.fill(0)
      for(let i=0;i<N;i++){
        spot[i]=-1;if(!(load[i]>0))continue
        const X=x[3*i]-c[0],Y=x[3*i+1]-c[1],Z=x[3*i+2]-c[2],d=X*t[0]+Y*t[1]+Z*t[2],k=1/(1-near*d),a=((X*r[0]+Y*r[1]+Z*r[2])*k-v.left)/v.cell,b=(v.top-(X*u[0]+Y*u[1]+Z*u[2])*k)/v.cell,p=Math.round(a),q=Math.round(b)
        if(p<1||q<1||p>W-2||q>H-2)continue
        const o=q*W+p;if(d<body[o]-10)continue
        spot[i]=o;px[i]=a;py[i]=b
        const e=Math.floor(a),g=Math.floor(b),f=a-e,h=b-g,w=load[i],s=g*W+e;rho[s]+=w*(1-f)*(1-h);rho[s+1]+=w*f*(1-h);rho[s+W]+=w*(1-f)*h;rho[s+W+1]+=w*f*h
      }
      soft(rho,W,H,1)
      const some=[];for(let o=0;o<n;o+=3)if(hair[o]&&rho[o]>0)some.push(rho[o]);some.sort((a,b)=>a-b);const usual=some[some.length>>1]||1
      const full=new Uint8Array(n);let any=0;for(let o=0;o<n;o++)if(hair[o]&&rho[o]>thin*usual){full[o]=1;any++}
      if(!any)continue
      // Who is nearest to what lacks hair is drawn there, and so is what lies behind.
      const next=nearest(full,W,H),gx=new Float32Array(n),gy=new Float32Array(n),gw=new Float32Array(n)
      for(let o=0;o<n;o++){
        if(!hair[o])continue
        hers++;if(full[o])continue
        const d=next.dist[o]*v.cell;lacks+=d>v.cell?1:0;if(d>reach)continue
        const a=next.at[o],ax=a%W,ay=Math.floor(a/W);gx[a]+=o%W-ax;gy[a]+=Math.floor(o/W)-ay;gw[a]+=1
      }
      for(let o=0;o<n;o++)if(gw[o]>0){gx[o]*=2/gw[o];gy[o]*=2/gw[o];gw[o]=1} // to the far end of the gap and not only to its middle
      soft(gx,W,H,6);soft(gy,W,H,6);soft(gw,W,H,6)
      for(let i=0;i<N;i++){
        const o=spot[i];if(o<0)continue
        // What the picture from the front shows lying on her body lies there, whatever the others say.
        const low=hangs(x[3*i+1]);if(v.front&&low>0&&hair[o]&&body[o]>-1e8)settled[i]=low
        const vw=v.w*(1+(v.less-1)*low)*(v.front?1:1-settled[i]);all[i]+=vw
        if(!hair[o]){
          const h=home.at[o],d=home.dist[o];if(d*v.cell>4*reach)continue
          let a=h%W-px[i],b=Math.floor(h/W)-py[i];const l=Math.hypot(a,b)||1,k=vw*v.cell*(l+1)/l;a*=k;b*=-k;over++;no[i]+=vw
          P[3*i]+=a*r[0]+b*u[0];P[3*i+1]+=a*r[1]+b*u[1];P[3*i+2]+=a*r[2]+b*u[2]
        }else if(gw[o]>.02){
          const w=vw*Math.min(1,gw[o]*3),k=w*v.cell/(gw[o]+.12),a=gx[o]*k,b=-gy[o]*k
          V[3*i]+=a*r[0]+b*u[0];V[3*i+1]+=a*r[1]+b*u[1];V[3*i+2]+=a*r[2]+b*u[2];Q[i]+=w
        }
      }
    }
    for(let i=0;i<N;i++){
      if(!(all[i]>0))continue
      const s=no[i]/all[i],t=Math.max(0,Math.min(1,(s-.08-(bear?.[i]??0))/.17)),k=t*t*(3-2*t)/Math.max(1e-6,no[i]),q=Math.min(1,Q[i]*2.5)/Math.max(1e-6,Q[i])*(1-t*t*(3-2*t))
      for(let a=0;a<3;a++)V[3*i+a]=V[3*i+a]*q+P[3*i+a]*k*Math.min(1,2.2*s)
      Q[i]=.12+Math.min(1,Q[i]*2.5)+t
    }
    // Neighbours go together, and whole pieces of a strand.
    const F=[0,1,2,3].map(()=>new Float32Array(S)),where=i=>{const a=(x[3*i]-from[0])/cell,b=(x[3*i+1]-from[1])/cell,c=(x[3*i+2]-from[2])/cell,p=Math.floor(a),q=Math.floor(b),r=Math.floor(c);return p<0||q<0||r<0||p>A-2||q>B-2||r>C-2?null:[p+A*(q+B*r),a-p,b-q,c-r]}
    for(let i=0;i<N;i++){
      if(!(load[i]>0))continue
      const s=where(i);if(!s)continue
      const [o,u,v,m]=s,w=load[i]*(Q[i]+.02),k=w
      for(let e=0;e<8;e++){const l=(e&1?u:1-u)*(e&2?v:1-v)*(e&4?m:1-m),g=o+(e&1)+(e&2?A:0)+(e&4?A*B:0);F[0][g]+=l*k*V[3*i];F[1][g]+=l*k*V[3*i+1];F[2][g]+=l*k*V[3*i+2];F[3][g]+=l*w}
    }
    for(const f of F){blur3(f);blur3(f)}
    for(let i=0;i<N;i++){
      const s=where(i);V[3*i]=V[3*i+1]=V[3*i+2]=0;if(!s||!(load[i]>0))continue
      const [o,u,v,m]=s;let X=0,Y=0,Z=0,W=1e-9;for(let e=0;e<8;e++){const l=(e&1?u:1-u)*(e&2?v:1-v)*(e&4?m:1-m),g=o+(e&1)+(e&2?A:0)+(e&4?A*B:0);X+=l*F[0][g];Y+=l*F[1][g];Z+=l*F[2][g];W+=l*F[3][g]}
      const t=Math.max(0,Math.min(1,(along[i]-rooted[0])/(rooted[1]-rooted[0]))),free=t*t*(3-2*t);X/=W;Y/=W;Z/=W
      const far=Math.hypot(X,Y,Z)*step,k=free*step*Math.min(1,most/Math.max(1e-6,far));V[3*i]=X*k;V[3*i+1]=Y*k;V[3*i+2]=Z*k
    }
    for(let t=0;t<6;t++)for(let c=0;c<count;c++)for(let a=0;a<3;a++){let was=V[3*c*points+a];for(let j=0;j<points;j++){const i=3*(c*points+j)+a,now=V[i],nx=j<points-1?V[i+3]:now;V[i]=.25*(was+nx)+.5*now;was=now}}
    for(let i=0;i<3*N;i++)x[i]+=V[i]
    if(away)out(x,count,points,away)
    report.push([+(100*lacks/hers).toFixed(1),+(100*over/N/views.length).toFixed(1)])
  }
  for(let i=0;i<3*N;i++)D[i]=x[i]-place[i]
  return {moved:D,report}
}

// Shares the room out among the locks, level by level: round the neck first, then from the neck outward. Who hangs beside whom stays beside him, so sheets stay sheets; only how much
// room each has becomes the same everywhere. deep(x,y,z): how deep inside the room of the hair a place lies, millimetres; solid(x,y,z): what is body; back: how far behind the
// middle of the head the axis lies that they hang round; core: how dense hair is deep inside against its outer `shell` millimetres.
export function share({place,count,points,load,deep,solid,back=0,from=-25,full=-70,to=-215,step=8,thick=9,much=.9,core=.5,shell=9,turns=120,rings=36,ring=5,soft=5}){
  const N=count*points,D=new Float32Array(3*N),levels=Math.floor((from-to)/step)+1,round=(x,z)=>Math.atan2(x,-(z-back))/(2*Math.PI)+.5 // 0 and 1 are the face, .5 is behind
  const A=new Float32Array(levels*turns*rings),B=new Float32Array(levels*turns*rings),blur=(f,wide,high,jump,times,wrap)=>{for(let t=0;t<times;t++){const g=f.slice();for(let l=0;l<levels;l++)for(let a=0;a<turns;a++)for(let r=0;r<rings;r++){
    const o=(l*turns+a)*rings+r,q=k=>k<0||k>=(jump===1?rings:jump===rings?turns:levels)?null:0,p=jump===1?r:jump===rings?a:l,m=q(p-1)===null?g[o]:g[o-jump],n=q(p+1)===null?g[o]:g[o+jump];f[o]=.25*(m+n)+.5*g[o]}}}
  for(let l=0;l<levels;l++)for(let a=0;a<turns;a++)for(let r=0;r<rings;r++){
    const y=from-l*step,t=2*Math.PI*((a+.5)/turns-.5),R=(r+.5)*ring,x=R*Math.sin(t),z=back-R*Math.cos(t),d=deep(x,y,z)
    if(d>0&&!solid(x,y,z)){const k=Math.max(0,Math.min(1,d/shell-.5));B[(l*turns+a)*rings+r]=R*Math.min(1,d/3)*(1-(1-core)*k*k*(3-2*k))}
  }
  const spot=i=>{const x=place[3*i],z=place[3*i+2];return [(from-place[3*i+1])/step,round(x,z)*turns-.5,Math.hypot(x,z-back)/ring-.5]}
  for(let i=0;i<N;i++){
    if(!(load[i]>0))continue
    const [l,a,r]=spot(i),L=Math.floor(l),f=l-L,p=Math.max(0,Math.min(turns-1,Math.round(a))),q=Math.max(0,Math.min(rings-1,Math.round(r)))
    if(L>=0&&L<levels)A[(L*turns+p)*rings+q]+=load[i]*(1-f)
    if(L+1>=0&&L+1<levels)A[((L+1)*turns+p)*rings+q]+=load[i]*f
  }
  for(const f of [A,B]){blur(f,0,0,turns*rings,2);blur(f,0,0,rings,1)}
  // Round the neck: the share of the hair before a place is the share of the room before the place it goes to.
  const edge=(turns+1)*levels,sa=new Float64Array(edge),sb=new Float64Array(edge)
  for(let l=0;l<levels;l++){for(const [F,s] of [[A,sa],[B,sb]]){let sum=0;for(let a=0;a<turns;a++){s[l*(turns+1)+a]=sum;for(let r=0;r<rings;r++)sum+=F[(l*turns+a)*rings+r]}s[l*(turns+1)+turns]=sum;if(sum>0)for(let a=0;a<=turns;a++)s[l*(turns+1)+a]/=sum}}
  const seek=(s,at,n,v)=>{let lo=0,hi=n;while(hi-lo>1){const m=lo+hi>>1;if(s[at+m]<=v)lo=m;else hi=m}const a=s[at+lo],b=s[at+hi];return lo+(b>a?(v-a)/(b-a):.5)}
  const goes=(l,a)=>{const o=l*(turns+1),e=a+.5,k=Math.max(0,Math.min(turns-1,Math.floor(e))),v=sa[o+k]+(sa[o+k+1]-sa[o+k])*(e-k);return sb[o+turns]>0&&sa[o+turns]>0?seek(sb,o,turns,Math.max(1e-6,Math.min(1-1e-6,v))):e}
  const wide=new Float32Array(levels*turns);for(let l=0;l<levels;l++)for(let a=0;a<turns;a++)wide[l*turns+a]=goes(l,a)-(a+.5)
  {const g=new Float32Array(wide.length);for(let t=0;t<soft;t++){g.set(wide);for(let l=0;l<levels;l++)for(let a=0;a<turns;a++){const o=l*turns+a;wide[o]=.5*g[o]+.125*(g[a?o-1:o]+g[a<turns-1?o+1:o]+g[l?o-turns:o]+g[l<levels-1?o+turns:o])}}}
  // From the neck outward, the same.
  const C=new Float32Array(levels*turns*rings)
  for(let l=0;l<levels;l++)for(let a=0;a<turns;a++){const to_=a+wide[l*turns+a],p=Math.max(0,Math.min(turns-1,Math.floor(to_))),f=to_-p;for(let r=0;r<rings;r++){const w=A[(l*turns+a)*rings+r];if(!w)continue;C[(l*turns+p)*rings+r]+=w*(1-f);C[(l*turns+Math.min(turns-1,p+1))*rings+r]+=w*f}}
  const B2=B.slice();for(const f of [C,B2]){blur(f,0,0,rings,4);blur(f,0,0,turns*rings,1)}
  const run=F=>{const s=new Float64Array(levels*turns*(rings+1));for(let o=0;o<levels*turns;o++){let sum=0;for(let r=0;r<rings;r++){s[o*(rings+1)+r]=sum;sum+=F[o*rings+r]}s[o*(rings+1)+rings]=sum;if(sum>0)for(let r=0;r<=rings;r++)s[o*(rings+1)+r]/=sum}return s},ca=run(C),cb=run(B2)
  const read=(l,a)=>{const k=Math.max(0,Math.min(turns-1.001,a)),p=Math.floor(k),f=k-p;return wide[l*turns+p]*(1-f)+wide[l*turns+p+1]*f}
  for(let i=0;i<N;i++){
    const y=place[3*i+1];if(y>from||!(load[i]>0))continue
    const [l,a,r]=spot(i),t=Math.max(0,Math.min(1,(from-y)/(from-full))),k=much*t*t*(3-2*t);let X=0,Z=0,W=0
    for(let e=0;e<2;e++){
      const L=Math.floor(l)+e,w=e?l-Math.floor(l):1-l+Math.floor(l);if(L<0||L>=levels||!(w>0))continue
      const b=a+read(L,a),p=Math.max(0,Math.min(turns-1,Math.round(b))),o=(L*turns+p)*(rings+1);if(!(ca[o+rings]>0)||!(cb[o+rings]>0))continue
      const c=Math.max(0,Math.min(rings-1e-3,r+.5)),q=Math.floor(c),v=ca[o+q]+(ca[o+q+1]-ca[o+q])*(c-q),R=ring*seek(cb,o,rings,Math.max(1e-6,Math.min(1-1e-6,v))),turn=2*Math.PI*((b+.5)/turns-.5)
      X+=w*R*Math.sin(turn);Z+=w*(back-R*Math.cos(turn));W+=w
    }
    if(W>0){D[3*i]=k*(X/W-place[3*i]);D[3*i+2]=k*(Z/W-place[3*i+2])}
  }
  for(let t=0;t<8;t++)for(let c=0;c<count;c++)for(let a=0;a<3;a++){let was=D[3*c*points+a];for(let j=0;j<points;j++){const i=3*(c*points+j)+a,now=D[i],next=j<points-1?D[i+3]:now;D[i]=.25*(was+next)+.5*now;was=now}}
  return D
}
