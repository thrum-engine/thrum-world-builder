// Lays the loose single hairs over a head of hair that is there already: where the packed hair ends is read from its locks, wherever they lie today, and each hair leaves that surface at a
// flat angle, runs along it at the height it was given and comes back to it or ends in the air. Plain numbers, no page: node runs it as well.
// Everything is in millimetres in the space of the head, y up and z forward, from the middle of the skull.

const CELL=3,EMPTY=1e9

// A row of numbers that looks like chance and is the same every time.
export const dice=seed=>()=>{seed=seed+0x6d2b79f5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296}
export const bell=r=>Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r())
const smooth=(a,b,x)=>{const t=Math.max(0,Math.min(1,(x-a)/(b-a)));return t*t*(3-2*t)}

// Squared distance to the nearest marked cell along one line (Felzenszwalb and Huttenlocher).
function nearest(f,n,at,step,v,z,q){
  let k=0;v[0]=0;z[0]=-EMPTY;z[1]=EMPTY
  for(let i=0;i<n;i++)q[i]=f[at+i*step]
  for(let i=1;i<n;i++){
    let s=((q[i]+i*i)-(q[v[k]]+v[k]*v[k]))/(2*i-2*v[k])
    while(s<=z[k]){k--;s=((q[i]+i*i)-(q[v[k]]+v[k]*v[k]))/(2*i-2*v[k])}
    k++;v[k]=i;z[k]=s;z[k+1]=EMPTY
  }
  k=0
  for(let i=0;i<n;i++){while(z[k+1]<i)k++;const d=i-v[k];f[at+i*step]=d*d+q[v[k]]}
}
function away(mark,[X,Y,Z]){
  const f=new Float32Array(mark.length),n=Math.max(X,Y,Z),v=new Int32Array(n),z=new Float64Array(n+1),q=new Float64Array(n)
  for(let i=0;i<f.length;i++)f[i]=mark[i]?0:1e7
  for(let c=0;c<Z;c++)for(let b=0;b<Y;b++)nearest(f,X,(c*Y+b)*X,1,v,z,q)
  for(let c=0;c<Z;c++)for(let a=0;a<X;a++)nearest(f,Y,c*Y*X+a,X,v,z,q)
  for(let b=0;b<Y;b++)for(let a=0;a<X;a++)nearest(f,Z,b*X+a,X*Y,v,z,q)
  return f
}
// Each cell a quarter, a half and a quarter of itself and its two neighbours, along each of the three axes. Whole rows at a time, for memory is read fastest in order.
function soften(f,[X,Y,Z],times=1){
  const P=X*Y,row=new Float32Array(X),sheet=new Float32Array(P)
  for(let t=0;t<times;t++){
    for(let o=0;o<P*Z;o+=X){let a=f[o],c=a;for(let i=0;i<X-1;i++){const n=f[o+i+1];f[o+i]=.25*a+.5*c+.25*n;a=c;c=n}f[o+X-1]=.25*a+.75*c}
    for(let z=0;z<Z;z++){
      const s=z*P;for(let i=0;i<X;i++)row[i]=f[s+i]
      for(let y=0;y<Y;y++){const o=s+y*X,u=y<Y-1?X:0;for(let i=0;i<X;i++){const c=f[o+i];f[o+i]=.25*row[i]+.5*c+.25*f[o+u+i];row[i]=c}}
    }
    for(let i=0;i<P;i++)sheet[i]=f[i]
    for(let z=0;z<Z;z++){const o=z*P,u=z<Z-1?P:0;for(let i=0;i<P;i++){const c=f[o+i];f[o+i]=.25*sheet[i]+.5*c+.25*f[o+u+i];sheet[i]=c}}
  }
  return f
}

// Where the packed hair ends. place: points of the locks, `points` for each; load: how much hair each point stands for, in metres of single hairs; skin(x,y,z): how far a place lies outside the skin.
export function surface({place,load,points,skin,least=.35}){
  const n=place.length/3,low=[1e9,1e9,1e9],high=[-1e9,-1e9,-1e9]
  for(let i=0;i<3*n;i++){const v=place[i],a=i%3;if(v<low[a])low[a]=v;if(v>high[a])high[a]=v}
  for(let a=0;a<3;a++){low[a]-=36;high[a]+=36}
  const size=low.map((l,a)=>Math.ceil((high[a]-l)/CELL)+1),[X,Y,Z]=size,dense=new Float32Array(X*Y*Z),way=[0,1,2].map(()=>new Float32Array(X*Y*Z))
  for(let i=0;i<n;i++){
    const j=i%points,p=3*(j?i-1:i),q=3*(j<points-1?i+1:i),x=(place[3*i]-low[0])/CELL,y=(place[3*i+1]-low[1])/CELL,z=(place[3*i+2]-low[2])/CELL,a=Math.floor(x),b=Math.floor(y),c=Math.floor(z),f=x-a,g=y-b,h=z-c,w=load[i]*1e3/CELL**3
    if(!(w>0))continue
    const d=[place[q]-place[p],place[q+1]-place[p+1],place[q+2]-place[p+2]],l=Math.hypot(...d)||1
    for(let k=0;k<8;k++){
      const o=((c+(k>>2))*Y+b+(k>>1&1))*X+a+(k&1),m=w*(k&1?f:1-f)*(k&2?g:1-g)*(k&4?h:1-h)
      dense[o]+=m;for(let e=0;e<3;e++)way[e][o]+=m*d[e]/l
    }
  }
  soften(dense,size,1)
  for(const w of way)soften(w,size,3)
  const inside=new Float32Array(X*Y*Z),solid=new Uint8Array(X*Y*Z)
  for(let c=0,o=0;c<Z;c++)for(let b=0;b<Y;b++)for(let a=0;a<X;a++,o++)inside[o]=dense[o]>least||skin&&skin(low[0]+a*CELL,low[1]+b*CELL,low[2]+c*CELL)<0?1:0
  // Single locks that stand off, and gaps between two, do not make a surface.
  soften(inside,size,3)
  for(let o=0;o<inside.length;o++)solid[o]=inside[o]>.5?1:0
  const out=away(solid,size),hollow=solid.map(v=>1-v),deep=away(hollow,size),far=new Float32Array(X*Y*Z)
  for(let o=0;o<far.length;o++)far[o]=CELL*(solid[o]?.5-Math.sqrt(deep[o]):Math.sqrt(out[o])-.5)
  soften(far,size,2)
  const ask=(f,x,y,z)=>{
    const a=Math.max(0,Math.min(X-1.001,(x-low[0])/CELL)),b=Math.max(0,Math.min(Y-1.001,(y-low[1])/CELL)),c=Math.max(0,Math.min(Z-1.001,(z-low[2])/CELL)),i=Math.floor(a),j=Math.floor(b),k=Math.floor(c),u=a-i,v=b-j,w=c-k,o=(k*Y+j)*X+i,p=X*Y
    return ((f[o]*(1-u)+f[o+1]*u)*(1-v)+(f[o+X]*(1-u)+f[o+X+1]*u)*v)*(1-w)+((f[o+p]*(1-u)+f[o+p+1]*u)*(1-v)+(f[o+p+X]*(1-u)+f[o+p+X+1]*u)*v)*w
  }
  return {
    low,high,size,cell:CELL,dense:(x,y,z)=>ask(dense,x,y,z),
    out:(x,y,z)=>ask(far,x,y,z), // millimetres outside the packed hair, below zero in it
    up(x,y,z,o=[0,0,0]){const e=2.5;o[0]=ask(far,x+e,y,z)-ask(far,x-e,y,z);o[1]=ask(far,x,y+e,z)-ask(far,x,y-e,z);o[2]=ask(far,x,y,z+e)-ask(far,x,y,z-e);const l=Math.hypot(...o)||1;o[0]/=l;o[1]/=l;o[2]/=l;return o},
    way(x,y,z,o=[0,0,0]){for(let e=0;e<3;e++)o[e]=ask(way[e],x,y,z);const l=Math.hypot(...o);if(l>1e-6){o[0]/=l;o[1]/=l;o[2]/=l}return l} // which way hair runs there; how sure that is comes back
  }
}

// Which part of the head a place belongs to: how far round it is (0 in front, a quarter turn on her left), and how far down: 0 on top, .5 at the height of the middle, 1 at the lowest ends.
export const chart=(x,y,z,lowest)=>[Math.atan2(x,z)/(2*Math.PI),y>0?Math.atan2(Math.hypot(x,z),y)/Math.PI:.5+.5*Math.min(1,y/Math.min(-1,lowest))]
export function look(table,[round,wide],turn,down){ // a table over that chart, smooth, closed round the head
  const a=((turn%1+1)%1)*round-.5,b=Math.max(0,Math.min(wide-1,down*wide-.5)),i=Math.floor(a),j=Math.min(wide-2,Math.floor(b)),f=a-i,g=b-j,at=(p,q)=>table[((p%round)+round)%round*wide+q]
  return (at(i,j)*(1-f)+at(i+1,j)*f)*(1-g)+(at(i,j+1)*(1-f)+at(i+1,j+1)*f)*g
}

// The hairs. L: the locks as above, with `along` (how far from its root each point lies). said: what the pictures said, see hair_stray.py.
// Back comes for every hair the lock it hangs on, where on it, and its points.
export function grow(L,said,{seed=said.seed??5,share=1,points=24}={}){
  const S=L.surface??surface(L),{place,load,along}=L,J=L.points,n=place.length/3,lowest=S.low[1]+36,round=said.chart
  // Where the hair one sees ends, seen from where the locks do: pictures of the page told.
  const base=(x,y,z)=>said.lift?look(said.lift,round,...chart(x,y,z,lowest)):0
  // How many points of locks share each four millimetres of surface, so that crowded locks get no more than others.
  const cell=new Int32Array(n).fill(-1),many=[],seen=new Map(),N=[0,0,0],V=[0,0,0]
  for(let i=0;i<n;i++){
    const j=i%J;if(!(load[i]>0)||j<2||j>J-2)continue
    const x=place[3*i],y=place[3*i+1],z=place[3*i+2],h=S.out(x,y,z)-base(x,y,z)
    if(h<-6||h>4)continue
    if(along[i]<3)continue
    S.up(x,y,z,N)
    const g=h+base(x,y,z),k=((Math.round((x-g*N[0])/4)+99)*256+Math.round((y-g*N[1])/4)+128)*256+Math.round((z-g*N[2])/4)+128,q=seen.get(k)
    if(q===undefined){seen.set(k,cell[i]=many.length);many.push(1)}else{cell[i]=q;many[q]++}
  }
  const area=many.length*16*.01*1.18 // square centimetres; a square grid laid over a slanting surface finds fewer cells than there is room
  const out={lock:[],at:[],points:[],reach:[],long:[],free:[],down:[],turn:[],id:[]}
  const {reach:tall,density}=said // for each height in `tall`, a table of hairs to the square centimetre
  tall.forEach((H0,c)=>{
    const most=Math.max(...density[c]),tries=most*area*share*n/many.length;if(!(most>0))return
    for(let k=0;k<tries;k++){
      // Each hair throws its own dice, first for a point on any lock. So where the locks lie a little otherwise the next time, a few hairs change and not all of them.
      const id=(c+1)*1e7+k,r=dice(seed*7919+id),i=Math.floor(r()*n)
      if(cell[i]<0||r()*many[cell[i]]>1)continue
      const x=place[3*i],y=place[3*i+1],z=place[3*i+2]
      // Between this height and its neighbours; and long enough to come back without a loop.
      const a=c?Math.sqrt(H0*tall[c-1]):H0*.7,b=c<tall.length-1?Math.sqrt(H0*tall[c+1]):H0*1.25,H=a+(b-a)*r()
      const free=r()<said.free,long=Math.max(said.least_mm,3.4*H+8,Math.min(said.most_mm,H*said.times*Math.exp((said.apart??.3)*bell(r))))*(free?.8:1),peak=free?1:.35+.3*r()
      // Counted is a hair where it stands off most, and that may be centimetres from where it leaves the others.
      if(S.way(x,y,z,V)<1e-4)continue
      const on=.9*peak*long-4,q0=[x+on*V[0],y+on*V[1],z+on*V[2]],off=S.out(...q0)-base(...q0)
      S.up(...q0,N)
      const [turn,down]=chart(q0[0]-off*N[0],q0[1]-off*N[1],q0[2]-off*N[2],lowest)
      if(r()*most>look(density[c],round,turn,down))continue
      const how={base:base(x,y,z),long,free,peak,wild:Array.isArray(said.wild)?said.wild[down<.545?0:down<.765?1:2]:said.wild,N,V},own=r()*4294967296|0
      // As high as it was meant to: how far the others and its own stiffness hold it back is known once it has flown.
      let p=null
      for(let k=0,ask=H;k<4;k++){
        const q=fly(S,[x,y,z],{...how,H:ask,r:dice(own)});if(!q)break
        p=q;const lack=H-q.top;if(Math.abs(lack)<.12*H+.3)break
        ask=Math.max(.3*H,Math.min(3*H+6,ask+lack))
      }
      if(!p)continue
      const q=hang(L,i,p,points)
      if(!q)continue
      out.lock.push(q.lock);out.at.push(q.at);out.points.push(q.points);out.reach.push(H);out.long.push(q.long);out.free.push(free);out.down.push(down);out.turn.push(turn);out.id.push(id)
    }
  })
  // In no order, so that the first half of them is half of them everywhere.
  const count=out.lock.length,order=[...Array(count).keys()],r=dice(seed)
  for(let i=count-1;i>0;i--){const j=Math.floor(r()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
  for(const k of Object.keys(out))out[k]=order.map(i=>out[k][i])
  return {...out,count,area,surface:S}
}

// One hair: a point that travels with the hair around it, held at a height that rises and falls, and cannot turn sharply.
function fly(S,[x,y,z],{H,base,long,free,peak,wild,r,N,V}){
  const step=1.5,m=Math.max(10,Math.round((long+10)/step)),P=[],deep=2.5+1.5*r(),turn=wild*(.5+.8*r())*(r()<.5?-1:1),l1=38+40*r(),l2=15+14*r(),f1=6.283*r(),f2=6.283*r(),lean=.5*wild*bell(r),soft=9+6*r()
  let d=null,top=-9
  S.up(x,y,z,N);const h0=S.out(x,y,z)-base
  x-=(h0+deep)*N[0];y-=(h0+deep)*N[1];z-=(h0+deep)*N[2]
  for(let k=0;k<=m;k++){
    P.push(x,y,z)
    const t=k/m,s=k*step
    // How high it wants to be: up at a flat angle, along, and down again; or up and out to the tip.
    const want=-deep+(H+deep)*(free?Math.sin(1.5708*Math.min(1,t*1.05))**1.25:Math.sin(Math.PI*(t<peak?.5*t/peak:.5+.5*(t-peak)/(1-peak)))**1.5)
    const h=S.out(x,y,z)-base,q0=.7*Math.max(0,h)+Math.max(0,base);S.up(x,y,z,N);if(h>top)top=h
    const sure=S.way(x-q0*N[0],y-q0*N[1],z-q0*N[2],V)
    if(!d){if(sure<1e-4)return null;d=[V[0],V[1],V[2]]}
    const ends=smooth(.02,.0005,sure) // past the last ends it goes on as it went, and falls a little
    for(let a=0;a<3;a++)V[a]+=(d[a]-V[a])*ends;V[1]-=.25*ends
    // Turned a little to one side and back, round the way out.
    const a=lean+turn*(.62*Math.sin(6.283*s/l1+f1)+.38*Math.sin(6.283*s/l2+f2)),c=Math.cos(a),q=Math.sin(a),dn=V[0]*N[0]+V[1]*N[1]+V[2]*N[2]
    const tx=V[0]-dn*N[0],ty=V[1]-dn*N[1],tz=V[2]-dn*N[2],bx=N[1]*tz-N[2]*ty,by=N[2]*tx-N[0]*tz,bz=N[0]*ty-N[1]*tx,climb=Math.max(-.85,Math.min(.85,(want-h)/(7+.35*H)))*(1-.7*ends)
    let wx=tx*c+bx*q+N[0]*climb,wy=ty*c+by*q+N[1]*climb,wz=tz*c+bz*q+N[2]*climb;const l=Math.hypot(wx,wy,wz)||1,g=Math.min(1,step/soft)
    d[0]+=(wx/l-d[0])*g;d[1]+=(wy/l-d[1])*g;d[2]+=(wz/l-d[2])*g;const e=Math.hypot(...d)||1;d[0]/=e;d[1]/=e;d[2]/=e
    x+=step*d[0];y+=step*d[1];z+=step*d[2]
  }
  P.top=top
  return P
}

// Hung on a lock that runs beside it, and its points at even steps.
function hang(L,i,P,points){
  const {place,along}=L,J=L.points,m=P.length/3,c=Math.floor(i/J),j=i%J,step=1.5
  const out=new Float32Array(3*points),at=new Float32Array(points),long=(m-1)*step,from=along[i],whole=along[c*J+J-1]
  for(let k=0;k<points;k++){
    const f=k/(points-1)*(m-1),a=Math.min(m-2,Math.floor(f)),t=f-a
    for(let e=0;e<3;e++)out[3*k+e]=P[3*a+e]*(1-t)+P[3*a+3+e]*t
    at[k]=Math.min(1,(from+f*step)/whole)
  }
  return {lock:c,at,points:out,long}
}

// All of it in one go, from what the page knows of its locks to the two tables its shaders read. Plain numbers in, plain numbers out, so that a worker can do it (stray_worker.js).
// J: P and S, where every point of every lock is and its side, four numbers each, `wide` of them to a row; whole and own, how long each lock is in metres and how many hairs it has against the usual;
// points and count, of a lock and of locks; head, from the world into the head's axes; middle, of the skull there; field, how far places lie outside the skin; said; share; make, points a hair, rows of the
// tables, and how many points of a lock before and after tell which way it runs.
const spot=(J,c,k)=>4*((Math.floor(c/2048)*J.points+k)+(c%2048)*J.wide)
const half=h=>{const e=h>>10&31,m=h&1023;return (h&32768?-1:1)*(e?2**(e-15)*(1+m/1024):2**-14*m/1024)}
export function locks(J){
  const {P,whole,own,points:K,count:n,head:e,middle:m,field:{data,low,span,size:[X,Y,Z]}}=J,place=new Float32Array(3*n*K),load=new Float32Array(n*K),along=new Float32Array(n*K),raw=Float32Array.from(data,half)
  for(let c=0;c<n;c++)for(let k=0;k<K;k++){
    const i=spot(J,c,k),x=P[i],y=P[i+1],z=P[i+2],q=c*K+k,t=k/(K-1)
    place[3*q]=1e3*(e[0]*x+e[4]*y+e[8]*z+e[12]-m[0]);place[3*q+1]=1e3*(e[1]*x+e[5]*y+e[9]*z+e[13]-m[1]);place[3*q+2]=1e3*(e[2]*x+e[6]*y+e[10]*z+e[14]-m[2])
    along[q]=1e3*t*whole[c];load[q]=whole[c]/(K-1)*22*own[c]*Math.min(1,Math.sqrt(Math.max(0,.96-t)/.46)) // about 22 hairs grow for each lock
  }
  const skin=(x,y,z)=>{const a=Math.round((.001*x+m[0]-low[0])/span[0]*X-.5),b=Math.round((.001*y+m[1]-low[1])/span[1]*Y-.5),c=Math.round((.001*z+m[2]-low[2])/span[2]*Z-.5);return a<0||b<0||c<0||a>=X||b>=Y||c>=Z?50:1e3*raw[(c*Y+b)*X+a]}
  return {place,load,along,points:K,skin}
}
// How dark a hair of this reach is, drawn from what was measured.
function inkOf({ink:{reach:to,shares,of}},reach,r){
  const i=Math.max(0,to.findIndex(v=>v>=reach)),u=r(),k=shares.findIndex(v=>v>=u),q=of[i],n=shares.length-1
  return k<0?q[n]:k===0?q[0]:q[k-1]+(q[k]-q[k-1])*(u-shares[k-1])/(shares[k]-shares[k-1])
}
export function work(J){
  const L=locks(J),{P,S,said,head:e,middle:m,make:[N,ROWS,REACH]}=J,G=grow(L,said,{points:N,share:J.share}),n=G.count,cols=Math.max(1,Math.ceil(n/ROWS)),K=J.points
  // Each point in the axes of its lock where it hangs, metres; the same axes as in the shader.
  const keep=new Float32Array(4*N*cols*ROWS),book=new Float32Array(4*2*cols*ROWS),points=new Float32Array(3*N*n)
  const toWorld=(p,k)=>{const x=.001*p[3*k]+m[0]-e[12],y=.001*p[3*k+1]+m[1]-e[13],z=.001*p[3*k+2]+m[2]-e[14];return [e[0]*x+e[1]*y+e[2]*z,e[4]*x+e[5]*y+e[6]*z,e[8]*x+e[9]*y+e[10]*z]}
  const get=(a,c,k)=>{const i=spot(J,c,k);return [a[i],a[i+1],a[i+2]]},sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],unit=a=>{const l=Math.hypot(...a)||1;return a.map(v=>v/l)},cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
  const mix=(a,b,f)=>a.map((v,q)=>v+(b[q]-v)*f),lies=(c,k)=>sub(get(P,c,Math.min(k+REACH+1,K-1)),get(P,c,Math.max(k-REACH-1,0)))
  for(let h=0;h<n;h++){
    const r=dice(11+G.id[h]),c=G.lock[h],at=G.at[h],p=G.points[h],x0=at[0]*(K-1),dx=G.long[h]/Math.max(1,L.along[c*K+K-1])*(K-1)/(N-1);let was=null
    points.set(p,3*N*h)
    for(let k=0;k<N;k++){
      const x=Math.min(x0+dx*k,K-1-.001),i=Math.floor(x),a=get(P,c,i),b=get(P,c,i+1),f=x-i,way=unit(mix(lies(c,i),lies(c,i+1),f)),s=mix(get(S,c,i),get(S,c,i+1),f),d=dot(s,way),side=unit(s.map((v,q)=>v-way[q]*d)),up=cross(way,side)
      const w=toWorld(p,k),o=w.map((v,q)=>v-a[q]-(b[q]-a[q])*f),q=4*(Math.floor(h/ROWS)*N+k+(h%ROWS)*N*cols)
      keep[q]=dot(o,way);keep[q+1]=dot(o,side);keep[q+2]=dot(o,up);keep[q+3]=was?Math.hypot(...sub(w,was)):0;was=w
    }
    const q=4*(2*Math.floor(h/ROWS)+(h%ROWS)*2*cols),dark=inkOf(said,G.reach[h],r)*look(said.dark,said.chart,G.turn[h],G.down[h])
    book.set([c,x0,dx,dark,.001*G.long[h],G.free[h]?1:0,Math.exp(.12*bell(r)),.45+.35*r()],q)
  }
  return {count:n,cols,keep,book,points,area:G.area}
}
