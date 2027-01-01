// Numbers about the flesh as it stands: volume, stretch, skin folded over itself, lag. Runs in Node as well.

const work=new WeakMap()
export function meshVolume(p,quad){
  let v=0
  for(let q=0;q<quad.length;q+=4)for(const [b,c] of [[1,2],[2,3]]){
    const i=4*quad[q],j=4*quad[q+b],k=4*quad[q+c]
    v+=p[i]*(p[j+1]*p[k+2]-p[j+2]*p[k+1])+p[i+1]*(p[j+2]*p[k]-p[j]*p[k+2])+p[i+2]*(p[j]*p[k+1]-p[j+1]*p[k])
  }
  return v/6
}
const lay=(S,quad)=>{ // both halves of every quad of skin that may move
  const tri=[]
  for(let q=0;q<quad.length;q+=4)for(const [b,c] of [[1,2],[2,3]]){const t=[quad[q],quad[q+b],quad[q+c]];if(t.every(i=>S.flesh[8*i+7]>0))tri.push(...t)}
  return Uint32Array.from(tri)
}
/// Pieces of skin that face the other way from their own corners: folded over, or turned inside out.
export function folded(S,tri){
  const P=S.point,N=S.normal
  let count=0
  for(let t=0;t<tri.length;t+=3){
    const a=4*tri[t],b=4*tri[t+1],c=4*tri[t+2]
    const ux=P[b]-P[a],uy=P[b+1]-P[a+1],uz=P[b+2]-P[a+2],vx=P[c]-P[a],vy=P[c+1]-P[a+1],vz=P[c+2]-P[a+2]
    if((uy*vz-uz*vy)*(N[a]+N[b]+N[c])+(uz*vx-ux*vz)*(N[a+1]+N[b+1]+N[c+1])+(ux*vy-uy*vx)*(N[a+2]+N[b+2]+N[c+2])<=0)count++
  }
  return count
}
export function measure({solver:S,links}){
  const {quad}=links,P=S.point,G=S.goal,E=S.feel,s=[]
  if(!work.has(S))work.set(S,{rest:meshVolume(S.rest,quad),tri:lay(S,quad)})
  const {rest,tri}=work.get(S)
  let lag=0
  for(let i=0;i<S.count;i++){
    if(!(S.flesh[8*i+7]>0))continue
    s.push(E[4*i],E[4*i+1])
    lag=Math.max(lag,Math.hypot(P[4*i]-G[4*i],P[4*i+1]-G[4*i+1],P[4*i+2]-G[4*i+2]))
  }
  s.sort((a,b)=>a-b)
  return {volume:100*(meshVolume(P,quad)/rest-1),slow:100*(meshVolume(G,quad)/rest-1),low:s[Math.floor(.01*s.length)],high:s[Math.floor(.99*s.length)],least:s[0],most:s[s.length-1],inverted:folded(S,tri),pieces:tri.length/3,lag:1000*lag}
}

/// Skin that shows its inner side to somebody looking at the body, in mm² at 4 mm a pixel, the most from any of twelve directions.
/// A crease that closes on itself does not count, however tight; only what can be seen.
export function insideOut(P,quad,mm=4){
  const n=P.length/4,step=mm/1000
  let worst=0,from=null
  for(let v=0;v<12;v++){
    const a=v*Math.PI/6,up=[.05,.5,-.35][v%3],c=Math.cos(up),D=[Math.sin(a)*c,Math.sin(up),Math.cos(a)*c],X=[Math.cos(a),0,-Math.sin(a)],Y=[-Math.sin(a)*Math.sin(up),c,-Math.cos(a)*Math.sin(up)]
    const x=new Float32Array(n),y=new Float32Array(n),z=new Float32Array(n)
    let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9
    for(let i=0;i<n;i++){const p=P[4*i],q=P[4*i+1],r=P[4*i+2];x[i]=(p*X[0]+q*X[1]+r*X[2])/step;y[i]=(p*Y[0]+q*Y[1]+r*Y[2])/step;z[i]=p*D[0]+q*D[1]+r*D[2];x0=Math.min(x0,x[i]);x1=Math.max(x1,x[i]);y0=Math.min(y0,y[i]);y1=Math.max(y1,y[i])}
    const w=Math.ceil(x1-x0)+2,h=Math.ceil(y1-y0)+2,near=new Float32Array(w*h).fill(-1e9),back=new Uint8Array(w*h)
    for(let q=0;q<quad.length;q+=4)for(const [k,l] of [[1,2],[2,3]]){
      const i=quad[q],j=quad[q+k],m=quad[q+l],ax=x[i]-x0,ay=y[i]-y0,bx=x[j]-x0,by=y[j]-y0,cx=x[m]-x0,cy=y[m]-y0,det=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
      if(Math.abs(det)<1e-9)continue
      const u0=Math.max(0,Math.ceil(Math.min(ax,bx,cx))),u1=Math.min(w-1,Math.floor(Math.max(ax,bx,cx))),v0=Math.max(0,Math.ceil(Math.min(ay,by,cy))),v1=Math.min(h-1,Math.floor(Math.max(ay,by,cy)))
      for(let V=v0;V<=v1;V++)for(let U=u0;U<=u1;U++){
        const s=((U-ax)*(cy-ay)-(V-ay)*(cx-ax))/det,t=((bx-ax)*(V-ay)-(by-ay)*(U-ax))/det
        if(s<0||t<0||s+t>1)continue
        const d=z[i]+(z[j]-z[i])*s+(z[m]-z[i])*t,o=V*w+U
        if(d>near[o]){near[o]=d;back[o]=det<0?1:0}
      }
    }
    let seen=0
    for(const b of back)seen+=b
    if(seen>worst){worst=seen;from=v}
  }
  return {area:worst*mm*mm,from}
}
