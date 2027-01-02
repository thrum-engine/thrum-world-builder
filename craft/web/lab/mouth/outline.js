// Where this person's lips end, read from the skin study's map of melanin and blood. The map also holds what the light in the photographs did, so
// one threshold on one pixel tears the edge to pieces: on one face the highlight took the red out of the middle of the lower lip. Instead the lips
// are laid out flat, what tells this person's lips from the skin round them is worked out from both pigments together, and one smooth line is laid
// through all columns at once where the change is, near where the shared outline expects it. Above the upper lip the sculpt has a ridge right where
// the red begins, sharper than any map; there the line follows it, which is what draws the cupid's bow.

import * as T from 'three'

const N=33,H=176,DEEP=.022 // columns along the mouth, steps away from the line, and how far those go in metres

export function outline(renderer,uniforms,{map,ring},uv,normal){
  const pos=[],at=[],up=[],flat=new T.BufferGeometry()
  ring.forEach((faces,l)=>{for(const f of faces)for(const v of f){const w=map[4*v+3];pos.push((map[4*v]/w+.5)/N+l-1,2*map[4*v+2]/w/DEEP-1,0);at.push(uv.getX(v),uv.getY(v));up.push(normal.getY(v))}})
  flat.setAttribute('position',new T.Float32BufferAttribute(pos,3));flat.setAttribute('uv',new T.Float32BufferAttribute(at,2));flat.setAttribute('up',new T.Float32BufferAttribute(up,1))
  const paint=new T.ShaderMaterial({side:T.DoubleSide,depthTest:false,depthWrite:false,toneMapped:false,
    uniforms:{colour:{value:false},skinPigment:uniforms.skinPigment,skinShared:uniforms.skinShared,skinFace:uniforms.skinFace},
    vertexShader:'attribute float up;varying vec2 at;varying float rise;void main(){at=uv;rise=up;gl_Position=vec4(position.xy,0.,1.);}',
    fragmentShader:`precision mediump sampler2DArray;uniform bool colour;uniform sampler2DArray skinPigment,skinShared;uniform vec4 skinFace;varying vec2 at;varying float rise;
void main(){vec2 s=dFdx(at),sum=vec2(0.);float lip=0.;vec2 extra=vec2(0.);
  for(int i=0;i<9;i++){vec2 p=at+s*(float(i)-4.)/8.,q=(p-skinFace.xy)/skinFace.z;
    vec4 far_=textureLod(skinPigment,vec3(p,0.),0.);
    sum+=skinFace.w>0.?textureLod(skinPigment,vec3(q,1.),1.5).xy:far_.xy;
    extra+=far_.ba;lip+=texture(skinShared,vec3(p,1.)).g;}
  gl_FragColor=colour?vec4(extra/9.,0.,1.):vec4(sum/9.,lip/9.,.55+.4*rise);}`})
  const scene=new T.Scene(),mesh=new T.Mesh(flat,paint),camera=new T.Camera(),target=new T.WebGLRenderTarget(2*N,H,{type:T.UnsignedByteType,depthBuffer:false}),raw=new Uint8Array(4*2*N*H)
  mesh.frustumCulled=false;scene.add(mesh)
  const keep=renderer.getRenderTarget(),auto=renderer.autoClear,colour=renderer.getClearColor(new T.Color()),alpha=renderer.getClearAlpha()
  renderer.autoClear=true;renderer.setClearColor(0,0);renderer.setRenderTarget(target);renderer.render(scene,camera);renderer.readRenderTargetPixels(target,0,0,2*N,H,raw)
  // Lightness and blue-channel residuals are in the full atlas even
  // when the pigment texture comes from the high-resolution face.
  const more=new Uint8Array(raw.length)
  paint.uniforms.colour.value=true
  renderer.render(scene,camera);renderer.readRenderTargetPixels(target,0,0,2*N,H,more)
  renderer.setRenderTarget(keep);renderer.autoClear=auto;renderer.setClearColor(colour,alpha)
  target.dispose();flat.dispose();paint.dispose()

  const mm=1e3*DEEP/H,step=d=>Math.round(d/mm-.5),edge=new Float32Array(2*N),inside=new Float32Array(4*N),residual=new Float32Array(4*N),beside=new Float32Array(4*N),seen=[]
  for(let l=0;l<2;l++){
    const get=(i,j,k)=>raw[4*((l*N+i)+2*N*j)+k]/255,there=(i,j)=>raw[4*((l*N+i)+2*N*j)+3]>0
    // The shared outline, one for everybody, in the same columns.
    const plan=Array.from({length:N},(_,i)=>{let j=H-1;while(j>step(1)&&!(there(i,j)&&get(i,j,2)>.5))j--;return j})
    for(let turn=0;turn<2;turn++)for(let i=1;i<N-1;i++)plan[i]=(plan[i-1]+2*plan[i]+plan[i+1])/4
    // What tells lip from skin here: the direction between the two that stands out most from how much each of them varies by itself.
    const band=(a,b)=>{const q=[];for(let i=6;i<=26;i++)for(let j=Math.max(0,step(a(plan[i]*mm)));j<Math.min(H,step(b(plan[i]*mm)));j++)if(there(i,j))q.push([get(i,j,0),get(i,j,1)]);return q}
    const mean=q=>[0,1].map(k=>q.reduce((s,p)=>s+p[k],0)/Math.max(1,q.length)),red=band(()=>1,p=>.45*p),skin=band(p=>p+3,p=>p+8),a=mean(red),b=mean(skin),S=[1e-4,0,1e-4]
    for(const [q,m] of [[red,a],[skin,b]])for(const p of q){const x=p[0]-m[0],y=p[1]-m[1];S[0]+=x*x/q.length;S[1]+=x*y/q.length;S[2]+=y*y/q.length}
    const det=S[0]*S[2]-S[1]*S[1],d=[a[0]-b[0],a[1]-b[1]],w=[(S[2]*d[0]-S[1]*d[1])/det,(S[0]*d[1]-S[1]*d[0])/det],size=w[0]*d[0]+w[1]*d[1]
    const share=(i,j)=>(w[0]*(get(i,j,0)-b[0])+w[1]*(get(i,j,1)-b[1]))/size // 1 on the lip, 0 on the skin
    // One line through all columns: how badly each place splits its column in two, how far it lies from the plan, and how much it jumps.
    const from=step(1.5),to=step(18),n=to-from,cost=[],back=[],wide=step(1.6)
    const lean=(i,a,b)=>{let s=0,t=0;for(let j=Math.max(0,a);j<Math.min(H,b);j++)if(there(i,j)){s+=(get(i,j,3)-.55)/.4;t++}return t?s/t:0} // how far a stretch of skin faces up
    for(let i=0;i<N;i++){
      const c=new Float32Array(n),near=1-Math.abs(i-16)/16,trust=size>.5?Math.min(1,near*2.5):0
      let sum=0
      for(let j=from;j<to+step(2);j++)if(there(i,j))sum+=Math.min(1,share(i,j)**2)
      for(let j=from;j<to;j++){
        c[j-from]=trust*sum*mm+((j-plan[i])*mm/3)**2-(l?0:5*Math.max(0,lean(i,j,j+wide)-lean(i,j-wide,j)))
        if(there(i,j)){const s=share(i,j);sum+=Math.min(1,(s-1)**2)-Math.min(1,s*s)}
      }
      if(!i){cost.push(c);continue}
      const best=new Float32Array(n),b_=new Int32Array(n),bend=plan[i]-plan[i-1],prev=cost[i-1]
      for(let j=0;j<n;j++){let m=1e9;for(let k=0;k<n;k++){const v=prev[k]+.55*((j-k-bend)*mm)**2;if(v<m){m=v;b_[j]=k}}best[j]=m+c[j]}
      cost.push(best);back[i]=b_
    }
    let j=0;for(let k=1;k<n;k++)if(cost[N-1][k]<cost[N-1][j])j=k
    const line=new Float32Array(N);for(let i=N-1;i>=0;i--){line[i]=(j+from+.5)*mm;if(i)j=back[i][j]}
    const calm=(f,t)=>{for(let q=0;q<t;q++){const o=f.slice();for(let i=1;i<N-1;i++)f[i]=(o[i-1]+2*o[i]+o[i+1])/4}return f}
    calm(line,l?1:0)
    for(let i=0;i<N;i++){const end=Math.min(1,Math.min(i,N-1-i)/3.5);line[i]*=.12+.88*Math.sin(end*Math.PI/2)} // at the corners lips run out to a point
    edge.set(line.map(x=>x/1e3),l*N)
    // The lip's own colour in each column, clear of the shadow on the line where the lips met in the photograph. Where a lip is too thin for that, its neighbours'.
    const own=[0,1,2,3].map(k=>Array.from({length:N},(_,i)=>{
      const q=[]
      for(let j=step(Math.max(2.4,.35*line[i]));j<step(.75*line[i]);j++){
        if(there(i,j))q.push(k<2?get(i,j,k):more[4*(l*N+i+2*N*j)+k-2]/255)
      }
      return q.length>5?q.reduce((s,v)=>s+v,0)/q.length:NaN
    }))
    for(const [k,f] of own.entries()){
      const known=f.map((v,i)=>i).filter(i=>Number.isFinite(f[i]))
      const fallback=k<2?a[k]:128/255
      for(let i=0;i<N;i++)if(!Number.isFinite(f[i])){
        f[i]=known.length?f[known.reduce((m,j)=>Math.abs(j-i)<Math.abs(m-i)?j:m)]:fallback
      }
      const dst=k<2?inside:residual
      calm(f,4).forEach((v,i)=>{dst[2*(l*N+i)+k%2]=v})
    }
    // And the skin's, a little way off: all along the lip the same few millimetres, evened out so that no freckle counts.
    const off=[0,1].map(k=>Array.from({length:N},(_,i)=>{const q=[];for(let j=step(line[i]+3.5);j<Math.min(H,step(line[i]+7));j++)if(there(i,j))q.push(get(i,j,k));q.sort((x,y)=>x-y);return q.length>5?q[q.length>>1]:NaN}))
    for(const [k,f] of off.entries()){const known=f.map((v,i)=>i).filter(i=>f[i]===f[i]);for(let i=0;i<N;i++)if(f[i]!==f[i])f[i]=known.length?f[known.reduce((m,j)=>Math.abs(j-i)<Math.abs(m-i)?j:m)]:b[k];calm(f,6).forEach((v,i)=>{beside[2*(l*N+i)+k]=v})}
    seen.push({lip:a,skin:b,apart:Math.sqrt(Math.max(0,size)),plan:plan.map(j=>j*mm),line})
  }
  return {edge,inside,beside,residual,seen,raw,width:2*N,height:H,mm}
}
