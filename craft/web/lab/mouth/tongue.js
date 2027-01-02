// The tongue as one bent line from root to tip that carries everything else. Its targets belong to the skull (the ridge behind the upper
// front teeth, the edge of those teeth, the palate), its root to the jaw, so it reaches them wherever the jaw is. Against the palate and
// inside the rows of teeth it gives way point by point, in the vertex shader.

import * as T from 'three'

const K=12,HELD=.42,WALL_SPACE=.0008,clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),smooth=(a,b,x)=>{const t=clamp((x-a)/(b-a));return t*t*(3-2*t)},bump=(s,m,w)=>Math.exp(-(((s-m)/w)**2))

// Distances from the tip along the curved leading edge.  At the side of
// the arch the leading edge is much further back than it is at the centre.
export function blade(position,centre,ends,n=17){
  const [root,tip]=ends,half=(n-1)/2
  let width=0
  for(let k=0;k<position.length;k+=3)if(position[k+2]>(tip+root)/2)width=Math.max(width,Math.abs(position[k]-centre))
  if(!(tip>root&&width>0))throw Error('Missing tongue surface')
  const z=new Float32Array(n).fill(root)
  for(let k=0;k<position.length;k+=3){
    const j=half*(1+(position[k]-centre)/width),i=Math.round(j)
    if(i>=0&&i<n)z[i]=Math.max(z[i],position[k+2])
  }
  for(const d of [1,-1])for(let i=half-1;i>=0;i--){
    const j=half+d*i
    z[j]=Math.max(z[j+d],z[j])
  }
  const front=Float32Array.from(z,(v,i)=>(2*v+z[Math.max(i-1,0)]+z[Math.min(i+1,n-1)])/4)
  // Keep the tip at the end of the axis.
  const bias=tip-front[half]
  return {front:front.map(v=>v+bias),width}
}

export class Tongue{
  constructor(data,jaw){
    const {about}=data,P=about.tongue,[z0,z1]=P.ends,V2=()=>Array.from({length:K},()=>new T.Vector2())
    Object.assign(this,{data,jaw,places:P,axis:about.axis,grid:about.palate,level:{TongueUp:0,TongueTeeth:0,TongueBack:0,TongueFront:0,TongueLow:0}})
    const line=(a,w,h)=>{const h16=new Uint16Array(a.length);for(let i=0;i<a.length;i++)h16[i]=T.DataUtils.toHalfFloat(a[i]);const t=new T.DataTexture(h16,w,h,T.RedFormat,T.HalfFloatType);t.internalFormat='R16F';t.minFilter=t.magFilter=T.LinearFilter;t.unpackAlignment=1;t.needsUpdate=true;return t}
    this.floor=P.edge[0] // heights go to the card relative to the edge of the upper front teeth, so that half floats are fine enough
    this.roofMap=line(data.palate.map(y=>100*(y-this.floor)),this.grid.x[2],this.grid.z[2])
    const rows=about.arrays.wall.shape.length>1?2:1,steps=data.wall.length/rows,turn=264/(steps-1) // the room at the crowns, and at the gums under them
    this.wallMap=line(data.wall.map(r=>100*r),steps,rows)
    // The tongue is made in a closed mouth. When it drops into the
    // lower arch, measure the reach to the inner face of its incisors.
    const middle=(steps-1)*.5
    this.seat=this.axis[1]+(data.wall[Math.floor(middle)]+data.wall[Math.ceil(middle)])*.5-WALL_SPACE
    const {front,width}=blade(data.tongue_position,this.axis[0],P.ends)
    this.rest=V2();this.now=V2();this.half=new Float32Array(K)
    for(let k=0;k<K;k++){ // half the width of its upper part along its length
      const p=data.tongue_position,z=z0+(z1-z0)*k/(K-1);let most=.003
      for(let i=0;i<p.length;i+=3)if(Math.abs(p[i+2]-z)<.0022&&p[i+1]>data.tongue_line[k]-.005)most=Math.max(most,Math.abs(p[i]-this.axis[0]))
      this.half[k]=most
    }
    this.rest.forEach((p,k)=>p.set(data.tongue_line[k],z0+(z1-z0)*k/(K-1)))
    this.now.forEach((p,k)=>p.copy(this.rest[k]))
    const g=this.grid,cell=([a,b,n])=>(b-a)/(n-1) // the maps hold values at points, a picture has them in the middle of its texels
    this.uniforms={tongueFront:{value:front},tongueWidth:{value:width},tongueRest:{value:this.rest},tongueNow:{value:this.now},tongueHalf:{value:this.half},tongueFree:{value:1},tongueEnds:{value:new T.Vector2(z0,z1)},tongueRoof:{value:this.roofMap},tongueWall:{value:this.wallMap},tongueTurn:{value:new T.Vector2(132+turn/2,1/(264+turn))},
      tongueGrid:{value:new T.Vector4(g.x[0]-cell(g.x)/2,g.z[0]-cell(g.z)/2,1/(cell(g.x)*g.x[2]),1/(cell(g.z)*g.z[2]))},tongueFrame:{value:new T.Vector4(...this.axis,P.edge[0],P.low_edge)}}
  }

  // Height of the palate over the midline.
  roof(z){const {z:[a,b,n],x:[,,m]}=this.grid,t=clamp((z-a)/(b-a)*(n-1),0,n-1.001),i=t|0,f=t-i,c=m>>1,p=this.data.palate;return p[i*m+c]*(1-f)+p[(i+1)*m+c]*f}

  step(want,dt){
    const {rest,now,level,jaw,places,axis}=this,e=jaw.turn.elements,M=jaw.move,ease=1-Math.exp(-dt*60)
    for(const n in level)level[n]+=(clamp(want[n]??0)-level[n])*ease
    const {TongueUp:up,TongueTeeth:out,TongueBack:back,TongueFront:front}=level,W=this.W??=now.map(()=>new T.Vector2()),x=axis[0]
    // Into the skull's axes.
    const wide=smooth(4,14,jaw.open)*(1-clamp(up+out+back+front)) // in a wide open mouth its back stays up and closes off the throat, and in front of that it lies a little flatter
    rest.forEach((p,k)=>{const s=k/(K-1),h=p.x+wide*(.0055*bump(s,.20,.20)-.0015*bump(s,.45,.2));W[k].set(e[1]*x+e[4]*h+e[7]*p.y+M.y,e[2]*x+e[5]*h+e[8]*p.y+M.z)})
    // Only the tip stays with the lower teeth. The body hangs from the skull as well and comes down less far than the jaw, so in an open mouth the front
    // of the tongue rises steeply and faces the light. Its border keeps lying against the lower teeth (tongueBend).
    const free=1-clamp(up+out+back+front)
    if(free>0)for(let k=1;k<K;k++){const s=k/(K-1);W[k].x+=HELD*free*bump(s,.68,.34)*(1-smooth(.68,1,s))*Math.max(0,rest[k].x-W[k].x)}
    this.uniforms.tongueFree.value=free
    const s=k=>k/(K-1),at=(q,o=this.o??=new T.Vector2())=>{const t=clamp(q*(K-1),0,K-1.001),i=t|0;return o.copy(W[i]).lerp(W[i+1],t-i)}
    if(front>0){const p=at(.60),lift=Math.max(0,this.roof(p.y)-.0025-p.x);for(let k=1;k<K;k++){const w=front*bump(s(k),.60,.27)*(1-smooth(.60,1,s(k)));W[k].x+=w*lift;W[k].y+=.0025*w}}
    if(back>0){const p=at(.30),lift=Math.max(0,this.roof(p.y)-p.x);for(let k=1;k<K;k++)W[k].x+=back*bump(s(k),.30,.22)*(1-smooth(.30,1,s(k)))*lift}
    const total=up+out
    if(total>0){
      const u=up/Math.max(1,total),o=out/Math.max(1,total),a=at(.95,this.p1??=new T.Vector2()),b=W[K-1]
      const uy=places.ridge[0]-a.x,uz=places.ridge[1]-a.y,oy=places.edge[0]-.0006-b.x,oz=places.edge[1]+.0015-b.y
      for(let k=1;k<K;k++){const w=smooth(.35,.97,s(k)),v=smooth(.25,1,s(k));W[k].x+=u*w*uy+o*v*oy;W[k].y+=u*w*uz+o*v*oz}
    }
    // Never through the palate.
    for(let k=1;k<K;k++)W[k].x=Math.min(W[k].x,this.roof(W[k].y)-.0002)
    // A lower blade is visible in the capture. In jaw space the
    // anterior surface lies behind the lower incisors. Ease into the
    // lower arch over the front half of this actor's palate, keeping
    // the posterior tongue free for the next velar closure.
    const start=axis[1],end=(start+rest[K-1].y)/2
    // In a calibrated view use the *visible* separation above the
    // lower incisors. The tip remains behind the mandibular teeth.
    // Constrain the blade a little farther back, in jaw coordinates.
    const film=want.measured,seen=want.blade
    let rise=0,along=0,guide=0,bite=0
    const tip=rest[K-1],seat=Math.max(this.seat??tip.y,tip.y)
    if(level.TongueLow>0&&film&&Number.isFinite(seen)&&seen>0&&seen<=1){
      const a=film[1],b=film[2],c=film[3],top=places.edge
      rise=-(a*e[3]+b*e[4]+c*e[5])
      along=-(a*e[6]+b*e[7]+c*e[8])
      const row=(e[0]*a+e[1]*b+e[2]*c)*x+(a*M.x+b*M.y+c*M.z)-rise*places.low_edge
      bite=row-along*seat
      const separation=bite-(a*x+b*top[0]+c*top[1])
      if(rise>.5&&separation>0)guide=seen*separation
    }
    for(let k=0;k<K;k++){
      const y=W[k].x-M.y,z=W[k].y-M.z,q=x-M.x,p=now[k],r=rest[k]
      p.set(e[3]*q+e[4]*y+e[5]*z,e[6]*q+e[7]*y+e[8]*z)
      if(level.TongueLow>0&&end>start&&Number.isFinite(places.low_edge)){
        const weight=level.TongueLow*smooth(start,guide>0?rest[K-3].y:end,r.y)
        const s=clamp((r.y-start)/(tip.y-start))
        const reach=seat-tip.y
        let height=places.low_edge+Math.min(0,tip.x-places.low_edge)*s
        if(guide>0){
          const z=r.y+s*reach
          // The two nodes on the blade share a projected tangent.
          // Preserve the rest depth of the free tip at the tooth.
          const h=places.low_edge+(guide-along*(z-seat))/rise
          height=k===K-1?Math.min(r.x,places.low_edge):h
        }else height=Math.min(r.x,height)
        p.x+=weight*(height-p.x)
        p.y+=weight*(r.y+s*reach-p.y)
      }
    }
  }

  static pars=`uniform float tongueFront[17],tongueWidth;uniform vec2 tongueRest[${K}],tongueNow[${K}],tongueEnds;uniform sampler2D tongueRoof,tongueWall;uniform vec2 tongueTurn;uniform float tongueHalf[${K}],tongueFree;uniform vec4 tongueGrid,tongueFrame;
#define TONGUE_LINE(NAME,L) void NAME(float s,out vec2 p,out vec2 d){float t=clamp(s,0.,1.)*${(K-1).toFixed(1)};int i=min(int(t),${K-2});float f=t-float(i);vec2 a=L[i],b=L[i+1],m=.5*(b-L[max(i-1,0)]),n=.5*(L[min(i+2,${K-1})]-a);if(i==0)m=b-a;if(i==${K-2})n=b-a;float g=f*f,h=g*f;p=(2.*h-3.*g+1.)*a+(h-2.*g+f)*m+(3.*g-2.*h)*b+(h-g)*n;d=(6.*g-6.*f)*a+(3.*g-4.*f+1.)*m+(6.*f-6.*g)*b+(3.*g-2.*f)*n;}
TONGUE_LINE(tongueWas,tongueRest)
TONGUE_LINE(tongueIs,tongueNow)
float tongueUnder=0.;
float tongueSoft(float over,float e){return over<-e?0.:over>e?over:(over+e)*(over+e)/(4.*e);}
vec3 tonguePlace(vec3 p){ // in the jaw's axes
  vec2 a,b,da,db;float s=(p.z-tongueEnds.x)/(tongueEnds.y-tongueEnds.x);
  float f_=clamp(8.*(1.+(p.x-tongueFrame.x)/tongueWidth),0.,16.);int j_=min(15,int(f_));
  float edge_=mix(tongueFront[j_],tongueFront[j_+1],f_-float(j_));
  float along=clamp((p.z-tongueEnds.x)/max(.5*(tongueEnds.y-tongueEnds.x),edge_-tongueEnds.x),0.,1.);
  vec2 onAxis,temp; tongueWas(s,onAxis,temp);
  tongueWas(along,a,da);tongueIs(along,b,db);
  b+=onAxis-a;a=onAxis;
  vec3 p0=p;float k_=clamp(s,0.,1.)*${(K-1).toFixed(1)};int i_=min(int(k_),${K-2});
  // A thick muscle: its back goes where the line goes, while its root stays on the floor of the mouth and its border on the lower teeth. When the tip is wanted somewhere, its border comes too.
  float border=smoothstep(.45,1.05,abs(p.x-tongueFrame.x)/mix(tongueHalf[i_],tongueHalf[i_+1],k_-float(i_))),under=max(tongueUnder=smoothstep(.0035,.0105,a.x-p.y),border*(1.-smoothstep(.5,.75,along)));
  float stretch=length(db)/max(length(da),1e-6),thin=inversesqrt(clamp(stretch,.6,2.2));da=normalize(da);db=normalize(db);
  float c=dot(da,db),q=da.x*db.y-da.y*db.x,h=(p.y-a.x)*thin;
  p=vec3(tongueFrame.x+(p.x-tongueFrame.x),b.x+c*h,b.y+q*h);
  p=mix(p,p0,under);
  vec3 w=mouthTurn*p+mouthMove;
  for(int k=0;k<2;k++){ // inside the lower teeth in the jaw's axes, inside the upper ones in the skull's
    vec3 r=k==0?p:w;vec2 o=r.xz-tongueFrame.xy;float far=length(o);
    float past=k==0?tongueFrame.w-r.y:r.y-tongueFrame.z,wall=.01*texture(tongueWall,vec2((degrees(atan(o.x,o.y))+tongueTurn.x)*tongueTurn.y,.25+.5*smoothstep(.003,.007,past))).r-${WALL_SPACE},on=k==0?(1.-smoothstep(-.0008,.0012,r.y-tongueFrame.w)):smoothstep(-.0008,.0012,r.y-tongueFrame.z);
    float in_=on*tongueSoft(far-wall,.0008);if(far>.004&&o.y>-.02)r.xz-=o/far*in_;
    if(k==0){p=r;w=mouthTurn*p+mouthMove;}else w=r;
  }
  float roof=tongueFrame.z+.01*texture(tongueRoof,(w.xz-tongueGrid.xy)*tongueGrid.zw).r-.0003;
  w.y-=tongueSoft(w.y-roof,.0006);
  return transpose(mouthTurn)*(w-mouthMove);
}

// Turn the normal by the whole deformation, including the lateral
// curvature, and the contacts with teeth and palate. Rotating it only by
// the central line puts a stationary bright stripe across a moving tip.
void tongueBend(inout vec3 p,inout vec3 n,out vec3 skull){
  vec3 direction=abs(n.x)<.8?vec3(1.,0.,0.):vec3(0.,1.,0.);
  float ds=(tongueEnds.y-tongueEnds.x)/256.;
  vec3 u=normalize(cross(n,direction)),v=cross(n,u);
  vec3 a=tonguePlace(p+ds*u)-tonguePlace(p-ds*u);
  vec3 b=tonguePlace(p+ds*v)-tonguePlace(p-ds*v);
  vec3 bent=cross(a,b);
  if(dot(bent,bent)>1e-18)n=normalize(bent);
  p=tonguePlace(p);
  skull=mouthTurn*p+mouthMove;
}`
  dispose(){this.roofMap.dispose();this.wallMap.dispose()}
}
