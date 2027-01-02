// Light inside the mouth. The mouth is a cave with one opening, and the opening is the lips' own edge as it is this frame. What a tooth
// receives is the share of its view that the opening fills, worked out exactly from that outline, plus what the wet pink walls hand on.
// Nothing here is set by hand per character or per expression.

import * as T from 'three'

const BULGE=.85,SLANT=Math.SQRT1_2 // a lip that is drawn over teeth is a little flatter than at rest; and where round lips stand most in the way, 45 degrees up their front
const N=33,M=22,AT=Array.from({length:M/2},(_,i)=>Math.round(i*(N-1)/(M/2-1))) // outline points used for the light, and which of the lips' places they are, from corner to corner
// What is left of the light at every kind of surface, over what the opening lets in by its shape: upper teeth, lower teeth, tongue, lining. Metres in which each colour falls to a
// third, and what the place gets to begin with. Teeth lose nothing. How deep a tooth lies says nothing: in a wide smile the premolars stand in the opening itself and are as light as the front teeth, while someone talks they
// lie behind the lips and are not. What a tooth sees of the opening says both (mouthView, mouthThrough).
const LOSS=[[0,0,0,1],[0,0,0,1],[.08,.08,.08,1],[.07,.07,.07,1]],FRONT=.004 // metres: so far behind the lips' front the front teeth stand anyway
const BROW=.0008 // metres above the biting edge within which the front of a crown still shades what lies behind it
const DEEP=.05 // metres that cheeks go back beside an open mouth
// Lamp occlusion is integrated against the two photographed lips and tooth rows below.
const BACK=[.55,1.6],TOOTH=[.48,.40,.33] // what lies close behind a lip's edge faces lit teeth: the share of the light outside that they have, the millimetres in which that falls to a third, and the colour teeth hand on (all by eye; the colour is close to Ciara's enamel)
const AJAR=.004 // metres between the lips from which on that holds for the lining as well. The line between closed lips is the portrait's (red.js)
const OVER=7 // points of skin across each lip that are followed
const K=17 // places across the rows of teeth where their edges are known

export class Cave{
  constructor(lips){
    this.lips=lips
    // The points of the skin that can: from just inside a lip's edge out over its red, a few for each place across. Where a stretched lip really stands decides how much light a lower tooth gets behind it.
    const {data}=lips,S=lips.face.rest,H=lips.shift,own=(v,l,j)=>{const c=lips.carry[4*v]/255;return Math.abs(c-lips.hold[l][j])<Math.abs(c-lips.hold[1-l][j])} // which lip it belongs to: the lower one follows the jaw
    this.skin=[0,1].map(l=>AT.map(j=>{
      const e=lips.rest[l][j],best=Array(OVER).fill(0)
      data.vertex.forEach((v,i)=>{
        const x=Math.abs(S[4*v]+H[4*v]-e.x),up=(l?-1:1)*(S[4*v+1]+H[4*v+1]-e.y)+.0015,out=S[4*v+2]+H[4*v+2]-e.z
        if(data.ink[4*i]>0||x>.0016||up<0||up>=.0105||out<-.002||out>.012||!own(v,l,j))return
        const k=Math.floor(up/.0105*OVER);if(!best[k]||x<best[k][0])best[k]=[x,v]
      })
      return best.filter(Boolean).map(b=>b[1])
    }))
    this.rolls=null // how round each lip is, column by column: radius, and how far its middle lies past the edge and behind it (red.js)
    this.uniforms={mouthHole:{value:Array.from({length:M},()=>new T.Vector3())},mouthBulge:{value:Array.from({length:M},()=>new T.Vector3())},mouthRoll:{value:new T.Vector4()},mouthUpper:{value:lips.now[0]},mouthLower:{value:lips.now[1]},mouthBounce:{value:new T.Vector3()},mouthFlesh:{value:new T.Vector3()},mouthLamp:{value:.05},mouthBite:{value:Array.from({length:K},()=>new T.Vector4())},mouthSpan:{value:new T.Vector2()},mouthRoom:{value:null},mouthRoomIs:{value:new T.Vector2()},
      mouthEye:{value:new T.Vector3()},mouthSide:{value:new T.Matrix3()},mouthWorld:{value:new T.Matrix4()},mouthOut:{value:new T.Vector3(0,0,1)},mouthLoss:{value:LOSS.map(v=>new T.Vector4(...v))},mouthBack:{value:new T.Vector2(...BACK)},mouthAjar:{value:0},mouthTurn:lips.u.jawTurn,mouthMove:lips.u.jawMove}
    // The biting edges as points in space, from the back on one side to the back on the other.
    const edge=k=>{const e=data[k],n=e.length/2,out=[];for(let i=0;i<n;i++){const a=(i/(n-1)*2-1)*data.about.span;if(Math.abs(a)<86){const r=a*Math.PI/180;out.push(new T.Vector3(data.about.axis[0]+e[2*i+1]*Math.sin(r),e[2*i],data.about.axis[1]+e[2*i+1]*Math.cos(r)))}}return out}
    this.rows=[edge('edge_upper'),edge('edge_lower')]
    // What shades the lower row is the front of the upper one, a millimetre before the line it bites on.
    const P=data.upper_position,[ax,az]=data.about.axis,polar=[];for(let i=0;i<P.length;i+=3)polar.push([Math.atan2(P[i]-ax,P[i+2]-az),P[i+1],Math.hypot(P[i]-ax,P[i+2]-az)])
    for(const e of this.rows[0]){
      const a=Math.atan2(e.x-ax,e.z-az),was=Math.hypot(e.x-ax,e.z-az);let r=was
      for(const [b,y,far] of polar)if(Math.abs(b-a)<.025&&y<e.y+BROW&&far>r&&far<was+.004)r=far
      e.x=ax+r*Math.sin(a);e.z=az+r*Math.cos(a)
    }
    const far=Math.max(...this.rows.flat().map(p=>Math.abs(p.x-data.about.axis[0])))
    this.uniforms.mouthSpan.value.set(data.about.axis[0]-far,(K-1)/(2*far))
    this.lay(0,this.rows[0])
    this.wall=[.53,.29,.25] // wet lining, gums and tongue, and a quarter of teeth, linear light
    this.around=.0030       // square metres of wall behind the lips
    this.deep=DEEP          // with the cheeks, and with the throat that gives nothing back, a wide open mouth is no brighter by its own walls than a small one
    this.flesh=[.030,.004,.003] // what comes through a centimetre of lip and cheek: a little, and red
    this.uniforms.mouthFlesh.value.fromArray(this.flesh)
  }

  // The place around, with its lamp in it, as something wet mirrors it: sharp, and coarser copies for where a pixel covers more of it.
  room(light){
    const from=light?.mirror??null,u=this.uniforms
    u.mouthRoomIs.value.set(from?1:0,light?.mirrorTurn??0)
    if(from===this.from)return
    this.from=from;u.mouthRoom.value?.dispose();u.mouthRoom.value=null
    if(!from)return
    const {data,width,height}=from.image,half=new Uint16Array(data.length)
    for(let i=0;i<data.length;i++)half[i]=T.DataUtils.toHalfFloat(Math.min(6e4,data[i]))
    u.mouthRoom.value=Object.assign(new T.DataTexture(half,width,height,T.RGBAFormat,T.HalfFloatType,T.UVMapping,T.RepeatWrapping,T.ClampToEdgeWrapping,T.LinearFilter,T.LinearMipmapLinearFilter),{generateMipmaps:true,needsUpdate:true})
  }
  dispose(){this.uniforms.mouthRoom.value?.dispose()}

  // Heights and depths of one row's edge at even steps across.
  lay(row,points){
    const b=this.uniforms.mouthBite.value,{x,y}=this.uniforms.mouthSpan.value,n=points.length;let j=0
    for(let k=0;k<K;k++){
      const at=x+k/y
      while(j<n-2&&points[j+1].x<at)j++
      const p=points[j],q=points[j+1],t=Math.min(1,Math.max(0,(at-p.x)/Math.max(1e-6,q.x-p.x))),h=p.y+t*(q.y-p.y),z=p.z+t*(q.z-p.z)
      if(row){b[k].z=h;b[k].w=z}else{b[k].x=h;b[k].y=z}
    }
  }

  // The rim and outer curve of both posed lips obstruct light. At contact the opening follows the seal.
  stand(h,b){
    const {face,jaw,now,gap0}=this.lips,S=face.rest,e=jaw.turn.elements,m=jaw.move,d=this.d??=[0,0,0]
    const strip=this.strip??=Array.from({length:OVER},()=>new T.Vector3())
    for(let i=0;i<M/2;i++){
      const j=AT[i],t=Math.min(1,Math.max(0,(now[0][j].y-now[1][j].y-gap0[j]-.0005)/.0025)),real=t*t*(3-2*t)
      for(let l=0;l<2;l++){
        const p=now[l][j],rim=h[l?M-1-i:i].copy(p),out=b[l?M-1-i:i]
        rim.y+=(l?.5:-.5)*(1-real)*gap0[j]
        const vertices=this.skin[l][i],sign=l?1:-1
        if(!vertices.length){this.round(l,j,out);continue}
        let top=-Infinity,front=-Infinity,edge=0,tip=0,n=0
        for(const v of vertices){
          const k=4*v,w=S[k+3];d.fill(0);face.at(v,d);this.bent?.(v,d)
          const x=S[k]+d[0],y=S[k+1]+d[1],z=S[k+2]+d[2]
          const a=strip[n].set(
            w*(e[0]*x+e[3]*y+e[6]*z+m.x)+(1-w)*x,
            w*(e[1]*x+e[4]*y+e[7]*z+m.y)+(1-w)*y,
            w*(e[2]*x+e[5]*y+e[8]*z+m.z)+(1-w)*z)
          if(sign*a.y>top){top=sign*a.y;edge=n}
          if(a.z>front){front=a.z;tip=n}
          n++
        }
        const start=strip[edge]
        rim.x+=real*(start.x-p.x);rim.y+=real*(start.y-p.y);rim.z+=real*(start.z-p.z)
        // The contour on a rounded lip lies halfway around the bend.
        // Intersect its posed section with the bisector of the front
        // and inner tangent planes. Taking the single furthest sample
        // along the diagonal makes the entire slope flip at a tie.
        out.copy(start)
        let a=start,da=start.z-front
        const step=tip>=edge?1:-1
        for(let k=edge+step;k!==tip+step&&da<0;k+=step){
          const z=strip[k],dz=z.z-front+top-sign*z.y
          if(dz>=0){out.lerpVectors(a,z,-da/(dz-da));break}
          a=z;da=dz
        }
      }
    }
  }
  // When the strip is absent, use the cross section measured from the red of the lip.
  round(l,i,p){
    const e=this.lips.now[l];if(!this.rolls)return p.copy(e[i])
    const r=this.rolls[l*N+i],a=e[Math.max(0,i-1)],c=e[Math.min(N-1,i+1)],s=Math.hypot(c.x-a.x,c.z-a.z)||1,out=BULGE*(SLANT*r.x-r.z),up=BULGE*(r.y-SLANT*r.x)
    return p.set(-(c.z-a.z)/s*out,l?-up:up,(c.x-a.x)/s*out).add(e[i])
  }

  step(stage){
    this.room(stage.light)
    const {lips,uniforms:u}=this,h=u.mouthHole.value,[U,L]=lips.now,n=M/2
    const b=u.mouthBulge.value,mean=[0,0,0,0];this.stand(h,b)
    for(let i=3;i<n-3;i++){const k=1/(n-6),j=M-1-i;mean[0]+=k*(b[i].y-h[i].y);mean[1]+=k*(b[i].z-h[i].z);mean[2]+=k*(h[j].y-b[j].y);mean[3]+=k*(b[j].z-h[j].z)}
    u.mouthRoll.value.fromArray(mean)
    const {jaw}=lips,moved=this.moved??=this.rows[1].map(()=>new T.Vector3());this.rows[1].forEach((p,i)=>moved[i].copy(p).applyMatrix3(jaw.turn).add(jaw.move));this.lay(1,moved)
    const gap=Math.max(0,U[16].y-L[16].y-lips.gap0[16]),wide=U[N-1].x-U[0].x,all=this.around+2*this.deep*gap,throat=this.deep?gap*wide/(all+gap*wide):0,f=Math.min(.6,lips.hole/(all+(this.deep?gap*wide:0)))
    const ajar=Math.min(1,Math.max(0,(lips.open||0)/AJAR));u.mouthAjar.value=ajar*ajar*(3-2*ajar)
    u.mouthBounce.value.fromArray(this.wall.map((q,i)=>{const r=q*(1-throat);return r*f/(1-r*(1-f))+this.flesh[i]}))
  }

  // Jaw and expression are solved before locomotion. Use the finished skull
  // transform and the current eye on every draw, also for a second viewpoint.
  place(stage,head,inverse){
    const u=this.uniforms,m=this.m??=new T.Matrix4(),q=this.q??=new T.Quaternion()
    m.multiplyMatrices(head.matrixWorld,inverse) // resting body -> world, for anything fixed to the skull
    u.mouthWorld.value.copy(m)
    u.mouthLamp.value=Math.tan(Math.min(25,Math.max(1,stage.light?.key?.shadow?.radius??3))*Math.PI/180) // how large the main lamp looks: its edge inside the mouth is as soft as that
    q.setFromRotationMatrix(m)
    u.mouthOut.value.set(0,.1,1).normalize().applyQuaternion(q).transformDirection(stage.camera.matrixWorldInverse)
    // camera -> resting body, for the direction each lamp shines from
    u.mouthSide.value.setFromMatrix4((this.m2??=new T.Matrix4()).makeRotationFromQuaternion(q.invert().multiply((this.q2??=new T.Quaternion()).setFromRotationMatrix(stage.camera.matrixWorld))))
    u.mouthEye.value.setFromMatrixPosition(stage.camera.matrixWorld).applyMatrix4(m.invert())
  }

  // GLSL: how much of the opening a point sees, and whether a straight line leaves through it. MOUTH_GRAZE: how far ahead a lamp must stand before all of it comes in.
  static pars=`uniform vec4 mouthLoss[4];uniform vec2 mouthBack;uniform float mouthAjar;uniform vec4 mouthRoll;uniform vec3 mouthHole[${M}],mouthBulge[${M}],mouthUpper[${N}],mouthLower[${N}],mouthBounce,mouthFlesh,mouthEye,mouthOut;uniform mat3 mouthSide;uniform float mouthLamp;uniform vec4 mouthBite[${K}];uniform vec2 mouthSpan;
// The rows of teeth are walls: the upper one down to its edge, the lower one up to its own. How far a point lies behind each.
vec4 mouthRow(float x,out vec4 by){float t=clamp((x-mouthSpan.x)*mouthSpan.y,0.,${K-2}.999);int i=int(t);by=(mouthBite[i+1]-mouthBite[i])*mouthSpan.y;return mix(mouthBite[i],mouthBite[i+1],t-float(i));}
vec2 mouthBehind(vec3 p){vec4 by,w=mouthRow(p.x,by);return MOUTH_WALLS*smoothstep(-.0004,.0014,w.yw-p.z);}
// The depth of a row is piecewise linear in x. Walk the intervals
// crossed by this ray in order. At a corner, two projections onto the
// frontal plane can jump behind the surface and make the rim invert.
float mouthCut(vec3 p,vec3 d,bool up){
  vec4 by,w=mouthRow(p.x,by);
  vec2 edge=up?w.xy:w.zw;
  float a=0.,fa=p.z-edge.y;
  if(fa>=0.)return d.y;
  float x=(p.x-mouthSpan.x)*mouthSpan.y,dx=d.x*mouthSpan.y;
  int stepX=dx>0.?1:-1;
  int j=dx>0.?max(0,int(floor(x))+1):min(${K-1},int(ceil(x))-1);
  // One final interval can end between knots, or outside the row.
  for(int h=0;h<=${K};h++){
    bool knot=j>=0&&j<${K}&&abs(dx)>1.e-7&&abs(float(j)-x)<abs(dx);
    float b=knot?(float(j)-x)/dx:1.;
    vec4 r=knot?mouthBite[clamp(j,0,${K-1})]:mouthRow(p.x+d.x,by);
    vec2 other=up?r.xy:r.zw;
    float fb=p.z+b*d.z-other.y;
    if(fb>=0.){
      float t=fa/(fa-fb),s=mix(a,b,t);
      float y=(mix(edge.x,other.x,t)-p.y)/max(1.e-7,s);
      return up?min(d.y,y):max(d.y,y);
    }
    if(!knot)break;
    a=b;fa=fb;edge=other;j+=stepX;
  }
  return d.y;
}
vec3 mouthRim(int i,vec3 p,vec2 behind){ // where a corner of the opening is seen, or the teeth's edge in front of it
  vec3 d=mouthHole[i]-p,b=mouthBulge[i]-p;bool up=i<${M/2};float k=up?behind.x:behind.y;
  if(b.z>.0003&&(up?b.y*max(d.z,.0003)<d.y*b.z:b.y*max(d.z,.0003)>d.y*b.z))d=mix(d,b,smoothstep(.0003,.003,b.z)); // the front of the lip, if that is higher in the way than its edge; little by little, for a crown reaches from behind it to beside it
  if(k>.001)d.y=mix(d.y,mouthCut(p,d,up),k);
  return normalize(d);
}
vec3 mouthNear(float mm){return mouthBack.x*vec3(${TOOTH.join()})*exp(-max(0.,mm)/mouthBack.y)*mouthAjar;} // light off the teeth, this many millimetres behind the edge of an open lip
float mouthSeal(float x){int lo=0,hi=${N-1};for(int j=0;j<5;j++){int m=(lo+hi)/2;if(mouthUpper[m].x+mouthLower[m].x<2.*x)lo=m;else hi=m;}float a=.5*(mouthUpper[lo].x+mouthLower[lo].x),b=.5*(mouthUpper[hi].x+mouthLower[hi].x);return mix(mouthUpper[lo].y-mouthLower[lo].y,mouthUpper[hi].y-mouthLower[hi].y,clamp((x-a)/max(b-a,1e-5),0.,1.));}
float mouthSlot(vec3 p,float deep){float g=max(0.,mouthSeal(p.x))*1000.+.3;return g/(g+2.*max(0.,deep-.6));} // light that gets this many millimetres down between two lips this far apart
// Cosine-weighted solid angle of a polygon on the unit sphere. Restrict
// it to the surface's visible hemisphere before integrating. A back-facing
// portion must never subtract light from a visible portion of the opening.
vec3 mouthArc(vec3 a,vec3 b){
  float c=clamp(dot(a,b),-1.,1.),y=abs(c);
  float v=(.8543985+(.4965155+.0145206*y)*y)/(3.4175940+(4.1616724+y)*y);
  return cross(b,a)*(c>0.?v:.5*inversesqrt(max(1.-c*c,1e-7))-v);
}
float mouthView(vec3 p,vec3 n,out vec3 window_){
  vec2 behind=mouthBehind(p);vec3 s=vec3(0.),a=mouthRim(0,p,behind),first=a;
  vec3 start_=a,prev_=a;float da=dot(a,n);bool have_=da>0.;vec3 total_=vec3(0.);
  for(int i=1;i<=${M};i++){
    vec3 b=i<${M}?mouthRim(i,p,behind):first;
    float db=dot(b,n);vec3 arc_=mouthArc(a,b);total_+=arc_;
    if((da>0.)!=(db>0.)){
      vec3 h=abs(db)*a+abs(da)*b;
      h*=inversesqrt(max(1e-24,dot(h,h)));
      if(have_)s+=mouthArc(prev_,h);else start_=h;
      prev_=h;have_=true;
    }
    if(db>0.){s+=da>0.?arc_:mouthArc(prev_,b);prev_=b;}
    a=b;da=db;
  }
  if(have_)s+=mouthArc(prev_,start_);
  // A corner can pass behind the tangent plane while the middle
  // still sees the opening. The closing arc can then be the long
  // way round the horizon. Resolve its winding with the full integral.
  float all_=dot(total_,n),seen_=dot(s,n);
  if(seen_<0.&&all_>0.)s+=n;
  window_=s;
  return clamp(dot(s,n),0.,1.);
}
float mouthView(vec3 p,vec3 n){vec3 window_;return mouthView(p,n,window_);}

float mouthSheet(vec3 q,out vec3 U,out vec3 L){ // depth of the surface between the lips here, and their two edges
  int lo=0,hi=${M/2-1};
  for(int j=0;j<4;j++){int m=(lo+hi)/2;if(mouthHole[m].x+mouthHole[${M-1}-m].x<2.*q.x)lo=m;else hi=m;}
  float a=.5*(mouthHole[lo].x+mouthHole[${M-1}-lo].x),b=.5*(mouthHole[hi].x+mouthHole[${M-1}-hi].x),t=clamp((q.x-a)/max(b-a,1e-5),0.,1.);
  U=mix(mouthHole[lo],mouthHole[hi],t);L=mix(mouthHole[${M-1}-lo],mouthHole[${M-1}-hi],t);
  return mix(L.z,U.z,clamp((q.y-L.y)/max(U.y-L.y,1e-4),0.,1.));
}
// Where a line from inside comes out. Lips and rows of teeth bend back towards the corners, so each crossing is closed in on from both sides.
#define MOUTH_CROSS(DEPTH,FRONT,S) {float a=0.,b=max(0.,FRONT-p.z)/d.z,fa=p.z-DEPTH(p),fb=p.z+b*d.z-DEPTH(p+b*d);S=0.;int was=0;if(fa<0.){if(fb<=0.)S=b;else for(int k=0;k<MOUTH_STEPS;k++){S=(a*fb-b*fa)/(fb-fa);float f=p.z+S*d.z-DEPTH(p+S*d);if(f<0.){a=S;fa=f;if(was<0)fb*=.5;was=-1;}else{b=S;fb=f;if(was>0)fa*=.5;was=1;}}}}
float mouthFront(vec3 q){vec3 U,L;return mouthSheet(q,U,L);}
float mouthTop(vec3 q){vec4 by;return mouthRow(q.x,by).y;}
float mouthLow(vec3 q){vec4 by;return mouthRow(q.x,by).w;}
float mouthThrough(vec3 p,vec3 d,float wide,out vec3 q){
  q=p;if(d.z<.03)return 0.;
  vec3 U,L;float s;MOUTH_CROSS(mouthFront,max(mouthHole[${(M/2-1)/2}].z,mouthHole[${M-1-(M/2-1)/2}].z)+.002,s)
  q=p+s*d;mouthSheet(q,U,L);
  float e=MOUTH_BLUR+wide*s,seen=smoothstep(-e,e,U.y-q.y)*smoothstep(-e,e,q.y-L.y)*smoothstep(-e,e,q.x-mouthHole[0].x)*smoothstep(-e,e,mouthHole[${M/2-1}].x-q.x)*smoothstep(.0,MOUTH_GRAZE,d.z); // lips and cheeks rise in front of what lies in the opening itself
  vec2 over=q.y+d.y/d.z*(vec2(U.z,L.z)+mouthRoll.yw-q.z);seen*=smoothstep(-e,e,U.y+mouthRoll.x-over.x)*smoothstep(-e,e,over.y-L.y+mouthRoll.z); // and past the front of the lips
  vec2 behind=mouthBehind(p);
  if(seen>0.&&behind.x+behind.y>.001){
    vec4 by;
    if(behind.x>.001){float r;MOUTH_CROSS(mouthTop,mouthBite[${(K-1)/2}].y+.002,r)float e2=MOUTH_BLUR+wide*r;seen*=mix(1.,smoothstep(-e2,e2,mouthRow(p.x+r*d.x,by).x-p.y-r*d.y),behind.x);}
    if(behind.y>.001){float r;MOUTH_CROSS(mouthLow,mouthBite[${(K-1)/2}].w+.002,r)float e2=MOUTH_BLUR+wide*r;seen*=mix(1.,smoothstep(-e2,e2,p.y+r*d.y-mouthRow(p.x+r*d.x,by).z),behind.y);}
  }
  return seen;
}
float mouthThrough(vec3 p,vec3 d,float wide){vec3 q;return mouthThrough(p,d,wide,q);}
`
  // What a smooth wet surface mirrors, d in the world and wide its blur in radians.
  static glass=`uniform sampler2D mouthRoom;uniform vec2 mouthRoomIs;
vec3 mouthMirror(vec3 d,float wide){return textureLod(mouthRoom,vec2((atan(d.z,d.x)+mouthRoomIs.y)*.15915494+.5,asin(clamp(d.y,-1.,1.))*.31830989+.5),log2(max(1.,wide*81.5))).rgb;}
`
  // What stands outside, a nose, a hand or the lips themselves, shades the mouth where the lamp's light passes the lips, so the shadow map is asked
  // there and not on the tooth, where the lips' own shadow would come out as a pattern of dots. The lamp that casts shadows is always the first.
  // Three declares this matrix in the vertex shader. Materials which have
  // already installed the soft PCF chunk declare it in the fragment too.
  static shade=source=>`\n#if defined(USE_ENVMAP) && defined(STANDARD) && defined(ENVMAP_TYPE_CUBE_UV)
// Use the vector integral of directions through the clipped opening.
// During speech the tongue can face up while its light enters from
// directly ahead. A full hemisphere gives the usual diffuse integral.
vec3 mouthSky(vec3 moment,float cosine){
  float area=min(1.,length(moment));
  if(cosine<=0.||area<1e-6)return vec3(0.);
  vec3 ray=normalize(moment*mouthSide);
  if(area>=1.-1.e-6)return getIBLIrradiance(ray)*(cosine*RECIPROCAL_PI);
  // A cone of half angle a has projected area pi*sin(a)^2.
  // Use its angular extent to choose the PMREM lobe (width ~ roughness^2).
  float rough=sqrt(sqrt(area));
  vec3 worldRay=inverseTransformDirection(ray,viewMatrix);
  return textureCubeUV(envMap,envMapRotation*worldRay,rough).rgb*(envMapIntensity*cosine);
}
#endif
${/uniform\s+mat4\s+directionalShadowMatrix\s*\[/.test(source)?'#define MOUTH_HAS_SHADOW_MATRIX':''}

#if defined(USE_SHADOWMAP) && NUM_DIR_LIGHT_SHADOWS > 0
#if !defined(MOUTH_HAS_SHADOW_MATRIX) || !defined(SHADOWMAP_TYPE_PCF)
uniform mat4 directionalShadowMatrix[NUM_DIR_LIGHT_SHADOWS];
#endif
uniform mat4 mouthWorld;
float mouthAsk(vec3 q,vec2 off){
  vec4 c=directionalShadowMatrix[0]*(mouthWorld*vec4(q,1.));c.xyz/=c.w;c.xy+=off*directionalLightShadows[0].shadowRadius/directionalLightShadows[0].shadowMapSize;
  if(any(lessThan(c.xyz,vec3(0.)))||any(greaterThan(c.xyz,vec3(1.))))return 1.;
  #if defined(SHADOWMAP_TYPE_PCF)
    return texture(directionalShadowMap[0],vec3(c.xy,c.z+directionalLightShadows[0].shadowBias));
  #else
    return 1.;
  #endif
}
float mouthShade(vec3 q){float s=0.;for(int k=0;k<12;k++){float r=sqrt((float(k)+.5)/12.),a=float(k)*2.39996;s+=mouthAsk(q,r*vec2(cos(a),sin(a)));}return s/12.;}
float mouthLet(){float s=0.;for(int k=0;k<4;k++){int i=8+k*5+k/2;s+=mouthAsk(mix(mouthLower[i],mouthUpper[i],.55),vec2(0.));}return s/4.;} // how much of the opening the lamp reaches
#else
float mouthShade(vec3 q){return 1.;}
float mouthLet(){return 1.;}
#endif
`
  // The turned-in edge of an open lip looks at lit teeth and gum half a millimetre away. Of a wall that faces ahead a place sees the more, the less it faces ahead itself. Added last, for no light from outside reaches there that could be dimmed.
  static rim=own=>`#if NUM_DIR_LIGHTS > 0
if(vLip.w>.003&&mouthAjar>.001){
  float deep_=lipDeep(),sees_=.5-.5*normalize(vMouthNormal).z;
  reflectedLight.indirectDiffuse+=${own}*(getIBLIrradiance(normalize(mouthOut))+directionalLights[0].color*max(0.,dot(directionalLights[0].direction,normalize(mouthOut))))*RECIPROCAL_PI*mouthNear(deep_)*sees_*smoothstep(-2.5,.0,deep_);
}
#endif
`
  // Skin resolves its diffuse light after Three's lamp pass. Blend in
  // the lining once that light is available. Switching the skin model
  // off halfway round the roll produced a dotted seam in side view.
  static lining(shader,finish){
    const sum='vec3 totalDiffuse = reflectedLight'
    if(!shader.includes(sum))throw new Error('Missing diffuse sum for lip lining')
    return shader.replace(sum,`#define MOUTH_AMOUNT smoothstep(.2,.45,lined)*smoothstep(-.2,1.6,mouthIn) // the rim of a lip stands in the light from outside until it turns under
#define MOUTH_SLOT mouthSlot(vMouth,max(-lipAt().z*1000.,12.*(1.-vLip.w))) // the wedge between two lips takes the light quickly, at the corners above all
#define MOUTH_KIND 3
#define MOUTH_SHINE smoothstep(.2,.45,lined) // but what it mirrors, seen edge on, is the inside of the mouth
#define MOUTH_DIM mix(1.,.3,vInk.a*vInk.a) // little light passes the teeth and the lips to the pocket beside them
${Cave.light}
${finish}${sum}`)
  }

  // Goes after three's own lights. amount: how far this surface lies inside the mouth; dim: grooves between teeth.
  static light=`{
  #ifdef MOUTH_SOFT
    #define MOUTH_EDGE(W) pow(vec3(W),vec3(.82,1.,.97)) // red wanders furthest inside a tooth, so a shadow on it has a warm edge
  #else
    #define MOUTH_EDGE(W) (W)
  #endif
  #ifdef MOUTH_SHINE
    float amount=MOUTH_AMOUNT,wetly=MOUTH_SHINE; // light and mirrored light may begin at different places
  #else
    float amount=MOUTH_AMOUNT,wetly=amount;
  #endif
  if(max(amount,wetly)>.004){
    vec3 mp=vMouth,mn=normalize(vMouthNormal),mv=normalize(mp-mouthEye),mr;
    #if defined(USE_CLEARCOAT) && !defined(MOUTH_SMOOTH)
      mr=reflect(mv,normalize(mouthSide*clearcoatNormal)); // the film's own bumps decide what is mirrored where
    #else
      mr=reflect(mv,mn);
    #endif
    #ifdef MOUTH_SOFT
      // The two directions are surface integrals on this crown in
      // jaw space. Keep the thin edge continuous through the turn.
      float mass=vOuter.w+vInner.w;
      vec3 localN=normalize(mix(mn,mouthArch,MOUTH_SOFT));
      vec3 mf=dot(vOuter.xyz,vOuter.xyz)>1.e-6?normalize(vOuter.xyz):localN;
      vec3 insideN=dot(vInner.xyz,vInner.xyz)>1.e-6?normalize(vInner.xyz):mn;
      float insideW=mass>0.?vInner.w/mass:0.;
      float scatter=smoothstep(.35,.65,vTone.x)*clamp(mass,0.,1.);
      if(scatter<1.)mf=normalize(mix(localN,mf,scatter));
      insideW*=scatter;
    #else
      vec3 mf=mn;
    #endif
    vec3 outWindow,inWindow=vec3(0.);
    float outerView=mouthView(mp,mf,outWindow),view=outerView,open=mouthThrough(mp,normalize(mr+vec3(0.,0.,.02)),.045),dim=MOUTH_DIM;
    #ifdef MOUTH_SOFT
      float innerView=insideW>0.?mouthView(mp,insideN,inWindow):0.;
      view=mix(outerView,innerView,insideW);
    #endif
    // The part outside the opening sees the diffuse walls. Wall radiosity
    // already accounts for the area of that opening and the throat.
    float round_=1.-view;
    #ifdef MOUTH_SOFT
      // Fraction of the diffuse hemisphere looking at the adjacent
      // crown. Its projected area cannot replace more than the walls.
      float share=0.;
      if(vAdjacent.w>0. && dot(vAdjacent.xyz,vAdjacent.xyz)>1.e-6){
        vec3 axis_=normalize(vAdjacent.xyz);
        float faces_=mix(max(0.,dot(mf,axis_)),max(0.,dot(insideN,axis_)),insideW);
        share=min(round_,faces_*vAdjacent.w*(2.-vAdjacent.w))*scatter;
      }
      round_-=share;
    #endif
    vec3 back_=(mouthBounce-mouthFlesh)*round_+mouthFlesh*(1.-view); // and what comes through the cheek is there wherever one looks
    float in_=max(0.,max(mouthUpper[${(N-1)/2}].z,mouthLower[${(N-1)/2}].z)-mp.z);
    float far_=max(0.,in_-${FRONT});
    vec3 lamps=vec3(1.),glints=vec3(1.),key=vec3(0.),by=mp;
    #if NUM_DIR_LIGHTS > 0
      vec3 inD=vec3(0.),allD=vec3(1e-6),inS=vec3(0.),allS=vec3(1e-6);
      for(int i=0;i<NUM_DIR_LIGHTS;i++){ // each lamp by itself: one behind the head must not shine through it
        vec3 l=directionalLights[i].direction,c=directionalLights[i].color;
        float w=mouthThrough(mp,mouthSide*l,mouthLamp,by);
        #ifdef MOUTH_SHADES
          if(i==0&&w>0.)w*=mouthShade(by+mouthSide*l*.010); // past the lips: those are worked out above
        #endif
        float d=max(0.,dot(normal,l)),e=d;
        #ifdef MOUTH_SOFT
          float localD=max(0.,dot(normal,l)+.45*MOUTH_SOFT)/pow(1.+.45*MOUTH_SOFT,2.);
          vec3 toward=mouthSide*l;
          float scattered=mix(max(0.,dot(mf,toward)),max(0.,dot(insideN,toward)),insideW);
          e=mix(localD,scattered,scatter);
        #endif
        float h=d>0.?pow(max(0.,dot(normal,normalize(l+geometryViewDir))),40.):0.;
        key+=c*max(0.,dot(l,normalize(mouthOut)))*(i==0?mouthLet():1.); // lamps send light through the opening too, and it goes from wall to wall
        allD+=c*d;inD+=c*e*MOUTH_EDGE(w);allS+=c*h;inS+=c*h*w;
      }
      lamps=min(vec3(3.),inD/allD);glints=inS/allS;
    #endif
    #if MOUTH_KIND < 2
      vec3 deep=vec3(mouthLoss[MOUTH_KIND].w),lampDeep=deep;
      #ifdef MOUTH_FLESH
        vec3 flesh_=mouthLoss[3].w*exp(-far_/mouthLoss[3].xyz);deep=mix(deep,flesh_,MOUTH_FLESH);lampDeep=mix(lampDeep,flesh_,MOUTH_FLESH); // gums and palate go dark like the cheeks
      #endif
    #else
      vec3 deep=mouthLoss[MOUTH_KIND].w*exp(-far_/mouthLoss[MOUTH_KIND].xyz),lampDeep=deep;
    #endif
    #if MOUTH_KIND == 3
      lampDeep=mix(vec3(1.),deep,mouthAjar);deep=mix(exp(-in_/vec3(.030,.021,.019)),deep,mouthAjar);
    #endif
    #ifdef MOUTH_SLOT
      float slot=mix(MOUTH_SLOT,1.,.8*mouthAjar);deep*=slot;lampDeep*=slot;open*=slot;
    #endif
    vec3 wall=.35*mouthBounce*deep*exp(min(0.,mr.z)*vec3(.7,1.,1.1)); // what does not leave through the lips meets another wet wall, a darker one further in
    vec3 shine=mix(wall,vec3(1.),open)*lampDeep;
    #if defined(USE_ENVMAP) && defined(STANDARD) && defined(ENVMAP_TYPE_CUBE_UV)
      // Use both hemispheres of a thin edge independently. Averaging
      // normals first would close the opening where they oppose.
      vec3 lit=mouthSky(outWindow,outerView);
      #ifdef MOUTH_SOFT
        if(insideW>0.)lit=mix(lit,mouthSky(inWindow,innerView),insideW);
      #endif
      lit=(lit+getIBLIrradiance(normalize(mouthOut))*RECIPROCAL_PI*back_)*material.diffuseColor*dim; // a tooth that faces the side gets what comes from the side
    #else
      vec3 lit=reflectedLight.indirectDiffuse*(vec3(view)+back_)*dim;
    #endif
    lit+=RECIPROCAL_PI*material.diffuseColor*key*back_*dim;
    lit*=deep;
    glints*=lampDeep; // the film of spit back there has nothing bright to mirror
    reflectedLight.indirectDiffuse=mix(reflectedLight.indirectDiffuse,lit,amount);
    reflectedLight.indirectSpecular*=mix(vec3(1.),shine*dim,wetly);
    #if defined(MOUTH_SOFT) && NUM_DIR_LIGHTS > 0
      reflectedLight.directDiffuse=mix(reflectedLight.directDiffuse,inD*RECIPROCAL_PI*material.diffuseColor*dim*lampDeep,amount); // light goes a little way round a tooth, past where its surface turns away from the lamp
    #else
      reflectedLight.directDiffuse*=mix(vec3(1.),lamps*dim*lampDeep,amount);
    #endif
    #ifdef MOUTH_SOFT
      // In a narrow contact the two sides have nearly the same diffuse
      // exitance. Solve the return between them instead of substituting
      // the much darker wall of the mouth. The directly visible opening
      // has already been excluded from the available solid angle.
      vec3 backlight=clamp(material.diffuseColor,vec3(0.),vec3(1.))*share;
      vec3 left=vec3(1.)-backlight;
      vec3 return_=backlight/max(vec3(1.e-5),left);
      reflectedLight.indirectDiffuse+=(reflectedLight.indirectDiffuse+reflectedLight.directDiffuse)*return_;
    #endif
    reflectedLight.directSpecular*=mix(vec3(1.),glints*dim,wetly);
    #ifdef USE_CLEARCOAT
      #ifdef MOUTH_GLASS
        if(mouthRoomIs.x>.5){ // the lamp is in that picture too, in its own shape
          vec3 md=inverseTransformDirection(reflect(-geometryViewDir,clearcoatNormal),viewMatrix);vec2 mb=vec2(MOUTH_GLASS);float mw=max(mb.x,mb.y*max(length(dFdx(md)),length(dFdy(md))));
          float gloss_=.022+.978*pow(1.-saturate(dot(clearcoatNormal,geometryViewDir)),5.);
          vec3 dark_=dim*wall*getIBLIrradiance(normalize(mouthOut))*RECIPROCAL_PI;
          #if MOUTH_KIND < 2
            dark_=mix(dark_,reflectedLight.indirectDiffuse+reflectedLight.directDiffuse,smoothstep(-.6,.0,mr.z)); // seen edge on, a crown mirrors its neighbour, which stands in the same light; only what looks back into the mouth meets the dark
          #endif
          vec3 seen=mix(dark_,dim*mouthMirror(md,mw)*min(vec3(1.),glints+.35),open);
          clearcoatSpecularIndirect=gloss_*seen;
          #ifdef MOUTH_SOFT
            // A reflected ray can hit the neighbouring tooth before
            // reaching either the mouth wall or the opening. The cast
            // supplies its angular extent, in the moving jaw's frame.
            if(vAdjacent.w>0. && dot(vAdjacent.xyz,vAdjacent.xyz)>1.e-6){
              float arc_=acos(1.-clamp(vAdjacent.w,0.,1.));
              float angle_=acos(clamp(dot(normalize(vAdjacent.xyz),mr),-1.,1.));
              float hit_=1.-smoothstep(arc_-mw,arc_+mw,angle_);
              // Two neighbouring facets see essentially the same
              // incident light. Use the reflectance removed by the
              // clear layer itself, even at grazing incidence.
              vec3 glass_=F_Schlick(material.clearcoatF0,material.clearcoatF90,saturate(dot(geometryClearcoatNormal,geometryViewDir)));
              clearcoatSpecularIndirect=mix(clearcoatSpecularIndirect,glass_*(reflectedLight.indirectDiffuse+reflectedLight.directDiffuse),hit_);
            }
          #endif
          clearcoatSpecularDirect=vec3(0.);
        }else
      #endif
      {clearcoatSpecularIndirect*=mix(vec3(1.),shine*dim,wetly);clearcoatSpecularDirect*=mix(vec3(1.),glints*dim,wetly);}
    #endif
  }
}`
}
