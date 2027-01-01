// Blood, stretch and folds at every point of the skin, worked out on the graphics card in two small passes a frame:
//   think   the body model's 31,750 points: how each patch is stretched and bent, what presses on it, and what its blood does about that
//   spread  carries the answer to all 129,792 vertices of the drawn body, for the skin's shader to look up
// It reads where the skin is from the skin study's own picture of the posed points, so nothing is bent a second time.

import {WIDE} from './shader.js'

export const SIDE=179 // points in a row; the soft body lays its points out the same way
export const RANGE=5.9915 // the pigment map's scale of blood holds this many natural logarithms

const UP=8 // at most four times so many numbers a point say how far its own lines are up
const FULL='out vec2 at;void main(){vec2 p=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);at=p;gl_Position=vec4(p,0.,1.);}'
const HEAD='precision highp float;precision highp int;precision highp sampler2D;precision highp usampler2D;precision highp isampler2DArray;\n'

const THINK=points=>`${HEAD}
layout(location=0) out vec4 state; // paling from what presses and pulls; debt of a long press; blood that has run down or drained; how long it has been without blood just now, 1 being seconds
layout(location=1) out vec4 now;   // change of blood, of its oxygen, folds one way and the other: above zero the share of this person's own lines, below it the depth of the shared ones in mm
uniform sampler2D posed,ring,seen,rest,about,place,answerA,answerB,was,soft,gate,mixed;
uniform isampler2DArray ups;uniform vec4 upNow[${UP}];uniform int upMany;
uniform float dt,softOn,heart,heart0,clock,heat,weep;
uniform vec4 rim[3]; // right, middle and left of the mouth: the vertices on the upper and the lower border of the red, how far apart they are at rest, and where across
uniform vec4 mood; // blush, effort, cold, fear
const int S=${SIDE};
// Skin's tension in N/m: soft at first, then steeply stiffer (a Fung law; doubling with every 2.7% of stretch), until the fibres carry it: 120 N/m is
// 0.1 MPa in 1.2 mm of skin, which is what skin over a bent joint bears. How soon it gets stiff is set so that a bent finger's joint
// has 10 to 20 kPa under it.
const float TAUT=5.,STIFF=26.,MOST=3.2;
vec4 at(float i){int k=int(i);return texelFetch(posed,ivec2(k%${WIDE},k/${WIDE}),0);}
// How far apart the two borders of the red are here, against how they rest on each other: more is an open mouth, less is lips that press and roll in.
float parted(float x){
  float q[3];for(int k=0;k<3;k++)q[k]=distance(at(rim[k].x).xyz,at(rim[k].y).xyz)/rim[k].z;
  float s=x<rim[1].w?clamp((x-rim[0].w)/(rim[1].w-rim[0].w),0.,1.):1.+clamp((x-rim[1].w)/(rim[2].w-rim[1].w),0.,1.);
  return s<1.?mix(q[0],q[1],s):mix(q[1],q[2],s-1.);
}
float beside(float i){int k=int(i);return texelFetch(was,ivec2(k%S,k/S),0).x;}
vec3 facing(float w){ // as skin/maps.js packs it
  float q=abs(w)-1.;vec2 e=vec2(floor(q/4096.),mod(q,4096.))/4095.*2.-1.;
  vec3 n=vec3(e,1.-abs(e.x)-abs(e.y));float t=max(-n.z,0.);
  n.xy+=vec2(n.x>=0.?-t:t,n.y>=0.?-t:t);
  return normalize(n);
}
float hash(vec3 p){p=fract(p*.3183099+.1);p*=17.;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}
float noise(vec3 x){
  vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);
  return mix(mix(mix(hash(i),hash(i+vec3(1,0,0)),f.x),mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x),f.y),mix(mix(hash(i+vec3(0,0,1)),hash(i+vec3(1,0,1)),f.x),mix(hash(i+vec3(0,1,1)),hash(i+vec3(1,1,1)),f.x),f.y),f.z);
}
void main(){
  ivec2 c=ivec2(gl_FragCoord.xy);
  state=now=vec4(0.);
  if(c.y*S+c.x>=${points})return;
  vec4 own=texelFetch(about,c,0),B2=texelFetch(answerB,c,0),old=texelFetch(was,c,0);
  if(B2.w>.5)return; // linings of mouth, nose and eyes
  if(any(isnan(old)))old=vec4(0.); // one bad number would stay for good
  float heed=fract(own.x)/.96,seam=max(B2.z,0.); // how far blood follows the room it has here; where lips lie on each other
  vec4 id=texelFetch(seen,c,0),r=texelFetch(rest,c,0),spot=texelFetch(place,c,0),A2=texelFetch(answerA,c,0);
  vec4 A=at(id.x),B=at(id.y),C=at(id.z),D=at(id.w),me=at(own.x);
  // ---- how the patch between the four neighbours is stretched, across the lines and along them, against the length that skin has by itself:
  // over a straight joint it lies slack, because it has to reach round the bent one
  vec3 e1=A.xyz-C.xyz,e2=B.xyz-D.xyz,du=e1*r.x+e2*r.y,dv=e1*r.z+e2*r.w;
  float uu=dot(du,du),vv=dot(dv,dv),uv=dot(du,dv),mid=.5*(uu+vv),k=.5*(uu-vv),gap=sqrt(k*k+uv*uv);
  float l1=sqrt(max(mid+gap,1e-3)),l2=sqrt(max(mid-gap,1e-3)),area=clamp(l1*l2,.3,3.);
  // ---- skin pulled over something round presses on what lies under it: tension times curvature
  vec3 n1=facing(A.w)-facing(C.w),n2=facing(B.w)-facing(D.w),nu=n1*r.x+n2*r.y,nv=n1*r.z+n2*r.w;
  vec2 w=k>0.?vec2(k+gap,uv):vec2(uv,gap-k);w=gap>1e-6?normalize(w):vec2(1.,0.);
  vec3 bent=vec3(dot(nu,du),dot(nu,dv)+dot(nv,du),dot(nv,dv));
  float k1=(bent.x*w.x*w.x+bent.y*w.x*w.y+bent.z*w.y*w.y)/(l1*l1),k2=(bent.x*w.y*w.y-bent.y*w.x*w.y+bent.z*w.x*w.x)/(l2*l2);
  float t1=TAUT*(exp(min(STIFF*max(l1-1.,0.),MOST))-1.),t2=TAUT*(exp(min(STIFF*max(l2-1.,0.),MOST))-1.);
  float pull=max(t1*k1+t2*k2,0.)*.001*floor(spot.w)/64.,press=softOn>.5?fract(texelFetch(soft,c,0).w)*40.:0.;
  // ---- lips that press on each other, from 152 pictures of four films in which the mouth is shut for an m, b or p: the lower one begins to pale where a tenth
  // of its red is gone from sight, by .15 e-folds at 80%, .45 at 70%, .9 at 53%. The upper one (seam up to .35) does not pale at all. Open lips are as at rest
  float kiss=seam>.35?(seam-.35)/.65*clamp(2.4*(.88-parted(spot.x)),0.,1.):0.;
  // ---- vessels empty between about 9 and 15 kPa (PMC7085692, PMC3041811), those of the lips less far. Stretched skin holds the same blood in more area,
  // but no photograph, of a face or of a fist, shows a patch that has lost more to it than 15% of stretch explains: skin glides in from around. The middle
  // of a finger's joint is redder than the bones beside it, straight or bent. Its corners, over the bone, lose one e-fold at most in a fist
  float low=mix(.13,.3,min(1.,6.*seam)),full=(low+(1.-low)/(1.+pow(press/12.,6.)))*(.35+.65/(1.+pow(pull/10.,3.)))*exp(-kiss),goal=(log(full)+max(-B2.z,0.)-heed*clamp(log(area)+B2.y,-fract(spot.w),.15))/${RANGE};
  vec4 g=texelFetch(ring,c,0);
  float round=.25*(beside(g.x)+beside(g.y)+beside(g.z)+beside(g.w));
  // Out at once. Back in about 0.6 s (90% in 1.38 s) after seconds of pressing, sooner where the neighbours have blood already. What was shut for a moment
  // only, as lips are for an m, is full again within two pictures of her films.
  float shut=clamp((1.-full)/(1.-low),0.,1.);
  state.w=dt<0.?0.:clamp(old.w+dt*(shut*(1.-old.w)-2.*(1.-shut)*old.w),0.,1.);
  float back=(.45+1.1*clamp(1.+round/.3,0.,1.))/mix(.06,.6,smoothstep(.1,.6,max(old.w,state.w)));
  state.x=dt<0.?goal:old.x+(goal-old.x)*(1.-exp(-dt*(goal<old.x?25.:back)));
  // ---- what went without blood gets more of it afterwards, the longer the more
  state.y=dt<0.?0.:clamp(old.y+dt*(shut*state.w*(1.-old.y)/4.-(1.-shut)*old.y/(12.+45.*old.y)),0.,1.);
  // ---- blood runs down: 10.4 kPa a metre, against where this point was when it was photographed: arms, which hang aslant in the resting body, held up
  // before the chest, the rest of a body standing. In within half a minute, out in a few seconds
  float down=clamp((mix(spot.y-heart0,0.,smoothstep(.2,.3,abs(spot.x)))-me.y+heart)*10.4,-14.,8.)*B2.x*.005;
  state.z=dt<0.?down:old.z+(down-old.z)*(1.-exp(-dt*(down>old.z?.055:.3)));
  // ---- moods, weather, and the slow patchy drift of a body at rest
  float patchy=.75+.5*noise(spot.xyz*55.);
  float feel=mood.x*A2.x*.09*patchy+mood.y*A2.y*.06*patchy+mood.z*(A2.z*.08-(1.-A2.z)*.04)-mood.w*A2.w*.085+heat*(.035+.035*A2.y)+weep*.08*min(B2.w*2.5,1.);
  float drift=.016*(noise(spot.xyz*26.+vec3(0.,clock*.045,3.))+.6*noise(spot.xyz*61.+vec3(clock*.07,0.,9.))-.8);
  float all=state.x+.11*state.y*(1.-shut)+state.z+feel+drift;
  // Blood that stands still for seconds gives up its oxygen, fast blood keeps it.
  float bright=-.9*state.z*step(0.,state.z)-.16*shut*state.w-mood.z*(.10+.24*min(1.,3.*seam)+.16*B2.x)-mood.w*.08+.12*(mood.x*A2.x+mood.y*A2.y+heat)+.12*state.y;
  // ---- folds: skin that has to lie in less room makes waves; how high for how much less was read from photographs (living.py, height_of). Where
  // more than a third of it has gone, the body has closed into one deep crease and hides it
  vec2 room=sqrt(vec2(uu,vv)),less=max(1.-room-.03,0.)*smoothstep(.48,.68,room),fold=-less/sqrt(1.+less*less/.0196)*own.zw;
  // This person's own lines, wherever pictures show some: from what drive on a place begins to show them, and at which it shows them in full. The drive is
  // how much shorter the skin is across them. Skin pulled along a line gets narrower across it, which takes up slack. A bend inwards presses the outer side
  // of the skin together as well, which is what makes the crease from nose to mouth. How much of either counts was learned from this person's pictures.
  // Where films of this person taught it, the numbers that move the face say it instead: our skin is smoother than a real one and gives way elsewhere.
  if(own.y>0.&&upMany>0){
    vec2 up=vec2(-.01);
    for(int k=0;k<upMany;k++){vec4 one=vec4(texelFetch(ups,ivec3(c,2*k),0)),two=vec4(texelFetch(ups,ivec3(c,2*k+1),0));up+=vec2(dot(upNow[k],one),dot(upNow[k],two));}
    fold+=own.y*clamp(up,0.,1.);
  }else if(own.y>0.&&upMany==0){ // below zero: the common set of lines is off
    vec4 lim=texelFetch(gate,c,0),how=texelFetch(mixed,c,0);vec2 drive=1.-room+how.xz*clamp(1.-room.yx,-.6,.6)-how.yw*vec2(bent.x,bent.z)/vec2(uu,vv);
    fold+=own.y*clamp((drive-lim.xz)*lim.yw,0.,1.);
  }
  now=vec4(clamp(all,-.38,.34),clamp(bright,-.5,.3),fold);
}`

const SPREAD=still=>`${HEAD}
out vec4 o;uniform sampler2D from;uniform usampler2D under;
vec4 at(uint i){return texelFetch(from,ivec2(int(i)%${SIDE},int(i)/${SIDE}),0);}
void main(){ivec2 c=ivec2(gl_FragCoord.xy)${still?'-ivec2(0,ROWS)':''};uvec4 u=texelFetch(under,c,0);o=.25*(at(u.x)+at(u.y)+at(u.z)+at(u.w));}`

// Noise that is the same in every session, different for every person.
function grain(seed){
  const h=(x,y,z)=>{let n=Math.imul(x,374761393)^Math.imul(y,668265263)^Math.imul(z,2147483647)^seed;n=Math.imul(n^n>>>13,1274126177);return ((n^n>>>16)>>>0)/4294967296}
  return (x,y,z)=>{
    const X=Math.floor(x),Y=Math.floor(y),Z=Math.floor(z),s=t=>t*t*(3-2*t),a=s(x-X),b=s(y-Y),c=s(z-Z),m=(p,q,t)=>p+(q-p)*t
    return m(m(m(h(X,Y,Z),h(X+1,Y,Z),a),m(h(X,Y+1,Z),h(X+1,Y+1,Z),a),b),m(m(h(X,Y,Z+1),h(X+1,Y,Z+1),a),m(h(X,Y+1,Z+1),h(X+1,Y+1,Z+1),a),b),c)*2-1
  }
}

export class Passes{
  // shared: tables of shared.bin. rest: this body's own resting vertices, three numbers each. heart: height of the heart at rest, in metres.
  // gain: what share of the slack shows as folds on this person's face.
  // own: what pictures of this person say about each point (living.py, person): how surely it has lines of its own, 0 to 1; how far these run off the
  // shared direction, in radians; from which drive to which they come up; and what goes into that drive (share of narrowing, millimetres of skin that a
  // bend presses together), one way and the other. Whoever has some gets none of the shared ones on their face, but for the lips, which are too red for
  // measuring. facing: this body's own resting normals.
  constructor({T,renderer,shared,rest,facing,heart,seed,gain=.1,own=null}){
    const {points,vertices}=shared.head,rows=this.rows=Math.ceil(vertices/WIDE),trash=this.trash=[],keep=o=>(trash.push(o),o)
    Object.assign(this,{T,renderer,points})
    const picture=(a,w,h,format,type,extra={})=>keep(Object.assign(new T.DataTexture(a,w,h,format,type),{minFilter:T.NearestFilter,magFilter:T.NearestFilter,needsUpdate:true,unpackAlignment:1,...extra}))
    const table=fill=>{const a=new Float32Array(4*SIDE*SIDE);for(let p=0;p<points;p++)fill(a,4*p,p);return picture(a,SIDE,SIDE,T.RGBAFormat,T.FloatType)}
    const {first,ring,way,lines,apart,folds,answers,lip,under,spare,bare,face,shown,tight,loose,redder}=shared
    const P=(p,c)=>rest[3*first[p]+c],around=(p,k)=>p+ring[4*p+k]
    // ---- the resting patch around each point, in the frame of its folds
    const back=new Float32Array(4*points)
    const hollow=new Float32Array(2*points) // how far a point is bent inwards at rest, 1/m
    let wrong=0
    for(let p=0;p<points;p++){
      const [a,b,c,d]=[0,1,2,3].map(k=>around(p,k)),E=[0,1,2].map(q=>P(a,q)-P(c,q)),F=[0,1,2].map(q=>P(b,q)-P(d,q))
      const n=[E[1]*F[2]-E[2]*F[1],E[2]*F[0]-E[0]*F[2],E[0]*F[1]-E[1]*F[0]],big=Math.hypot(...n)
      const u=[0,1,2].map(q=>way[2*p]*E[q]+way[2*p+1]*F[q]),l=Math.hypot(...u)
      if(!(big>1e-10)||!(l>1e-6)){wrong++;continue}
      const N=n.map(x=>x/big),side=a=>[N[1]*a[2]-N[2]*a[1],N[2]*a[0]-N[0]*a[2],N[0]*a[1]-N[1]*a[0]],along=u.map(x=>x/l),off=own?.turn[p]??0,beside=side(along)
      const U=along.map((x,q)=>Math.cos(off)*x+Math.sin(off)*beside[q]),V=side(U),dot=(x,y)=>x[0]*y[0]+x[1]*y[1]+x[2]*y[2]
      const m=[dot(E,U),dot(F,U),dot(E,V),dot(F,V)],det=m[0]*m[3]-m[1]*m[2]
      if(Math.abs(det)<1e-12){wrong++;continue}
      const a1=(1-spare[2*p])/det,a2=(1-spare[2*p+1])/det
      back.set([a1*m[3],-a1*m[2],-a2*m[1],a2*m[0]],4*p) // shares of the two edges that make one step across the lines, and one along them
      const tilt=(i,j)=>[0,1,2].map(q=>facing[3*first[i]+q]-facing[3*first[j]+q]),n1=tilt(a,c),n2=tilt(b,d)
      hollow[2*p]=-(back[4*p]*dot(n1,U)+back[4*p+1]*dot(n2,U));hollow[2*p+1]=-(back[4*p+2]*dot(n1,V)+back[4*p+3]*dot(n2,V))
    }
    this.wrong=wrong
    this.rough=1 // how rough this person's skin is, 1 being ordinary
    const g=grain(seed),near=(p,s,o)=>g(P(p,0)*s+o,P(p,1)*s,P(p,2)*s)
    const A=Object.fromEntries(shared.head.states.map((n,i)=>[n,i])),W=shared.head.states.length,answer=(p,n)=>answers[W*p+A[n]]
    const u=this.uniforms={
      posed:{value:null},was:{value:null},soft:{value:null},
      ring:{value:table((a,o,p)=>{for(let k=0;k<4;k++)a[o+k]=around(p,k)})},
      seen:{value:table((a,o,p)=>{for(let k=0;k<4;k++)a[o+k]=first[around(p,k)]})},
      rest:{value:table((a,o,p)=>a.set(back.subarray(4*p,4*p+4),o))},
      // Its own vertex, and as a fraction how far blood follows the room it has; how surely it has lines of its own; millimetres of height that a full share of slack shows here in the shared lines, one way and the other.
      about:{value:table(this.about=(a,o,p)=>{
        const s=1000/apart[p]/3.2,soft=x=>Math.min(1,Math.max(0,(x-.06)/.12)),much=(this.rough*shown[p]*(1-face[p])+gain*face[p]*(own?lip[4*p]:1))*(1-.4*lip[4*p])*2.4*apart[p]
        a[o]=first[p]+.96*lip[4*p+2];a[o+1]=own?.own[p]??0
        a[o+2]=much*soft(folds[2*p])*(.8+.55*near(p,s,5));a[o+3]=much*soft(folds[2*p+1])*(.8+.55*near(p,s,17))
      })},
      // Where the own lines begin to show, counted from how the point is bent at rest, and one over the way from there to full; for both directions.
      gate:{value:own?table((a,o,p)=>{for(const k of [0,1]){const [low,high]=own.gate.subarray(4*p+2*k,4*p+2*k+2);a[o+2*k]=low+own.mix[4*p+2*k+1]/1e3*hollow[2*p+k];a[o+2*k+1]=high>low?1/(high-low):0}}):null},
      mixed:{value:own?table((a,o,p)=>{for(const k of [0,1]){a[o+2*k]=own.mix[4*p+2*k];a[o+2*k+1]=own.mix[4*p+2*k+1]/1e3}}):null}, // the bend in metres
      // Where it is at rest, and how much squeezing adds blood at most (natural logarithm of the area; `loose` in living.py). In front of the point, in
      // steps of 1/64: how far skin that is pulled over something round presses its own blood out here.
      place:{value:table((a,o,p)=>{a[o]=P(p,0);a[o+1]=P(p,1);a[o+2]=P(p,2);a[o+3]=Math.round(64*tight[p])+Math.min(.9,loose[p])})},
      answerA:{value:table((a,o,p)=>a.set(['blush','effort','cold','fear'].map(n=>answer(p,n)),o))},
      // The second number: slack at rest whose redness the map of the resting skin holds already. The third: above zero how hard lips press on each other
      // here, below it how much more blood lies over a finger's joint (`joints` in living.py).
      answerB:{value:table((a,o,p)=>a.set([answer(p,'hang'),-Math.log((1-spare[2*p])*(1-spare[2*p+1]))*(1-bare[p]),lip[4*p+1]-redder[p],lip[4*p+3]>.5?1:.4*answer(p,'weep')],o))}, // the last: over a half is lining, below it how red weeping makes it
      dt:{value:0},softOn:{value:0},heart:{value:heart},heart0:{value:heart},clock:{value:0},rim:{value:this.rims(shared,P)},heat:{value:0},weep:{value:0},mood:{value:new T.Vector4()}
    }
    // What raises the own lines: for each point one row of whole numbers for either direction, four to a layer, to be weighed by what `raise` makes of the face.
    this.rule=own?.rule??null
    const layers=this.rule?this.rule.length/2:1,ups=new Int8Array(4*SIDE*SIDE*layers)
    if(this.rule)for(let p=0,K=this.rule.length;p<points;p++)for(const j of [0,1])for(let k=0;k<K;k++)ups[4*(((2*(k>>2)+j)*SIDE*SIDE)+p)+(k&3)]=own.up[(2*p+j)*K+k]
    Object.assign(u,{ups:{value:keep(Object.assign(new T.DataArrayTexture(ups,SIDE,SIDE,layers),{format:T.RGBAIntegerFormat,type:T.ByteType,internalFormat:'RGBA8I',minFilter:T.NearestFilter,magFilter:T.NearestFilter,unpackAlignment:1,needsUpdate:true}))},
      upNow:{value:Array.from({length:UP},()=>new T.Vector4())},upMany:{value:this.rule?this.rule.length/4:0}})
    const none=picture(new Float32Array(4),1,1,T.RGBAFormat,T.FloatType)
    u.soft.value=none;this.none=none;u.gate.value??=none;u.mixed.value??=none
    // Where each line runs. The small wander of a real one is drawn finer than these points lie, in the shader.
    const still=table((a,o,p)=>{a[o]=lines[2*p];a[o+1]=lines[2*p+1];a[o+2]=answer(p,'sweat');a[o+3]=lip[4*p+2]})
    const hang=new Uint16Array(4*WIDE*rows)
    for(let v=0;v<vertices;v++){const q=under[4*v];hang[4*v]=q;for(let k=1;k<4;k++)hang[4*v+k]=q+under[4*v+k]}
    const from=picture(hang,WIDE,rows,T.RGBAIntegerFormat,T.UnsignedShortType,{internalFormat:'RGBA16UI'})
    const target=(w,h,count)=>keep(new T.WebGLRenderTarget(w,h,{count,type:T.FloatType,format:T.RGBAFormat,minFilter:T.NearestFilter,magFilter:T.NearestFilter,depthBuffer:false,generateMipmaps:false}))
    this.state=[target(SIDE,SIDE,2),target(SIDE,SIDE,2)]
    this.out=target(WIDE,2*rows,1)
    const pass=(fragmentShader,uniforms,defines={})=>keep(new T.RawShaderMaterial({glslVersion:T.GLSL3,vertexShader:HEAD+FULL,fragmentShader,uniforms,defines,depthTest:false,depthWrite:false,blending:T.NoBlending}))
    this.think=pass(THINK(points),u)
    this.now={value:null}
    this.carry=pass(SPREAD(false),{from:this.now,under:{value:from}})
    this.fixed=pass(SPREAD(true),{from:{value:still},under:{value:from}},{ROWS:rows})
    const g3=keep(new T.BufferGeometry());g3.setAttribute('position',new T.BufferAttribute(new Float32Array(9),3));g3.boundingSphere=new T.Sphere(new T.Vector3(),9)
    this.mesh=new T.Mesh(g3,this.think);this.mesh.frustumCulled=false
    this.scene=new T.Scene();this.scene.add(this.mesh);this.scene.matrixWorldAutoUpdate=false
    this.eye=new T.Camera()
    this.colour=new T.Color()
    this.turn=0
    this.guarded(()=>{
      renderer.setClearColor(0,0)
      for(const t of [...this.state,this.out]){renderer.setRenderTarget(t);renderer.clear(true,false,false)}
      this.half(true);this.draw(this.fixed,this.out)
    })
  }
  get texture(){return this.out.texture}
  // The highest and the lowest red point of the mouth in three places across it.
  rims({lip,first},P){
    const {T,points}=this,red=[];for(let p=0;p<points;p++)if(lip[4*p]>.5&&lip[4*p+3]<.5)red.push(p)
    const x=red.map(p=>P(p,0)),low=Math.min(...x),high=Math.max(...x)
    return [.3,.5,.7].map(t=>{
      const at=low+t*(high-low),near=red.filter(p=>Math.abs(P(p,0)-at)<.0022),end=s=>near.reduce((a,b)=>s*P(b,1)>s*P(a,1)?b:a),u=end(1),d=end(-1)
      return new T.Vector4(first[u],first[d],Math.hypot(...[0,1,2].map(c=>P(u,c)-P(d,c))),at)
    })
  }
  half(still){const {out,rows}=this;out.viewport.set(0,still?rows:0,WIDE,rows);out.scissor.copy(out.viewport);out.scissorTest=true}
  draw(material,to){this.mesh.material=material;this.renderer.setRenderTarget(to);this.renderer.render(this.scene,this.eye)}
  guarded(work){
    const {renderer:r,colour}=this,was={target:r.getRenderTarget(),auto:r.autoClear,shadows:r.shadowMap.autoUpdate,alpha:r.getClearAlpha()}
    r.getClearColor(colour);r.autoClear=false;r.shadowMap.autoUpdate=false
    try{work()}finally{r.setRenderTarget(was.target);r.autoClear=was.auto;r.shadowMap.autoUpdate=was.shadows;r.setClearColor(colour,was.alpha)}
  }
  // One step on. posed: the skin study's picture of where every point is. soft: the soft body's points with their pressure, if there is one.
  step(dt,posed,soft){
    const {uniforms:u,state}=this,to=state[1-this.turn]
    u.posed.value=posed;u.dt.value=this.begun?dt:-1;this.begun=true // at first everything is as it would have settled
    u.was.value=state[this.turn].textures[0]
    u.softOn.value=+(soft?.image?.width===SIDE);u.soft.value=u.softOn.value?soft:this.none
    this.now.value=to.textures[1]
    this.half(false)
    this.guarded(()=>{this.draw(this.think,to);this.draw(this.carry,this.out)})
    this.turn=1-this.turn
  }
  // How the face is moved right now, as its numbers (psi) less those at rest (still). moods: whole expressions (mooded) bring the lines of their own photographs.
  raise(face,moods=false){
    if(!this.rule||!face)return
    const {psi,still,mooded}=face,n=psi.length
    this.rule.forEach((r,k)=>{let s=r[n];for(let i=0;i<n;i++)s+=r[i]*(psi[i]-still[i]-(moods?mooded[i]:0));this.uniforms.upNow.value[k>>2].setComponent(k&3,s)})
  }
  // The skin study measures how rough a person's skin is, and may come after this one.
  fit(rough=1){
    if(Math.abs(rough-this.rough)<.01)return
    this.rough=rough
    const t=this.uniforms.about.value
    for(let p=0;p<this.points;p++)this.about(t.image.data,4*p,p)
    t.needsUpdate=true
  }
  // For checks: the numbers of every point, read back from the card. Slow.
  read(which=1){const a=new Float32Array(4*SIDE*SIDE);this.renderer.readRenderTargetPixels(this.state[this.turn],0,0,SIDE,SIDE,a,undefined,which);return a}
  dispose(){for(const t of this.trash)t.dispose()}
}

// shared.bin: every column on its own, as steps from one entry to the next, low bytes before high ones.
export function unpack(head,bytes){
  const out={head}
  for(const [name,{at,kind,count,wide,scale}] of Object.entries(head.tables)){
    const size=+kind[1],a=scale===1?new Int32Array(count*wide):new Float32Array(count*wide)
    for(let c=0;c<wide;c++){
      const o=at+c*count*size
      for(let i=0,sum=0;i<count;i++){
        let v=0
        for(let b=0;b<size;b++)v|=bytes[o+b*count+i]<<8*b
        sum+=v<<32-8*size>>32-8*size
        a[i*wide+c]=sum*scale
      }
    }
    out[name]=a
  }
  return out
}
