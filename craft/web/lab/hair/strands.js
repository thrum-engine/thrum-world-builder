// Hair that is somebody's own, one by one: followed in the picture she was cast with (hair_traced.py). Each hair is held by one of the laid locks of long.js and goes where that goes. What one hair does
// to light is the table of hair_optics.py, as everywhere on this page; what reaches it through the others is asked from the volume of all of them; and how much lighter or darker than its neighbours
// each place of a strand is, the picture says. Nothing else is done to it.
//
// Three small passes work in textures with a place for every point of every hair: where it is, how much light comes to it, and what of that goes to the eye. Then the hairs are drawn as strips.

import * as T from 'three'
import {glsl} from './light.js'
import {books,castFragment,pourFragment,quad,ribbon,shade,volumeGlsl} from './long.js'
import {Carriers} from './carry.js'

const P=25,ROWS=4096,LIT=4,KL=(P-1)/LIT+1,FINE=96 // points of a hair, as hair_traced.py has it; rows of the textures; light is worked out at every fourth point, and how light the picture is along a hair is known in FINE places
const CASTS=9000 // of them cast the lamp's shadow
const HAIR=.000036 // half the width of a hair, metres
const own=`
const int K=${P},ROWS=${ROWS},KL=${KL};
ivec2 spot(int hair,int k){return ivec2(k+K*(hair/ROWS),hair%ROWS);}
ivec2 litSpot(int hair,int k){return ivec2(k+KL*(hair/ROWS),hair%ROWS);}
float chance(float n){uint h=uint(int(floor(n*16.+.5)));h^=h>>16;h*=0x7feb352du;h^=h>>15;h*=0x846ca68bu;h^=h>>16;return float(h>>8)/16777216.;}`

// From beside its lock to wherever that is now.
const placed=locks=>`precision highp float;precision highp int;precision highp sampler2D;precision highp isampler2D;
layout(location=0) out vec4 o;
uniform isampler2D ownRest;uniform sampler2D ownHold,clumpPlace,clumpSide;uniform int ownCount;uniform float ownScale;
${own}
const int LK=${locks.points};
ivec2 lock(int c,int k){return ivec2(k+LK*(c/${locks.rows}),c%${locks.rows});}
const int ROUND=6;
vec3 line(sampler2D from,int c,int i,int by,float t){return mix(texelFetch(from,lock(c,clamp(i+by,0,LK-1)),0).xyz,texelFetch(from,lock(c,clamp(i+1+by,0,LK-1)),0).xyz,t);}
void frame(int c,float at,out vec3 p,out mat3 F){
  float f=clamp(at,0.,float(LK-1));int i=int(min(floor(f),float(LK-2)));float t=f-float(i);
  // The way a lock goes is the line of a stretch of it. By its slope in one point all its waves would swing what it holds about.
  vec3 w=normalize(line(clumpPlace,c,i,ROUND,t)-line(clumpPlace,c,i,-ROUND,t)+1e-9),s=line(clumpSide,c,i,0,t)+line(clumpSide,c,i,ROUND/2,t)+line(clumpSide,c,i,-ROUND/2,t);
  p=line(clumpPlace,c,i,0,t);s=normalize(s-w*dot(s,w)+1e-9);F=mat3(w,s,cross(w,s));
}
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);int k=px.x%K,id=px.y+ROWS*(px.x/K);
  if(id>=ownCount){o=vec4(0.);return;}
  vec4 h=texelFetch(ownHold,ivec2(id/ROWS,id%ROWS),0);vec3 p;mat3 F;
  frame(int(h.x+.5),h.y+h.z*float(k),p,F);
  ivec4 r=texelFetch(ownRest,px,0);
  o=vec4(p+F*(vec3(r.xyz)*ownScale*.001),1.);
}`

// What one place of a hair sends to the eye.
const painted=`precision highp float;precision highp int;precision highp sampler2D;
layout(location=0) out vec4 o;
${glsl}
uniform sampler2D ownPlace,ownHold,ownLight,ownRoom,ownShine;uniform int ownCount;uniform vec3 keyWay,keyLight,rimWay,rimLight,eyeAt,ownAbsorbs,ownTint;uniform vec4 ownLook;uniform sampler2D ownDye;uniform float soft,ownSun,ownStray,ownDyed,ownLow;uniform mat4 toHead;uniform vec3 ownCommon;
${own}
// hairDirect of light.js for a lamp that is not a point. A window of half its distance shines on a hair from a whole range of tilts at once, and what would be a narrow white line becomes a broad soft one;
// wide is the spread of those tilts, in radians squared, which adds to that of the hair itself.
vec3 broad(Hair h,Pass m,vec3 l,float tau,float wide_){
  float so=dot(h.eye,h.way),si=dot(l,h.way),sum=so+si+h.slip;
  vec3 a=h.eye-so*h.way,b=l-si*h.way;
  float c=clamp(dot(a,b)/sqrt(max(1e-8,dot(a,a)*dot(b,b))),-1.,1.),u=acos(c)/3.14159265*(63./64.)+.5/64.,v=h.rough;
  vec4 r=textureLod(hairLobes,vec3(u,m.w,m.d.r),0.),g=textureLod(hairLobes,vec3(u,m.w,m.d.g),0.),k=textureLod(hairLobes,vec3(u,m.w,m.d.b),0.);
  vec3 one=vec3(h.shine*r.x*bell(sum+2.*SCALE,v+wide_))+vec3(r.y,g.y,k.y)*bell(sum-SCALE,v*.35+wide_)+vec3(r.z,g.z,k.z)*bell(sum-4.*SCALE,v*3.+wide_)+vec3(r.w,g.w,k.w)*bell(sum,v*4.+wide_);
  float straight=exp(-tau),far=bell(sum,v*4.+.12+wide_);
  vec3 through=exp(-tau*(1.-m.ahead))-straight,after=(m.back*(1.+c)+m.ahead*(1.-c))/6.2831853*far;
  return straight*one+through*after+(straight+through)*m.many*h.deep*.7*.6366*far*sqrt(max(0.,1.-si*si));
}
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);int k=px.x%K,id=px.y+ROWS*(px.x/K);
  if(id>=ownCount){o=vec4(0.);return;}
  vec4 p=texelFetch(ownPlace,px,0);
  vec3 way=normalize(texelFetch(ownPlace,spot(id,min(k+1,K-1)),0).xyz-texelFetch(ownPlace,spot(id,max(k-1,0)),0).xyz+1e-9),eye=normalize(eyeAt-p.xyz);
  float f=float(k)/${LIT}.;int i=min(int(f),KL-2);f-=float(i);
  vec4 L=mix(texelFetch(ownLight,litSpot(id,i),0),texelFetch(ownLight,litSpot(id,i+1),0),f),R=mix(texelFetch(ownRoom,litSpot(id,i),0),texelFetch(ownRoom,litSpot(id,i+1),0),f),S=mix(texelFetch(ownShine,litSpot(id,i),0),texelFetch(ownShine,litSpot(id,i+1),0),f);
  float r1=chance(float(id)*2.3+1.),r2=chance(float(id)*3.1+7.);
  // No two hairs hold the same pigment, and no two lie at the same tilt.
  vec3 sigma=ownAbsorbs*(.8+.4*r1);
  Hair h=Hair(way,eye,sigma,.03*(.75+.5*r2),.05*(r2-.5),.8,1.);Pass m=passing(h);
  vec3 light=broad(h,m,keyWay,.5*L.x,.25*soft*soft+ownStray)*keyLight*L.y*ownSun;
  if(dot(rimLight,vec3(1.))>0.)light+=broad(h,m,rimWay,.5*L.z,ownStray)*rimLight*ownSun;
  light+=R.rgb*thickColour(sigma)*ownLook.x+S.rgb*ownLook.y+S.a*thickColour(sigma*.5)*ownLook.z;
  // However deep it lies, some light finds its way from hair to hair.
  vec3 thick=thickColour(sigma);
  light=max(light,ownLow*max(roomLight[0]+.08*keyLight*ownSun,vec3(0.))*mix(vec3(dot(thick,vec3(.333))),thick,.5));
  // What the picture she was cast with shows in this place, as a share of what the light above would make of it. Strand for strand follows when it is drawn.
  vec3 dye=mix(texelFetch(ownDye,litSpot(id,i),0).rgb,texelFetch(ownDye,litSpot(id,i+1),0).rgb,f);
  dye=(dye*255.-128.)/32.;
  // Deep shade that it shows there holds from where it was taken. From the side one sees past what throws it.
  dye-=min(0.,dot(dye-ownCommon,vec3(.3,.5,.2))+.7)*(1.-smoothstep(.45,.85,(mat3(toHead)*eye).z));
  o=vec4(light*ownTint*exp2(dye*ownDyed),R.w<0.?0.:1.);
}`

const strip=`
const float BROAD=12.; // times as wide as a hair: what fills the inside of a head of hair, where nobody sees one hair, and lets no light from behind through
uniform highp sampler2D ownPlace,ownColour,ownHold;uniform float pixels,ownThick,ownLeast,ownTurn,ownFront,ownLift;
centroid varying vec4 vLight;centroid varying vec2 vAlong;
${own}
void main(){
  int id=gl_InstanceID,k=int(position.x+.5);
  vec3 p=texelFetch(ownPlace,spot(id,k),0).xyz,a=texelFetch(ownPlace,spot(id,max(k-1,0)),0).xyz,b=texelFetch(ownPlace,spot(id,min(k+1,K-1)),0).xyz;
  vec4 c=texelFetch(ownColour,spot(id,k),0);int kind=int(texelFetch(ownHold,ivec2(id/ROWS,id%ROWS),0).w+.5);
  float s=float(k)/float(K-1),full_=ownThick*(.8+.4*chance(float(id)+.5))*((kind&32)>0?BROAD:1.),r=full_;
  if((kind&4)>0)r*=1.-.75*smoothstep(.7,1.,s); // only a real tip is fine
  if((kind&24)>0)r*=(kind&16)>0?mix(.3,1.,smoothstep(0.,.3,s)):mix(.6,1.,smoothstep(0.,.08,s)); // and a hair of the hairline is finest where it sets out
  vec4 v=viewMatrix*vec4(p,1.);vec3 w=(viewMatrix*vec4(b-a,0.)).xyz;
  float pixel=-2.*v.z/(projectionMatrix[1][1]*pixels),half_=max(r,.5*ownLeast*pixel);
  // Behind the head a hair closes to a line of no width; sent away point by point it would be drawn out across the picture.
  v.xy+=normalize(vec2(-w.y,w.x)+1e-9)*position.y*half_*step(.5,c.a);
  gl_Position=projectionMatrix*v;
  // Hair lies on skin that is known to a few tenths of a millimetre. Without this leeway its first millimetres would be cut off where the skin stands that much higher.
  vec4 nearer=projectionMatrix*vec4(v.xy,v.z+ownLift,1.);gl_Position.z=nearer.z/nearer.w*gl_Position.w;
  // A hair is finer than a pixel. Where many lie over each other each is drawn as wide as can be drawn and as many fewer of them, others in each of the drawings a still picture is the mean of; the ones
  // nearest to the eye stay longest. Single ones before the wall are all drawn, each as faint as it is fine.
  // Whether a hair is drawn is asked once for all of it, at its middle: a part of it sent away would be drawn out across the picture.
  float far_=-(viewMatrix*vec4(texelFetch(ownPlace,spot(id,K/2),0).xyz,1.)).z,whole_=min(1.,2.*full_/(ownLeast*2.*far_/(projectionMatrix[1][1]*pixels)));bool fly=(kind&18)>0;
  if(!fly&&chance(float(id)*1.7+977.*ownTurn+3.)>whole_*((kind&1)>0?ownFront:1.))gl_Position=vec4(2.,2.,2.,1.);
  vLight=vec4(c.rgb,fly?min(1.,r/half_):1.);vAlong=vec2(float(id/ROWS)*${FINE}.+.5+s*${FINE-1}.,float(id%ROWS)+.5);
}`
const drawn=`
centroid varying vec4 vLight;centroid varying vec2 vAlong;uniform sampler2D ownFine;uniform vec3 ownFollows;uniform vec4 ownLook;uniform vec2 ownSize;
void main(){
  // Lighter and darker as the picture is where this hair lies in it; and a darker one is redder, as they are there.
  gl_FragColor=vec4(vLight.rgb*exp2((texture2D(ownFine,vAlong*ownSize).r*255.-128.)/64.*ownFollows*ownLook.w),vLight.a);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`

// The lamp's shadow is theirs too: a fair sample of them, as much wider as they are fewer. What lies close to the head shades it in another way (long.js).
const cast=`
uniform highp sampler2D ownPlace;uniform highp sampler3D headField;uniform mat4 toHead;uniform vec3 fieldLow,fieldSpan;uniform float ownCast;
varying vec2 vDepth;
${own}
void main(){
  int id=gl_InstanceID,k=int(position.x+.5);
  vec3 p=texelFetch(ownPlace,spot(id,k),0).xyz,a=texelFetch(ownPlace,spot(id,max(k-1,0)),0).xyz,b=texelFetch(ownPlace,spot(id,min(k+1,K-1)),0).xyz;
  vec3 h=((toHead*vec4(p,1.)).xyz-fieldLow)/fieldSpan;
  float clear_=any(lessThan(h,vec3(0.)))||any(greaterThan(h,vec3(1.)))?.05:texture(headField,h).r;
  vec4 v=viewMatrix*vec4(p,1.);vec3 w=(viewMatrix*vec4(b-a,0.)).xyz;
  v.xy+=normalize(vec2(-w.y,w.x)+1e-9)*position.y*ownCast*smoothstep(.018,.026,clear_);
  gl_Position=projectionMatrix*v;vDepth=gl_Position.zw;
}`
// Every so many points stand for all of them where only the shade of the whole matters.
const poured=`precision highp float;precision highp int;precision highp sampler2D;
uniform sampler2D ownPlace;uniform vec3 hairLow;uniform float hairCell,ownEach,ownSpace;uniform int hairGrid,hairAcross,ownCount;
out vec2 mine;out float load;
${own}
void main(){
#ifdef WIDE
  float big=4.;
#else
  float big=1.;
#endif
  int n=int(float(gl_VertexID)*ownEach),k=(n*7)%(K-1),id=n/(K-1),G=hairGrid/int(big);
  vec3 a=texelFetch(ownPlace,spot(id,k),0).xyz,b=texelFetch(ownPlace,spot(id,k+1),0).xyz,g=(mix(a,b,chance(float(n)+.3))-hairLow)/(hairCell*big)-.5;
  float z=floor(g.z+chance(float(gl_VertexID)));vec2 f=floor(g.xy+.5);
  load=distance(a,b)*ownEach*ownSpace/(hairCell*hairCell*hairCell*big*big*big);
  bool lost=id>=ownCount||any(lessThan(f,vec2(1.)))||any(greaterThan(f,vec2(float(G-2))))||z<0.||z>float(G-1);
  int layer=int(z);
#ifdef WIDE
  vec2 within=vec2(float(layer%4),float(layer%16/4))*float(G);layer=hairGrid+layer/16;
#else
  vec2 within=vec2(0.);
#endif
  vec2 tile=vec2(float(layer%hairAcross),float(layer/hairAcross))*float(hairGrid)+within,size=vec2(float(hairGrid*hairAcross),float(hairGrid*((hairGrid+hairAcross-1)/hairAcross)));
  mine=tile+g.xy+.5;
  gl_Position=lost?vec4(2.,2.,2.,1.):vec4((tile+f+.5)/size*2.-1.,0.,1.);
  gl_PointSize=3.;
}`

// `hung`: the guides and wisps that were made for it (hair_hang.py); older hair is held by the locks of long.js.
export async function load(stage,long,data,hung){
  const note=data.own
  if(!note||!long)return null
  const r=await fetch(`/lab/hair/${stage.id}/own.bin?${note.hairs}-${note.made??''}`,{cache:'no-cache'})
  if(!r.ok)throw new Error(`The hairs of ${stage.id} are missing (own.bin); run thrum_pipeline.sculpt.joint.hair_traced again`)
  return new Strands(stage,long,note,await r.arrayBuffer(),hung?new Carriers(long,long.guides,hung):null)
}

export class Strands{
  constructor(stage,long,note,raw,carriers=null){
    if(note.points!==P)throw new Error('own.bin has other points than strands.js')
    Object.assign(this,{stage,long,note,carriers})
    const n=this.count=note.hairs,cols=Math.ceil(n/ROWS),from=new Int16Array(raw,0,4*P*n),hold=new Float32Array(raw,8*P*n,4*n),dye=note.dyed?new Uint8Array(raw,8*P*n+16*n,4*KL*n):null
    if(note.dyed){ // hair grows no further into the face than in that picture
      const a=stage.body.geometry.attributes.scalp,grows=new Uint8Array(raw,8*P*n+16*n+4*KL*n+FINE*n);if(grows.length===a.count){for(let i=0;i<a.count;i++)a.array[4*i]=grows[i];a.needsUpdate=true}else console.warn('The hair of this character was followed on another body (own.bin)')
    }
    const rest=new Int16Array(4*P*cols*ROWS),held=new Float32Array(4*cols*ROWS),dyed=new Uint8Array(4*KL*cols*ROWS).fill(128),fine=new Uint8Array(FINE*cols*ROWS).fill(128),thin=note.dyed?new Uint8Array(raw,8*P*n+16*n+4*KL*n,FINE*n):null
    for(let i=0;i<n;i++){const c=Math.floor(i/ROWS),r=i%ROWS;rest.set(from.subarray(4*P*i,4*P*(i+1)),4*(r*P*cols+c*P));held.set(hold.subarray(4*i,4*i+4),4*(r*cols+c));if(dye){dyed.set(dye.subarray(4*KL*i,4*KL*(i+1)),4*(r*KL*cols+c*KL));fine.set(thin.subarray(FINE*i,FINE*(i+1)),r*FINE*cols+c*FINE)}}
    this.rest=Object.assign(new T.DataTexture(rest,P*cols,ROWS,T.RGBAIntegerFormat,T.ShortType),{internalFormat:'RGBA16I',needsUpdate:true})
    this.hold=Object.assign(new T.DataTexture(held,cols,ROWS,T.RGBAFormat,T.FloatType),{needsUpdate:true})
    this.dye=Object.assign(new T.DataTexture(dyed,KL*cols,ROWS,T.RGBAFormat,T.UnsignedByteType),{needsUpdate:true})
    this.fine=Object.assign(new T.DataTexture(fine,FINE*cols,ROWS,T.RedFormat,T.UnsignedByteType),{minFilter:T.LinearFilter,magFilter:T.LinearFilter,unpackAlignment:1,needsUpdate:true})
    const target=(wide,type,count=1)=>new T.WebGLRenderTarget(wide*cols,ROWS,{count,type,format:T.RGBAFormat,minFilter:T.NearestFilter,magFilter:T.NearestFilter,depthBuffer:false,generateMipmaps:false})
    this.place=target(P,T.FloatType);this.colour=target(P,T.HalfFloatType);this.lit=target(KL,T.HalfFloatType,3)
    for(const t of [this.place,this.colour,this.lit])t.scissorTest=true
    const v=value=>({value}),look=note.look??{},base=long.uniforms
    const u=this.uniforms={...base,ownRest:v(this.rest),ownHold:v(this.hold),ownPlace:v(this.place.texture),ownColour:v(this.colour.texture),ownLight:v(this.lit.textures[0]),ownRoom:v(this.lit.textures[1]),ownShine:v(this.lit.textures[2]),
      ownCount:v(n),ownScale:v(note.scale),ownAbsorbs:v(new T.Vector3(...(look.absorbs??base.absorbs.value.toArray()))),ownTint:v(new T.Vector3(...(look.tint??[1,1,1]))),ownDye:v(this.dye),ownFine:v(this.fine),ownSize:v(new T.Vector2(1/(FINE*cols),1/ROWS)),ownDyed:v(1),ownCommon:v(new T.Vector3(...(look.common??[0,0,0]))),ownFollows:v(new T.Vector3(...(look.follows??[1,1,1]))),ownSun:v(look.sun??1),ownStray:v(look.stray??.1),ownLow:v(.2),
      // how much of the room's light all of the hair together sends back; how much a hair mirrors, white; and in its own colour; and how much of what the picture says of light and dark strands is laid on
      ownLook:v(new T.Vector4(...(look.parts??[1,.0486,.3,1]))),ownThick:v(HAIR),ownLeast:v(.7),ownTurn:v(0),ownFront:v(1.6),ownLift:v(.0006),ownEach:v(1),ownSpace:v(2*HAIR)}
    if(carriers){u.clumpPlace=v(carriers.place.textures[0]);u.clumpSide=v(carriers.place.textures[1])}
    const pass=(fragmentShader,vertexShader=quad,extra={})=>new T.ShaderMaterial({glslVersion:T.GLSL3,uniforms:u,vertexShader:'precision highp float;'+vertexShader,fragmentShader,depthTest:false,depthWrite:false,blending:T.NoBlending,toneMapped:false,...extra})
    const locks=carriers?{points:carriers.points,rows:carriers.rows}:{points:long.size.points,rows:long.shape.height},add={blending:T.CustomBlending,blendEquation:T.AddEquation,blendSrc:T.OneFactor,blendDst:T.OneFactor,transparent:true}
    this.put=pass(placed(locks));this.paint=pass(painted)
    this.pour=pass(pourFragment,poured,add);this.pourWide=long.pourWide?pass(pourFragment,'\n#define WIDE\n'+poured,add):null
    this.shade=new T.ShaderMaterial({glslVersion:T.GLSL3,uniforms:{...u,clumpPlace:v(this.place.texture),clumps:v(n)},vertexShader:'precision highp float;'+quad,
      fragmentShader:shade(P).replace(books(P),own+'\nivec2 page(int a,int b){return ivec2(0);}').replace(/int at=\d+\*k;/,`int at=${LIT}*k;`).replaceAll('STEPS','7').replaceAll('REACH','6').replaceAll('KEYS','3').replaceAll('SIDES','8').replaceAll('GROW','1.7'),depthTest:false,depthWrite:false,blending:T.NoBlending,toneMapped:false})
    const some=()=>{const g=new T.BufferGeometry();g.setDrawRange(0,1);const o=new T.Points(g,this.pour);o.frustumCulled=false;return o}
    this.drops=some()
    const {p,index}=ribbon(P,1),g=new T.InstancedBufferGeometry();g.setAttribute('position',p);g.setIndex(index);g.instanceCount=n
    this.mesh=new T.Mesh(g,new T.ShaderMaterial({uniforms:u,vertexShader:strip,fragmentShader:drawn,side:T.DoubleSide,alphaToCoverage:true}))
    this.mesh.name='Her own hair';this.mesh.frustumCulled=false
    this.mesh.onBeforeRender=(_,scene,camera)=>long.recheck(camera)
    stage.scene.add(this.mesh)
    const few=Math.min(CASTS,n),c=ribbon(P,2),s=new T.InstancedBufferGeometry();s.setAttribute('position',c.p);s.setIndex(c.index);s.instanceCount=few
    u.ownCast=v(HAIR*n/few)
    this.caster=new T.Mesh(s,new T.ShaderMaterial({vertexShader:'void main(){gl_Position=vec4(2.,2.,2.,1.);}',fragmentShader:'void main(){gl_FragColor=vec4(0.);}'}))
    Object.assign(this.caster,{name:'Shadow of her own hair',frustumCulled:false,castShadow:true,customDepthMaterial:new T.ShaderMaterial({uniforms:u,vertexShader:cast,fragmentShader:castFragment,side:T.DoubleSide})})
    long.caster.castShadow=false
    stage.scene.add(this.caster)
    stage.lens?.turns.push(this.turn=i=>{u.ownTurn.value=i})
  }

  // After the locks are where they are now.
  places(){
    const {long}=this
    this.carriers?.step()
    this.part(this.place,P)
    long.render(long.sheet,this.put,this.place)
  }
  // Only the columns that are in use.
  part(target,wide){target.scissor.set(0,0,wide*Math.ceil(this.mesh.geometry.instanceCount/ROWS),ROWS)}
  pours(){
    const {long,uniforms:u}=this,all=this.mesh.geometry.instanceCount*(P-1),most=600000
    u.ownEach.value=Math.max(1,all/most);u.ownSpace.value=2*HAIR*this.count/this.mesh.geometry.instanceCount
    this.drops.geometry.setDrawRange(0,Math.min(all,most))
    long.render(this.drops,this.pour,long.volume,true);if(this.pourWide)long.render(this.drops,this.pourWide,long.volume)
  }
  lights(){
    const {long}=this
    this.part(this.lit,KL);long.render(long.sheet,this.shade,this.lit)
    this.part(this.colour,P);long.render(long.sheet,this.paint,this.colour)
  }
  // Fewer and thicker ones when the head is small in the picture.
  far(share){
    const some=(this.stage.lens?.times??1)>1?this.count:Math.max(20000,Math.round(this.count*Math.min(1,share)))
    this.mesh.geometry.instanceCount=some;this.uniforms.ownThick.value=HAIR*(this.count/some)**.8
  }
  show(on){this.mesh.visible=this.caster.visible=on}
  dispose(){
    const q=this.stage.lens?.turns;if(q?.includes(this.turn))q.splice(q.indexOf(this.turn),1)
    for(const m of [this.mesh,this.caster]){m.removeFromParent();m.geometry.dispose();m.material.dispose();m.customDepthMaterial?.dispose()}
    this.long.caster.castShadow=true;this.drops.geometry.dispose();this.carriers?.dispose()
    for(const m of [this.put,this.paint,this.pour,this.pourWide,this.shade])m?.dispose()
    for(const t of [this.place,this.colour,this.lit,this.rest,this.hold,this.dye,this.fine])t.dispose()
  }
}
