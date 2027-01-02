// The moving face. Adds up about a hundred of Google's face numbers on the graphics card, closes the lids exactly on the eyeball whatever the
// expression, and turns the shading with the skin. One picture holds how far every body vertex has moved, so anything may read it.
// Data: thrum_pipeline/sculpt/joint/expressions.py. What drives the numbers: expressions.js.

import * as T from 'three'

const WIDE=512 // the body's vertices as a picture, one texel each: vertex i sits at (i%512, i/512)
const GAP=.00017,SHUT=.0004 // metres between lid and eyeball: never less than the first, so that a flat triangle between two lid points clears the round eye; the second while a lid is closed
const FOLLOW=[.75,.3] // how far the upper and lower lid turn with the eye when it looks up or down. Upper: 30 of 40 degrees in healthy lids (repub.eur.nl/pub/9595). Lower: by eye
const THICK=.001 // metres of lid that always stay between the skin and the eye; where a lid is thinner at rest, it keeps its own thickness
const EASE=.0006 // metres over which the eye's push on the lid begins, so that no edge shows where it starts
const MEET=.05 // where closed lids meet, as a share of the opening from below. In pictures of two people closing their eyes the lower lid rose 0 to 5 percent
const FRONT=new T.Vector3(0,0,1)
const KINDS={int16:Int16Array,int32:Int32Array,uint32:Uint32Array,uint8:Uint8Array,float32:Float32Array}
const mix=(a,b,t)=>a+(b-a)*t,clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x))

async function read(base,what){
  const say=()=>new Error(`${what} is missing. Build it with thrum_pipeline.sculpt.joint.expressions.`)
  const [a,b]=await Promise.all([fetch(base+'.json',{cache:'no-cache'}),fetch(base+'.bin',{cache:'no-cache'})]).catch(()=>{throw say()})
  if(!a.ok||!b.ok||/html/.test(a.headers.get('content-type')??''))throw say()
  const about=await a.json(),raw=await b.arrayBuffer(),out={about}
  for(const [k,{type,shape,at}] of Object.entries(about.arrays))out[k]=new KINDS[type](raw,at,shape.reduce((p,n)=>p*n,1))
  return out
}
const along=(rise,n,gaze)=>{const a=Math.min(17.999,Math.acos(clamp(n.dot(gaze),-1,1))*57.29578/5),k=Math.floor(a);return mix(rise[k],rise[k+1],a-k)}
// A lid is too thick to follow the rim of the cornea, so it spreads the bulge out.
const spread=rise=>rise.map((v,k)=>Math.max(v,rise[Math.max(k,9)]+(rise[0]-rise[9])*(.5+.5*Math.cos(Math.PI*Math.min(1,k/9.6)))))

import {animationRoot} from './animation.js'
const spaces=new Map()
export async function loadFace(id){
  const root=animationRoot(id)+'/lab/expressions/'
  if(!spaces.has(root))spaces.set(root,read(root+'space','The set of face movements').catch(e=>{spaces.delete(root);throw e}))
  // How this person's face rests in their own portrait, if that has been read (rest_pose.py): small amounts of single movements.
  const rest=animationRoot(id)?null:fetch(`${root}${id}/rest.json`,{cache:'no-cache'}).then(r=>r.ok&&!/html/.test(r.headers.get('content-type')??'')?r.json():null).catch(()=>null)
  const [space,own,pose]=await Promise.all([spaces.get(root),read(`${root}${id}/face`,`The face data of “${id}”`),rest])
  return {space,own,rest:pose}
}

const FULL='void main(){gl_Position=vec4(vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.),0.,1.);}'
const HEAD='precision highp float;precision highp int;precision highp sampler2D;precision highp isampler2D;precision highp usampler2D;precision highp isampler2DArray;out vec4 result;\n'
const place=v=>`ivec2(${v}%${WIDE},${v}/${WIDE})`

export class Face{
  constructor(renderer,body,skeleton,{space,own}){
    const A=space.about,geo=body.geometry,count=geo.attributes.position.count
    if(count!==A.vertices||own.about.vertices!==count)throw new Error('The face data belongs to another build of this body. Build it again.')
    Object.assign(this,{renderer,space,own,count,names:A.shapes,size:A.numbers.length,numbers:A.numbers})
    this.high=Math.ceil(count/WIDE)
    this.psi=new Float32Array(this.size)  // the face as numbers, set by the driver each frame
    this.still=new Float32Array(this.size) // how much of that is only how this person's face rests: it brings no folds of an expression with it
    this.filmed=new Float32Array(this.size) // and how much was read from films of this person: that brings its own folds and lids, not those of the photographs
    this.valley=own.about.film_beside?1:0 // how deep the photographs' folds are cut into a lower face read from a film: as deep as they are, where the films' shapes were learned beside them (dense.py)
    this.mooded=new Float32Array(this.size) // how much of psi whole expressions brought: they show the finest folds of their own photographs (living.js)
    this.looked=0                         // how far up the eyes looked in that film, in radians: numbers read from it have the lids where they followed them already
    this.shut=[0,0]                       // left, right: 0 as the expression has the lids, 1 closed
    this.gaze=[new T.Vector3(0,0,1),new T.Vector3(0,0,1)] // where each eyeball points, resting body space
    this.jaw={turn:new T.Quaternion(),move:new T.Vector3(),hinge:new T.Vector3().fromArray(own.about.hinge),drop:0}
    this.spans=[];let row=0
    for(const [name,[n]] of Object.entries(A.regions)){this.spans.push([name,row,n]);row+=n}
    this.awake=false
    this.corrected=!!own.relief           // off: the face as Google's numbers alone have it
    this.likeness()
    this.eyes=['left','right'].map(s=>this.eye(s))
    this.skin(geo,skeleton)
    this.passes()
    this.uniforms={faceMove:{value:this.move.texture},faceTurn:{value:this.turn.texture},faceDeep:{value:1}}
    // For any shader: how far the face has moved a body vertex, in the resting body, before the bones.
    this.glsl=`uniform highp sampler2D faceMove,faceTurn;
vec3 faceAt(int vertex){return texelFetch(faceMove,${place('vertex')},0).xyz;}
vec3 faceTurnAt(int vertex){return texelFetch(faceTurn,${place('vertex')},0).xyz;}
float faceShadeAt(int vertex){return texelFetch(faceTurn,${place('vertex')},0).w;}` // how much less light gets in than at rest, as a logarithm
  }

  // ---- data for the card
  picture(array,format,type,internal,w=WIDE,h=this.high){
    const t=new T.DataTexture(array,w,h,format,type)
    if(internal)t.internalFormat=internal
    t.minFilter=t.magFilter=T.NearestFilter
    t.unpackAlignment=1
    t.needsUpdate=true
    return t
  }

  skin(geo,skeleton){
    const {space,own,count,high}=this,N=WIDE*high,where=new Int32Array(4*N).fill(-1),ring=new Uint32Array(4*N),rest=new Float32Array(4*N)
    const P=geo.attributes.position.array,J=geo.attributes.skinIndex.array,G=geo.attributes.skinWeight.array,jaw=skeleton.bones.findIndex(b=>b.name==='Jaw')
    space.face.forEach((v,i)=>{for(let k=0;k<3;k++)where[4*v+k]=space.where[3*i+k];for(let k=0;k<4;k++)ring[4*v+k]=space.ring[4*i+k]})
    own.lid_vertex.forEach((v,i)=>{where[4*v+3]=own.lid_slot[i]})
    for(let v=0;v<count;v++){
      for(let k=0;k<3;k++)rest[4*v+k]=P[3*v+k]
      for(let k=0;k<4;k++)if(J[4*v+k]===jaw)rest[4*v+3]+=G[4*v+k]
    }
    Object.assign(this,{where,rest})
    this.whereMap=this.picture(where,T.RGBAIntegerFormat,T.IntType,'RGBA32I')
    this.ringMap=this.picture(ring,T.RGBAIntegerFormat,T.UnsignedIntType,'RGBA32UI')
    this.restMap=this.picture(rest,T.RGBAFormat,T.FloatType)
    this.sets=this.spans.map(([name,row,n])=>{
      const a=space[name],points=a.length/3/n,w=Math.ceil(Math.sqrt(points)),h=Math.ceil(points/w),full=new Int16Array(4*w*h*n) // three.js cannot send three-channel integers
      for(let k=0;k<n;k++)for(let i=0,q=3*points*k,o=4*w*h*k;i<points;i++,q+=3,o+=4){full[o]=a[q];full[o+1]=a[q+1];full[o+2]=a[q+2]}
      const t=new T.DataArrayTexture(full,w,h,n)
      Object.assign(t,{format:T.RGBAIntegerFormat,type:T.ShortType,internalFormat:'RGBA16I',minFilter:T.NearestFilter,magFilter:T.NearestFilter,unpackAlignment:1,needsUpdate:true})
      return {name,row,n,points,w,map:t,data:a}
    })
    // Lid points: 16 weights each, and what keeps them out of the eye.
    const L=own.lid_weight.length/16,W=5*Math.floor(2048/5),lids=new Float32Array(4*W*Math.ceil(5*L/W))
    for(let i=0;i<L;i++)for(let k=0;k<16;k++)lids[20*i+k]=own.lid_weight[16*i+k]/16384
    own.lid_vertex.forEach((v,i)=>{ // is this point in front of the eye at rest, and how much lid lies between
      const s=own.lid_slot[i],e=this.eyes[s&1],n=new T.Vector3(P[3*v],P[3*v+1],P[3*v+2]).sub(e.C),r=n.length()
      n.divideScalar(r)
      lids[20*(s>>1)+16]=n.z>.15&&r>this.height(e,n,FRONT)-.0001?1:0
      lids[20*(s>>1)+17]=Math.min(THICK,r-this.soft(e,n,FRONT)-EASE)
    })
    this.lids=lids
    this.lidWide=W
    this.lidMap=this.picture(lids,T.RGBAFormat,T.FloatType,null,W,lids.length/4/W)
  }

  // What this person's pictures show beyond Google's numbers: for each of their own expressions how much further each point goes, folds and full cheeks
  // included, and how much further the lids. An expression counts by how much of it is in the face right now, whoever put it there: each region is
  // explained as a sum of the person's own expressions.
  likeness(){
    const {own,spans,size}=this,M=own.relief?own.about.own.length:0,C=this.space.about.channels.length
    this.kinds=M
    // Lips that roll in (lips_in.py): one layer for each lip, on top of what Google's `LipsIn` does. press: how much of LipsIn is in the face.
    this.press=0
    this.rolls=[0,0]
    this.layers=M+(own.roll?2:0)
    this.habits=new Float32Array(own.film?own.about.arrays.film.shape[0]:0)
    this.shares=[0,1,2].map(()=>new Float32Array(M)) // for folds
    this.moodShares=[0,1,2].map(()=>new Float32Array(M)) // for the finest folds: whole expressions alone
    this.lidShares=[0,1,2].map(()=>new Float32Array(M)) // for the lids: numbers read from films have them right already
    // Numbers read from films raise the photographs' folds as well: all that the photographs show in the upper face. In the lower face the films have brought
    // shapes of their own, which know the cheek but no fold in it, so there the photographs give the folds alone.
    this.folded=[true,true,!own.film] // left, right, lower face
    this.bands=new Float32Array(M)
    this.shades=[0,1,2].map(()=>new Float32Array(M)) // for the light that an expression keeps out: that is the same whoever makes it
    this.sides=[0,1,2].map(i=>{
      const [,row,n]=spans[i],A=[...Array(M)].map((_,m)=>Float32Array.from({length:n},(_,k)=>{let s=0;for(let c=0;c<C;c++)s+=own.shapes[(m*C+c)*size+row+k];return s}))
      const G=A.map(a=>A.map(b=>a.reduce((s,v,k)=>s+v*b[k],0))),most=Math.max(0,...G.map((g,m)=>g[m]))
      return {row,n,A,G,calm:.015*most} // an expression that hardly uses a region says little about it
    })
  }
  share(){
    const {psi,still,filmed,mooded,shares,shades,lidShares:lids,folded}=this
    this.explain(shades,k=>psi[k]-still[k])
    if(filmed.some(v=>v))this.explain(lids,k=>psi[k]-still[k]-filmed[k]);else lids.forEach((w,i)=>w.set(shades[i]))
    this.explain(this.moodShares,k=>mooded[k])
    shares.forEach((w,i)=>w.set((folded[i]?shades:lids)[i]))
    this.bands.fill(0)
    if(this.own.relief_band)for(let m=0;m<this.kinds;m++)this.bands[m]=this.valley*Math.max(0,shades[2][m]-shares[2][m])
  }
  explain(shares,number){
    const {sides,kinds}=this
    sides.forEach(({row,n,A,G,calm},i)=>{
      const w=shares[i],b=this.b1??=new Float32Array(32),chance=1/Math.sqrt(n)
      if(!this.corrected){w.fill(0);return}
      // Every expression goes along with any face a little, by chance: 1/√n is what two directions in n numbers have in common. Only what goes beyond that counts, or
      // a smile is read as some anger and some doubt too and gets their folds. What is left is scaled back, so that a pure expression stays whole.
      let all=0;for(let k=0;k<n;k++)all+=number(row+k)**2
      for(let m=0;m<kinds;m++){let s=0;const a=A[m];for(let k=0;k<n;k++)s+=a[k]*number(row+k);b[m]=s-chance*Math.sqrt(all*G[m][m]);w[m]*=1-chance}
      for(let turn=0;turn<10;turn++)for(let m=0;m<kinds;m++){let s=b[m];const g=G[m];for(let j=0;j<kinds;j++)if(j!==m)s-=g[j]*w[j];w[m]=Math.max(0,Math.min(1.25,s/(g[m]+calm+1e-9)))}
      for(let m=0;m<kinds;m++)w[m]=Math.min(1.25,w[m]/(1-chance))
    })
  }

  // What this person's films show beyond Google's numbers while the lower face moves (dense.py): the fold from the nose to the corner of the mouth, the cheek
  // that fills, the chin that is pushed up. A rule learned from the same films says how much of each such shape goes with the numbers read from them. It takes
  // the positive and the negative part of each number as well, because skin folds one way only.
  habit(){
    const {own,filmed,habits:h}=this
    h.fill(0)
    if(!h.length||!this.corrected)return
    const [,row,n]=this.spans[2],R=own.film_rule,most=own.about.film_most??1.15
    for(let k=0;k<n;k++){const v=filmed[row+k],part=v>0?n+k:2*n+k;if(v)for(let s=0,o=0;s<h.length;s++,o+=3*n)h[s]+=v*(R[o+k]+R[o+part])}
    for(let s=0;s<h.length;s++)h[s]=clamp(h[s],-most,most)
  }

  // How far each lip is rolled in. Where a smile has thinned the red already there is less to fold, and lips pushed out have more.
  roll(){
    const {own,psi,press:w,rolls}=this
    rolls.fill(0)
    if(!own.roll||w<=0)return
    own.about.roll.red_mm.forEach(([calm,pressed],i)=>{let now=calm;for(let k=0,o=i*this.size;k<this.size;k++)now+=psi[k]*own.roll_red[o+k];rolls[i]=w*clamp(now/mix(calm,pressed,w),.3,1.3)})
  }

  passes(){
    const {sets,renderer}=this,kind=renderer.extensions.has('EXT_color_buffer_float')?T.FloatType:T.HalfFloatType
    const target=()=>new T.WebGLRenderTarget(WIDE,this.high,{type:kind,format:T.RGBAFormat,minFilter:T.NearestFilter,magFilter:T.NearestFilter,depthBuffer:false,generateMipmaps:false})
    this.move=target()
    this.turn=target()
    const sum=(s,i)=>`if(at.${'xyz'[i]}>=0){ivec2 q=ivec2(at.${'xyz'[i]}%${s.w},at.${'xyz'[i]}/${s.w});for(int k=0;k<${s.n};k++)d+=${s.name}Now[k]*vec3(texelFetch(${s.name}Set,ivec3(q,k),0).xyz);}`
    const u=this.u={where:{value:this.whereMap},rest:{value:this.restMap},lids:{value:this.lidMap},jawTurn:{value:new T.Matrix3()},jawMove:{value:new T.Vector3()},
      lidMove:{value:Array.from({length:32},()=>new T.Vector3())},ball:{value:[new T.Vector4(),new T.Vector4()]},gazes:{value:this.gaze},rise:{value:new Float32Array(38)},over:{value:new Float32Array(38)}}
    for(const s of sets){u[s.name+'Set']={value:s.map};u[s.name+'Now']={value:new Float32Array(s.n)}}
    const M=this.layers,own=this.kinds,S=this.habits.length,{face}=this.space,high=this.reliefHigh=Math.ceil((face.reduce((m,v)=>Math.max(m,v),0)+1)/WIDE)
    if(S){
      const {film}=this.own,full=this.filmData=new Int16Array(4*WIDE*high*S)
      for(let k=0,q=0;k<S;k++)for(let i=0;i<face.length;i++,q+=3){const o=4*(k*WIDE*high+face[i]);full[o]=film[q];full[o+1]=film[q+1];full[o+2]=film[q+2]}
      const t=this.filmMap=new T.DataArrayTexture(full,WIDE,high,S)
      Object.assign(t,{format:T.RGBAIntegerFormat,type:T.ShortType,internalFormat:'RGBA16I',minFilter:T.NearestFilter,magFilter:T.NearestFilter,unpackAlignment:1,needsUpdate:true})
      u.film={value:t};u.filmNow={value:this.habits}
    }
    if(M){
      const {relief,relief_low,shade,roll,roll_dark}=this.own,full=new Int16Array(4*WIDE*high*M)
      for(let m=0;m<M;m++){
        const k=m<own?m:m-own,from=m<own?relief:roll,dark=m<own?shade:roll_dark
        for(let i=0,q=3*k*face.length;i<face.length;i++,q+=3){const o=4*(m*WIDE*high+face[i]);full[o]=from[q];full[o+1]=from[q+1];full[o+2]=from[q+2];full[o+3]=(relief_low?.[i]??0)+256*(dark?.[k*face.length+i]??0)}
      }
      const t=this.reliefMap=new T.DataArrayTexture(full,WIDE,high,M)
      Object.assign(t,{format:T.RGBAIntegerFormat,type:T.ShortType,internalFormat:'RGBA16I',minFilter:T.NearestFilter,magFilter:T.NearestFilter,unpackAlignment:1,needsUpdate:true})
      this.reliefData=full
      if(this.own.relief_band){
        const {relief_band:band}=this.own,full=this.bandData=new Int16Array(4*WIDE*high*own)
        for(let m=0,q=0;m<own;m++)for(let i=0;i<face.length;i++,q+=3){const o=4*(m*WIDE*high+face[i]);full[o]=band[q];full[o+1]=band[q+1];full[o+2]=band[q+2]}
        const b=this.bandMap=new T.DataArrayTexture(full,WIDE,high,own)
        Object.assign(b,{format:T.RGBAIntegerFormat,type:T.ShortType,internalFormat:'RGBA16I',minFilter:T.NearestFilter,magFilter:T.NearestFilter,unpackAlignment:1,needsUpdate:true})
        u.band={value:b};u.bandNow={value:this.bands}
      }
      u.relief={value:t};u.reliefNow={value:Array.from({length:M},()=>new T.Vector3())};u.shadeNow={value:Array.from({length:M},()=>new T.Vector3())}
    }
    this.eyes.forEach((e,i)=>this.seat(i,e.radius,e.rise))
    const pass=(uniforms,code)=>new T.RawShaderMaterial({glslVersion:T.GLSL3,uniforms,vertexShader:FULL,fragmentShader:HEAD+code,depthTest:false,depthWrite:false})
    this.adder=pass(u,`uniform isampler2D where;uniform sampler2D rest,lids;uniform mat3 jawTurn;uniform vec3 jawMove,lidMove[32];uniform vec4 ball[2];uniform vec3 gazes[2];uniform float rise[38],over[38];
${sets.map(s=>`uniform isampler2DArray ${s.name}Set;uniform float ${s.name}Now[${s.n}];`).join('\n')}
${M?`uniform isampler2DArray relief;uniform vec3 reliefNow[${M}];`:''}${this.bandMap?`uniform isampler2DArray band;uniform float bandNow[${own}];`:''}${S?`uniform isampler2DArray film;uniform float filmNow[${S}];`:''}
void main(){
  ivec2 here=ivec2(gl_FragCoord.xy);ivec4 at=texelFetch(where,here,0);result=vec4(0.);
  if(all(lessThan(at,ivec4(0))))return;
  vec3 d=vec3(0.);
  ${sets.map(sum).join('\n  ')}
  vec4 r=texelFetch(rest,here,0);
  ${S?`if(here.y<${high})for(int k=0;k<${S};k++)if(abs(filmNow[k])>.002)d+=filmNow[k]*1e-6*vec3(texelFetch(film,ivec3(here,k),0).xyz);`:''}
  ${M?`if(here.y<${high}){
    float low=float(texelFetch(relief,ivec3(here,0),0).w&255)/255.,left=smoothstep(-.005,.005,r.x);vec3 by=vec3(left*(1.-low),(1.-left)*(1.-low),low);
    for(int k=0;k<${M};k++){float w=dot(by,reliefNow[k]);if(w>.002)d+=w*1e-6*vec3(texelFetch(relief,ivec3(here,k),0).xyz);}
    ${this.bandMap?`for(int k=0;k<${own};k++){float w=low*bandNow[k];if(w>.002)d+=w*1e-6*vec3(texelFetch(band,ivec3(here,k),0).xyz);}`:''}
  }`:''}
  if(r.w>0.){ // the jaw bone will turn this point as well, so take that share out first
    mat3 A=mat3(1.-r.w)+r.w*jawTurn;d=inverse(A)*(r.xyz+d-r.w*jawMove)-r.xyz;
  }
  if(at.w>=0){ // lids: first follow the edge, then stay their own thickness above the eye
    int e=at.w&1,i=at.w>>1,o=5*i;ivec2 q=ivec2(o%${this.lidWide},o/${this.lidWide});
    for(int k=0;k<4;k++){vec4 w=texelFetch(lids,q+ivec2(k,0),0);int j=16*e+4*k;d+=w.x*lidMove[j]+w.y*lidMove[j+1]+w.z*lidMove[j+2]+w.w*lidMove[j+3];}
    vec4 lid=texelFetch(lids,q+ivec2(4,0),0);
    if(lid.x>.5){
      vec3 v=r.xyz+d-ball[e].xyz;float far=length(v),a=min(17.999,degrees(acos(clamp(dot(v/far,gazes[e]),-1.,1.)))/5.);int k=int(a)+19*e;
      float bare=mix(rise[k],rise[k+1],fract(a))+${GAP.toFixed(6)},lidded=mix(over[k],over[k+1],fract(a))+lid.y;
      float under=ball[e].w+lidded-far,ease=clamp((under+${EASE.toFixed(6)})/${(2*EASE).toFixed(6)},0.,1.);
      d+=v/far*max(ball[e].w+bare-far,under>${EASE.toFixed(6)}?under:${EASE.toFixed(6)}*ease*ease);
    }
  }
  result=vec4(d,1.);
}`)
    // The normal comes from the surface as it ends up, jaw included, and the jaw bone's own turn is then taken out of it. Bone blending alone gets it
    // wrong wherever the jaw's hold on the skin fades, which shows as a glassy line along the chin.
    this.turner=pass({folds:{value:null},sampleFold:{value:0},where:u.where,rest:u.rest,ring:{value:this.ringMap},moved:{value:this.move.texture},jawTurn:u.jawTurn,jawMove:u.jawMove,...M?{relief:u.relief,shadeNow:u.shadeNow}:{}},`uniform isampler2D where;uniform usampler2D ring;uniform sampler2D rest,moved,folds;uniform float sampleFold;uniform mat3 jawTurn;uniform vec3 jawMove;
${M?`uniform isampler2DArray relief;uniform vec3 shadeNow[${M}];`:''}
mat3 hold(float w){return mat3(1.-w)+w*jawTurn;}
void main(){
  ivec2 here=ivec2(gl_FragCoord.xy);result=vec4(0.);
  if(all(lessThan(texelFetch(where,here,0).xyz,ivec3(0))))return;
  uvec4 k=texelFetch(ring,here,0);ivec2 at[4]=ivec2[4](${['x','y','z','w'].map(c=>place(`int(k.${c})`)).join(',')});vec3 was[4],is[4];
  for(int i=0;i<4;i++){vec4 r=texelFetch(rest,at[i],0);was[i]=r.xyz;is[i]=r.xyz+texelFetch(moved,at[i],0).xyz;if(r.w>0.)is[i]=hold(r.w)*is[i]+r.w*jawMove;}
  vec3 n=cross(was[0]-was[2],was[1]-was[3]),m=cross(is[0]-is[2],is[1]-is[3]);float l=length(n),L=length(m),w=texelFetch(rest,here,0).w;
  if(l<1e-12||L<1e-12)return;
  m/=L;
  if(w>0.)m=normalize(inverse(hold(w))*m);
  float less=0.; // light that this expression keeps from getting in, such as under lowered brows
  ${M?`if(here.y<${high}){
    float low=float(texelFetch(relief,ivec3(here,0),0).w&255)/255.,left=smoothstep(-.005,.005,texelFetch(rest,here,0).x);vec3 by=vec3(left*(1.-low),(1.-left)*(1.-low),low);
    for(int k=0;k<${M};k++){float g=dot(by,shadeNow[k]);if(g>.002)less+=g*float(texelFetch(relief,ivec3(here,k),0).w>>8);}
  }`:''}
  float loss=less/127.;
  // Photograph and film can see the same crease. Count it once.
  if(sampleFold>.5)loss=max(loss,texelFetch(folds,here,0).r);
  result=vec4(m-n/l,-loss); // how the normal changes, and the logarithm of the light
}`)
    this.scene=new T.Scene()
    this.quad=new T.Mesh(new T.BufferGeometry().setAttribute('position',new T.BufferAttribute(new Float32Array(9),3)),this.adder)
    this.quad.frustumCulled=false
    this.scene.add(this.quad)
    this.camera=new T.Camera()
  }

  // ---- lids
  eye(side){
    const {own,space}=this,e=own.about.eyes[side],R=own['rest_'+side],V=()=>new T.Vector3()
    const eye={side,centre:e.centre,C:V().fromArray(e.centre),radius:e.radius,rise:e.rise_mm.map(v=>v/1000),wide:e.opening_mm/space.about.opening_mm,motion:own['motion_'+side],
      rest:Array.from({length:16},(_,i)=>V().fromArray(R,3*i)),target:Array.from({length:16},V),clear:[]}
    eye.over=spread(eye.rise)
    eye.clear=eye.rest.map(p=>{const n=V().copy(p).sub(eye.C),r=n.length();return r-this.soft(eye,n.divideScalar(r),FRONT)})
    return eye
  }

  // How far the eye's surface is from its centre in direction n, and the same as a lid feels it.
  height(eye,n,gaze){return eye.radius+along(eye.rise,n,gaze)}
  soft(eye,n,gaze){return eye.radius+along(eye.over,n,gaze)}
  // Other eyes in the same sockets: rise is how far the front stands out above the ball, in metres, every 5 degrees from its middle.
  seat(i,radius,rise){
    const e=this.eyes[i],u=this.u
    Object.assign(e,{radius,rise:[...rise],over:spread(rise)})
    u.ball.value[i].set(...e.centre,radius);u.rise.value.set(e.rise,19*i);u.over.value.set(e.over,19*i)
  }

  closeLids(i){
    const eye=this.eyes[i],{motion,rest,target,C,wide}=eye,[,row,n]=this.spans[i],{psi}=this,E=this.scratch??=new Float32Array(48),out=this.u.lidMove.value,gaze=this.gaze[i],b=this.shut[i]
    const u=this.v1??=new T.Vector3(),l=this.v2??=new T.Vector3(),q=this.v3??=new T.Vector3(),up=this.v4??=new T.Vector3()
    const F=this.scratchFilm??=new Float32Array(48) // the part of it that was read from films of this person
    E.fill(0);F.fill(0)
    for(let k=0;k<n;k++){const w=psi[row+k],f=this.filmed[row+k];if(w)for(let c=0,o=48*k;c<48;c++){E[c]+=w*motion[o+c];F[c]+=f*motion[o+c]}}
    // How much further the lids go in this person's own pictures of what the face is doing.
    const more=this.more??=new Float32Array(48),{lid_fix:fix}=this.own
    more.fill(0)
    if(fix)for(let m=0;m<this.kinds;m++){const w=this.lidShares[i][m];if(w>.002)for(let c=0,o=48*(2*m+i);c<48;c++)more[c]+=w*fix[o+c]}
    const settle=(j,dir,shut,low)=>{ // put place j on the eye's surface in this direction, with its resting clearance
      dir.sub(C).normalize()
      target[j].copy(C).addScaledVector(dir,Math.max(this.height(eye,dir,gaze)+GAP,this.soft(eye,dir,gaze)+mix(eye.clear[j],SHUT+(low?0:.0001),shut)))
      out[16*i+j].set(target[j].x-rest[j].x-E[3*j],target[j].y-rest[j].y-E[3*j+1],target[j].z-rest[j].z-E[3*j+2])
    }
    const tilt=Math.asin(clamp(gaze.y,-1,1))-this.looked,turn=(p,a)=>{const y=p.y-C.y,z=p.z-C.z,c=Math.cos(a),s=Math.sin(a);p.y=C.y+c*y+s*z;p.z=C.z-s*y+c*z}
    for(const j of [0,8])settle(j,u.set(rest[j].x+E[3*j]+more[3*j],rest[j].y+E[3*j+1]+more[3*j+1],rest[j].z+E[3*j+2]+more[3*j+2]),0)
    let open=0
    for(let j=1;j<8;j++){
      const a=3*j,c=3*(j+8),U=rest[j],L=rest[j+8]
      // An eye that opens less wide also narrows by less: the lids move by a share of this eye's own opening. What was read from a film is in this eye's own millimetres already.
      const part=c=>(wide*(E[a+c]-E[a+24+c])+(1-wide)*(F[a+c]-F[a+24+c]))/2
      const x=(E[a]+E[c])/2,y=(E[a+1]+E[c+1])/2,z=(E[a+2]+E[c+2])/2,dx=part(0),dy=part(1),dz=part(2)
      u.set(U.x+x+dx+more[a],U.y+y+dy+more[a+1],U.z+z+dz+more[a+2]);l.set(L.x+x-dx+more[c],L.y+y-dy+more[c+1],L.z+z-dz+more[c+2])
      up.subVectors(U,L);const tall=up.length();up.divideScalar(tall)
      if(tilt){const a=tilt*Math.sin(Math.PI*j/8);turn(u,FOLLOW[0]*a);turn(l,FOLLOW[1]*a)}
      const gap=q.subVectors(u,l).dot(up)/tall
      if(j===4)open=gap
      // Expressions may ask for less than nothing. From a nearly shut eye on, the lids are led to the line where they meet.
      const s=clamp(1-gap/.14),shut=Math.max(b,s*s*(3-2*s))
      q.copy(l).lerp(u,MEET)
      u.lerp(q,shut).addScaledVector(up,-.00018*shut);l.lerp(q,shut)
      settle(j,u,shut,false);settle(j+8,l,shut,true)
    }
    eye.open=Math.max(0,open)*(1-b)
  }

  // ---- jaw: the turn and shift nearest to how the lower teeth move in the model
  turnJaw(){
    const {own,psi,jaw}=this,[,row,n]=this.spans[2],M=this.m12??=new Float64Array(12),a=own.teeth
    M.fill(0)
    for(let k=0;k<n;k++){const w=psi[row+k];if(w)for(let c=0;c<12;c++)M[c]+=w*a[12*k+c]}
    const F=(this.F??=new T.Matrix3()).set(1+M[0],M[3],M[6],M[1],1+M[4],M[7],M[2],M[5],1+M[8]),R=(this.R??=new T.Matrix3()).copy(F),I=this.I??=new T.Matrix3()
    for(let i=0;i<7;i++){I.copy(R).invert().transpose();for(let c=0;c<9;c++)R.elements[c]=.5*(R.elements[c]+I.elements[c])}
    jaw.turn.setFromRotationMatrix((this.M4??=new T.Matrix4()).setFromMatrix3(R))
    const c=this.teethMiddle,v=this.v5??=new T.Vector3()
    jaw.move.set(M[9],M[10],M[11]).add(v.copy(c).applyMatrix3(F)).sub(v.copy(c).applyMatrix3(R))
  }
  // The jaw as it is really turned, by whoever turns it: a rotation about the hinge, and a shift.
  setJaw(turn,move){
    const {jaw,u}=this,R=u.jawTurn.value.setFromMatrix4((this.M4??=new T.Matrix4()).makeRotationFromQuaternion(turn))
    u.jawMove.value.copy(jaw.hinge).add(move).sub((this.v5??=new T.Vector3()).copy(jaw.hinge).applyMatrix3(R))
  }
  setTeeth(mesh){const m=new T.Vector3(),p=mesh.geometry.attributes.position;for(let i=0;i<p.count;i++)m.add(new T.Vector3().fromBufferAttribute(p,i));this.teethMiddle=m.divideScalar(p.count).sub(this.jaw.hinge)}

  // ---- once a frame. First what the lids and the jaw should do, once psi, shut and gaze are set
  solve(){this.share();this.habit();this.roll();this.closeLids(0);this.closeLids(1);this.turnJaw();this.setJaw(this.jaw.turn,this.jaw.move)}
  // then the skin, once the jaw has its final place
  draw(){
    const {renderer,u}=this
    for(const s of this.sets){const w=u[s.name+'Now'].value;for(let k=0;k<s.n;k++)w[k]=this.psi[s.row+k]*this.space.about.scale[s.row+k]}
    if(this.layers){const n=this.kinds;for(const [q,[a,b,c]] of [[u.reliefNow.value,this.shares],[u.shadeNow.value,this.shades]])for(let m=0;m<this.layers;m++)m<n?q[m].set(a[m],b[m],c[m]):q[m].setScalar(this.rolls[m-n])}
    const old=renderer.getRenderTarget(),shadows=renderer.shadowMap.autoUpdate
    renderer.shadowMap.autoUpdate=false
    for(const [material,target] of [[this.adder,this.move],[this.turner,this.turn]]){this.quad.material=material;renderer.setRenderTarget(target);renderer.render(this.scene,this.camera)}
    renderer.setRenderTarget(old)
    renderer.shadowMap.autoUpdate=shadows
  }

  // The same sum on the processor, for one body vertex: adds how far the face has moved it to d.
  // What this person's pictures and films add at a point to Google's numbers, for the shares the face has now. Metres, added to d.
  beyond(v,d){
    const o=4*v,high=this.reliefHigh,step=4*WIDE*high
    if(!(v<WIDE*high))return d
    let x=0,y=0,z=0
    for(let s=0,p=o;s<this.habits.length;s++,p+=step){const a=this.filmData,g=this.habits[s]*1e-6;if(g){x+=g*a[p];y+=g*a[p+1];z+=g*a[p+2]}}
    if(this.layers){
      const a=this.reliefData,low=(a[o+3]&255)/255,q=clamp((this.rest[o]+.005)/.01),left=q*q*(3-2*q),[A,B,C]=this.shares
      for(let m=0,p=o;m<this.layers;m++,p+=step){const g=(m<this.kinds?(left*A[m]+(1-left)*B[m])*(1-low)+low*C[m]:this.rolls[m-this.kinds])*1e-6;if(g>2e-9){x+=g*a[p];y+=g*a[p+1];z+=g*a[p+2]}}
      const b=this.bandData;if(b)for(let m=0,p=o;m<this.kinds;m++,p+=step){const g=low*this.bands[m]*1e-6;if(g>2e-9){x+=g*b[p];y+=g*b[p+1];z+=g*b[p+2]}}
    }
    d[0]+=x;d[1]+=y;d[2]+=z
    return d
  }
  // As if the lower face stood like this, for whoever wants to know `beyond` before the face moves: numbers beyond rest, and whether a film gave them.
  // Without numbers: back to what it was.
  suppose(low,fromFilm=false){
    const {psi,filmed,still}=this,[,row,n]=this.spans[2],was=this.supposed??=low?{psi:psi.slice(),filmed:filmed.slice()}:null
    if(!was)return
    if(low){psi.set(still);filmed.fill(0);for(let k=0;k<n;k++){psi[row+k]+=low[k];if(fromFilm)filmed[row+k]=low[k]}}
    else{psi.set(was.psi);filmed.set(was.filmed);this.supposed=null}
    this.share();this.habit();this.roll()
  }

  at(v,d){
    const {where,rest,space,psi,u}=this,o=4*v
    if(where[o]<0&&where[o+1]<0&&where[o+2]<0&&where[o+3]<0)return d
    let x=0,y=0,z=0
    for(let i=0;i<3;i++){
      const p=where[o+i]
      if(p<0)continue
      const {data,row,n,points}=this.sets[i],S=space.about.scale
      for(let k=0,q=3*p;k<n;k++,q+=3*points){const w=psi[row+k]*S[row+k];x+=w*data[q];y+=w*data[q+1];z+=w*data[q+2]}
    }
    const w=rest[o+3],X=rest[o],Y=rest[o+1],Z=rest[o+2],more=this.beyond3??=[0,0,0]
    more.fill(0);this.beyond(v,more);x+=more[0];y+=more[1];z+=more[2]
    if(w>0){
      const R=u.jawTurn.value.elements,m=u.jawMove.value,A=this.A??=new T.Matrix3()
      for(let c=0;c<9;c++)A.elements[c]=w*R[c]+(c%4?0:1-w)
      const r=(this.v6??=new T.Vector3()).set(X+x-w*m.x,Y+y-w*m.y,Z+z-w*m.z).applyMatrix3(A.invert())
      x=r.x-X;y=r.y-Y;z=r.z-Z
    }
    const s=where[o+3]
    if(s>=0){
      const e=s&1,q=20*(s>>1),{lids}=this
      for(let k=0;k<16;k++){const g=lids[q+k],m=u.lidMove.value[16*e+k];x+=g*m.x;y+=g*m.y;z+=g*m.z}
      if(lids[q+16]>.5){
        const eye=this.eyes[e],{C}=eye,n=(this.v6??=new T.Vector3()).set(X+x-C.x,Y+y-C.y,Z+z-C.z),r=n.length()
        n.divideScalar(r)
        const under=this.soft(eye,n,this.gaze[e])+lids[q+17]-r,ease=clamp((under+EASE)/(2*EASE)),more=Math.max(this.height(eye,n,this.gaze[e])+GAP-r,under>EASE?under:EASE*ease*ease)
        x+=more*n.x;y+=more*n.y;z+=more*n.z
      }
    }
    d[0]+=x;d[1]+=y;d[2]+=z
    return d
  }

  // A named shape's numbers in one channel: this person's own where there were pictures of it, otherwise the one everybody shares.
  shape(name,channel,own=true){
    const {shapes,channels}=this.space.about,c=channels.indexOf(channel),mine=own?(this.own.about.own??[]).indexOf(name):-1,i=mine<0?shapes.indexOf(name):mine,table=mine<0?this.space.shapes:this.own.shapes
    return i<0||c<0?null:table.subarray((i*channels.length+c)*this.size,(i*channels.length+c+1)*this.size)
  }
  // The left half of its lower face, so that one side of the mouth can do more than the other. The upper face has its own numbers for each side.
  half(name,channel,own=true){
    const {shapes,channels}=this.space.about,n=this.spans[2][2],c=channels.indexOf(channel)-2,mine=own?(this.own.about.own??[]).indexOf(name):-1,i=mine<0?shapes.indexOf(name):mine,table=mine<0?this.space.halves:this.own.halves
    return i<0||c<0||!table?null:table.subarray((i*(channels.length-2)+c)*n,(i*(channels.length-2)+c+1)*n)
  }
  // All 383 of Google's numbers, cut down to the ones used here.
  pick(all,out=new Float32Array(this.size)){const P=this.space.pick,n=all.length;for(let r=0;r<this.size;r++){let s=0;for(let k=0;k<n;k++)s+=P[383*r+k]*all[k];out[r]=s}return out}
  // Millimetres that the present face moves the places people read a face by.
  measure(out={}){const {measures:names}=this.space.about,M=this.space.measures;names.forEach((n,i)=>{let s=0;for(let k=0;k<this.size;k++)s+=M[i*this.size+k]*this.psi[k];out[n]=s});return out}

  // ---- the materials that show it
  edit=s=>{
    Object.assign(s.uniforms,this.uniforms)
    s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\n'+this.glsl)
      .replace('#include <morphnormal_vertex>','#include <morphnormal_vertex>\nobjectNormal=normalize(objectNormal+faceTurnAt(gl_VertexID));')
      .replace('#include <morphtarget_vertex>','#include <morphtarget_vertex>\ntransformed+=faceAt(gl_VertexID);')
  }
  // The skin itself also loses the light that an expression keeps out. That was read from photographs as how much darker the finished light is, so it goes onto the finished light:
  // earlier on, the skin's own scattering would redden it a second time.
  shown=s=>{
    this.edit(s)
    // A recorded fold can supply the loss even without a still expression atlas.
    s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\ncentroid varying float vFaceShade;').replace('#include <morphtarget_vertex>','#include <morphtarget_vertex>\nvFaceShade=faceShadeAt(gl_VertexID);')
    const at='#include <aomap_fragment>',f=s.fragmentShader.replace('#include <common>','#include <common>\ncentroid varying float vFaceShade;uniform float faceDeep;')
    s.fragmentShader=f.includes(at)?f.replace(at,at+'\n{float kept=exp(faceDeep*vFaceShade);reflectedLight.indirectDiffuse*=kept;reflectedLight.directDiffuse*=kept;reflectedLight.directSpecular*=kept;reflectedLight.indirectSpecular*=kept;}'):f.replace('#include <map_fragment>','#include <map_fragment>\ndiffuseColor.rgb*=exp(faceDeep*vFaceShade*vec3(.90,1.02,1.04));')
  }

  // Something small that hangs on the lids, such as the water line. weights: 16 per vertex, for the 16 places of that eye.
  hang(mesh,i,weights,sink=0){
    const n=weights.length/16,was=mesh.material,geo=mesh.geometry
    for(let k=0;k<4;k++){const a=new Float32Array(4*n);for(let v=0;v<n;v++)a.set(weights.subarray(16*v+4*k,16*v+4*k+4),4*v);geo.setAttribute('_lid'+k,new T.BufferAttribute(a,4))}
    const shift={value:Array.from({length:16},()=>new T.Vector3())},deep={value:0},middle={value:this.eyes[i].C}
    const m=mesh.material=was.clone()
    m.onBeforeCompile=s=>{
      Object.assign(s.uniforms,{lidShift:shift,lidDeep:deep,lidMiddle:middle})
      s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>\n${[0,1,2,3].map(k=>`attribute vec4 _lid${k};`).join('')}uniform vec3 lidShift[16],lidMiddle;uniform float lidDeep;`)
        .replace('#include <morphtarget_vertex>',`#include <morphtarget_vertex>\n${[0,1,2,3].map(k=>['x','y','z','w'].map((c,j)=>`transformed+=_lid${k}.${c}*lidShift[${4*k+j}];`).join('')).join('\n')}\ntransformed-=lidDeep*normalize(transformed-lidMiddle);`)
    }
    m.customProgramCacheKey=()=>'hangs-on-lids'
    return {step:()=>{const e=this.eyes[i];for(let j=0;j<16;j++)shift.value[j].subVectors(e.target[j],e.rest[j]);deep.value=sink*clamp(1-e.open/.12)},
      undo:()=>{mesh.material=was;m.dispose();for(let k=0;k<4;k++)geo.deleteAttribute('_lid'+k)}}
  }

  dispose(){for(const t of [this.whereMap,this.ringMap,this.restMap,this.lidMap,...this.reliefMap?[this.reliefMap]:[],...this.filmMap?[this.filmMap]:[],...this.bandMap?[this.bandMap]:[],...this.sets.map(s=>s.map),this.move,this.turn,this.adder,this.turner,this.quad.geometry])t.dispose()}
}
