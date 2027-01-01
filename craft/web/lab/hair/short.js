// Brows, lashes, beard and down: each hair is one curve that stands on a triangle of skin and turns with it.
// A hair is narrower than a pixel from most distances, so it is drawn at least MIN pixels wide and made as much fainter.

import * as T from 'three'
import {glsl as lightGlsl} from './light.js'
import {probeGlsl} from './probe.js'

const MIN=1.05
const KINDS={brow:{rows:9,order:3},lash:{rows:11,order:5},beard:{rows:9,order:3},down:{rows:4,order:2}}

function ribbon(rows){
  const p=[],index=[]
  for(let i=0;i<rows;i++)p.push(i/(rows-1),-1,0,i/(rows-1),1,0)
  for(let i=0;i<rows-1;i++)index.push(2*i,2*i+1,2*i+2,2*i+2,2*i+1,2*i+3)
  return {p:new T.Float32BufferAttribute(p,3),index}
}

const vertex=side=>`
#define OWN (kind<.5?.34:.85) // the brows', the lashes'
#include <common>
#include <shadowmap_pars_vertex>
attribute vec3 corner,frame,mid,tip,tuft;attribute vec4 look;attribute vec2 bary;
uniform float pixels,wet,seed,sway;uniform vec3 keyWay,keyLight,rimWay,rimLight,skinColour;uniform float kind;
uniform vec3 breath;
centroid varying vec3 vKey,vRest;centroid varying vec4 vVeil;centroid varying float vCover;
${probeGlsl(side)}
${lightGlsl}
float chance(float n){return fract(sin(n*12.9898+4.1414)*43758.5453);}
#ifdef LIDS
uniform highp sampler2D lashRoots;
vec3 onLid(int row,float t){float x=t*float(LIDS-1);int i=min(int(x),LIDS-2);return mix(texelFetch(lashRoots,ivec2(i,row),0).xyz,texelFetch(lashRoots,ivec2(i+1,row),0).xyz,x-float(i));}
#endif
void main(){
#ifdef LIDS
  // Lashes on lids that eyes draws: place along the lid, which lid, millimetres up from its edge.
  int lid=3*int(corner.y+.5);
  vec3 X=normalize(onLid(lid+1,corner.x)),Y=normalize(cross(onLid(lid+2,corner.x),X)),N=cross(X,Y),root=onLid(lid,corner.x)+Y*corner.z*.001;
  mat3 F=mat3(X,Y,N);
#else
  vec3 a=placeOf(corner.x),b=placeOf(corner.y),c=placeOf(corner.z);
  vec3 root=a+(b-a)*bary.x+(c-a)*bary.y,N=normalize(cross(b-a,c-a));
  vec3 p=placeOf(frame.x),X=normalize(placeOf(frame.y)-p),Z=normalize(cross(X,placeOf(frame.z)-p)),Y=cross(Z,X);
  mat3 F=mat3(X,Y,Z);
#endif
  float id=float(gl_InstanceID)+seed;
  vec3 M=F*mid*.001,E=F*mix(tip,tuft,wet*(kind>1.5?1.:.9))*.001;
  float len=length(E);
  E+=breath*len*len*sway*(.6+.8*chance(id)); // air bends the tip most
  float t=position.x;
  vec3 at=root+2.*t*(1.-t)*M+t*t*E,way=normalize(mix(M,E-M,t)+1e-6*X);
  float dry=1.-wet*.15,thin=kind>2.5?1.-.7*t:kind>1.5?1.-.9*pow(t,1.35):kind>.5?(1.-.84*t*t*t*t)*(.88+.12*smoothstep(0.,.2,t)):(1.-.78*pow(t,1.6))*(.25+.75*smoothstep(0.,.20,t)); // a hair of the brow comes out of the skin at a low angle, so one sees it begin thin
  // Toward the nose the hairs of a brow stand up. From the other side of the face one looks across them and sees more skin than from the front, where they lie one behind the other.
  if(kind<.5){vec3 on=normalize(E),to=normalize(cameraPosition-root);thin*=1.-.62*smoothstep(.27,.72,abs(dot(cross(N,on),to)))*smoothstep(.25,-.25,dot(on,to));}
  float r=look.x*.001*thin;
  vec4 v=viewMatrix*vec4(at,1.);
  vec3 w=(viewMatrix*vec4(way,0.)).xyz,out_=normalize(cross(w,v.xyz));
  float pixel=-v.z/(projectionMatrix[1][1]*pixels*.5),half_=max(r,.5*(kind<1.5?1.5:${MIN})*pixel); // hairs of the brows and lashes a little wider still, or a row of them comes out as dots
  // Where a hair points at the eye its side is ill defined and it is only a dot.
  vCover=min(1.,r/half_);
  v.xyz+=out_*position.y*half_;
  gl_Position=projectionMatrix*v;

  vec3 sigma=look.yzw,eye=normalize(cameraPosition-at);
#ifndef VEIL // the veil takes no light. With light worked out here and never read, NVIDIA's OpenGL compiler throws away the place of the hair as well, and nothing is drawn
  float j=chance(id+3.)-.5;
  Hair h=Hair(way,eye,sigma*(1.+.35*wet),kind>2.5?.05:mix(.030,.014,wet),.07*j,kind>1.5?.15:kind>.5?.10:.22,mix(kind>1.5?.6:kind>.5?.17:.45,1.6,wet));
  float low=kind>.5&&kind<1.5?0.:.7*(1.-t)*(1.-t);
  float facing=dot(N,keyWay),open=kind>.5&&kind<1.5?1.:smoothstep(-.12,.3,facing);
  vKey=hairDirect(h,keyWay,low)*keyLight*open;
  float back=dot(N,rimWay),openRim=kind>.5&&kind<1.5?smoothstep(-.7,.2,back):smoothstep(-.3,.25,back);
  // Around: the room, and the skin the hair stands on.
  vec3 d=darkness(sigma),all_=vec3(textureLod(hairShares,vec2(.3,d.r),0.).w,textureLod(hairShares,vec2(.3,d.g),0.).w,textureLod(hairShares,vec2(.3,d.b),0.).w);
  vec3 room=roomAt(normalize(N+.6*eye)),skin=(kind<.5?.85*(1.-.2*t):kind<1.5?.9*(1.-.5*t):.5*(1.-.5*t))*all_*skinColour; // a lash is lit from behind by the lid it stands on, and through a pale brow hair one sees the skin it lies on
  vRest=hairDirect(h,rimWay,low)*rimLight*openRim+skin*roomAt(N);
  vKey+=skin*keyLight*max(0.,facing)*.3183;
  if(kind<2.5)vRest+=(kind>.5&&kind<1.5?.18:.5)*all_*room;
#endif
  if(kind<1.5){
    // What lies behind a hair of the brows or a lash is seen through it, in its very light and with all that is on it: skin, or the eye. So the hair takes from that, a thin
    // tip less, and gives only the white shine of its surface. One without pigment is white of itself. The colour goes first, for all hairs at once; how much is left, hair by hair.
    // Some of the light that gets into a hair comes out of it again, in its own colour: so many hairs over one another end in that colour and not in black. One over the
    // skin looks the same either way.
    vec3 one=.55*exp(-1.7*sigma*(1.+.35*wet)),own=one*OWN*vec3(.94,1.01,1.09),through=(one-own)/(1.-own);float much=.25+.75*thin;
    vec3 left=mix(vec3(1.),through,much),glow=own*(1.-through)*much*skinColour;float most=max(left.r,max(left.g,left.b));
    vVeil=vec4(left/most,1.-most);
#ifndef VEIL
    // Its own red glow is left out: light gets into such a hair from the skin behind it, and that the veil has already.
    float most_=max(sigma.r,max(sigma.g,sigma.b));h.sigma=vec3(most_);h.deep=0.;h.shine=mix(kind<.5?.12:.17,1.6,wet);
    vKey=(hairDirect(h,keyWay,low)*(kind<.5?open:1.)+glow*max(0.,facing)*.3183)*keyLight;
    vRest=(hairDirect(h,rimWay,low)*openRim+glow*max(0.,back)*.3183)*rimLight+(.018+.3*exp(-6.*most_))*room+glow*roomAt(N);
#endif
  }
#ifndef VEIL
  if(kind>2.5){
    // Down lies on the skin and has its light. One sees it only where the skin turns away, not from above, and not end on.
    float edge=1.-abs(dot(N,eye));
    vKey*=.6;vRest+=skin*roomAt(N);
    vCover*=(.1+.9*smoothstep(.55,.97,edge))*smoothstep(.1,.6,length(cross(way,eye)));
  }
#if defined(USE_SHADOWMAP)&&NUM_DIR_LIGHT_SHADOWS>0
  vDirectionalShadowCoord[0]=directionalShadowMatrix[0]*vec4(at+N*.012,1.);
#endif
#endif
}`

const fragment=`
#include <common>
#include <packing>
#include <lights_pars_begin>
#include <shadowmap_pars_fragment>
centroid varying vec3 vKey,vRest;centroid varying vec4 vVeil;centroid varying float vCover;
void main(){
#ifdef VEIL
  float most=1.-vVeil.a; // the second drawing takes 1-cover*(1-most) of all colours alike, so where a hair covers only part of a pixel this one must leave the rest of the sum
  gl_FragColor=vec4(mix(vec3(1.),vVeil.rgb*most,vCover)/mix(1.,most,vCover),1.);
#ifdef TONE_MAPPING
  gl_FragColor.rgb=pow(gl_FragColor.rgb,vec3(.6)); // drawn straight to a screen, where numbers are not amounts of light: about what the film makes of it
#endif
  return;
#endif
  float lit=1.;
#if defined(USE_SHADOWMAP)&&NUM_DIR_LIGHT_SHADOWS>0
  lit=getShadow(directionalShadowMap[0],directionalLightShadows[0].shadowMapSize,directionalLightShadows[0].shadowIntensity,directionalLightShadows[0].shadowBias,directionalLightShadows[0].shadowRadius,vDirectionalShadowCoord[0]);
#endif
  gl_FragColor=vec4(vKey*lit+vRest,vCover);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
#ifdef VEILED
  gl_FragColor=vec4(gl_FragColor.rgb*vCover,vCover*vVeil.a);
#endif
}`

export class ShortHair{
  constructor(stage,data,shared,probe){
    this.stage=stage
    this.meshes={}
    const order=['brow','lash','beard','down'],numbers={brow:0,lash:1,beard:2,down:3}
    for(const part of data.short){
      const {rows,order:rank}=KINDS[part.kind],{p,index}=ribbon(rows),g=new T.InstancedBufferGeometry()
      g.setAttribute('position',p)
      g.setIndex(index)
      g.instanceCount=part.count
      const cut=(name,k,half)=>{const a=data.arrays['short.'+name].subarray(k*part.first,k*(part.first+part.count));return half?new T.InstancedBufferAttribute(a,k,false):new T.InstancedBufferAttribute(Float32Array.from(a),k)}
      for(const [n,k] of [['corner',3],['frame',3],['bary',2]])g.setAttribute(n,cut(n,k))
      for(const n of ['mid','tip','tuft','look']){const a=cut(n,n==='look'?4:3,true);a.isFloat16BufferAttribute=true;g.setAttribute(n,a)}
      const uniforms=Object.assign(T.UniformsUtils.clone(T.UniformsLib.lights),shared,probe.uniforms,{kind:{value:numbers[part.kind]},seed:{value:part.first},sway:{value:part.kind==='down'?0:part.kind==='lash'?9:5}})
      const material=new T.ShaderMaterial({uniforms,vertexShader:vertex(probe.side),fragmentShader:fragment,lights:true,transparent:true,depthWrite:false,side:T.DoubleSide})
      const m=this.meshes[part.kind]=new T.Mesh(g,material)
      if(part.kind==='brow'||part.kind==='lash'){ // drawn twice: what it takes from what lies behind it, then its shine
        Object.assign(material,{defines:{VEILED:''},blending:T.CustomBlending,blendSrc:T.OneFactor,blendDst:T.OneMinusSrcAlphaFactor})
        const veil=m.veil=new T.Mesh(g,new T.ShaderMaterial({uniforms,vertexShader:vertex(probe.side),fragmentShader:fragment,lights:true,transparent:true,depthWrite:false,side:T.DoubleSide,defines:{VEIL:''},
          blending:T.CustomBlending,blendSrc:T.ZeroFactor,blendDst:T.SrcColorFactor,blendSrcAlpha:T.ZeroFactor,blendDstAlpha:T.OneFactor}))
        veil.name=`Hair ${part.kind} veil`;veil.frustumCulled=false;veil.renderOrder=rank-.5;m.add(veil)
        // And once more for its distance alone, after all of them, so that none hides another: or a lens that blurs what is far takes a lash before a wall for the wall.
        const far=m.far=new T.Mesh(g,new T.ShaderMaterial({uniforms,vertexShader:vertex(probe.side),fragmentShader:'void main(){gl_FragColor=vec4(0.);}',defines:{VEIL:''},lights:true,transparent:true,colorWrite:false,side:T.DoubleSide}))
        far.name=`Hair ${part.kind} distance`;far.frustumCulled=false;far.renderOrder=rank+.25;m.add(far)
      }
      m.name='Hair '+part.kind
      m.frustumCulled=false
      m.receiveShadow=true
      m.renderOrder=rank
      stage.scene.add(m)
    }
  }
  // Where the eyes study draws the lids, lashes grow from its root lines, at the places it wrote for them (eyes.lashPlaces) or else at the nearest
  // ones. Each lash keeps the shape and place it had on the sculpted lid; from
  // there on it turns with the lid that is drawn. Without that study they stand on the sculpted lid again.
  ride(eyes){
    const m=this.meshes.lash,lids=eyes?.rootMap&&eyes.lids?.grow&&eyes.lids.now?eyes.lids:null
    if(!m||lids===this.lids)return
    const g=m.geometry
    this.own??=Object.fromEntries(['corner','mid','tip','tuft'].map(k=>[k,g.attributes[k]]))
    this.lids=lids
    const mat=m.material
    if(!lids){
      for(const k in this.own)g.setAttribute(k,this.own[k])
      for(const q of [mat,m.veil.material,m.far.material]){delete q.defines.LIDS;q.needsUpdate=true}
      return
    }
    // The root lines with the lids as they were sculpted, on the resting body.
    const now=lids.now.slice()
    lids.now.fill(0);lids.grow(new T.Matrix4())
    const line=lids.roots.slice(),W=eyes.rootMap.image.width
    lids.now.set(now);lids.serial=(lids.serial??0)+1
    const P=this.stage.surface.position,at=v=>new T.Vector3(P[3*v],P[3*v+1],P[3*v+2]),row=(r,i,o)=>o.fromArray(line,4*(r*W+i))
    const n=g.instanceCount,half=T.DataUtils.toHalfFloat,full=T.DataUtils.fromHalfFloat,corner=new Float32Array(3*n),out={mid:new Uint16Array(3*n),tip:new Uint16Array(3*n),tuft:new Uint16Array(3*n)}
    const given=eyes.lashPlaces?.length===n?eyes.lashPlaces:null,Z=new T.Vector3()
    const {corner:C,...shape}=this.own,B=g.attributes.bary.array,Q=g.attributes.frame.array,X=new T.Vector3(),Y=new T.Vector3(),N=new T.Vector3(),q=new T.Vector3()
    for(let i=0;i<n;i++){
      const [a,b,c]=[0,1,2].map(k=>at(C.array[3*i+k])),root=a.clone().addScaledVector(b.sub(a),B[2*i]).addScaledVector(c.sub(a),B[2*i+1])
      const p=at(Q[3*i]);X.subVectors(at(Q[3*i+1]),p).normalize();N.crossVectors(X,q.subVectors(at(Q[3*i+2]),p)).normalize();Y.crossVectors(N,X)
      const local=new T.Matrix3().set(X.x,Y.x,N.x,X.y,Y.y,N.y,X.z,Y.z,N.z)
      const turn=k=>new T.Vector3(...[0,1,2].map(j=>full(shape[k].array[3*i+j]))).applyMatrix3(local),ways=Object.fromEntries(Object.keys(shape).map(k=>[k,turn(k)]))
      if(given){
        const [t,lid,off]=given[i],u=t*(W-1),k=Math.min(W-2,u|0),lay=(r,o)=>row(r,k,o).lerp(row(r,k+1,Z),u-k)
        lay(3*lid+1,X).normalize();Y.crossVectors(lay(3*lid+2,N),X).normalize();N.crossVectors(X,Y)
        corner.set([t,lid,off],3*i)
        for(const k in ways)out[k].set([half(ways[k].dot(X)),half(ways[k].dot(Y)),half(ways[k].dot(N))],3*i)
        continue
      }
      const low=ways.tip.y<0?1:0,lid=(root.x>0?0:2)+low
      let best=1e9,t=0
      for(let k=0;k<W;k++){const d=row(3*lid,k,q).distanceToSquared(root);if(d<best){best=d;t=k}}
      row(3*lid+1,t,X).normalize();Y.crossVectors(row(3*lid+2,t,N),X).normalize();N.crossVectors(X,Y)
      const slide=q.subVectors(root,row(3*lid,t,new T.Vector3())).dot(X)/Math.max(1e-6,row(3*lid,Math.min(W-1,t+1),new T.Vector3()).distanceTo(row(3*lid,Math.max(0,t-1),new T.Vector3())))*2
      const away=Math.sign(Y.y)*(low?-1:1)
      corner.set([Math.min(.985,Math.max(.015,(t+Math.min(1,Math.max(-1,slide)))/(W-1))),lid,away*[0,.3,.6,.1][i%4]],3*i)
      for(const k in ways)out[k].set([half(ways[k].dot(X)),half(ways[k].dot(Y)),half(ways[k].dot(N))],3*i)
    }
    g.setAttribute('corner',new T.InstancedBufferAttribute(corner,3))
    for(const k in out){const a=new T.InstancedBufferAttribute(out[k],3);a.isFloat16BufferAttribute=true;g.setAttribute(k,a)}
    mat.uniforms.lashRoots={value:eyes.rootMap}
    for(const q of [mat,m.veil.material,m.far.material]){q.defines.LIDS=W;q.needsUpdate=true}
  }

  step(){
    const eyes=this.stage.others?.eyes
    this.ride(eyes)
    if(this.lids&&this.meshes.lash.visible)eyes.roots() // as the lids stand in this frame
  }

  show(kind,on){if(this.meshes[kind])this.meshes[kind].visible=on}
  dispose(){for(const m of Object.values(this.meshes)){m.veil?.material.dispose();m.far?.material.dispose();m.removeFromParent();m.geometry.dispose();m.material.dispose()}}
}
