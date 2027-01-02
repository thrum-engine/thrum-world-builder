// The wisps of somebody's own hair, carried by the guides (hair_hang.py). Every point of a wisp keeps its place beside three guides, in the axes each has there; where these part, one before the shoulder
// and one behind it, the wisp goes with the nearest. In its style hair lies where the groom laid it. What wind or a hand has moved is kept out of head, ears and skin here, for guides are fewer than wisps.

import * as T from 'three'
import {quad} from './long.js'

const ROWS=1024
export class Carriers{
  constructor(long,guides,{carried:note,arrays:A,scalp}){
    const n=this.count=note.wisps,K=this.points=note.points,cols=Math.ceil(n/ROWS),half=T.DataUtils.fromHalfFloat,look=A['guide.look']
    this.rows=ROWS;this.long=long
    const book=new Float32Array(12*cols*ROWS),rest=new Uint16Array(12*K*cols*ROWS),from=A['carry.rest']
    for(let c=0;c<n;c++){
      const g=[0,1,2].map(j=>A['carry.guides'][3*c+j]),col=Math.floor(c/ROWS),row=c%ROWS
      // Its guides, how long it is; what share each has in it; and how many pieces of each guide go to a metre.
      book.set([...g,A['carry.long'][c],...[0,1,2].map(j=>half(A['carry.share'][3*c+j])),0,...g.map(j=>1/look[2*j]),0],12*(row*cols+col))
      rest.set(from.subarray(12*K*c,12*K*(c+1)),12*K*(row*cols+col))
    }
    this.book=Object.assign(new T.DataTexture(book,3*cols,ROWS,T.RGBAFormat,T.FloatType),{needsUpdate:true})
    this.rest=Object.assign(new T.DataTexture(rest,3*K*cols,ROWS,T.RGBAFormat,T.HalfFloatType),{needsUpdate:true})
    this.place=new T.WebGLRenderTarget(K*cols,ROWS,{count:2,type:T.FloatType,format:T.RGBAFormat,minFilter:T.NearestFilter,magFilter:T.NearestFilter,depthBuffer:false,generateMipmaps:false})
    const v=value=>({value}),u=long.uniforms
    this.carry=new T.ShaderMaterial({glslVersion:T.GLSL3,vertexShader:'precision highp float;'+quad,depthTest:false,depthWrite:false,blending:T.NoBlending,toneMapped:false,
      uniforms:{guidePlace:v(guides.place),guideSide:v(guides.sides),guideWall:v(guides.walls),carryBook:v(this.book),carryRest:v(this.rest),carried:v(n),away:v(new T.Vector2(...note.away)),
        toHead:u.toHead,skullMiddle:u.skullMiddle,headField:u.headField,fieldLow:u.fieldLow,fieldSpan:u.fieldSpan},
      fragmentShader:`precision highp float;precision highp int;precision highp sampler2D;precision highp sampler3D;
layout(location=0) out vec4 outPlace;layout(location=1) out vec4 outSide;
uniform sampler2D guidePlace,guideSide,guideWall,carryBook,carryRest;uniform sampler3D headField;uniform int carried;uniform vec2 away;uniform mat4 toHead;uniform vec3 skullMiddle,fieldLow,fieldSpan;
const int K=${K},ROWS=${ROWS},P=${scalp.points};
vec3 spot(int g,int i){return texelFetch(guidePlace,ivec2(i,g),0).xyz;}
// The same lines are in hair_hang.curve: where a guide runs at point f of it, and its own axes there.
void curve(int g,float f,out vec3 p,out mat3 R){
  f=clamp(f,0.,float(P-1));int i=int(min(floor(f),float(P-2)));float t=f-float(i);
  vec3 b=spot(g,i),c=spot(g,i+1),a=i>0?spot(g,i-1):2.*b-c,e=i<P-2?spot(g,i+2):2.*c-b,q=.5*(c-a),r=.5*(e-b),x=2.*(b-c)+q+r,y=3.*(c-b)-2.*q-r,w=normalize((3.*x*t+2.*y)*t+q+1e-9);
  vec3 s=mix(texelFetch(guideSide,ivec2(i,g),0).xyz,texelFetch(guideSide,ivec2(i+1,g),0).xyz,t);s=normalize(s-w*dot(s,w)+1e-9);
  p=((x*t+y)*t+q)*t+b;R=mat3(w,s,cross(w,s));
}
float room(vec3 q){return texture(headField,q).r;}
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);int k=px.x%K,col=px.x/K,c=px.y+ROWS*col;
  if(c>=carried){outPlace=outSide=vec4(0.);return;}
  vec4 A=texelFetch(carryBook,ivec2(3*col,px.y),0),B=texelFetch(carryBook,ivec2(3*col+1,px.y),0),C=texelFetch(carryBook,ivec2(3*col+2,px.y),0);
  float s=float(k)/float(K-1)*A.w;vec3 at[3],side[3],lies;
  for(int j=0;j<3;j++){
    vec3 p;mat3 R;curve(int(A[j]+.5),s*C[j],p,R);
    vec4 e=texelFetch(carryRest,ivec2(3*(k+K*col)+j,px.y),0);
    at[j]=p+R*e.xyz*.001;side[j]=R[1];lies[j]=e.w*.001;
  }
  vec3 w=B.xyz;w.yz*=1.-smoothstep(vec2(.012),vec2(.040),vec2(distance(at[1],at[0]),distance(at[2],at[0])));w/=w.x+w.y+w.z;
  vec3 p=w.x*at[0]+w.y*at[1]+w.z*at[2];
  float gone=smoothstep(away.x,away.y,distance((toHead*vec4(p,1.)).xyz,lies+skullMiddle));
  if(gone>0.){
    vec3 q=((toHead*vec4(p,1.)).xyz-fieldLow)/fieldSpan,o=.0035/fieldSpan;
    if(all(greaterThan(q,vec3(.02)))&&all(lessThan(q,vec3(.98)))){
      float d=room(q);
      if(d<.0025){
        vec3 n=vec3(room(q+vec3(o.x,0.,0.))-room(q-vec3(o.x,0.,0.)),room(q+vec3(0.,o.y,0.))-room(q-vec3(0.,o.y,0.)),room(q+vec3(0.,0.,o.z))-room(q-vec3(0.,0.,o.z)));
        p+=gone*min(.012,.0025-d)*(transpose(mat3(toHead))*n)/max(1e-5,length(n));
      }
    }
    // The skin beneath its nearest guide, as a plane.
    float f=clamp(s*C.x,0.,float(P-1));int i=int(min(floor(f),float(P-2)));
    vec4 l=mix(texelFetch(guideWall,ivec2(i,int(A.x+.5)),0),texelFetch(guideWall,ivec2(i+1,int(A.x+.5)),0),f-float(i));float firm=length(l.xyz);
    if(firm>.25){l/=firm;p+=l.xyz*gone*clamp(.003-dot(p,l.xyz)+l.w,0.,.014)*smoothstep(.25,.85,firm);}
  }
  outPlace=vec4(p,gone);outSide=vec4(w.x*side[0]+w.y*side[1]+w.z*side[2],0.);
}`})
  }
  step(){const {long}=this;long.render(long.sheet,this.carry,this.place)}
  dispose(){this.carry.dispose();for(const t of [this.book,this.rest,this.place])t.dispose()}
}
