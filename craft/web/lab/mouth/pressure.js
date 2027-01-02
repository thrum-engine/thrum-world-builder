// The tooth solver gives unilateral contact for individual skin vertices.
// Distribute that reaction along the lip's own connected surface. A nearby
// vertex of the opposite lip must never receive it across an air gap.
import * as T from 'three'

const WIDTH=256, STEP=.00005 // distance precision of the contact surface, in metres

export function graph(vertices,index,rest,follow,shift,twin){
  const body=v=>twin.get(v)??v,admit=v=>follow[4*v+3]>=0&&shift[4*v+3]>0
  const nodes=new Map()
  for(const v of vertices)if(admit(body(v)))nodes.set(body(v),new Set())
  for(let i=0;i<index.length;i+=3)for(let k=0;k<3;k++){
    const a=body(index[i+k]),b=body(index[i+(k+1)%3])
    if(a!==b){nodes.get(a)?.add(b);nodes.get(b)?.add(a)}
  }
  // The next ring supplies fixed boundary conditions.
  const ids=new Map(Array.from(nodes.keys(),(v,i)=>[v,i]))
  for(const ring of nodes.values())for(const w of ring)if(!ids.has(w))ids.set(w,ids.size)
  const rows=new Float32Array(ids.size*4),slot=new Float32Array(rest.length/4),edges=[]
  for(const [v,i] of ids){
    const from=4*v,ring=nodes.get(v)
    rows.set([v,edges.length/2,ring?.size??0,follow[from+3]],i*4)
    if(!ring)continue
    slot[v]=1+i
    for(const w of ring){
      const o=4*w
      edges.push(ids.get(w),Math.max(STEP,Math.hypot(rest[from]-rest[o],rest[from+1]-rest[o+1],rest[from+2]-rest[o+2])))
    }
  }
  for(const [v,w] of twin)slot[v]=slot[w]
  return {rows,slot,edges:new Float32Array(edges)}
}

function table(data,width,n,format){
  const count=width*n,buffer=new Float32Array(count*Math.max(1,Math.ceil(data.length/count)))
  buffer.set(data)
  const texture=new T.DataTexture(buffer,width,buffer.length/count,format,T.FloatType)
  texture.needsUpdate=true
  return texture
}

export function contactField(data,rows,slot){
  const {lip_anchor:at,lip_field:links}=data
  const patch=new Float32Array(rows.length/2)
  if(at==null&&links==null)return {patch,links:new Float32Array()}
  if(!(at instanceof Uint32Array)||!(links instanceof Float32Array)
    ||at.length%3||links.length%2||!at.length||links.length/2>=2**24){
    throw Error('Incomplete lip motion surface')
  }
  let offset=0
  for(let i=0;i<at.length;i+=3){
    const v=at[i],n=at[i+2]
    if(v>=slot.length||at[i+1]!==offset||offset+n>links.length/2){
      throw Error('Lip motion row is outside the bound surface')
    }
    const id=slot[v]-1
    // Vertices on the fixed perimeter supply samples only.
    if(id>=0){patch[2*id]=offset;patch[2*id+1]=n}
    offset+=n
  }
  if(2*offset!==links.length)throw Error('Unused lip motion samples')
  for(let i=0;i<links.length;i+=2){
    const v=links[i]
    if(!Number.isInteger(v)||v<0||v>=slot.length||!Number.isFinite(links[i+1])){
      throw Error('Invalid lip motion sample')
    }
  }
  return {patch,links}
}

// The tooth-contact surface for both the initial guess and the fitted skin.
// Coordinates are metres in the resting arch. Each half of the atlas
// contains the full angular and height range of one dental arch.
export function reachSurface({stepY,heights,span}){
  return `float reachAt(vec3 p,float row){
  float a=degrees(atan(p.x-axis.x,p.z-axis.y)),h=(p.y-(row<.5?base.x:base.y))/${(stepY*heights).toFixed(6)};
  if(h<0.||h>1.)return 0.;
  h=clamp(h,${(.5/heights).toFixed(6)},${(1-.5/heights).toFixed(6)});
  return .01*texture(reach,vec2((a+${span.toFixed(1)})/${(2*span).toFixed(1)},.5*(h+row))).r;
}`
}

function shader(vertexShader,uniforms,body){
  return new T.RawShaderMaterial({vertexShader,uniforms,glslVersion:T.GLSL3,depthWrite:false,depthTest:false,
    fragmentShader:`precision highp float;
precision highp int;
out vec4 result;
ivec2 cell(int i){return ivec2(i%${WIDTH},i/${WIDTH});}
uniform sampler2D rows,rest,links,slot,coarse,freePose,previous,shift,follow;
uniform mat3 jawTurn;
uniform vec3 jawMove;
uniform vec2 axis;
uniform int bodyWidth;
ivec2 address(int i){return ivec2(i%bodyWidth,i/bodyWidth);}
mat3 skin(float w){return mat3(1.-w)+w*jawTurn;}
vec3 radial(vec3 p){
  vec2 q=p.xz-axis;
  return vec3(q.x,0.,q.y)/max(1e-6,length(q));
}
${body}`})
}

// Store the pose before contact and the minimum outward displacement.
// Both teeth and jaw poses are frozen while the membrane relaxes.
// An affine displacement field on the connected skin, applied before contact.
// Rest points include the measured change of shape from the portrait.
const prepare=lips=>`
uniform sampler2D lipPatch,lipStencil,reach,tissue;
uniform vec2 base;
uniform float bite;
${reachSurface(lips)}
vec3 reference(ivec2 id){return texelFetch(rest,id,0).xyz+texelFetch(shift,id,0).xyz;}
vec4 motion(ivec2 id){
  vec4 r=texelFetch(rest,id,0),d=texelFetch(coarse,id,0);
  vec3 p=skin(r.w)*(r.xyz+d.xyz)+r.w*jawMove;
  return vec4(p-radial(p)*d.w,d.w);
}
void main(){
  ivec2 here=ivec2(gl_FragCoord.xy);
  vec4 row=texelFetch(rows,here,0);
  ivec2 id=address(int(row.x));
  if(row.z==0.){result=vec4(0.);return;}
  vec4 now=motion(id);
  vec2 at=texelFetch(lipPatch,here,0).rg;
  int off=int(at.x),n=int(at.y);
  if(n==0){result=now;return;}
  vec3 centre=now.xyz-reference(id),adjust=vec3(0.);
  for(int j=0;j<n;j++){
    vec2 sample_=texelFetch(lipStencil,cell(off+j),0).rg;
    ivec2 t=address(int(sample_.x));
    adjust+=sample_.y*((motion(t).xyz-reference(t))-centre);
  }
  // Re-evaluate the unilateral constraint at the actual location,
  // including the hinge and the thickness of the loaded tissue.
  // The recorded patch has already been smoothed in the metric of
  // this very surface and seated on the upper arch.
  float fit=texelFetch(tissue,id,0).w;
  vec3 start=now.xyz+(1.-fit)*adjust,p=start;
  vec4 f=texelFetch(follow,id,0),s=texelFetch(shift,id,0);
  float thick=f.w>0.?f.w*(1.-.9*bite*f.z):f.w;
  // The recorded displacement already includes outer wall contact.
  // Keep the inner lining clear as the lower arch moves (metres).
  thick=mix(thick,min(thick,.0009),fit);
  float before=length(p.xz-axis);
  for(int k=0;k<2;k++){
    vec2 out_=p.xz-axis;float far=length(out_);vec3 q=transpose(jawTurn)*(p-jawMove);
    float o=max(reachAt(p,0.)+thick-far,reachAt(q,1.)+thick-length(q.xz-axis));
    float e=clamp(.8*(thick-.0009),.0003,.0035);o=o<-e?0.:o>e?o:(o+e)*(o+e)/(4.*e);
    if(far>.004)p.xz+=out_/far*min(o*s.w,.02);
  }
  result=vec4(start,max(0.,length(p.xz-axis)-before));
}`

// Projected Jacobi on the connected skin. A spring carries the additional
// stretch caused by contact. Its rest length is the pre-contact length for
// compression, and tends to the neutral length where the tooth loads it.
// This preserves wrinkles and expression exactly at zero contact.
const relax=`
uniform bool first;
void main(){
  ivec2 here=ivec2(gl_FragCoord.xy);
  vec4 a=texelFetch(freePose,here,0),row=texelFetch(rows,here,0);
  int start=int(row.y),n=int(row.z);
  if(n==0){result=vec4(0.);return;}
  vec3 sum=vec3(0.);
  float total=0.;
  for(int k=0;k<n;k++){
    vec2 edge=texelFetch(links,cell(start+k),0).xy;
    ivec2 there=cell(int(edge.x));
    vec4 b=texelFetch(freePose,there,0);
    vec3 carried=first?radial(b.xyz)*b.w:texelFetch(previous,there,0).xyz;
    vec3 between=a.xyz-b.xyz;
    float length_=max(${STEP.toFixed(7)},length(between)),w=1./(length_*length_);
    float strain=max(0.,1.-edge.y/length_),load=min(1.,max(a.w,b.w)/length_);
    sum+=w*(carried-strain*load*between);
    total+=w;
  }
  // The soft layer is attached at depth. One diameter is the distance
  // over which a reaction can spread before it reaches firmer tissue.
  float h2=float(n)/total,depth=max(.000001,row.w);
  float mobility=mix(1./(1.+h2/(4.*depth*depth)),1.,min(1.,a.w*inversesqrt(h2)));
  vec3 d=mobility*sum/total,r=radial(a.xyz);
  result=vec4(d+r*max(0.,a.w-dot(d,r)),0.);
}`

const release=`
void main(){
  ivec2 here=ivec2(gl_FragCoord.xy);
  vec4 d=texelFetch(coarse,here,0);
  if(texelFetch(follow,here,0).w>-.5)d.w=texelFetch(shift,here,0).w;
  int i=int(texelFetch(slot,here,0).r)-1;
  if(i>=0){
    vec4 initial=texelFetch(freePose,cell(i),0);
    vec4 r=texelFetch(rest,here,0);
    vec3 current=skin(r.w)*(r.xyz+d.xyz)+r.w*jawMove;
    vec3 extra=initial.xyz+texelFetch(previous,cell(i),0).xyz-current;
    if(any(notEqual(extra,vec3(0.))))d.xyz+=inverse(skin(texelFetch(rest,here,0).w))*extra;
  }
  result=d;
}`

export class Pressure{
  constructor(lips,index){
    const {rows,slot,edges}=graph(lips.data.vertex,index,lips.face.rest,lips.follow,lips.shift,lips.twin)
    const {target,u}=lips,options={type:T.FloatType,format:T.RGBAFormat,minFilter:T.NearestFilter,magFilter:T.NearestFilter,depthBuffer:false}
    this.coarse=target.clone()
    const field=()=>new T.WebGLRenderTarget(WIDTH,Math.max(1,Math.ceil(rows.length/(4*WIDTH))),options)
    this.free=field()
    this.work=[field(),field()]
    const sheets=[table(rows,WIDTH,4,T.RGBAFormat),table(edges,WIDTH,2,T.RGFormat),table(slot,target.width,1,T.RedFormat)]
    const {patch,links}=contactField(lips.data,rows,slot)
    sheets.push(table(patch,WIDTH,2,T.RGFormat),table(links,WIDTH,2,T.RGFormat))
    const params=this.params={rest:u.rest,jawTurn:u.jawTurn,jawMove:u.jawMove,axis:u.axis,shift:u.shift,follow:u.follow,
      tissue:u.tissue,lipPatch:{value:sheets[3]},lipStencil:{value:sheets[4]},reach:u.reach,base:u.base,bite:u.bite,
      bodyWidth:{value:target.width},rows:{value:sheets[0]},links:{value:sheets[1]},slot:{value:sheets[2]},
      coarse:{value:this.coarse.texture},freePose:{value:this.free.texture},previous:{value:null},first:{value:true}}
    const pass=source=>shader(lips.material.vertexShader,params,source)
    this.prepare=pass(prepare(lips))
    this.relax=pass(relax)
    this.release=pass(release)
    this.owned=[this.coarse,this.free,...this.work,...sheets,this.prepare,this.relax,this.release]
  }

  draw(lips,iterations=10){
    const {renderer,quad,scene,camera,material}=lips,{previous,first}=this.params
    const render=(program,buffer)=>{
      quad.material=program
      renderer.setRenderTarget(buffer)
      renderer.render(scene,camera)
    }
    try{
      render(material,this.coarse)
      render(this.prepare,this.free)
      previous.value=this.free.texture
      for(let k=0;k<iterations;k++){
        first.value=k===0
        const destination=this.work[k%2]
        render(this.relax,destination)
        previous.value=destination.texture
      }
      render(this.release,lips.target)
    }finally{
      quad.material=material
    }
  }

  dispose(){for(const q of this.owned)q.dispose()}
}
