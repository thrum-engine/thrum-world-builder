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
const prepare=`
void main(){
  vec4 row=texelFetch(rows,ivec2(gl_FragCoord.xy),0);
  ivec2 id=address(int(row.x));
  vec4 r=texelFetch(rest,id,0),d=texelFetch(coarse,id,0);
  vec3 p=skin(r.w)*(r.xyz+d.xyz)+r.w*jawMove;
  float pressure=row.z>0.?d.w:0.;
  result=vec4(p-radial(p)*pressure,pressure);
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
    vec3 extra=texelFetch(previous,cell(i),0).xyz-initial.w*radial(initial.xyz);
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
    const params=this.params={rest:u.rest,jawTurn:u.jawTurn,jawMove:u.jawMove,axis:u.axis,shift:u.shift,follow:u.follow,
      bodyWidth:{value:target.width},rows:{value:sheets[0]},links:{value:sheets[1]},slot:{value:sheets[2]},
      coarse:{value:this.coarse.texture},freePose:{value:this.free.texture},previous:{value:null},first:{value:true}}
    const pass=source=>shader(lips.material.vertexShader,params,source)
    this.prepare=pass(prepare)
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

