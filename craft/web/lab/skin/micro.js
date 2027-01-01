// Grows the block of finest relief from its scattered points: 98 KB of them make 8 MB of plates, lines, pores and soft noise, in a few milliseconds on the
// graphics card. The same arithmetic as write_micro in thrum_pipeline/sculpt/joint/skin.py, which also says what each channel is.

const f=(x,n=6)=>{const s=Number(x).toFixed(n);return `(${s.includes('.')?s:s+'.'})`}

export function micro(T,renderer,bytes,r){
  const N=r.size,seeds=new T.DataTexture(new Uint8Array(bytes),256,bytes.byteLength/1024,T.RGBAFormat,T.UnsignedByteType)
  seeds.needsUpdate=true
  const noise=l=>l.map(([at,n,mean,w])=>`(value(${at},${n},p)-${f(mean)})*${f(w)}`).join('+'),plates=([at,n,wide])=>`plates(${at},${n},${f(wide)},q)`
  const grow=new T.ShaderMaterial({depthTest:false,depthWrite:false,toneMapped:false,uniforms:{seeds:{value:seeds},slice:{value:0}},
    vertexShader:'void main(){gl_Position=vec4(position.xy,0.,1.);}',
    fragmentShader:`precision highp float;precision highp int;
uniform highp sampler2D seeds;uniform float slice;
const float PERIOD=${f(r.period_mm)};
vec4 four(int i){return texelFetch(seeds,ivec2(i&255,i>>8),0);}
ivec3 wrap(ivec3 c,int n){return ((c%n)+n)%n;}
int cell(ivec3 c,int n){c=wrap(c,n);return (c.z*n+c.y)*n+c.x;}
float one(int at,ivec3 c,int n){int k=cell(c,n);return four(at+(k>>2))[k&3];}
float value(int at,int n,vec3 p){
  vec3 q=p*float(n),t=fract(q);ivec3 i=ivec3(floor(q));t=t*t*(3.-2.*t);
  vec4 near=vec4(one(at,i,n),one(at,i+ivec3(1,0,0),n),one(at,i+ivec3(0,1,0),n),one(at,i+ivec3(1,1,0),n));
  vec4 far=vec4(one(at,i+ivec3(0,0,1),n),one(at,i+ivec3(1,0,1),n),one(at,i+ivec3(0,1,1),n),one(at,i+ivec3(1,1,1),n));
  vec4 z=mix(near,far,t.z);vec2 y=mix(z.xy,z.zw,t.y);return mix(y.x,y.y,t.x);
}
float plates(int at,int n,float wide,vec3 q){ // low cushions with lines between them
  vec3 p=q*float(n);ivec3 i=ivec3(floor(p));float d1=9.,d2=9.,r1=0.,r2=0.;
  for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
    ivec3 c=i+ivec3(x,y,z);vec4 s=four(at+cell(c,n));float d=distance(vec3(c)+.5+(s.xyz-.5)*.95,p);
    if(d<d1){d2=d1;r2=r1;d1=d;r1=s.w;}else if(d<d2){d2=d;r2=s.w;}
  }
  float deep=.08+.92*pow((r1+r2)*.5,1.6)*1.5,line=exp(-pow((d2-d1)*PERIOD/float(n)/(wide*(.7+.6*r2)),1.25))*clamp(deep,0.,1.);
  return 1.-line-.3*d1*d1-.1*(r1-.5);
}
float pits(int at,int n,vec3 q){ // wide shallow dimples with the opening in their middle
  vec3 p=q*float(n);ivec3 i=ivec3(floor(p));float most=0.;
  for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
    ivec3 c=i+ivec3(x,y,z);vec4 s=four(at+cell(c,n));float d=distance(vec3(c)+.5+(s.xyz-.5)*.9,p)*PERIOD/float(n)/(.12+.23*s.w*s.w);
    most=max(most,(.42*exp(-.55*d*d)+.58*exp(-3.2*d*d))*(.45+.55*fract(s.w*17.)));
  }
  return most;
}
void main(){
  vec3 p=vec3(gl_FragCoord.xy,slice+.5)/${f(N,1)},q=p+vec3(${r.waves.map(noise).join(',')});
  float height=.62*${plates(r.plates[0])}+.38*${plates(r.plates[1])};
  gl_FragColor=vec4((height-${f(r.range[0])})/${f(r.range[1]-r.range[0])},pits(${r.pits.join()},q),.5+${noise(r.soft[0])},.5+${noise(r.soft[1])});
}`})
  const to=new T.WebGL3DRenderTarget(N,N,N,{format:T.RGBAFormat,type:T.UnsignedByteType,depthBuffer:false,generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter,magFilter:T.LinearFilter})
  for(const k of ['wrapS','wrapT','wrapR'])to.texture[k]=T.RepeatWrapping
  const page=new T.Scene(),eye=new T.OrthographicCamera(-1,1,1,-1,0,1),sheet=new T.Mesh(new T.PlaneGeometry(2,2),grow),was={target:renderer.getRenderTarget(),auto:renderer.autoClear}
  sheet.frustumCulled=false;page.add(sheet)
  renderer.autoClear=false
  renderer.initRenderTarget(to)
  try{
    for(let z=0;z<N;z++){
      to.texture.generateMipmaps=z===N-1 // the smaller copies are made once, after the last slice
      grow.uniforms.slice.value=z
      renderer.setRenderTarget(to,z);renderer.render(page,eye)
    }
  }finally{to.texture.generateMipmaps=true;renderer.setRenderTarget(was.target);renderer.autoClear=was.auto}
  seeds.dispose();grow.dispose();sheet.geometry.dispose()
  return to
}
