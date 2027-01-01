// What a camera adds to a picture and a renderer leaves out: only one distance is sharp, bright places spill a little light over their surroundings,
// nothing is sharper than glass and film allow, and there is a trace of grain. The scene is drawn into a picture of physical light first; blur and spill
// happen there, as in a real lens, and only then comes the film curve. Without it every hair out to the shoulder is sharper than in any photograph.
// Grain is set by the points one ends up seeing: drawn twice as fine and scaled down it is laid on twice as strong. In her photographs a smooth neck varies by .001 from point to point.
// Rooms are lit from windows and lamps at the height of a face and above, so somebody who stands in one gets darker towards the feet. A lamp that shines from
// very far away, as ours does, leaves that out. stage.light.now.fall says how much of the light is left on the floor (1: as much as on the face).
// A hair is thinner than a pixel, and with four samples a pixel it breaks up into dots: hard, dry, like wire. So a picture may be drawn `times` over, each time shifted by a part of a pixel, and the
// mean of them is what one sees. ?times=16 does so from the start. Who is told by `turns` which of them comes next may draw something else each time: hair does, other hairs of the same head.
// In live playback each frame samples the same strands at a slightly different position on the pixel grid. The history filter (`gather`) rejects changes at edges,
// so swapping strands between frames makes flyaways flash. Only vary the strand set when all samples are combined in the same picture.
// Address: ?lens=0 leaves it out, ?lens=20 opens it to 20 mm. stage.lens.wide sets the opening in mm, stage.lens.on switches it.

const quad=`varying vec2 at;void main(){at=uv;gl_Position=vec4(position.xy,0.,1.);}`
const spread=n=>{ // weights of a bell curve n steps to either side
  const w=Array.from({length:n+1},(_,i)=>Math.exp(-.5*(i/(n/2.4))**2)),s=w[0]+2*w.slice(1).reduce((a,b)=>a+b,0);return w.map(v=>(v/s).toFixed(5))
}
const blur=n=>`varying vec2 at;uniform sampler2D from;uniform vec2 along;uniform float most;
vec3 get(vec2 p){return min(texture2D(from,p).rgb,vec3(most));}
void main(){vec3 c=get(at)*${spread(n)[0]};${spread(n).slice(1).map((w,i)=>`c+=(get(at+along*${i+1}.)+get(at-along*${i+1}.))*${w};`).join('')}gl_FragColor=vec4(c,1.);}`

// How far away each pixel is: the nearest of its neighbours counts. A pixel at the edge of a hair holds a mixture of hair and wall; taken for wall it would
// be blurred away, and the hair would come out in dots.
const reachOut=`varying vec2 at;uniform highp sampler2D depth;uniform vec2 px,ends;
void main(){vec2 z=vec2(1.,texture2D(depth,at).x);for(int i=0;i<9;i++)z.x=min(z.x,texture2D(depth,at+px*vec2(i%3-1,i/3-1)).x);gl_FragColor=vec4(ends.x*ends.y/(ends.y-z*(ends.y-ends.x)),0.,1.);} // the second number: the pixel itself`
// The new frame over the frames before it. What they left may not stray from what the new one shows round about, or the past would trail behind whatever moves.
const gathered=`varying vec2 at;uniform sampler2D now,was;uniform vec2 px;uniform float share;
void main(){
  vec3 c=texture2D(now,at).rgb,m=vec3(0.),q=vec3(0.),p=vec3(0.);
  for(int i=0;i<9;i++){vec2 o=at+px*vec2(i%3-1,i/3-1);vec3 v=min(texture2D(now,o).rgb,vec3(40.));m+=v;q+=v*v;p+=texture2D(was,o).rgb;}
  m/=9.;p/=9.;vec3 s=sqrt(max(q/9.-m*m,0.)),h=clamp(texture2D(was,at).rgb,m-1.5*s-.01*m-.002,m+1.5*s+.01*m+.002);
  float off=length((p-m)/(m+.05)),a=share<1.&&off<1e6?max(share,smoothstep(.5,1.2,off)):1.;
  gl_FragColor=vec4(a<1.?mix(h,c,a):c,1.);
}`
const finish=`varying vec2 at;uniform sampler2D light,near,far;uniform highp sampler2D depth;uniform vec2 px;uniform vec4 eye,rise;uniform vec3 spill,fall;uniform float moment,grain,soft,stain; // eye: sharp distance and disc size in pixels per unit of blur, largest disc, on
float away(vec2 p){return texture2D(depth,p).x;}
float disc(float z){return clamp(eye.y*abs(z-eye.x)/z,0.,eye.z);} // radius in pixels
float hash(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
vec3 calm(vec3 c){return c/(1.+.12*max(c.r,max(c.g,c.b)));} // one glint may not outshout its whole surroundings
vec3 show(vec3 c){
  #ifdef TONE_MAPPING
    c=toneMapping(c);
  #endif
  return linearToOutputTexel(vec4(c,1.)).rgb;
}
vec3 wild(vec3 c){return c/max(1.-.12*max(c.r,max(c.g,c.b)),.02);}
void main(){
  float here=away(at),own=disc(here),turn=6.2832*fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
  // Glass and film: never sharper than about half a pixel.
  vec3 sum=calm(texture2D(light,at).rgb);float all=1.;
  for(int i=0;i<4;i++){vec2 o=vec2(i<2?1.:0.,i<2?0.:1.)*(i%2==0?1.:-1.);sum+=calm(texture2D(light,at+o*px).rgb)*soft;all+=soft;}
  float reach=eye.w>.5?eye.z:0.;
  if(reach>.6){
    // A blurred neighbour in front spreads over what is sharp behind it, and what is blurred behind never spills over something sharp in front.
    float most=own;
    for(int i=0;i<8;i++){float a=turn+.7854*float(i);most=max(most,min(disc(away(at+vec2(cos(a),sin(a))*px*reach*.7)),reach));}
    if(most>.6)for(int i=0;i<28;i++){
      float r=sqrt((float(i)+.5)/28.)*most,a=turn+2.39996*float(i);vec2 p=at+vec2(cos(a),sin(a))*r*px;
      float z=away(p),theirs=disc(z);
      float w=smoothstep(r-.75,r+.25,z>here+.01?min(theirs,own):theirs);
      sum+=calm(texture2D(light,p).rgb)*w;all+=w;
    }
  }
  vec3 c=wild(sum/all);
  float dim=1.;
  if(fall.z<1.){ // height above the floor of what is seen here; the wall and the floor themselves have no depth and stay as they are
    float d=texture2D(depth,at).y;vec2 n=at*2.-1.;
    if(d<fall.y*4.+20.)dim=mix(fall.z,1.,smoothstep(fall.x,fall.y,rise.x+d*(rise.y*n.x+rise.z*n.y+rise.w)));
  }
  float kept=1.-spill.x-spill.y;vec3 spilt=texture2D(near,at).rgb*spill.x+texture2D(far,at).rgb*spill.y,sharp=show(c*dim*kept+spilt);
  // Cameras and films keep colour half as finely as light. Without that pores and fine lines come out orange, because light in skin loses blue before red; in photographs they are grey.
  if(stain>.3){
    vec3 mean=sharp;float w=1.;
    for(int i=0;i<8;i++){float a=.7854*float(i)+.39*float(i%2),r=i%2==0?1.:1.9,k=i%2==0?.61:.165;mean+=k*show(texture2D(light,at+vec2(cos(a),sin(a))*r*stain*px).rgb*dim*kept+spilt);w+=k;}
    mean/=w;sharp=mean+dot(sharp-mean,vec3(.299,.587,.114));
  }
  gl_FragColor=vec4(sharp,1.);
  // Grain is strongest in the middle tones and mostly grey.
  vec2 g=gl_FragCoord.xy+17.*moment;float n=hash(g)+hash(g+61.7)-hash(g+23.1)-hash(g+97.3),l=dot(gl_FragColor.rgb,vec3(.3,.6,.1));
  gl_FragColor.rgb+=grain*n*(.35+2.6*l*(1.-l));
}`

// How wide the lens is open, in millimetres. Her portraits are sharp from the tip of the nose to the last curl on the shoulder; with 12 the hair beside the face, ten centimetres behind the eyes, was a millimetre
// out of focus, its strands ran together, and everything that was matched to her pictures was matched through that blur.
const WIDE=3

export class Lens{
  constructor({T,renderer,camera,tier,focus,fall,track}){
    const asked=new URLSearchParams(globalThis.location?.search??'').get('lens')
    Object.assign(this,{T,renderer,camera,focus,fall,track,gather:false,share:1,on:tier!=='phone'&&asked!=='0',wide:asked&&asked!=='0'?+asked||WIDE:WIDE,grain:.0035,stain:1,spill:[.035,.02],soft:.06,size:new T.Vector2(),w:0,h:0,count:0,turns:[],times:Math.max(1,+(new URLSearchParams(globalThis.location?.search??'').get('times')??1)),fixed:new URLSearchParams(globalThis.location?.search??'').has('times')})
    this.scene=new T.Scene();this.card=new T.Mesh(new T.PlaneGeometry(2,2));this.card.frustumCulled=false;this.scene.add(this.card);this.eye=new T.Camera()
    const mat=(fragmentShader,uniforms,more)=>new T.ShaderMaterial({vertexShader:quad,fragmentShader,uniforms,depthTest:false,depthWrite:false,toneMapped:false,...more})
    this.blur=mat(blur(6),{from:{value:null},along:{value:new T.Vector2()},most:{value:12}})
    this.add=mat('varying vec2 at;uniform sampler2D from;uniform float share;void main(){gl_FragColor=vec4(texture2D(from,at).rgb,share);}',{from:{value:null},share:{value:1}},{transparent:true,blending:T.CustomBlending,blendSrc:T.SrcAlphaFactor,blendDst:T.OneMinusSrcAlphaFactor,blendEquation:T.AddEquation})
    this.over=mat(gathered,{now:{value:null},was:{value:null},px:{value:new T.Vector2()},share:{value:1}})
    this.off=mat(reachOut,{depth:{value:null},px:{value:new T.Vector2()},ends:{value:new T.Vector2()}})
    this.last=mat(finish,{light:{value:null},near:{value:null},far:{value:null},depth:{value:null},px:{value:new T.Vector2()},eye:{value:new T.Vector4()},rise:{value:new T.Vector4()},fall:{value:new T.Vector3(0,1,1)},spill:{value:new T.Vector3()},moment:{value:0},grain:{value:0},soft:{value:0},stain:{value:0}},{toneMapped:true})
  }

  fit(){
    const {T,renderer,size}=this
    renderer.getDrawingBufferSize(size)
    if(size.x===this.w&&size.y===this.h)return
    this.free();this.w=size.x;this.h=size.y
    const o={type:T.HalfFloatType,minFilter:T.LinearFilter,magFilter:T.LinearFilter,depthBuffer:false,generateMipmaps:false}
    this.full=new T.WebGLRenderTarget(this.w,this.h,{...o,depthBuffer:true,samples:4})
    this.full.depthTexture=new T.DepthTexture(this.w,this.h,T.FloatType)
    this.how=new T.WebGLRenderTarget(this.w,this.h,{type:T.FloatType,format:T.RGFormat,minFilter:T.NearestFilter,magFilter:T.NearestFilter,depthBuffer:false,generateMipmaps:false})
    this.parts=[8,32].map(k=>[0,1].map(()=>new T.WebGLRenderTarget(Math.max(4,Math.round(this.w/k)),Math.max(4,Math.round(this.h/k)),o)))
  }

  // How many pixels the things in view have moved since the last frame, at most: the joints of the body, and a few places round the head, which says when somebody turns or the camera does.
  moved(){
    const {camera,w,h}=this,q=this.at_??=new this.T.Vector3(),was=this.were,now=[];let most=0
    this.track?.((x,y,z)=>{q.set(x,y,z).project(camera);const i=now.length;now.push(q.x,q.y);if(was&&i<was.length&&Math.abs(q.x)<1.1&&Math.abs(q.y)<1.1)most=Math.max(most,Math.hypot((q.x-was[i])*w,(q.y-was[i+1])*h)/2)})
    this.were=now;return was?.length===now.length?most:1e9
  }

  pass(material,to){this.card.material=material;this.renderer.setRenderTarget(to);this.renderer.render(this.scene,this.eye)}

  render(scene){
    const {renderer,camera,T}=this
    if(!this.on||renderer.getRenderTarget())return renderer.render(scene,camera)
    this.fit()
    const auto=renderer.autoClear,shadows=renderer.shadowMap.autoUpdate
    try{
      const P=camera.projectionMatrix.elements,[x_,y_]=[P[8],P[9]],times=Math.round(this.times)
      for(let i=1;i<times;i++){
        // Spread evenly over a soft point a little wider than a pixel, as glass draws it; the last picture, not shifted, gives the distances as well.
        const r=.62*Math.sqrt(i/times),a=2.39996*i;P[8]=x_+2*r*Math.cos(a)/this.w;P[9]=y_+2*r*Math.sin(a)/this.h;for(const f of this.turns)f(i)
        renderer.setRenderTarget(this.full);renderer.autoClear=auto;renderer.render(scene,camera);renderer.shadowMap.autoUpdate=false
        this.sum??=new T.WebGLRenderTarget(this.w,this.h,{type:T.FloatType,minFilter:T.LinearFilter,magFilter:T.LinearFilter,depthBuffer:false,generateMipmaps:false})
        this.add.uniforms.from.value=this.full.texture;this.add.uniforms.share.value=1/i;renderer.autoClear=false;this.pass(this.add,this.sum)
      }
      const gather=this.gather&&times<2,calm=gather?Math.min(1,Math.max(0,(.6-this.share)/.25)):0,k=gather&&calm>0?this.frame_=((this.frame_??0)+1)%8:0,r=calm*.62*Math.sqrt(k/8)
      P[8]=x_+2*r*Math.cos(2.39996*k)/this.w;P[9]=y_+2*r*Math.sin(2.39996*k)/this.h;renderer.autoClear=auto;for(const f of this.turns)f(0)
      renderer.setRenderTarget(this.full);renderer.render(scene,camera)
      P[8]=x_;P[9]=y_
      renderer.shadowMap.autoUpdate=false
      let seen=this.full.texture
      if(gather){
        const v=this.moved(),o=this.over.uniforms,new_=!this.past;this.share=Math.max(.08,v/(v+.7))
        this.past??=[0,1].map(()=>new T.WebGLRenderTarget(this.w,this.h,{type:T.HalfFloatType,minFilter:T.LinearFilter,magFilter:T.LinearFilter,depthBuffer:false,generateMipmaps:false}))
        o.now.value=seen;o.was.value=this.past[0].texture;o.px.value.set(1/this.w,1/this.h);o.share.value=new_?1:this.share;this.pass(this.over,this.past[1]);this.past.reverse();seen=this.past[0].texture
      }
      if(times>1){this.add.uniforms.from.value=this.full.texture;this.add.uniforms.share.value=1/times;renderer.autoClear=false;this.pass(this.add,this.sum);renderer.autoClear=auto;seen=this.sum.texture}
      const b=this.blur.uniforms
      let from=seen
      for(const [a,c] of this.parts){
        b.from.value=from;b.along.value.set(1/a.width,0);this.pass(this.blur,a)
        b.from.value=a.texture;b.along.value.set(0,1/a.height);this.pass(this.blur,c)
        from=c.texture
      }
      const u=this.last.uniforms,far=this.focus?.()??2,high=2*far*Math.tan(camera.fov*Math.PI/360)*(camera.view?.enabled?camera.view.height/camera.view.fullHeight:1)
      u.light.value=seen;u.near.value=this.parts[0][1].texture;u.far.value=this.parts[1][1].texture
      u.px.value.set(1/this.w,1/this.h)
      const d=this.off.uniforms;d.depth.value=this.full.depthTexture;d.px.value.copy(u.px.value);d.ends.value.set(camera.near,camera.far);this.pass(this.off,this.how);u.depth.value=this.how.texture
      // A point at distance z lands as a disc whose width, measured at the sharp distance, is the opening times (z - far) / z.
      // Nobody photographs a hand from near by with the opening of a portrait: the smaller the field, the smaller the opening.
      const open=this.wide*Math.min(1,Math.max(.25,high/.34))
      u.eye.value.set(far,open/1000/2/high*this.h,Math.min(18,this.h*.012),this.wide>0?1:0)
      const m=camera.matrixWorld.elements,p=camera.projectionMatrix.elements;u.rise.value.set(m[13],m[1]/p[0],m[5]/p[5],m[1]*p[8]/p[0]+m[5]*p[9]/p[5]-m[9]);u.fall.value.set(...(this.fall?.()??[0,1,1]))
      u.spill.value.set(...this.spill,0);u.grain.value=this.grain*Math.max(1,renderer.getPixelRatio()/(globalThis.devicePixelRatio||1));u.soft.value=this.soft;u.stain.value=this.stain*this.h/1200;u.moment.value=this.count=(this.count+1)%61
      this.pass(this.last,null)
    }finally{renderer.setRenderTarget(null);renderer.autoClear=auto;renderer.shadowMap.autoUpdate=shadows}
  }

  free(){this.sum?.dispose();this.sum=null;this.past?.forEach(t=>t.dispose());this.past=this.were=null;this.full?.depthTexture?.dispose();this.full?.dispose();this.how?.dispose();this.parts?.flat().forEach(t=>t.dispose());this.full=this.parts=null}
  dispose(){this.free();this.blur.dispose();this.add.dispose();this.over.dispose();this.off.dispose();this.last.dispose();this.card.geometry.dispose()}
}
