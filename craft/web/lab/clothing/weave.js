// The cloth itself, close up. A piece of each fabric that is worn is drawn once on the graphics card when the clothes open, with loops, ribs and floats
// at their true size, and repeats. Being textures, they are averaged by the card where they get finer than the picture: far off they are
// plain cloth of the right colour, and nothing shimmers or makes rings.

export const WEAVES=['knit','rib','twill','cords','tricot','eyelet','plain','marl']
export const PRINTS=['sprig'],PRINT=.15 // patterns printed on the finished cloth, and the metres a piece of them covers
export const TILE=.05,BROAD=.25 // metres a piece of weave covers, and the piece with streaks, ripples and pills
export const SLOPE=1.6,GENTLE=.22 // the steepest either can hold
export const CRUMPLE=.24,STEEP=3 // metres a piece of fine wrinkles covers, and the steepest slope it holds

const tools=`
precision highp float;precision highp int;
uniform float kind;varying vec2 vAt;
float hash(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
// Smooth noise that repeats after n cells.
float noise(vec2 p,vec2 n){vec2 i=floor(p),f=p-i;f=f*f*(3.-2.*f);
  return mix(mix(hash(mod(i,n)),hash(mod(i+vec2(1.,0.),n)),f.x),mix(hash(mod(i+vec2(0.,1.),n)),hash(mod(i+1.,n)),f.x),f.y);}
// Single fibres that have come loose: thin curly lines.
float stray(vec2 p,float n,float thin){return smoothstep(thin,0.,abs(noise(p*n,vec2(n))-.5))*smoothstep(.45,.7,noise(p*n*.5+7.3,vec2(n*.5)));}`

const weave=`${tools}
// Height in metres at p, 0 to 1 over the piece. bare: how deep between the yarns one looks, 0 to 1. tone: how that bit of yarn took the dye.
float leg(vec2 q,float t,float side,float thick){float c=side*(.115+.15*t),x=(q.x-c)/(.165*thick);return x*x<1.?sqrt(1.-x*x)*sin(3.1416*clamp(t/1.45,0.,1.)):0.;}
float knit(vec2 p,vec2 n,out float tone){ // plain knit from the right side: columns of loops, each a V that comes out of the one below
  vec2 s=p*n;s.x+=.07*(noise(vec2(s.x*.5,s.y*.23),vec2(n.x*.5,n.y*.23))-.5);
  float h=0.;tone=.5;
  for(float k=0.;k<2.;k++){
    vec2 c=vec2(floor(s.x),floor(s.y)-k),q=vec2(s.x-c.x-.5+.05*(hash(mod(c,n)+3.1)-.5),0.);float t=s.y-c.y;
    float thick=.86+.34*noise(vec2(c.x*.31+c.y*17.,c.y),vec2(1000.,1000.));
    for(float side=-1.;side<2.;side+=2.){float a=leg(q,t,side,thick);if(a>h){h=a;tone=noise(vec2(c.x*.8+side*.3,mod(c.y,n.y)*5.),vec2(n.x*.8,1000.));}}
  }
  float along=noise(vec2(s.x*11.,s.y*2.),vec2(n.x*11.,n.y*2.));
  return h*(.86+.28*along);
}
float cloth(vec2 p,out float bare,out float tone){
  float h;
  if(kind<.5){float a=knit(p,vec2(74.,92.),tone);bare=1.-smoothstep(.10,.62,a);h=.00010*a;} // as fine as in a photograph of such a shirt
  else if(kind<1.5){ // rib: every other column stands up, the ones between lie back
    float r=.5+.5*cos(6.28318*p.x*37.),a=knit(p,vec2(74.,92.),tone);r=smoothstep(.08,.85,r);
    bare=max(1.-smoothstep(.1,.6,a),.75*(1.-r));h=.00034*r+.00010*a;
  }
  else if(kind<2.5){ // twill, two over and one under
    vec2 n=vec2(180.,120.),s=p*n;s.x+=.25*(noise(vec2(p.x*60.,p.y*24.),vec2(60.,24.))-.5);vec2 c=floor(s),f=s-c-.5;
    float m=mod(c.x+c.y,3.),thick=.92+.2*noise(vec2(c.x*7.,p.y*18.),vec2(1260.,18.));
    float t=m<.5?-1.:(m<1.5?f.y+.5:f.y+1.5); // along the float: 0 to 2
    float x=f.x/(.52*thick),y=f.y/.55;
    float over=t<0.?0.:sqrt(max(0.,1.-x*x))*sqrt(max(0.,sin(1.5708*clamp(t,0.,2.)))),under=.42*sqrt(max(0.,1.-y*y))*(1.-.4*abs(f.x));
    h=max(over,under);tone=over>under?noise(vec2(c.x*3.,p.y*30.),vec2(540.,30.)):noise(vec2(p.x*30.,c.y*3.),vec2(30.,360.));
    bare=1.-smoothstep(.15,.7,h);h*=.00012*(.9+.2*noise(s*vec2(5.,2.),n*vec2(5.,2.)));
  }
  else if(kind<3.5){ // elastic: rubber cords wrapped in yarn, side by side
    float r=.5+.5*cos(6.28318*p.y*19.);vec2 s=p*vec2(75.,114.);float a=.5+.5*cos(6.28318*(s.x+.5*floor(s.y)));
    tone=noise(vec2(p.x*75.,floor(p.y*114.)),vec2(75.,114.));bare=.7*(1.-smoothstep(.05,.5,r))+.25*(1.-a);h=.00030*sqrt(r)+.00006*a;
  }
  else if(kind<5.5){ // tricot, which is knitted lengthways from smooth thread: fine columns, close together. With eyelets, every one in the middle of four others
    float a=knit(p,vec2(112.,150.),tone);tone=.5+.25*(tone-.5);bare=.45*(1.-smoothstep(.05,.5,a));h=.000045*a;
    if(kind>4.5){
      vec2 s=p*vec2(20.,34.);s.x+=.5*mod(floor(s.y),2.);vec2 q=(fract(s)-.5)*vec2(1./20.,1./34.)*50.; // millimetres from the middle of a hole
      float r=length(q*vec2(1.,.86)),hole=1.-smoothstep(.30,.46,r);
      h=mix(h,-.00022,hole)+.00006*exp(-pow((r-.62)/.16,2.));bare=max(bare,hole);
    }
  }
  else if(kind>6.5){ // marl: a fine rib of yarn spun from light and dark fibres. Between its columns are narrow dark gaps, no two of them alike
    vec2 s=p*vec2(56.,84.);s.x+=.16*(noise(vec2(p.x*28.,p.y*12.),vec2(28.,12.))-.5);
    float col=floor(s.x),x=s.x-col-.5,row=floor(s.y),each=noise(vec2(col*7.3,p.y*9.),vec2(100000.,9.));
    bare=smoothstep(.10+.16*each,.50,abs(x))*(.62+.76*each);
    h=.00015*sqrt(max(0.,1.-4.*x*x))*(.84+.16*cos(6.28318*(s.y+.5*abs(x))));
    // What one sees first is the columns, close and even. The fibres only make faint streaks across them, most a few millimetres long and here and there a lighter one of some centimetres.
    float f=noise(vec2(p.x*22.+row*13.,row),vec2(22.,100000.))-.5,g=noise(vec2(p.x*56.+row*29.,row+.5),vec2(56.,100000.))-.5,fleck=smoothstep(.70,.92,noise(vec2(p.x*34.+row*5.,row+9.),vec2(34.,100000.)));
    float pale=smoothstep(.66,.90,noise(vec2(p.x*3.+row*7.,row+3.3),vec2(3.,100000.)));
    tone=.5+.32*f+.38*g-.19*fleck+.27*pale+.33*(noise(p*vec2(170.,230.),vec2(170.,230.))-.5);
  }
  else{ // plain weave: over one thread, under the next. No thread is quite as thick as the one beside it
    vec2 n=vec2(180.,160.),s=p*n+.24*vec2(noise(p*vec2(90.,24.),vec2(90.,24.))-.5,noise(p*vec2(24.,80.)+5.1,vec2(24.,80.))-.5),c=floor(s),f=s-c-.5;
    c=mod(c,n);
    float up=.5+.5*cos(3.14159*(s.y-.5+c.x)),across=1.-(.5+.5*cos(3.14159*(s.x-.5+c.y))); // how high the thread that runs up stands here, and the one that crosses it
    float a=.40+.16*noise(vec2(c.x*7.3,p.y*11.),vec2(100000.,11.)),b=.40+.17*noise(vec2(p.x*11.,c.y*5.7),vec2(11.,100000.));
    float over=abs(f.x)<a?sqrt(1.-f.x*f.x/(a*a))*(.35+.65*up):0.,under=abs(f.y)<b?sqrt(1.-f.y*f.y/(b*b))*(.35+.65*across):0.;
    h=max(over,under);tone=over>under?noise(vec2(c.x*3.7,p.y*26.),vec2(100000.,26.)):noise(vec2(p.x*26.,c.y*4.1),vec2(26.,100000.));
    bare=1.-smoothstep(.12,.55,h);h*=.00009*(.92+.16*noise(s*vec2(4.,4.),n*4.));
  }
  float f=stray(p,34.,.035)+stray(p+.37,52.,.03);
  if(kind<1.5){h+=.00006*f;tone+=.45*f;bare*=1.-.6*f;}
  return h;
}
void main(){
  float bare,tone,b2,t2,e=1./RES,h=cloth(vAt,bare,tone),hx=cloth(fract(vAt+vec2(e,0.)),b2,t2),hy=cloth(fract(vAt+vec2(0.,e)),b2,t2);
  vec2 slope=vec2(hx-h,hy-h)/(e*${TILE.toFixed(4)});
  float strong=kind<1.5?.36:kind>6.5?.90:kind>4.5&&kind<5.5?.62:kind>3.5&&kind<4.5?.22:.30,light=(1.-strong*.95*bare)*(1.+strong*.42*(tone-.5)*2.);
  gl_FragColor=vec4(slope/${(2*SLOPE).toFixed(2)}+.5,clamp(light*.5,0.,1.),bare);
}`

const broad=`${tools}
float relief(vec2 p){ // cloth never lies quite flat: short ripples, mostly crossways, and here and there a pill
  float h=.00016*(noise(p*vec2(17.,23.),vec2(17.,23.))-.5)+.00007*(noise(p*vec2(43.,51.)+3.7,vec2(43.,51.))-.5)+.00003*(noise(p*vec2(120.,160.),vec2(120.,160.))-.5);
  vec2 s=p*22.,c=floor(s);float r=hash(c+41.);
  if(r<.06){vec2 q=(s-c-vec2(.3+.4*hash(c+5.),.3+.4*hash(c+9.)))*${(BROAD/22).toFixed(5)};float w=.00045+.00045*hash(c+2.);h+=.00013*exp(-dot(q,q)/(w*w))*(.7+.6*noise(p*900.,vec2(900.)));}
  return h;
}
void main(){
  float e=1./RES,h=relief(vAt);vec2 slope=vec2(relief(fract(vAt+vec2(e,0.)))-h,relief(fract(vAt+vec2(0.,e)))-h)/(e*${BROAD.toFixed(3)});
  // Along a course the yarn is spun from fibres that took the dye unevenly: short streaks, a stitch high, lighter as often as darker. Their strength, length,
  // height and evenness follow a photograph of grey heather jersey (workspace/studies/pictures/ciara/master/dressed_full.png).
  // Every course starts at another fraction of a cell. With whole numbers the cells of all courses would lie over each other, and from a few metres that is a grid.
  float row=floor(vAt.y*320.),a=noise(vec2(vAt.x*62.+row*13.618,row),vec2(62.,100000.)),b=noise(vec2(vAt.x*190.+row*29.382,row+.5),vec2(190.,100000.));
  row=floor(vAt.y*213.+.35*noise(vAt*vec2(40.,20.),vec2(40.,20.)));float d=noise(vec2(vAt.x*36.+row*7.236,row+9.),vec2(36.,100000.)),torn=.45+.55*noise(vAt*vec2(170.,320.)+2.,vec2(170.,320.));
  float streak=exp((.41*(a-.5)+.41*(d-.5))*(.4+.9*torn)+.28*(b-.5)+.42*(noise(vAt*vec2(410.,560.)+5.,vec2(410.,560.))-.5));
  float cloud=noise(vAt*5.,vec2(5.))*.6+noise(vAt*13.+4.,vec2(13.))*.4;
  gl_FragColor=vec4(slope/${(2*GENTLE).toFixed(2)}+.5,clamp(streak*.5,0.,1.),cloud);
}`

// Fine wrinkles as they lie in cloth that is pushed together from left and right. A few long folds, unevenly far apart; between them shorter and
// finer ones that come and go. Their slope is about .6 on average.
const crumple=`${tools}
float n2(vec2 p,float a,float b,float s){vec2 n=vec2(a,b);return noise(p*n+s,n);}
float fold(vec2 p){
  float one=.5+.5*sin(6.28318*(9.*p.x+1.9*n2(p,4.,3.,1.3)+.95*n2(p,9.,5.,2.1)+.25*n2(p,19.,9.,3.7)));one=2.*pow(max(one,0.),1.5)-1.;
  float two=sin(6.28318*(17.*p.x+2.6*n2(p,7.,5.,6.2)+.9*n2(p,13.,7.,7.9))),three=sin(6.28318*(27.*p.x+3.2*n2(p,9.,7.,10.4)+.8*n2(p,23.,11.,4.4)));
  return ${(CRUMPLE/6.28318).toFixed(6)}*(.70*one*(.35+.85*smoothstep(.25,.75,.7*n2(p,9.,4.,4.6)+.3*n2(p,17.,7.,5.5)))/9.
    +.95*two*smoothstep(.40,.78,.6*n2(p,11.,6.,8.8)+.4*n2(p,21.,9.,9.3))/17.+.38*three*smoothstep(.55,.85,n2(p,16.,8.,11.6))/27.);
}
void main(){
  float e=1./RES,h=fold(vAt),d=e*${CRUMPLE.toFixed(3)};
  vec2 slope=vec2(fold(fract(vAt+vec2(e,0.)))-h,fold(fract(vAt+vec2(0.,e)))-h)/d;
  gl_FragColor=vec4(slope/${(2*STEEP).toFixed(2)}+.5,clamp(.5+h*${(6.28318*9/CRUMPLE*.6).toFixed(3)},0.,1.),1.);
}`

// Small flowers with a few leaves and buds, strewn over the cloth. What comes out is ink, already multiplied by how much of the ground it covers.
const sprig=`${tools}
vec2 cell(vec2 p,vec2 n,out vec2 c){vec2 s=p*n;s.x+=.5*mod(floor(s.y),2.);c=floor(s);return s;}
void lay(inout vec4 ink,vec3 dye,float a){ink=ink*(1.-a)+vec4(dye,1.)*a;}
float leaf(vec2 q,vec2 at,float turn,vec2 size){q-=at;q=vec2(cos(turn)*q.x+sin(turn)*q.y,cos(turn)*q.y-sin(turn)*q.x)/size;float w=1.-q.x*q.x;return smoothstep(.16,-.16,abs(q.y)-w*w*.9)*step(abs(q.x),1.);}
void main(){
  vec4 ink=vec4(0.);const float mm=${(1000*PRINT).toFixed(0)}.;
  vec3 petal=vec3(0.611,0.536,0.449),heart=vec3(0.565,0.220,0.102),green=vec3(0.082,0.130,0.117),bud=vec3(0.565,0.201,0.173);
  for(float big=0.;big<2.;big++){ // buds first, flowers over them
    vec2 n=big<.5?vec2(6.,8.):vec2(5.,6.);
    for(float j=-1.;j<2.;j++)for(float i=-1.;i<2.;i++){
      float row=floor(vAt.y*n.y)+j,shift=.5*mod(row+20.*n.y,2.),col=floor(vAt.x*n.x-shift)+i;
      vec2 id=mod(vec2(col,row)+20.*n,n)+vec2(big*31.,big*17.);float a=hash(id),b=hash(id+7.7),c=hash(id+3.1);
      vec2 q=(vAt*n-vec2(col+shift+.5,row+.5)-(vec2(a,b)-.5)*(big<.5?.62:.40))*mm/n;float t=6.28318*c;q=vec2(cos(t)*q.x+sin(t)*q.y,cos(t)*q.y-sin(t)*q.x);
      float r=length(q),o=atan(q.y,q.x);
      if(big<.5){
        if(a<.30)continue;
        lay(ink,green,leaf(q,vec2(1.5,-.9),-.6,vec2(1.5,.55)));lay(ink,green,.8*smoothstep(.16,.02,abs(q.y+.25*q.x))*step(-.2,q.x)*step(q.x,2.6));
        lay(ink,bud,smoothstep(.95+.10,.95-.10,r*(1.+.10*cos(3.*o))));
      }else{
        float R=3.9+1.3*b,p=abs(cos(2.5*o)),edge=R*(.50+.50*pow(p,.55))*(1.+.05*sin(o*3.+a*9.));
        lay(ink,green,leaf(q,vec2(R*1.02,R*.42),.5,vec2(2.7,1.0)));lay(ink,green,leaf(q,vec2(-R*.72,-R*.92),.95,vec2(2.4,.9)));
        lay(ink,petal*(.86+.14*p)*mix(vec3(.80,.72,.66),vec3(1.),smoothstep(.12,.62,r/R)),smoothstep(edge+.12,edge-.12,r));
        lay(ink,heart*(.8+.4*noise(q*2.+9.,vec2(100.))),smoothstep(R*.235+.12,R*.235-.12,r));
      }
    }
  }
  gl_FragColor=ink*(.94+.06*noise(vAt*vec2(400.),vec2(400.)));
}`

// Draws those that are asked for by name. Textures of 1024 by 1024 at a desk and 512 on a phone, which goes without the wrinkles.
export function makeWeave(T,renderer,tier,names){
  const size=tier==='phone'?512:1024,look={minFilter:T.LinearMipmapLinearFilter,magFilter:T.LinearFilter,wrapS:T.RepeatWrapping,wrapT:T.RepeatWrapping,generateMipmaps:true,anisotropy:Math.min(tier==='phone'?4:8,renderer.capabilities.getMaxAnisotropy()),depthBuffer:false}
  const pieces=new T.WebGLArrayRenderTarget(size,size,names.length,look),whole=new T.WebGLRenderTarget(size,size,look),fine=tier==='phone'?null:new T.WebGLRenderTarget(512,512,look)
  const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,0,1),paint=code=>new T.ShaderMaterial({uniforms:{kind:{value:0}},vertexShader:'varying vec2 vAt;void main(){vAt=uv;gl_Position=vec4(position.xy,0.,1.);}',fragmentShader:code.replaceAll('RES',size.toFixed(1)),depthTest:false,depthWrite:false})
  const near=paint(weave),far=paint(broad),card=new T.Mesh(new T.PlaneGeometry(2,2),near)
  card.frustumCulled=false;scene.add(card)
  const was=renderer.getRenderTarget(),clear=renderer.autoClear,shadows=renderer.shadowMap.autoUpdate
  renderer.shadowMap.autoUpdate=false
  names.forEach((name,k)=>{
    const ink=PRINTS.includes(name)?paint(sprig):null
    card.material=ink??near;near.uniforms.kind.value=WEAVES.indexOf(name);renderer.setRenderTarget(pieces,k);renderer.render(scene,camera);ink?.dispose()
  })
  card.material=far;renderer.setRenderTarget(whole);renderer.render(scene,camera)
  if(fine){const small=paint(crumple.replaceAll('RES','512.'));card.material=small;renderer.setRenderTarget(fine);renderer.render(scene,camera);small.dispose()}
  renderer.setRenderTarget(was);renderer.autoClear=clear;renderer.shadowMap.autoUpdate=shadows
  near.dispose();far.dispose();card.geometry.dispose()
  return {weave:pieces.texture,broad:whole.texture,crumple:fine?.texture??null,dispose(){pieces.dispose();whole.dispose();fine?.dispose()}}
}
