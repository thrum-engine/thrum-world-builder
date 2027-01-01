// What living skin adds to the skin's own shader, at the places agreed in workspace/studies/LIVING.md: comment lines in skin/shader.js.

import {LAYER,LINES,SIDE} from '../lines.js'

export const MARKS=6,WIDE=512 // presses remembered at once; texels in a row of livingNow
const f=(x,n=4)=>{const s=Number(x).toFixed(n);return `(${s.includes('.')?s:s+'.'})`} // in brackets, because a measured number may be negative

const both=`
#define LIVING
varying vec4 vLiving,vFold;       // change of blood, of its oxygen, folds one way and the other (above zero: share of the person's own lines, below: depth of the shared ones in mm); where across the folds, sweat, how far stretch counts here (not on lids, which unfold)
uniform vec4 livingPress[${MARKS}],livingMark[${MARKS}]; // where a finger pressed and how wide; how pale, how flushed, how far in it is still pale, how pale the pulled skin around it is
uniform int livingMany;uniform vec4 livingOxygen,livingDial; // colour of a whole step of oxygen and its growth with blood; strength of folds, of stretch, sweat, what to show
// The lines measured from this person's pictures share a texture with others of that kind (lines.js): height one way and the other, darkness one way, and 1
// less darkness the other way. Their window in the layout: left, top, side, and millimetres of height that a full value stands for.
${LINES}
uniform vec4 livingFace;
uniform vec4 livingDark; // how much a line darkens red, green and blue, against each other; what lips lose besides blood when they are pressed
uniform vec3 livingLow;uniform vec2 livingParts; // the same for the wide valleys of cheeks, chin and lower lids, where no red light gets in from beside; where the lower face begins, and how high the eyes are
vec3 livingFilm=vec3(0.); // the same for red, green and blue, as films have shown it (furrows.py); below zero lighter
float livingPull=0.,livingBunch=0.,livingDeep=0.,livingOwn=0.; // the last two: how much darker (log) it is here because this is the bottom of a fold, the last where a photograph of this very expression says so
float livingBlood(){
  float b=vLiving.x,pale=0.,red=0.;
  for(int i=0;i<livingMany;i++){
    vec4 m=livingMark[i];float x=length(vRest-livingPress[i].xyz)/livingPress[i].w;
    if(x>3.)continue;
    x*=1.+.04*sin(dot(vRest,vec3(431.,-377.,509.)))+.03*sin(dot(vRest,vec3(-911.,733.,617.))); // vessels do not end on a circle
    // Under the finger they are empty. The skin around a dent is pulled tight and pales as well: beside a finger pressed a centimetre deep both people's
    // photographs show 0.9 e-folds of blood less at its rim, half of that 15 mm from its middle and nothing at 25. A fifth of it is the stretch of the
    // soft body itself.
    float far=max(x-1.,0.)/.85;
    pale=max(pale,max(m.x*smoothstep(m.z+.42,m.z-.42,x),m.w*exp(-far*far)));
    red+=m.y*smoothstep(1.9,.6,x);
  }
  return max(b+red-.28*pale,-.38);
}
`

// The finest folds of whole expressions, each as its own photograph has them: two expressions to a layer, height and darkness of each.
const MOOD=n=>n?`
uniform vec3 foldNow[${n}];uniform vec2 foldFine; // how much of each expression is in the left and the right half of the upper face and in the lower one; where the lower one begins, and millimetres of height that a full value stands for
`:''
const mood=n=>n?`
  if(all(greaterThan(at,vec2(.004)))&&all(lessThan(at,vec2(.996)))){
    float low=clamp((foldFine.x-vRest.y)/.008+.5,0.,1.),left=smoothstep(-.005,.005,vRest.x);vec3 by=vec3(left*(1.-low),(1.-left)*(1.-low),low);
    vec2 w=vec2(max(1./${SIDE}.,.5*max(length(ax),length(ay))),0.);
    for(int i=0;i<${n};i++){
      float g=dot(by,foldNow[i])*livingDial.x;if(g<.01)continue;
      float z=float(${LAYER.moods}+i/2);bool odd=(i&1)==1;
      #define FINE(q) (odd?textureGrad(faceLines,vec3(q,z),ax,ay).ba:textureGrad(faceLines,vec3(q,z),ax,ay).rg)
      float k=g*foldFine.y*255./127./(2.*w.x),hu=k*(FINE(at+w.xy).x-FINE(at-w.xy).x),hv=k*(FINE(at+w.yx).x-FINE(at-w.yx).x);
      skinG+=((hu*ax.x+hv*ax.y)*r1+(hu*ay.x+hv*ay.y)*r2)*turn;
      float m=FINE(at).y;livingOwn+=g*(odd?1.-m:m);
    }
  }`:''

// What this person's films show of dark and light in folds beyond all that (furrows.py): four expressions to a layer.
const FILM=n=>n?`
uniform vec3 filmNow[${n}],filmTint[4];uniform vec2 filmFine; // how deep the folds of each expression are in the same three parts of the face; how much of it red, green and blue lose, dark and light, above and below; where the lower face begins, and how much darker a full value is
`:''
const film=n=>n?`
  if(all(greaterThan(at,vec2(.004)))&&all(lessThan(at,vec2(.996)))){
    float low=clamp((filmFine.x-vRest.y)/.008+.5,0.,1.),left=smoothstep(-.005,.005,vRest.x),more=0.;vec3 by=vec3(left*(1.-low),(1.-left)*(1.-low),low);
    for(int i=0;i<${n};i++){
      float g=dot(by,filmNow[i])*livingDial.x;if(g<.01)continue;
      more+=g*filmFine.y*(255.*textureGrad(faceLines,vec3(at,float(${LAYER.films}+i/4)),ax,ay)[i&3]-128.)/127.;
    }
    livingFilm=min(more*(more>0.?mix(filmTint[0],filmTint[2],low):mix(filmTint[1],filmTint[3],low)),vec3(.9));
  }`:''

const relief=(n,f)=>`
{
  vec3 n=normalize(vNormal),sx=-dFdx(vViewPosition)*1000.,sy=-dFdy(vViewPosition)*1000.;
  // How far this bit of skin is stretched: the same two pixel steps on the resting body and here. Squares of the largest and the smallest stretch.
  float a=dot(skinRx,skinRx),b=dot(skinRx,skinRy),c=dot(skinRy,skinRy),d=max(a*c-b*b,1e-6*a*c+1e-12),A=dot(sx,sx),B=dot(sx,sy),C=dot(sy,sy);
  float mid=.5*(c*A-2.*b*B+a*C)/d,gap=sqrt(max(mid*mid-max((A*C-B*B)/d,1e-6),0.)),m1=max(mid+gap,1e-3),m2=max(mid-gap,1e-3);
  livingPull=max(sqrt(m1)-1.,0.)*.6*vFold.w;livingBunch=max(1.-sqrt(m2),0.)*.6*vFold.w;
  // Pulled skin irons its fine relief flat along the pull; pushed together it heaps it up. Each slope is scaled by the stretch along its own direction.
  float k=1.5*livingDial.y*.6*vFold.w,F1=clamp(pow(m1,-k),.3,2.),F2=clamp(pow(m2,-k),.3,2.),q1=gap>1e-3?(F1-F2)/(m1-m2):0.,q0=F1-q1*m1;
  float gx=dot(sx,skinG),gy=dot(sy,skinG);
  skinG=q0*skinG+q1*(c*sx*gx-b*(sx*gy+sy*gx)+a*sy*gy)/d;
  vec2 fx=dFdx(vFold.xy),fy=dFdy(vFold.xy),own=max(vLiving.zw,0.)*livingDial.x,deep=max(-vLiving.zw,0.)*livingDial.x,at=(vSkinUv-livingFace.xy)/livingFace.z,ax=dFdx(at),ay=dFdy(at);
  #ifdef CREASES
    deep*=1.-.75*creaseHere; // hands and feet fold along lines of their own, skin/creases.js
  #endif
  vec3 r1=cross(sy,n),r2=cross(n,sx);float e=dot(sx,r1),turn=sign(e)/max(abs(e),1e-9);
  // The lines this very person's face folds along, as deep as the squeeze of this moment makes them.
  if(livingFace.w>0.&&max(own.x,own.y)>.004&&all(greaterThan(at,vec2(.004)))&&all(lessThan(at,vec2(.996)))){
    vec2 k=own*livingFace.w*255./127.,w=vec2(max(1./${SIDE}.,.5*max(length(ax),length(ay))),0.);
    #define OWN(q) textureGrad(faceLines,vec3(q,${LAYER.living}.),ax,ay)
    float hu=dot(OWN(at+w.xy).rg-OWN(at-w.xy).rg,k)/(2.*w.x),hv=dot(OWN(at+w.yx).rg-OWN(at-w.yx).rg,k)/(2.*w.x);
    skinG+=((hu*ax.x+hv*ax.y)*r1+(hu*ay.x+hv*ay.y)*r2)*turn;
    vec2 m=OWN(at).ba;float o=dot(vec2(m.x,1.-m.y),own);
    livingDeep+=o;
  }
${mood(n)}${film(f)}
  // Everywhere else: broad rounded ridges with sharp valleys between them, on lines that belong to the skin. No two are alike: they wander, one is deep
  // and the next hardly there, each breaks off after a while, and finer ones run between them. All of that is measured in steps from line to line, so
  // it suits the wide folds of a neck and the narrow ones of a finger.
  if(max(deep.x,deep.y)>.004){
    float low=0.;
    const float FAR=.07; // the soft noise has three bumps from edge to edge, so one for every five lines
    vec3 q=vec3(vFold.xy,vFold.x-vFold.y)*FAR+.37,qx=vec3(fx,fx.x-fx.y)*FAR,qy=vec3(fy,fy.x-fy.y)*FAR;
    float stray=textureGrad(skinMicro,q,qx,qy).b;
    vec2 bend=.7*vec2(textureGrad(skinMicro,q+qx,qx,qy).b-stray,textureGrad(skinMicro,q+qy,qx,qy).b-stray);
    for(int i=0;i<2;i++)for(int k=0;k<2;k++){
      float close=k==0?1.:2.3,p=(vFold[i]+.7*(stray-.5))*close+float(k)*.37,line=floor(p+.5),along=vFold[1-i];
      vec2 step_=(vec2(fx[i],fy[i])+bend)*close; // lines a pixel
      float some=fract(sin(line*12.9898+float(i)*4.1+float(k)*7.7)*43758.5453);
      float much=(.35+1.1*some*some)*smoothstep(.30,.56,textureLod(skinMicro,vec3(along*.035,some*7.,.5*float(i)),0.).a);
      float h=deep[i]*(k==0?much:.35*much)*(1.-smoothstep(.3,.8,abs(step_.x)+abs(step_.y)));
      if(h<.003)continue;
      float s=sin(PI*p),w=mix(.24,.10,smoothstep(.05,.6,h)),r=sqrt(s*s+w*w);
      skinG+=(step_.x*r1+step_.y*r2)*turn*h*PI*s*cos(PI*p)/r;
      // How dark the bottom is follows from how steep its walls are, not from its depth: narrow folds over a knuckle are dark, wide ones at a waist are not.
      float steep=PI*h*close*sqrt(max((c*fx[i]*fx[i]-2.*b*fx[i]*fy[i]+a*fy[i]*fy[i])/d,0.));
      low+=.7*log(1.+steep*steep)*max(0.,1.-r-.12);
    }
    livingDeep+=min(low,.7);
  }
  float g=length(skinG);skinG*=min(1.,1.5/max(g,1e-4))*smoothstep(0.,.2,dot(n,normalize(vViewPosition)));
}`

const shine=`
{
  skinGloss*=exp(-1.5*min(livingDeep+livingOwn,.9)); // no lamp is mirrored at the bottom of a fold
  // Tight skin is smooth and glossy, bunched skin rough and dull. Sweat lies on it as a film.
  float sleek=smoothstep(.08,.45,livingPull)*(1.-smoothstep(.1,.35,livingBunch))*livingDial.y,dull=smoothstep(.08,.4,livingBunch)*livingDial.y,wet=clamp(vFold.z*livingDial.z,0.,1.);
  skinTight*=1.-.5*sleek+.35*dull;skinBroad*=1.-.3*sleek+.2*dull;skinGloss*=1.+.3*sleek-.2*dull;
  skinTight=mix(skinTight,.05,.75*wet);skinBroad=mix(skinBroad,.11,.6*wet);skinGloss*=1.+.8*wet;
  if(livingDial.w>.5){ // for looking at what it does
    vec3 cold=vec3(.02,.12,.6),none=vec3(.5),hot=vec3(.7,.03,.02);
    float v=livingDial.w<1.5?livingBlood()/.25:livingDial.w<2.5?(livingPull-livingBunch)/.4:livingDial.w<3.5?0.:vLiving.y/.4;
    diffuseColor.rgb=mix(none,v<0.?cold:hot,clamp(abs(v),0.,1.));
    if(livingDial.w>2.5&&livingDial.w<3.5)diffuseColor.rgb=mix(none,vec3(.9,.25,.02),clamp(max(max(vLiving.z,vLiving.w),max(-vLiving.z,-vLiving.w)/.6),0.,1.))*(.35+.65*abs(sin(PI*vFold.x)))*(.7+.3*abs(sin(PI*vFold.y)));
  }
}`

// What leaves the bottom of a fold has to get past its walls, whichever lamp it came from and however far it has wandered inside, and it has turned redder
// with each touch. That was read from photographs as how much darker the finished light is, so it goes onto the finished light: earlier on, the skin's own
// scattering would redden it a second time.
const last=`#include <aomap_fragment>
{float valley=clamp((livingParts.x-vRest.y)/.008+.5,0.,1.)*(1.-(1.-smoothstep(.012,.017,abs(vRest.x)))*smoothstep(-.040,-.032,vRest.y-livingParts.y)); // below the eyes, but not on the nose
vec3 kept=exp(-min(livingDeep,.9)*mix(livingDark.rgb,livingLow,valley)-min(livingOwn,.9)); // the photographs' own darkness takes all colours alike: no tint is made up for it
kept*=exp(-livingFilm);reflectedLight.indirectDiffuse*=kept;reflectedLight.directDiffuse*=kept;
float less=exp(-max(livingFilm.g,0.));reflectedLight.directSpecular*=less;reflectedLight.indirectSpecular*=less;}`

// Puts code where the skin's shader has a marked place. Says which places it did not find.
function put(text,mark,code,missing){
  const line=`//living ${mark}`
  if(!text.includes(line))missing.push(mark)
  return text.replace(line,()=>code)
}
function pigments(s,missing,moods=0,films=0){
  let g=s.fragmentShader
  g=put(g,'pars',both+MOOD(moods)+FILM(films),missing)
  // Lips are darker than the skin around them, and the fit calls a part of that melanin. Most of it is blood that lies deep, and it goes with the rest: a lip
  // that is pressed empty comes to look like the skin beside it, not like yellow wax.
  g=put(g,'blood','float living=livingBlood();p.y+=living;p.x+=living*livingDark.w*skinRed*(1.-s1.b);',missing)
  g=put(g,'paint',`c*=exp(clamp(vLiving.y,-1.,1.)*livingOxygen.rgb*exp((clamp(q.y,0.,1.)-${f(.635)})*livingOxygen.a));`,missing)
  s.fragmentShader=g
}
function vertex(s,uniforms,rows){
  Object.assign(s.uniforms,uniforms)
  // The eyes study draws lids with the body's own shader and says there which body vertex each of theirs stands for.
  const id=/\blidBody\b/.test(s.vertexShader)?'lidBody':'gl_VertexID'
  // The vertex stage may read 16 textures, and with every feature on they are all taken. Where the soft body has replaced the stage's first flesh,
  // that one's texture is never read any more, only still declared. Its place is taken here.
  if(/\bsoftCarry\b/.test(s.vertexShader))s.vertexShader=s.vertexShader.replace(/uniform (?:highp |mediump )?sampler2D fleshShift;/,'\n#define fleshShift livingNow\n')
  s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nuniform highp sampler2D livingNow;varying vec4 vLiving,vFold;')
    .replace('#include <fog_vertex>',`#include <fog_vertex>
{ivec2 c=ivec2(${id}%${WIDE},${id}/${WIDE});vLiving=texelFetch(livingNow,c,0);vFold=texelFetch(livingNow,c+ivec2(0,${rows}),0);}`)
}

// The picture itself.
export function show(s,uniforms,rows,moods=0,films=0){
  const missing=[]
  if(!/skinPigments/.test(s.fragmentShader))return missing // no skin study on this body: nothing to add to
  vertex(s,uniforms,rows)
  pigments(s,missing,moods,films)
  const g=put(put(s.fragmentShader,'relief',relief(moods,films),missing),'shine',shine,missing).replace('#include <aomap_fragment>',()=>last)
  // The stage's own stand-in for paling under a finger would come on top.
  s.fragmentShader=g.replace(/for\(int i=0;i<2;i\+\+\)\{\s*if\(handRest\[i\]\.w<=0\.\)continue;\s*float d=length\(vStageRest-handRest[\s\S]*?\n\}\n/,'')
  return missing
}
// Light on its way in: the same blood dims it.
export function light(s,uniforms,rows){
  const missing=[]
  if(s.vertexShader.includes('livingNow')||!/skinPigments/.test(s.fragmentShader))return missing
  vertex(s,uniforms,rows)
  pigments(s,missing)
  return missing
}
