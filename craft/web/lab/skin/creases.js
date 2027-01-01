// The lines of hands and feet: those of the palm, over the joints, at the roots of the fingers. How dark each is was read from this person's own close-ups
// (thrum_pipeline/sculpt/joint/creases.py), a picture with a channel for each hand and foot. The body's normal map holds their relief for a hand held open.
//
// Here comes what depends on the pose. Skin folds in along these very lines: on the inner side of a joint that bends they grow deep and dark, on its outer
// side, over a knuckle, they are pulled flat and vanish. How far a joint is bent comes from the skeleton, and how much of it a place feels from how near it lies.

import {LAYER,LINES,SIDE,lines} from '../lines.js'

const HOME='/lab/skin/',FINGERS=['Thumb','Index','Middle','Ring','Pinky']
const REACH=.42 // how far along the skin a joint folds it, in lengths of the shorter of the two bones that meet there
const GROWS=.8,FLATTENS=1.3 // for each radian: how much darker and deeper a line gets, and how fast it goes
const MOST=.95 // no line is darker than this in the logarithm: at the bottom of a shut fold there is hardly any light
const FOLD={dark:.6,deep:.4,wide:.36,pad:.45,palm:1.1} // where a finger bends, its skin folds in along one line: how dark and deep (mm) that gets, half its width, how far the skin beside it swells, and the pad below the finger
const f=x=>`(${Number(x).toFixed(5)})`

// The joints of hands and feet: where they lie in the resting body, which way their inner side faces, and how to read how far they are bent.
function joints(T,stage,parts,folds={}){
  const {bones,boneInverses}=stage.skeleton,at=new Map(bones.map((b,i)=>[b.name,i])),M=new T.Matrix4(),V=T.Vector3
  const rest=n=>{const i=at.get(n);return i===undefined?null:new V().setFromMatrixPosition(M.copy(boneInverses[i]).invert())}
  const nails=stage.meshes?.Nails?.geometry.attributes,list=[],from=[]
  // The inner side of a finger lies across from its nail.
  const nailed=tip=>{
    if(!nails)return null
    const sum=new V(),n=new V(),p=new V()
    for(let i=0;i<nails.position.count;i++)if(p.fromBufferAttribute(nails.position,i).distanceTo(tip)<.022)sum.add(n.fromBufferAttribute(nails.normal,i))
    return sum.length()>1e-6?sum.normalize():null
  }
  for(const part of parts){
    from.push(list.length)
    const side=part.startsWith('left')?'Left':'Right'
    const add=(name,along,before,outer)=>{
      const i=at.get(name),b=bones[i],p=at.get(b.parent?.name),here=rest(name),way=along.clone().normalize(),inner=outer.clone().negate()
      inner.addScaledVector(way,-inner.dot(way)).normalize()
      list.push({i,p,here,way,inner,axis:new V().crossVectors(way,inner),reach:REACH*Math.min(along.length(),before),fold:folds[name]??-99,root:/1$/.test(name)&&!name.includes('Thumb')})
    }
    if(part.endsWith('hand')){
      const n=k=>`${side}Hand${k}`,hand=rest(n(''))
      if(!hand)continue
      const long=rest(n('Middle1')).sub(hand),back=new V().crossVectors(long,rest(n('Pinky1')).sub(rest(n('Index1')))).multiplyScalar(side==='Left'?1:-1).normalize()
      add(n(''),long,long.length(),back)
      for(const k of FINGERS){
        const P=[hand,...[1,2,3,4].map(i=>rest(n(k+i))).filter(Boolean)],outer=nailed(P.at(-1))??back
        for(let i=1;i<P.length-1;i++)add(n(k+i),P[i+1].clone().sub(P[i]),P[i].distanceTo(P[i-1]),outer)
      }
    }else{
      const foot=rest(`${side}Foot`),toes=rest(`${side}ToeBase`),down=new V(0,-1,0)
      if(!foot||!toes)continue
      const long=toes.clone().sub(foot);add(`${side}Foot`,long,.09,down)
      add(`${side}ToeBase`,long.clone().setY(0),.05,down)
    }
  }
  from.push(list.length)
  return {list,from}
}

const pars=(head,{list,from})=>`
${LINES}
const vec3 creaseAt[4]=vec3[4](${head.windows.map(v=>`vec3(${v.map(f).join(',')})`).join(',')}); // where in the layout each hand and foot lies: left, top, side
const int creaseFrom[5]=int[5](${from.join(',')});
uniform vec4 creaseJoint[${list.length}],creaseInner[${list.length}]; // where in the resting body a joint lies, how far it is bent; which way its inner side faces, how far that reaches
const vec4 creaseWay[${list.length}]=vec4[${list.length}](${list.map(j=>`vec4(${[...j.way,j.fold].map(f).join(',')})`).join(',')}); // the way the finger goes on, and how many mm along it the skin folds
const bool creaseRoot[${list.length}]=bool[${list.length}](${list.map(j=>j.root).join(',')});
uniform float creaseShare;float creaseDark=0.,creaseHere=0.; // the second for others: how far this is a hand or a foot, whose folds are drawn here
#define CREASES
void creaseLook(vec3 rx,vec3 ry){ // the two steps on the resting body, in mm
  int mine=-1;float out_=.497;vec2 at;
  for(int i=0;i<4;i++){vec2 q=(vSkinUv-creaseAt[i].xy)/creaseAt[i].z,o=abs(q-.5);float far=max(o.x,o.y);if(far<out_){mine=i;at=q;out_=far;}}
  vec2 ax=dFdx(vSkinUv),ay=dFdy(vSkinUv);
  if(mine<0)return;
  creaseHere=creaseShare*(1.-smoothstep(.47,.497,out_));
  ax/=creaseAt[mine].z;ay/=creaseAt[mine].z;
  vec4 pick=vec4(mine==0,mine==1,mine==2,mine==3);
  #define CREASE(q) dot(textureGrad(faceLines,vec3(q,${LAYER.limbs}.),ax,ay),pick)
  float here=CREASE(at),fold=0.,shut=0.;vec3 rise=vec3(0.); // how far the skin around is pushed together; how dark a fold of a joint is here, and how the skin rises beside it
  for(int i=creaseFrom[mine];i<creaseFrom[mine+1];i++){
    vec3 p=vRest-creaseJoint[i].xyz;float in_=dot(p,creaseInner[i].xyz),reach=creaseInner[i].w;p-=in_*creaseInner[i].xyz;
    float bent=creaseJoint[i].w;fold+=bent*exp(-dot(p,p)/(reach*reach))*clamp(in_/(.45*reach),-1.,1.);
    if(bent>.02&&in_>0.&&creaseWay[i].w>-50.){
      p*=1000.;float x=dot(p,creaseWay[i].xyz)-creaseWay[i].w,y=dot(p,cross(creaseWay[i].xyz,creaseInner[i].xyz)),is=float(i);
      float much=(1.-exp(-bent*bent/.55))*smoothstep(0.,.35*reach,in_)*(1.-smoothstep(8.,11.,abs(y)));
      x+=.35*sin(.9*y+2.1*is)+.18*sin(2.3*y+is)+.012*y*y;
      float w=${f(FOLD.wide)}*(1.+.6*much),v=exp(-x*x/(w*w)),a=(x-3.4)/2.4,b=(x+3.4)/2.4,A=exp(-a*a),B=exp(-b*b),slope=${f(FOLD.deep)}*v*2.*x/(w*w)-${f(FOLD.pad)}*2./2.4*(a*A+b*B);
      shut=max(shut,${f(FOLD.dark)}*much*v*(.8+.2*sin(1.7*y+3.*is)));
      if(creaseRoot[i]){float c=(x+10.)/7.;slope-=${f(FOLD.palm)}*2./7.*c*exp(-c*c);}
      rise+=much*slope*creaseWay[i].xyz;
    }
  }
  float much=fold>0.?1.+${f(GROWS)}*fold:1./(1.+${f(FLATTENS)}*fold*fold-fold*${f(FLATTENS*.5)});
  creaseDark=${f(MOST)}*(1.-exp(-(here*much+shut)/${f(MOST)}))*creaseShare;
  vec2 w=vec2(max(1./${SIDE}.,.5*max(length(ax),length(ay))),0.);
  vec3 n=normalize(vNormal),sx=-dFdx(vViewPosition)*1000.,sy=-dFdy(vViewPosition)*1000.,r1=cross(sy,n),r2=cross(n,sx);
  float k=-${f(head.deep)}*(much-1.)*creaseShare/(2.*w.x),hu=k*(CREASE(at+w.xy)-CREASE(at-w.xy)),hv=k*(CREASE(at+w.yx)-CREASE(at-w.yx)),e=dot(sx,r1);
  float hx=hu*ax.x+hv*ax.y+creaseShare*dot(rise,rx),hy=hu*ay.x+hv*ay.y+creaseShare*dot(rise,ry);
  vec3 g=skinG+(hx*r1+hy*r2)*sign(e)/max(abs(e),1e-9)*smoothstep(0.,.25,dot(n,normalize(vViewPosition)));
  skinG=g*min(1.,1.5/max(length(g),1e-4));
}
// What a groove keeps of the light: some of it is thrown from wall to wall, and each time the skin takes its share, so shallow ones look red and deep ones dark.
vec3 creaseKept(){float lost=1.-exp(-creaseDark*${f(1/BOUNCE)});return (1.-lost)/(1.-lost*vec3(${head.tint.map(t=>f(1-BOUNCE*t)).join(',')}));}
`
const BOUNCE=.69

export function creases({T,stage,folder}){
  const share={value:1},undo=[];let gone=false,bend=null
  const uniforms={creaseShare:share,creaseJoint:{value:[]},creaseInner:{value:[]}}
  const D=new T.Matrix4(),place=new T.Vector3(),size=new T.Vector3(),q=[new T.Quaternion(),new T.Quaternion()]
  const turned=(i,to)=>{D.multiplyMatrices(stage.skeleton.bones[i].matrixWorld,stage.skeleton.boneInverses[i]).decompose(place,to,size);return to}
  const read=async()=>{
    const [head,blob]=await Promise.all([['json','json','json'],['webp','image','blob']].map(([end,kind,as])=>fetch(`${HOME}${folder}/limbs.${end}`,{cache:'no-cache'}).then(r=>r.ok&&(r.headers.get('content-type')??'').includes(kind)?r[as]():null)))
    if(!head||!blob||gone)return // nobody has read this person's hands
    const image=await createImageBitmap(blob,{premultiplyAlpha:'none',colorSpaceConversion:'none'}),own=lines(stage),found=joints(T,stage,head.parts,head.folds)
    if(gone||!found.list.length)return image.close()
    own.put('limbs',image);image.close();undo.push(()=>own.drop('limbs'))
    uniforms.faceLines=own.uniform
    uniforms.creaseJoint.value=found.list.map(j=>new T.Vector4(...j.here,0));uniforms.creaseInner.value=found.list.map(j=>new T.Vector4(...j.inner,j.reach))
    bend=found.list;api.joints=bend
    undo.push(stage.patch(stage.body,'skin',s=>{
      const before=s.fragmentShader
      if(!before.includes('//living relief'))return // the light's own passes draw no lines
      Object.assign(s.uniforms,uniforms)
      s.fragmentShader=before.replace('//living relief',()=>'creaseLook(skinRx,skinRy);\n  //living relief').replace('void main() {',()=>pars(head,found)+'void main() {')
        .replace('#include <aomap_fragment>',()=>'{vec3 kept=creaseKept();reflectedLight.indirectDiffuse*=kept;reflectedLight.directDiffuse*=kept;reflectedLight.indirectSpecular*=1.-.6*creaseDark;}\n#include <aomap_fragment>')
    }))
  }
  read().catch(e=>console.warn('lines of hands and feet:',e.message))
  const api={share,uniforms,
    step(){
      if(!bend)return
      bend.forEach((j,k)=>{
        const r=turned(j.p,q[0]).invert().multiply(turned(j.i,q[1])),a=2*Math.atan2(r.x*j.axis.x+r.y*j.axis.y+r.z*j.axis.z,r.w)
        uniforms.creaseJoint.value[k].w=a>Math.PI?a-2*Math.PI:a<-Math.PI?a+2*Math.PI:a
      })
    },
    dispose(){gone=true;bend=null;undo.splice(0).reverse().forEach(f=>f())}}
  return api
}
