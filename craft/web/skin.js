// Skin for sculpted characters. Colour comes from the photographs; everything finer than their pixels is grown here.
// Pores and the tiny plates between them are cells measured in millimetres on the resting body, so they need no texture,
// have no seams, move with the skin, and fade out once they are smaller than a screen pixel.

const cells=`
vec3 hash3(vec3 p){
  p=fract(p*vec3(.1031,.1030,.0973));p+=dot(p,p.yxz+33.33);
  return fract((p.xxy+p.yxx)*p.zyx);
}
// Smooth minimum over the nearest cell centres: a field of soft domes with creases between them, and its slope.
vec4 domes(vec3 p,float blend){
  vec3 i=floor(p),f=p-i;float sum=0.;vec3 slope=vec3(0.);
  for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++)for(int z=-1;z<=1;z++){
    vec3 g=vec3(x,y,z),r=g+hash3(i+g)*.9+.05-f;float w=exp(-blend*dot(r,r));
    sum+=w;slope+=2.*blend*w*r;
  }
  return vec4(-slope/(sum*blend),-log(sum)/blend);
}`

export function growSkin(material,uniforms){
  material.customProgramCacheKey=()=>'grown-skin'
  material.onBeforeCompile=s=>{
    Object.assign(s.uniforms,uniforms)
    s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>
attribute vec4 _flesh_node;attribute vec4 _flesh_weight;attribute float _basewear;
uniform sampler2D fleshShift;uniform float fleshWidth,fleshOn;
varying float vWorn;varying vec3 vRest;varying mat3 vRestTurn;
vec3 fleshAt(float i){float x=mod(i,fleshWidth);return texelFetch(fleshShift,ivec2(int(x),int((i-x)/fleshWidth+.5)),0).xyz;}`)
      .replace('#include <skinning_vertex>',`#include <skinning_vertex>
vRest=position;vWorn=_basewear;
#ifdef USE_SKINNING
vRestTurn=mat3(viewMatrix*modelMatrix)*mat3(skinMatrix);
if(fleshOn>.5){vec4 w=_flesh_weight;
  if(w.x+w.y+w.z+w.w>.5)transformed+=fleshAt(_flesh_node.x)*w.x+fleshAt(_flesh_node.y)*w.y+fleshAt(_flesh_node.z)*w.z+fleshAt(_flesh_node.w)*w.w;}
#else
vRestTurn=mat3(1.);
#endif`)
    s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
varying float vWorn;varying vec3 vRest;varying mat3 vRestTurn;
uniform float clay,scatter;uniform vec3 tone;
float skin=1.; // 0 where there is underwear, metres inside whose hem vWorn says
${cells}
vec3 broadNormal;float oil=0.;`)
      .replace('#include <map_fragment>',`#include <map_fragment>
skin=1.-smoothstep(-.5,.5,vWorn/max(fwidth(vWorn),1e-6))*step(1e-6,abs(vWorn));
diffuseColor.rgb*=mix(vec3(1.),tone,skin);
if(clay>.5)diffuseColor.rgb=mix(vec3(.27),vec3(.52,.50,.47),skin);`)
      .replace('#include <normal_fragment_maps>',`#include <normal_fragment_maps>
broadNormal=normal;
{ // Two sizes of cell: plates about .9 mm across and finer grain inside them.
  vec3 mm=vRest*1000.;float pixel=max(length(dFdx(mm)),length(dFdy(mm)));
  float near=skin*(1.-smoothstep(.18,.55,pixel)),fine=1.-smoothstep(.07,.2,pixel);
  if(near>.001&&clay<.5){
    vec4 a=domes(mm/vec3(.92,.80,.92),5.);
    vec3 g=a.xyz*.17*near;oil=near*smoothstep(.02,.3,a.w);
    if(fine>.001)g+=domes(mm/.31+17.,5.).xyz*.09*fine;
    normal=normalize(normal-normalize(vRestTurn[0])*g.x-normalize(vRestTurn[1])*g.y-normalize(vRestTurn[2])*g.z);
  }
}`)
      .replace('#include <roughnessmap_fragment>',`#include <roughnessmap_fragment>
roughnessFactor=mix(.92,clay>.5?.62:roughnessFactor,skin);`)
      // Red light travels furthest inside skin, so it wraps around the turn into shadow; blue hardly does.
      .replace('#include <lights_physical_pars_fragment>',`#include <lights_physical_pars_fragment>
void skinDirect(const in IncidentLight L,const in vec3 P,const in vec3 N,const in vec3 V,const in vec3 C,const in PhysicalMaterial m,inout ReflectedLight o){
  ReflectedLight t=ReflectedLight(vec3(0.),vec3(0.),vec3(0.),vec3(0.));
  RE_Direct_Physical(L,P,N,V,C,m,t);
  float soak=scatter*skin,d=dot(broadNormal,L.direction);vec3 wrap=vec3(.38,.15,.07)*soak;
  vec3 soft=clamp((d+wrap)/((1.+wrap)*(1.+wrap)),0.,1.);
  float hard=max(dot(N,L.direction),0.);
  o.directDiffuse+=mix(vec3(hard),soft,vec3(.85,.6,.45)*soak)*L.color*BRDF_Lambert(m.diffuseColor);
  vec3 H=normalize(L.direction+V);float nh=max(dot(broadNormal,H),0.),r=.62,a2=r*r*r*r,q=nh*nh*(a2-1.)+1.;
  float sheen=a2/(PI*q*q)*.25*max(d,0.);
  o.directSpecular+=mix(t.directSpecular,vec3(.028)*sheen*L.color*3.+t.directSpecular*(.55+.35*oil),clay>.5?0.:skin);
}
#undef RE_Direct
#define RE_Direct skinDirect`)
  }
  return material
}
