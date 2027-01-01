// Stand-in lashes for the eye page, to prove that the root lines carry them through a blink. The hair study makes the real ones.

import * as T from 'three'
import {ROOTS} from './lids.js'

const chance=n=>{const s=Math.sin(n*12.9898+4.1414)*43758.5453;return s-Math.floor(s)}

export class Lashes{
  constructor(lids,{colour=[.035,.02,.014],length=1,number=1}={}){
    const at=[],shape=[],index=[],ROWS=9
    let id=0
    for(let lid=0;lid<4;lid++){
      const low=lid&1,count=Math.round((low?62:104)*number)
      for(let i=0;i<count;i++){
        id++
        const t=.045+.80*(i+.9*(chance(id)-.5))/count+.015,tuft=Math.round(i/3.2+chance(id+9)*.6),lean=(tuft*3.2/count-i/count)*9
        // Longest a third of the way in from the outer corner.
        const long=(low?4.6:8.6)*length*(.62+.38*Math.sin(Math.PI*Math.min(1,.18+.95*(1-t))))*(.72+.4*chance(id+3)),row=chance(id+5)*(low?.5:.9)
        for(let k=0;k<ROWS;k++)for(const s of [-1,1]){at.push(t,lid,k/(ROWS-1),s);shape.push(long,(low?-.42:-.55)*(t<.5?1:-.55)*Math.abs(t-.5)*2.2+.10*(chance(id+7)-.5)+.02*lean,row,.050*(.7+.6*chance(id+11)))}
        const b=(id-1)*2*ROWS
        for(let k=0;k<ROWS-1;k++){const o=b+2*k;index.push(o,o+1,o+2,o+2,o+1,o+3)}
      }
    }
    const g=new T.BufferGeometry()
    g.setAttribute('position',new T.Float32BufferAttribute(new Float32Array(at.length/4*3),3))
    g.setAttribute('at',new T.Float32BufferAttribute(at,4));g.setAttribute('shape',new T.Float32BufferAttribute(shape,4));g.setIndex(index)
    const m=this.material=new T.ShaderMaterial({transparent:true,depthWrite:false,side:T.DoubleSide,uniforms:{roots:{value:lids.rootMap},colour:{value:new T.Vector3(...colour)},pixels:{value:1000}},
      vertexShader:`attribute vec4 at,shape;uniform sampler2D roots;uniform float pixels;varying float vCover,vAlong;varying vec3 vWay;
vec3 root(int row,float t){float x=t*${ROOTS-1}.;int i=min(int(x),${ROOTS-2});return mix(texelFetch(roots,ivec2(i,row),0).xyz,texelFetch(roots,ivec2(i+1,row),0).xyz,x-float(i));}
void main(){
  int lid=int(at.y+.5);float low=mod(at.y+.01,2.)>.5?1.:0.,s=at.z;
  vec3 p=root(3*lid,at.x),x=normalize(root(3*lid+1,at.x)),n=normalize(root(3*lid+2,at.x)),up=normalize(cross(n,x));
  up*=dot(up,vec3(0.,1.,0.))<0.?-1.:1.;up*=low>.5?-1.:1.; // away from the opening
  float L=shape.x*.001,curl=low>.5?1.0:1.75;
  // Out of the lid, then in a curve away from the opening.
  float a=low>.5?.50:.18,b=a+curl*s;
  vec3 way=normalize(n*cos(b)+up*sin(b)+x*shape.y*(.6+.6*s));
  vec3 q=p+up*shape.z*.00035+L*s*normalize(n*cos(a+curl*s*.5)+up*sin(a+curl*s*.5)+x*shape.y*(.6+.3*s));
  vec4 v=viewMatrix*vec4(q,1.);vec3 w=(viewMatrix*vec4(way,0.)).xyz,o=normalize(cross(w,v.xyz));
  float r=shape.w*.001*(1.-.86*pow(s,1.5)),pixel=-v.z/(projectionMatrix[1][1]*pixels*.5),h=max(r,.55*pixel);
  vCover=min(1.,r/h);vAlong=s;vWay=way;v.xyz+=o*at.w*h;gl_Position=projectionMatrix*v;
}`,
      fragmentShader:`uniform vec3 colour;varying float vCover,vAlong;varying vec3 vWay;
void main(){vec3 l=normalize(vec3(-.5,.6,.7));float s=sqrt(max(0.,1.-dot(vWay,l)*dot(vWay,l)));gl_FragColor=vec4(colour*(.55+.6*s)+.05*pow(s,60.),vCover);
#include <tonemapping_fragment>
#include <colorspace_fragment>
}`})
    this.mesh=new T.Mesh(g,m);this.mesh.name='Test lashes';this.mesh.frustumCulled=false;this.mesh.renderOrder=5
  }
  dispose(){this.mesh.removeFromParent();this.mesh.geometry.dispose();this.material.dispose()}
}
