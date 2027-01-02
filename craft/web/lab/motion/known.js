import {selectAnimation} from '../animation.js'
// A film whose movement is known to the last degree: our own body, dressed in the colours of the real films, in front of the same camera.
// The motion study's solver reads it like any other film; tools/known.py then compares. Opened by tools/known.mjs, which hands over the movement.
import {requireActor} from '../cast.js'
import {cast} from '../stage.js'
import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'

const {id}=requireActor(await cast(),new URLSearchParams(location.search).get('c'))
const canvas=document.querySelector('canvas'),W=+(new URLSearchParams(location.search).get('w')??832),H=+(new URLSearchParams(location.search).get('h')??1248)
const renderer=new T.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true})
renderer.setPixelRatio(1);renderer.setSize(W,H);renderer.shadowMap.enabled=true;renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=1.15
const scene=new T.Scene();scene.background=new T.Color('#8b8b8f')
scene.add(new T.HemisphereLight('#ffffff','#9a948c',2.4))
const sun=new T.DirectionalLight('#fff6ea',1.6);sun.position.set(2.2,4,1.5);sun.castShadow=true;sun.shadow.mapSize.set(2048,2048);sun.shadow.camera.left=sun.shadow.camera.bottom=-2.5;sun.shadow.camera.right=sun.shadow.camera.top=2.5;sun.shadow.radius=6;scene.add(sun,sun.target)

// the floor's grid and the belt
const run={value:new T.Vector2()},ground=new T.Mesh(new T.PlaneGeometry(60,60),new T.MeshStandardMaterial({color:'#b9b9bb',roughness:.95}))
ground.rotation.x=-Math.PI/2;ground.position.y=-.0005;ground.receiveShadow=true
ground.material.onBeforeCompile=s=>{
  s.uniforms.run=run
  s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nvarying vec2 at;').replace('#include <begin_vertex>','#include <begin_vertex>\nat=vec2(position.x,-position.y);')
  s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
varying vec2 at;uniform vec2 run;
float line(vec2 p,float w){vec2 d=abs(fract(p+.5)-.5),a=fwidth(p);vec2 l=1.-smoothstep(vec2(w),w+a*1.5,d);return max(l.x,l.y);}`)
    .replace('#include <map_fragment>','#include <map_fragment>\nvec2 q=(at-run)/.25;diffuseColor.rgb*=1.-.72*line(q,.022);')
}
scene.add(ground)

const selected=await selectAnimation(id,location.hostname)
const gltf=await new GLTFLoader().loadAsync(`${selected?.root??''}/actors/${id}/character.glb`)
const root=gltf.scene;scene.add(root)
const body=root.getObjectByName('Body'),bones=Object.fromEntries(body.skeleton.bones.map(b=>[b.name,b]))
root.traverse(o=>{if(o.isMesh){o.frustumCulled=false;o.castShadow=true;if(/Cornea|Tears/.test(o.name))o.visible=false}})
root.updateMatrixWorld(true)

// ---- clothes and hair, painted on and puffed up a little as cloth is
{
  const g=body.geometry,P=g.attributes.position,N=g.attributes.normal,J=g.attributes.skinIndex,K=g.attributes.skinWeight,names=body.skeleton.bones.map(b=>b.name),at=n=>new T.Vector3().setFromMatrixPosition(bones[n].matrixWorld)
  const colour=new Float32Array(3*P.count).fill(1),paint=new Float32Array(P.count),C={shirt:[.80,.74,.33],right:[.83,.22,.02],left:[.02,.07,.30],hair:[.36,.085,.025]},p=new T.Vector3(),n=new T.Vector3()
  const hem=at('Hips').y-.02,ankle=at('LeftFoot').y,eye=at('EyeLeft'),neck=at('Neck'),arm={Left:[at('LeftArm'),at('LeftForeArm')],Right:[at('RightArm'),at('RightForeArm')]}
  const puff=(x,y,z)=>.5+.5*Math.sin(37*x+9*Math.sin(23*y))*Math.sin(29*y+5*z)
  for(let v=0;v<P.count;v++){
    p.fromBufferAttribute(P,v);n.fromBufferAttribute(N,v)
    const w={};for(let k=0;k<4;k++){const b=names[J.getComponent(v,k)];w[b]=(w[b]??0)+K.getComponent(v,k)}
    const lead=Object.entries(w).sort((a,b)=>b[1]-a[1])[0][0],side=lead.startsWith('Left')?'Left':'Right'
    let c=null,out=0
    if(/^(Left|Right)Arm/.test(lead)){const [a,b]=arm[side],d=b.clone().sub(a),t=p.clone().sub(a).dot(d)/d.lengthSq();if(t<.5){c='shirt';out=.007+.006*puff(p.x,p.y,p.z)+.006*Math.max(0,t)}}
    else if(/UpLeg|(Left|Right)Leg/.test(lead)){if(p.y>ankle+.055){c=p.y>hem&&p.y>at(side+'UpLeg').y+.02?'shirt':side.toLowerCase();out=c==='shirt'?.012:.0025}}
    else if(/Spine|Hips|Shoulder/.test(lead)||lead==='Neck'&&p.y<neck.y+.015){if(p.y>hem){c='shirt';out=.008+.012*puff(p.x,p.y,p.z)*T.MathUtils.smoothstep(p.y,hem+.35,hem)}else{c=p.x>0?'left':'right';out=.003}}
    else if(lead==='Head'){const back=eye.z-p.z,up=p.y-eye.y;if(back>.085+.02*Math.sin(60*up)&&up>-.075||up>.062+.25*Math.max(0,.03-back)){c='hair';out=.016*T.MathUtils.smoothstep(Math.max(back-.07,2*(up-.06)),0,.05)}}
    if(c){paint[v]=1;colour.set(C[c],3*v);P.setXYZ(v,p.x+n.x*out,p.y+n.y*out,p.z+n.z*out)}
  }
  g.setAttribute('paint',new T.BufferAttribute(paint,1));g.setAttribute('dye',new T.BufferAttribute(colour,3))
  const m=body.material;m.normalScale?.set(.6,.6);m.roughness=.62
  m.onBeforeCompile=s=>{
    s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nattribute float paint;attribute vec3 dye;varying float vPaint;varying vec3 vDye;').replace('#include <begin_vertex>','#include <begin_vertex>\nvPaint=paint;vDye=dye;')
    s.fragmentShader=s.fragmentShader.replace('#include <common>','#include <common>\nvarying float vPaint;varying vec3 vDye;').replace('#include <map_fragment>','#include <map_fragment>\ndiffuseColor.rgb=mix(diffuseColor.rgb,vDye/max(vPaint,.001),step(.5,vPaint));')
  }
  m.needsUpdate=true
  // a ponytail, stiff
  const tail=new T.Mesh(new T.SphereGeometry(1,24,16),new T.MeshStandardMaterial({color:new T.Color(...C.hair),roughness:.5}));tail.scale.set(.032,.12,.036);tail.castShadow=true
  const h=at('Head');tail.position.set(0,eye.y-.075-h.y,eye.z-.205-h.z);tail.rotation.x=.18
  if(!/henrik/.test(id))bones.Head.add(tail)
}

const camera=new T.PerspectiveCamera(30,W/H,.05,60)
window.known={
  // cam: position, right, up, back, fov_y as in the solver's files; names: bone order; place: how many metres the ground has run
  aim(cam){const m=new T.Matrix4().makeBasis(new T.Vector3(...cam.right),new T.Vector3(...cam.up),new T.Vector3(...cam.back));camera.position.set(...cam.position);camera.quaternion.setFromRotationMatrix(m);camera.fov=cam.fov_y;camera.updateProjectionMatrix();camera.updateMatrixWorld()},
  frame(names,q,at,ground=[0,0]){
    names.forEach((n,i)=>bones[n]?.quaternion.set(q[4*i],q[4*i+1],q[4*i+2],q[4*i+3]))
    bones.Hips.position.set(...at)
    sun.position.set(at[0]+2.2,4,at[2]+1.5);sun.target.position.set(at[0],.8,at[2])
    run.value.set(ground[0]%.25,ground[1]%.25)
    scene.updateMatrixWorld(true);renderer.render(scene,camera)
  }
}
window.ready=true
