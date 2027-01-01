// The ground under a person's feet. It belongs to the picture that surrounds them, a real place or a sheet of white paper that runs up behind them, and is
// laid flat under the feet here. The person only takes light away from it: the lamp's where their shadow falls, the room's where feet and legs are in the way.
// So without a person nobody can see that there is a ground, and with one they stand on it.
// stage.floor is the disc, stage.ground this class; stage.ground.grid=1 shows lines a metre apart (address: ?grid=1, or less for fainter ones).
// stage.ground.run is how far the ground has gone by under a person who walks on the spot, in metres: the lines travel with it.

import * as T from 'three'

const MOST=30
// Round pieces of a body, in its resting pose: which bone carries each, where it is and how wide, in metres for a person of 1.64 m.
function pieces(at,tall){
  const k=tall/1.64,out=[],mix=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t),add=(bone,p,r)=>out.push({bone,p,r:r*k})
  for(const s of ['Left','Right']){
    const [hip,knee,heel,ball]=['UpLeg','Leg','Foot','ToeBase'].map(n=>at(s+n))
    if(!hip||!knee||!heel||!ball)continue
    add(s+'UpLeg',mix(hip,knee,.35),.078);add(s+'UpLeg',mix(hip,knee,.75),.06)
    for(const [t,r] of [[.12,.052],[.4,.053],[.72,.038],[.93,.034]])add(s+'Leg',mix(knee,heel,t),r)
    // Feet turn outwards: everything on them lies along their own way from ankle to toes, or a toe's shade falls beside the foot.
    const long=Math.hypot(ball[0]-heel[0],ball[2]-heel[2]),f=[(ball[0]-heel[0])/long,(ball[2]-heel[2])/long],on=(p,high,ahead,aside)=>[p[0]+(f[0]*ahead+f[1]*aside)*k,high*k,p[2]+(f[1]*ahead-f[0]*aside)*k]
    add(s+'Foot',on(heel,.032,-.018,0),.032);add(s+'Foot',on(mix(heel,ball,.45),.032,0,0),.03)
    for(const x of [-.022,.022])add(s+'Foot',on(ball,.026,0,x),.025)
    for(const x of [-.024,0,.022])add(s+'ToeBase',on(ball,.013,.04,x),.0125)
  }
  for(const [n,r] of [['Hips',.15],['Spine1',.13],['Spine2',.15],['Head',.09]]){const p=at(n);if(p)add(n,p,r)}
  return out.slice(0,MOST)
}

export class Floor{
  constructor({scene,light,skeleton,tier}){
    const pivot=skeleton.bones.map((b,i)=>new T.Vector3().setFromMatrixPosition(skeleton.boneInverses[i].clone().invert()).toArray()),names=skeleton.bones.map(b=>b.name),at=n=>pivot[names.indexOf(n)]
    this.light=light
    this.balls=pieces(at,Math.max(...pivot.map(p=>p[1]))*1.064).map(b=>{const i=names.indexOf(b.bone);return {...b,node:skeleton.bones[i],local:new T.Vector3(...b.p).applyMatrix4(skeleton.boneInverses[i])}})
    this.uniforms={balls:{value:Array.from({length:MOST},()=>new T.Vector4(0,50,0,0))},around:{value:null},paper:{value:new T.Vector4()},way:{value:new T.Vector4()},turn:{value:new T.Vector2(1,0)},lamp:{value:new T.Color()},room:{value:new T.Color()},bright:{value:1},high:{value:1.5},ends:{value:new T.Vector2(1.2,3.1)},grid:{value:0},run:{value:new T.Vector2()},poolMap:{value:null},poolOn:{value:0}}
    const m=new T.ShadowMaterial({transparent:true,depthWrite:false})
    m.onBeforeCompile=s=>{
      Object.assign(s.uniforms,this.uniforms)
      s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nvarying vec3 vGround;').replace('#include <fog_vertex>','vGround=(modelMatrix*vec4(position,1.)).xyz;\n#include <fog_vertex>')
      s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
varying vec3 vGround;uniform vec4 balls[${MOST}],paper,way;uniform sampler2D around;uniform vec2 turn,ends,run;uniform vec3 lamp,room;uniform float bright,high,grid,poolOn;uniform sampler2D poolMap;`)
        .replace('gl_FragColor = vec4( color, opacity * ( 1.0 - getShadowMask() ) );',`
  float lit=way.w>0.?1.:getShadowMask(),open=1.;
  for(int i=0;i<${MOST};i++){
    vec3 d=balls[i].xyz-vGround;float far=max(length(d),1e-3),r=min(balls[i].w/far,1.);d/=far;
    open*=1.-clamp(d.y,0.,1.)*r*r;                       // how much of the sky over this spot the ball takes away
    if(way.w>0.){                                         // how much of a wide lamp: a disc in front of a disc, both seen from this spot
      float b=asin(r),apart=acos(clamp(dot(d,way.xyz),-1.,1.));
      lit*=1.-min(1.,b*b/(way.w*way.w))*smoothstep(way.w+b,abs(way.w-b),apart);
    }
  }
  // Where a body takes the sky away, the body itself shines back a little, in the colour of skin.
  vec3 kept=(lamp*lit+room*(open+(1.-open)*vec3(.34,.26,.22)))/max(lamp+room,vec3(1e-4)),ground=paper.rgb;
  float out_=length(vGround.xz),here=1.;
  if(paper.w<.9)here=smoothstep(ends.y,ends.x,out_);
  if(paper.w<.5){
    vec3 d=normalize(vec3(vGround.x,-high,vGround.z));d.xz=vec2(turn.x*d.x-turn.y*d.z,turn.y*d.x+turn.x*d.z);
    ground=texture2D(around,equirectUv(d)).rgb*bright;
    // Straight down every direction round the compass meets in one point: there the mean of them counts, or a star shows on the floor.
    float mid=smoothstep(.7,.05,out_);
    if(mid>0.){vec3 all_=vec3(0.);for(int i=0;i<8;i++){float a=.7854*float(i);all_+=texture2D(around,equirectUv(normalize(vec3(.12*cos(a),-1.,.12*sin(a))))).rgb;}ground=mix(ground,all_*bright/8.,mid);}
  }
  if(poolOn>.5){ // what fell on it (water.js)
    vec2 q=.5+vGround.xz/3.2;
    if(all(greaterThan(q,vec2(0.)))&&all(lessThan(q,vec2(1.))))ground*=1.-.4*smoothstep(.05,.5,texture2D(poolMap,q).x);
  }
  if(grid>0.){vec2 g=abs(fract(vGround.xz+run-.5)-.5)/fwidth(vGround.xz);ground=mix(ground,vec3(.5*dot(ground,vec3(.33))),grid*(1.-min(min(g.x,g.y)/1.5,1.))*smoothstep(4.,1.,out_));}
  gl_FragColor=vec4(ground*kept,here*smoothstep(ends.y+2.,ends.y,out_));`)
    }
    this.mesh=new T.Mesh(new T.CircleGeometry(5.1,96),m)
    this.mesh.rotation.x=-Math.PI/2;this.mesh.receiveShadow=true;this.mesh.renderOrder=-1
    const q=new URLSearchParams(globalThis.location?.search??'').get('grid');this.grid=q===null?0:+q||1;this.run=this.uniforms.run.value
    this.v=new T.Vector3()
    scene.add(this.mesh)
  }
  step(){
    const u=this.uniforms,{light}=this,g=light.ground
    if(!g)return
    this.balls.forEach((b,i)=>{this.v.copy(b.local).applyMatrix4(b.node.matrixWorld);u.balls.value[i].set(this.v.x,this.v.y,this.v.z,b.r)})
    u.paper.value.set(...(g.paper??[0,0,0,0]));u.around.value=g.picture??null
    u.turn.value.set(Math.cos(g.turn),Math.sin(g.turn));u.bright.value=g.bright;u.high.value=g.high??1.5
    // As wide as the skin takes it to be (skin.js, skinLamp). A lamp as small as the sun throws the shadow it has drawn. A window is much wider seen from the
    // ground beside it than from a face, and takes light away near by only.
    const wide=.35*light.key.shadow.radius**2*Math.PI/180
    this.v.copy(light.key.position).sub(light.key.target.position).normalize();u.way.value.set(this.v.x,this.v.y,this.v.z,wide>.02?Math.min(1.7*wide,.65):0)
    // A white room throws light back until shadows have hardly any colour of their own.
    const grey=c=>{const m=.3*c[0]+.6*c[1]+.1*c[2];return c.map(v=>v+(m-v)*.7)}
    u.lamp.value.setRGB(...grey(g.lamp));u.room.value.setRGB(...grey(g.room));u.grid.value=this.grid
  }
  // Water that has run down: the map and the switch are the ones of water.js.
  wet(map,on){this.uniforms.poolMap=map;this.uniforms.poolOn=on;this.mesh.material.needsUpdate=true}
  dispose(){this.mesh.removeFromParent();this.mesh.geometry.dispose();this.mesh.material.dispose()}
}
