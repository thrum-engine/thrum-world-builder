// Five kinds of light to judge skin by, built from physical quantities rather than painted: sun against sky, an overcast dome, one window in a
// dim room, a low sun from behind, one candle. Each gives lamps for three.js, a surrounding to reflect, and, where the lamp is broad, the same
// lamp as a bundle of directions so that its shadow is as soft as it should be.

import * as T from 'three'

const bump=(x,m,a,b)=>Math.exp(-.5*((x-m)/(x<m?a:b))**2)
// Colour of a glowing body, linear sRGB, luminance 1 (observer after Wyman 2013). With a second temperature: as a camera set for that one sees it.
const CAT=[[.8951,.2664,-.1614],[-.7502,1.7135,.0367],[.0389,-.0685,1.0296]],BACK=[[.9869929,-.1470543,.1599627],[.4323053,.5183603,.0492912],[-.0085287,.0400428,.9684867]]
const by=(m,v)=>m.map(r=>r[0]*v[0]+r[1]*v[1]+r[2]*v[2])
export function kelvin(K,set){
  let X=0,Y=0,Z=0
  for(let l=380;l<=780;l+=5){
    const p=1/(l**5*(Math.exp(1.4388e7/(l*K))-1))
    X+=p*(1.056*bump(l,599.8,37.9,31)+.362*bump(l,442,16,26.7)-.065*bump(l,501.1,20.4,26.2))
    Y+=p*(.821*bump(l,568.8,46.9,40.5)+.286*bump(l,530.9,16.3,31.1))
    Z+=p*(1.217*bump(l,437,11.8,36)+.681*bump(l,459,26,13.8))
  }
  let q=[X/Y,1,Z/Y]
  if(set===true)return q
  if(set){const w=by(CAT,kelvin(set,true)),d=by(CAT,[.95047,1,1.08883]);q=by(BACK,by(CAT,q).map((v,i)=>v*d[i]/w[i]))}
  const [x,y,z]=q,c=[3.2405*x-1.5371*y-.4985*z,-.9693*x+1.876*y+.0416*z,.0556*x-.204*y+1.0572*z].map(v=>Math.max(v,0)),l=.2126*c[0]+.7152*c[1]+.0722*c[2]
  return c.map(v=>v/l)
}
const times=(c,k)=>c.map(v=>v*k),plus=(a,b)=>a.map((v,i)=>v+b[i])
const rad=Math.PI/180
export const toward=(az,el)=>[Math.sin(az*rad)*Math.cos(el*rad),Math.sin(el*rad),Math.cos(az*rad)*Math.cos(el*rad)]
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]

const GREY=[1,1,1] // cloud, with the camera set for it
function clear(sun,strength,ground,set,blue=11000){ // clear sky, brighter towards the horizon and around the sun
  const SKY=kelvin(blue,set),GROUND=kelvin(5600,set),GLOW=kelvin(6200,set)
  return d=>{
    if(d[1]<0)return times(GROUND,ground)
    const near=Math.acos(Math.min(1,dot(d,sun)))/rad,y=d[1]
    return plus(times(SKY,strength*(.55+.75*(1-y)**3)),times(GLOW,strength*2.2*Math.exp(-((near/20)**2))))
  }
}
const PANE={az:-78,el:14,w:24,h:27}
const inPane=d=>{const az=Math.atan2(d[0],d[2])/rad,el=Math.asin(d[1])/rad;return Math.abs(az-PANE.az)<PANE.w&&Math.abs(el-PANE.el)<PANE.h}
const ROOM=kelvin(5700,6500)
const room=d=>times(ROOM,.13+.09*Math.max(0,-d[0])+.05*Math.max(0,d[0])+.03*d[1]) // what pale walls throw back: about an eighth of the window

// light: E is what falls on a card held square to the lamp. ref is the light the camera is set for.
export const RIGS={
  Sun:{about:'Clear sky, sun at 40 degrees',key:{dir:toward(-42,40),colour:kelvin(5400,5900),E:10},sky:clear(toward(-42,40),.42,.5,5900),ref:7.4},
  Overcast:{about:'Even cloud: three times brighter overhead than at the horizon',sky:d=>d[1]>=0?times(GREY,1.2*(1+2*d[1])/3):times([1.04,1,.94],.17),ref:1.75},
  Side:{about:'One window to the side of a dim room',key:{dir:toward(PANE.az,PANE.el),colour:GREY,E:4.4,soft:true},sky:room,ref:2.1},
  Back:{about:'Low sun behind, sky in front, camera set for the shade',key:{dir:toward(152,20),colour:kelvin(4200,7200),E:9},sky:clear(toward(152,20),.36,.24,7200,8500),ref:2.3},
  Candle:{about:'One flame near the face, camera set for 3000 K',key:{at:[-.15,-.15,.35],colour:kelvin(1900,3000),E:4},sky:()=>[.004,.0024,.001],ref:3.7},
  Even:{about:'Even white light from everywhere, as in a colour meter',sky:()=>[1,1,1],ref:Math.PI,hidden:true}
}

export class Lights{
  constructor(stage){
    const {renderer,scene}=stage
    Object.assign(this,{stage,made:new Map(),name:null})
    this.maker=new T.PMREMGenerator(renderer)
    for(const l of [stage.light.key,stage.light.rim]){l.intensity=0;l.visible=false}
    this.sun=new T.DirectionalLight('#fff',0)
    this.sun.castShadow=true
    this.sun.shadow.mapSize.set(2048,2048)
    this.sun.shadow.radius=1.6
    this.flame=new T.PointLight('#fff',0,0,2)
    this.flame.castShadow=true
    this.flame.shadow.mapSize.set(1024,1024)
    Object.assign(this.flame.shadow,{normalBias:.0025,bias:-.0008,radius:1.6})
    Object.assign(this.flame.shadow.camera,{near:.02,far:3})
    scene.add(this.sun,this.sun.target,this.flame)
    scene.environmentIntensity=1
  }

  paint(light){ // surroundings as a picture of the whole sphere
    const w=256,h=128,a=new Float32Array(4*w*h)
    for(let j=0;j<h;j++)for(let i=0;i<w;i++){
      const v=((j+.5)/h-.5)*Math.PI,u=((i+.5)/w-.5)*2*Math.PI,c=light([Math.cos(v)*Math.cos(u),Math.sin(v),Math.cos(v)*Math.sin(u)]),o=4*(j*w+i)
      a[o]=c[0];a[o+1]=c[1];a[o+2]=c[2];a[o+3]=1
    }
    const t=new T.DataTexture(a,w,h,T.RGBAFormat,T.FloatType,T.EquirectangularReflectionMapping,T.RepeatWrapping,T.ClampToEdgeWrapping,T.LinearFilter,T.LinearFilter)
    t.needsUpdate=true
    const out=this.maker.fromEquirectangular(t).texture
    t.dispose()
    return out
  }

  make(name){
    if(this.made.has(name))return this.made.get(name)
    const r=RIGS[name],o={...r,dome:this.paint(r.sky),lamps:[]}
    o.full=o.dome
    if(r.key?.soft){
      // The window as 6 by 6 small lamps, and as a bright pane to reflect.
      const n=6;let area=0
      for(let i=0;i<n;i++)for(let j=0;j<n;j++){const el=PANE.el+PANE.h*(2*(j+.5)/n-1),d=toward(PANE.az+PANE.w*(2*(i+.5)/n-1),el),part=4*PANE.w*PANE.h*rad*rad/n/n*Math.cos(el*rad);area+=part*dot(d,r.key.dir);o.lamps.push({dir:new T.Vector3(...d),part,cone:Math.tan(PANE.w*rad/n*1.1)})}
      const shine=r.key.E/area
      for(const l of o.lamps)l.colour=times(r.key.colour,shine*l.part)
      o.full=this.paint(d=>inPane(d)?times(r.key.colour,shine):r.sky(d))
    }
    this.made.set(name,o)
    return o
  }

  use(name){
    const {stage}=this,{renderer,scene}=stage,r=this.rig=this.make(name),k=r.key
    this.name=name
    this.sun.visible=!!k?.dir;this.flame.visible=!!k?.at
    if(k?.dir){this.sun.color.setRGB(...k.colour);this.sun.intensity=k.E}
    if(k?.at){this.flame.color.setRGB(...k.colour);this.flame.intensity=k.E*(k.at[0]**2+k.at[1]**2+k.at[2]**2)}
    stage.lamps=r.lamps
    renderer.toneMappingExposure=1.15*Math.PI/r.ref // a photographer sets the camera for the skin, a little above a grey card
    // What stands behind is the same surrounding, out of focus and darker, so that edges can be judged.
    scene.background=new T.Color(...({Sun:[.10,.13,.17],Overcast:[.16,.165,.17],Side:[.018,.017,.016],Back:[.05,.052,.055],Candle:[.0035,.0025,.002],Even:[.18,.18,.18]}[name]))
    this.aim();this.side('new')
  }

  // Older materials know no soft lamps: for them the window is one lamp, with the room as its surrounding. The light that arrives is the same.
  side(which){const r=this.rig,soft=r.key?.soft;this.stage.scene.environment=soft&&which==='new'?r.full:r.dome;this.stage.dome=r.dome;if(soft)this.sun.intensity=which==='new'?0:r.key.E}

  aim(reach=.17,at=this.stage.face()){ // lamps follow what is being looked at, so that shadows stay sharp close up
    const k=this.rig?.key
    if(k?.dir){
      const s=this.sun,c=s.shadow.camera
      s.target.position.copy(at);s.position.set(...k.dir).multiplyScalar(2.6).add(at)
      if(Math.abs(c.right-reach)>1e-4){Object.assign(c,{left:-reach,right:reach,top:reach,bottom:-reach,near:.4,far:5});c.updateProjectionMatrix()}
      s.shadow.normalBias=.0006+reach*.004;s.shadow.bias=-.00008-reach*.0002
    }
    if(k?.at)this.flame.position.copy(this.stage.face()).add(new T.Vector3(...k.at))
  }
}
