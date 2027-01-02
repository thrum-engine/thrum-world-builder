// The light a character stands in, and the place it comes from: a window, open shade, sun, evening, a flame, a photo studio.
// Each place is painted as a whole sphere in physical amounts, so that what lights the skin, what shows in an eye and what stands out of focus
// behind the person are the same thing. The lamp is separate because it throws the sharp shadows. Names used elsewhere: key, rim, angle, height, place().

import * as T from 'three'
import {kelvin,toward} from './skin/lights.js'

const RAD=Math.PI/180,times=(c,k)=>c.map(v=>v*k),plus=(...l)=>l.reduce((a,b)=>a.map((v,i)=>v+b[i])),clamp=(x,a,b)=>Math.min(b,Math.max(a,x))
const mix=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t),ease=(a,b,x)=>{const t=clamp((x-a)/(b-a),0,1);return t*t*(3-2*t)}
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
// A soft-edged rectangle seen from the middle: azimuth and elevation of its centre, half its width and height, softness of the edge, in degrees.
const pane=(az,el,a0,e0,w,h,s=2)=>{const x=Math.abs(((az-a0+540)%360)-180);return (1-ease(w-s,w+s,x))*(1-ease(h-s,h+s,Math.abs(el-e0)))}
// Uneven like a tree line or a wall with things on it, the same every time.
const rough=(az,k)=>Math.sin(az*RAD*3*k)*.5+Math.sin(az*RAD*7*k+1.3)*.3+Math.sin(az*RAD*17*k+4.1)*.2

const SKY=kelvin(11000,5900),GREY=[1,1.005,1.02],WARM=kelvin(3000,5200),DAY=kelvin(6100,5600)
function outside({sky,glow,sun,trees,grass,far}){ // az, el in degrees and the direction; az 0 is in front of the person, where the camera stands
  return (az,el,d)=>{
    const line=4+3.5*rough(az,1),top=ease(line-1.5,line+1.5,el)
    if(top>=1)return plus(sky(el),times(glow,Math.exp(-((Math.acos(clamp(dot(d,sun),-1,1))/RAD/22)**2))))
    const wood=times(trees,.7+.5*rough(az+40,2)**2+.25*rough(az,5)),ground=mix(grass,times(far,1),ease(-14,0,el))
    return mix(mix(ground,wood,ease(-3.5,-1,el)),plus(sky(el),times(glow,.4)),top)
  }
}

// fall: how much of the light is left at the feet, indoors (lens.js); fall_over: between which heights it is lost, as shares of the person's.
// key: E is what falls on a card held square to the lamp, wide how soft its shadow is. ref: the light the camera is set for.
// backdrop: one even colour behind the person, as an amount of light. The ground is made of the same paper then, without an edge (floor.js).
export const PLACES={
  Daylight:{about:'A white room in daylight, with paper behind and under the person',key:{az:34,el:31,colour:[.95,1,1.07],E:2.9,wide:8},ref:1.15*Math.PI,behind:1,fall:.72,
    // Light falls off along the wall away from the windows and darkens softly where the paper bends into the floor. On the wall lies what comes through the
    // panes, very pale, so that the room is a room and not a cut-out.
    backdrop:(az,el)=>{
      const sun=pane(az,el,166,17,8.5,14,1.4)+pane(az,el,185.5,17,8.5,14,1.4)+.6*pane(az,el,214,15,7,13,2)
      return times([1,1.004,1.02-.02*sun],.60+.07*Math.cos((az-150)*RAD)-.06*ease(32,70,el)-.13*ease(1,-16,el)+.25*sun)
    },
    // What a wet eye mirrors: the window that is the lamp, with its bars. Together the panes send as much as the lamp does.
    glass:key=>(az,el)=>times(key.colour,key.E/.31*pane(az,el,key.az,key.el-4,15,19,1)*(1-pane(az,el,key.az,key.el-4,.8,19,.7))*(1-pane(az,el,key.az,key.el+3,15,.8,.7))),
    room:key=>(az,el)=>{
    // White walls and a white floor give much light back, most of it from the side of the windows.
    const side=.5+.5*Math.cos((az-key.az)*RAD)
    let c=times([1,1.01,1.03],.36+.30*side+.10*ease(20,70,el)+.20*ease(95,150,Math.abs(((az+540)%360)-180)))
    c=mix(c,[1.9,2.0,2.15],.8*pane(az,el,key.az-62,22,16,26,8))        // a second window
    return mix(c,times([1,1,1],.62+.22*side),ease(4,-14,el))            // the paper on the floor
  }},
  Window:{about:'Beside a tall window in a bright room',key:{az:-52,el:24,colour:DAY,E:3.3,wide:5},ref:3.0,behind:.55,fall:.68,room:key=>(az,el)=>{
    // The window's own light comes from the lamp; here is what the walls, the ceiling and a second window further back give.
    const wall=.36+.10*Math.sin((az-key.az)*RAD)*-1+.05*rough(az,1),up=ease(30,60,el),down=ease(-10,-45,el)
    let c=times(mix([1,.975,.94],[1,.99,.97],up),wall*(1+.35*up)*(1-.55*down))
    c=mix(c,[.20,.16,.125],.85*pane(az,el,key.az+232,-4,13,34,3))      // a bookcase
    c=mix(c,[.30,.27,.235],.7*pane(az,el,key.az+190,-22,20,16,3))       // something low
    c=mix(c,[3.4,3.55,3.75],pane(az,el,key.az+262,12,7,24,2))           // the second window, behind on the far side
    c=mix(c,[1.9,1.35,.8],pane(az,el,key.az+206,6,3.5,4.5,1.5))         // a lamp that is on
    return c
  }},
  Shade:{about:'Outdoors in open shade on a bright day',key:{az:-30,el:58,colour:GREY,E:1.35,wide:9},ref:2.25,behind:.8,
    room:key=>outside({sky:el=>times(mix([1.25,1.27,1.3],[.95,1.05,1.25],ease(5,70,el)),1.0),glow:[.5,.5,.48],sun:toward(key.az,key.el),trees:[.10,.135,.06],grass:[.20,.245,.10],far:[.27,.32,.16]})},
  Sun:{about:'Clear sky, sun at 40 degrees',key:{az:-42,el:40,colour:kelvin(5400,5900),E:9.5,wide:1},ref:7.0,behind:.8,
    room:key=>outside({sky:el=>times(SKY,.42*(.55+.9*(1-Math.sin(Math.max(el,0)*RAD))**3)),glow:[.8,.72,.6],sun:toward(key.az,key.el),trees:[.13,.18,.06],grass:[.42,.48,.18],far:[.55,.58,.28]})},
  Evening:{about:'Low sun behind, camera set for the shade',key:{az:150,el:16,colour:kelvin(3700,6000),E:7.5,wide:1.5},ref:2.0,behind:.55,
    room:key=>outside({sky:el=>mix(times(kelvin(4300,6000),.95),times(kelvin(9500,6000),.42),ease(0,45,el)),glow:times(kelvin(3500,6000),2.6),sun:toward(key.az,key.el),trees:[.055,.055,.035],grass:[.13,.12,.055],far:[.26,.20,.09]})},
  Studio:{about:'A large soft lamp in a white photo studio',key:{az:-24,el:34,colour:[1,1,1],E:2.0,wide:8},rim:{az:158,el:30,colour:[1,1,1],E:.9},ref:3.05,behind:1,fall:.8,
    room:key=>(az,el)=>{
      let c=times([1,1,1.005],.50+.16*Math.cos(az*RAD)+.10*ease(0,60,el)-.2*ease(-15,-60,el))
      const back=ease(110,140,Math.abs(az))*ease(-30,-5,el)*(1-ease(45,70,el))
      return mix(c,[.98,.98,.98],back)                                   // the lit paper behind, white in the picture
    }},
  Flame:{about:'One flame near the face at night',key:{az:-32,el:-8,colour:kelvin(1900,2900),E:3.6,wide:2},ref:3.4,behind:1,room:()=>(az,el)=>times(kelvin(2300,2900),.010+.006*rough(az,1)*(el<20))}
}

// Photographs of real places (thrum_pipeline/sculpt/joint/places.py), each with its lamp already taken out. Where there is one it replaces the painted place.
const LOOK='/lab/light/',half=async(path,w,h)=>{
  const raw=new Uint16Array(await (await fetch(path)).arrayBuffer()),a=new Float32Array(4*w*h)
  for(let i=0,n=w*h;i<n;i++){a[4*i]=T.DataUtils.fromHalfFloat(raw[3*i]);a[4*i+1]=T.DataUtils.fromHalfFloat(raw[3*i+1]);a[4*i+2]=T.DataUtils.fromHalfFloat(raw[3*i+2]);a[4*i+3]=1}
  return a
}
const equirect=(data,w,h,type)=>Object.assign(new T.DataTexture(data,w,h,T.RGBAFormat,type,T.EquirectangularReflectionMapping,T.RepeatWrapping,T.ClampToEdgeWrapping,T.LinearFilter,T.LinearFilter),{needsUpdate:true})
async function picture(path,white,wide){
  const im=await createImageBitmap(await (await fetch(path)).blob(),{resizeWidth:wide,resizeHeight:wide/2,resizeQuality:'high',imageOrientation:'flipY'}),c=new OffscreenCanvas(wide,wide/2),g=c.getContext('2d',{willReadFrequently:true})
  g.drawImage(im,0,0);im.close()
  const b=g.getImageData(0,0,wide,wide/2).data,a=new Uint16Array(b.length),line=Uint16Array.from({length:256},(_,i)=>{const x=i/255;return T.DataUtils.toHalfFloat(white*(x<=.04045?x/12.92:((x+.055)/1.055)**2.4))}),one=T.DataUtils.toHalfFloat(1)
  for(let i=0;i<b.length;i+=4){a[i]=line[b[i]];a[i+1]=line[b[i+1]];a[i+2]=line[b[i+2]];a[i+3]=one}
  return equirect(a,wide,wide/2,T.HalfFloatType)
}
PLACES.Door={...PLACES.Window,about:'Beside a balcony door in an empty room, dim behind'} // until its photograph is there it is lit like the window
const STEP=4 // degrees the surroundings are behind the lamp at most while it turns
let book=null
const real=()=>book??=fetch(LOOK+'places.json').then(r=>r.ok&&/json/.test(r.headers.get('content-type')??'')?r.json():{}).catch(()=>({}))

export class Light{
  constructor({renderer,scene,tier}){
    Object.assign(this,{renderer,scene,tier,name:null,angle:0,height:30,stale:0,mirror:null,mirrorTurn:0,mirrored:0,drawn:0,by:0,turned:0,ready:Promise.resolve(),seen:{},maker:new T.PMREMGenerator(renderer)})
    const side=tier==='phone'?1024:2048,key=this.key=new T.DirectionalLight('#fff',0),rim=this.rim=new T.DirectionalLight('#fff',0)
    key.castShadow=true
    key.shadow.mapSize.set(side,side)
    this.reach=0;this.at=new T.Vector3(0,.95,0)
    scene.add(key,key.target,rim,rim.target)
    this.D=new T.Vector3()
    this.look(1.15,this.at)
  }
  get places(){return PLACES}

  // The light somebody was photographed in, worked out from the shading of their face by thrum_pipeline/sculpt/joint/portrait.py.
  borrow({key,dome,backdrop,gain=[1,1],fall=1,fall_over,glint}){ // glint: the lamp as the eyes in the photograph mirror it (eye_mirror.py). gain: lamp and room, so that the page with hair and skin comes out as bright as the photograph
    const raw=Uint8Array.from(atob(dome.half),c=>c.charCodeAt(0)),half=new Uint16Array(raw.buffer),{width:w,height:h}=dome,at=(i,j,c)=>T.DataUtils.fromHalfFloat(half[3*(clamp(j,0,h-1)*w+((i%w)+w)%w)+c])
    const room=()=>(az,el)=>{
      const x=(az-(this.angle-key.az)+540)%360/360*w-.5,y=clamp((el+90)/180*h-.5,0,h-1),i=Math.floor(x),j=Math.floor(y),s=x-i,t=y-j
      return [0,1,2].map(c=>gain[1]*((1-t)*((1-s)*at(i,j,c)+s*at(i+1,j,c))+t*((1-s)*at(i,j+1,c)+s*at(i+1,j+1,c))))
    }
    const spot=glint?.width?new Uint16Array(Uint8Array.from(atob(glint.half),c=>c.charCodeAt(0)).buffer):null,dot=(i,j,c)=>i<0||j<0||i>=glint.width||j>=glint.height?0:T.DataUtils.fromHalfFloat(spot[3*(j*glint.width+i)+c])
    const glass=glint&&(()=>(az,el)=>{
      if(!spot)return [0,0,0]
      const x=((az-(this.angle-key.az)-glint.az+540)%360-180)/glint.step,y=(el-glint.el)/glint.step,i=Math.floor(x),j=Math.floor(y),s=x-i,t=y-j
      return [0,1,2].map(c=>(1-t)*((1-s)*dot(i,j,c)+s*dot(i+1,j,c))+t*((1-s)*dot(i,j+1,c)+s*dot(i+1,j+1,c)))
    })
    this.use(null,{key:{...key,E:key.E*gain[0]},ref:1.15*Math.PI,behind:1,fall,fall_over,room,backdrop,glass})
  }
  // Photographs arrive a moment later: wait for `ready` where it matters. Until then the painted place stands in.
  async fetch(name){
    const p=(await real())[name]
    if(!p||this.seen[name]||this.gone)return
    const at=LOOK+p.file,phone=this.tier==='phone',[small,all,behind]=await Promise.all([half(at+'.bin',...p.small),phone?null:half(at+'_all.bin',...p.all),!phone&&p.behind?half(at+'_behind.bin',...p.behind).then(a=>equirect(a,...p.behind,T.FloatType)):picture(at+'.jpg',p.white,phone?1024:2048)])
    if(this.gone){behind.dispose();return}
    this.seen[name]={...p,photo:small,mirror:all&&equirect(all,...p.all,T.FloatType),picture:behind,behind:1}
    if(this.name===name)this.use(name)
  }
  use(name,own){
    if(!own&&!PLACES[name])name='Daylight'
    const p=own??this.seen[name]??PLACES[name]
    this.name=own?'Photograph':name;this.now=p
    if(!own&&!p.photo)this.ready=this.fetch(name).catch(e=>console.warn('No photograph of this place',e))
    this.angle=p.key.az;this.height=p.key.el
    this.key.color.setRGB(...p.key.colour);this.key.intensity=p.key.E
    this.key.shadow.radius=p.key.wide
    this.rim.visible=!!p.rim
    if(p.rim){this.rim.color.setRGB(...p.rim.colour);this.rim.intensity=p.rim.E}else this.rim.intensity=0
    this.renderer.toneMappingExposure=1.15*Math.PI/p.ref
    this.place(true)
  }

  // Moves the lamp at once. What surrounds the person belongs to the lamp, so it turns along, painted anew as soon as the lamp rests.
  place(now=false){
    const t=toward(this.angle,this.height)
    this.key.position.fromArray(t).multiplyScalar(2.6).add(this.at)
    this.key.target.position.copy(this.at)
    if(this.now?.rim){this.rim.position.fromArray(toward(this.angle-this.now.key.az+this.now.rim.az,this.now.rim.el)).multiplyScalar(2.6).add(this.at);this.rim.target.position.copy(this.at)}
    this.stale=now?1e9:this.stale+1;this.moved=performance.now()
    if(now)this.paint();else this.round()
  }
  // The same place turned about the person by a few degrees, lamp and all: nothing has to be painted for that. For a light that stays with whoever looks (showcase/main.js).
  turn(angle){
    angle=((angle+540)%360+360)%360-180
    if(Math.abs((angle-this.angle+540)%360-180)<.02)return
    this.angle=angle
    const t=toward(angle,this.height)
    this.key.position.fromArray(t).multiplyScalar(2.6).add(this.at)
    if(this.now?.rim)this.rim.position.fromArray(toward(angle-this.now.key.az+this.now.rim.az,this.now.rim.el)).multiplyScalar(2.6).add(this.at)
    this.round()
  }
  // What was painted goes round with the lamp at once. In steps, for the skin gathers its soft light anew each time.
  round(){
    const by=(this.angle-this.drawn+540)%360-180,{scene}=this
    if(Math.abs(by-this.by)<(performance.now()-this.turned>90?.05:STEP))return
    this.turned=performance.now();this.by=by
    scene.environmentRotation.y=by*RAD
    if(this.now.picture)scene.backgroundRotation.y=(this.drawn-this.now.key.az+by)*RAD
    this.mirrorTurn=this.mirrored+by*RAD
  }
  // Once a frame: the shadow's picture covers what the camera sees and no more, so that shadows stay fine close up.
  look(reach,at){
    const s=this.key,c=s.shadow.camera
    if(Math.abs(reach-this.reach)>this.reach*.06||this.at.distanceTo(at)>.02){
      this.reach=reach;this.at.copy(at)
      Object.assign(c,{left:-reach,right:reach,top:reach,bottom:-reach,near:.4,far:5});c.updateProjectionMatrix()
      s.shadow.normalBias=.0008+reach*.006;s.shadow.bias=-.00008-reach*.0002
      s.position.fromArray(toward(this.angle,this.height)).multiplyScalar(2.6).add(this.at);s.target.position.copy(this.at)
    }
    if(this.stale&&performance.now()-this.moved>90)this.paint();else if(this.now)this.round()
  }

  paint(){
    const w=256,h=128,{photo,picture}=this.now,turn=this.angle-this.now.key.az
    let a=new Float32Array(4*w*h)
    if(photo){
      for(let i=0;i<w;i++){
        const x=i+turn/360*w,x0=Math.floor(x),f=x-x0,l=((x0%w)+w)%w,r=(l+1)%w
        for(let j=0;j<h;j++){const o=4*(j*w+i),p=4*(j*w+l),q=4*(j*w+r);for(let c=0;c<3;c++)a[o+c]=photo[p+c]*(1-f)+photo[q+c]*f;a[o+3]=1}
      }
    }else{
      const see=this.now.room({...this.now.key,az:this.angle,el:this.height})
      for(let j=0;j<h;j++)for(let i=0;i<w;i++){
        const v=((j+.5)/h-.5)*Math.PI,u=((i+.5)/w-.5)*2*Math.PI,d=[Math.cos(v)*Math.cos(u),Math.sin(v),Math.cos(v)*Math.sin(u)],c=see(Math.atan2(d[0],d[2])/RAD,v/RAD,d),o=4*(j*w+i)
        a[o]=c[0];a[o+1]=c[1];a[o+2]=c[2];a[o+3]=1
      }
    }
    this.mirror=this.now.mirror??null;this.mirrorTurn=turn*RAD
    if(this.now.glass&&!this.mirror){ // a painted place: made when somebody asks for it, once for every place of the lamp
      const at={...this.now.key,az:this.angle,el:this.height},see=this.now.room(at),glass=this.now.glass(at),W=512,H=256,m=new Float32Array(4*W*H)
      for(let j=0;j<H;j++)for(let i=0;i<W;i++){
        const v=((j+.5)/H-.5)*Math.PI,u=((i+.5)/W-.5)*2*Math.PI,az=Math.atan2(Math.cos(v)*Math.cos(u),Math.cos(v)*Math.sin(u))/RAD,c=see(az,v/RAD),g=glass(az,v/RAD),o=4*(j*W+i)
        for(let k=0;k<3;k++)m[o+k]=c[k]+g[k];m[o+3]=1
      }
      this.made?.dispose();this.mirror=this.made=equirect(m,W,H,T.FloatType);this.mirrorTurn=0
    }
    // What falls on level ground: from the lamp, and from the upper half of the room. And how the ground looks where the horizon is far below it.
    const up=[0,0,0],low=[0,0,0,0]
    for(let j=0;j<h;j++){
      const v=((j+.5)/h-.5)*Math.PI,part=Math.cos(v)*Math.PI/h*2*Math.PI/w
      for(let i=0;i<w;i++){const o=4*(j*w+i);if(v>0)for(let c=0;c<3;c++)up[c]+=a[o+c]*Math.sin(v)*part;else if(v<-.15&&v>-.9){for(let c=0;c<3;c++)low[c]+=a[o+c]*part;low[3]+=part}}
    }
    const {backdrop,behind,key}=this.now,painted=typeof backdrop==='function'
    const t=equirect(a,w,h,T.FloatType)
    const old=this.dome
    this.dome=this.maker.fromEquirectangular(t)
    t.dispose()
    const {scene}=this
    scene.environment=this.dome.texture;scene.environmentIntensity=1
    scene.background=backdrop?this.sheet(backdrop):picture??this.dome.texture;scene.backgroundBlurriness=picture?0:.22;scene.backgroundIntensity=this.now.behind
    scene.backgroundRotation.y=picture?turn*RAD:0
    this.ground={paper:painted||picture?null:backdrop?[...times(backdrop,behind),1]:[...times(low.slice(0,3),behind/low[3]),.7],picture:painted?this.plain:picture,bright:behind,turn:painted?0:turn*RAD,
      lamp:times(key.colour,key.E*Math.max(0,Math.sin(this.height*RAD))),room:up,high:this.now.high}
    old?.dispose()
    this.stale=0
    this.drawn=this.angle;this.by=0;this.turned=0;this.mirrored=this.mirrorTurn;scene.environmentRotation.y=0
    this.painted?.()
  }

  // One even colour behind the person, or a wall painted by direction, as an amount of light like everything else, so that it goes through the same film as
  // the skin does.
  sheet(colour){
    this.plain?.dispose()
    if(typeof colour!=='function')return this.plain=Object.assign(new T.DataTexture(new Float32Array([...colour,1]),1,1,T.RGBAFormat,T.FloatType),{needsUpdate:true})
    const w=256,h=128,a=new Uint16Array(4*w*h)
    for(let j=0;j<h;j++)for(let i=0;i<w;i++){
      const v=((j+.5)/h-.5)*Math.PI,u=((i+.5)/w-.5)*2*Math.PI,c=colour(Math.atan2(Math.cos(v)*Math.cos(u),Math.cos(v)*Math.sin(u))/RAD,v/RAD);[...c,1].forEach((x,k)=>a[4*(j*w+i)+k]=T.DataUtils.toHalfFloat(x))
    }
    return this.plain=equirect(a,w,h,T.HalfFloatType)
  }

  dispose(){this.gone=true;this.plain?.dispose();this.made?.dispose();for(const p of Object.values(this.seen)){p.mirror?.dispose();p.picture.dispose()}
    this.dome?.dispose();this.maker.dispose();this.key.shadow.map?.dispose()}
}
