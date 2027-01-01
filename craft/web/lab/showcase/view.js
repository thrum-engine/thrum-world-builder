// The camera of the page for visitors. It is the playground's (camera.js) and does three things more: it glides from one framing to the next in one even
// movement, it keeps to a part of her while she moves, and it can stand where the camera of a photograph stood.
// What it is told is a window full of world: how many metres high the window is where she stands, and how long the lens is. The distance follows.

import {Rig} from '../camera.js'

const clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),mix=(a,b,t)=>a+(b-a)*t,smooth=t=>t*t*t*(t*(6*t-15)+10),RAD=Math.PI/180
const FREE=['yaw','pitch','roll','tan','x','y'] // x, y: how far the middle of her picture lies right of and below the middle of the window, in pixels
export const near=(a,to)=>a+2*Math.PI*Math.round((to-a)/(2*Math.PI)) // the same direction, the short way round

// A shot is {at():point, width, height, from:[x,y,z], lens, keep} or {through():{at,yaw,pitch,roll,dist,tan,x,y}, zoom(factor,x,y), left()} for a photograph.
export class View extends Rig{
  constructor(T,camera){
    super(T,camera)
    for(const s of [this.goal,this.now])Object.assign(s,{roll:0,tan:Math.tan(14*RAD),high:.5,x:0,y:0})
    this.here=new T.Vector3(0,1.4,0);this.aside=new T.Vector3();this.flight=null;this.calm=false // calm: people who asked their computer for less movement
  }
  size(w,h,inset=this.inset){
    Object.assign(this,{w,h,inset})
    this.camera.aspect=w/h
    if(this.shot&&this.untouched)this.frame(true)
  }
  // keep holds on to the side the visitor turned to.
  frame(keep){
    const {shot,goal,now,w,h,inset:i}=this
    if(shot.through){const g=shot.through();goal.at.copy(g.at);for(const k of FREE)goal[k]=g[k];goal.high=2*g.dist*g.tan;goal.yaw=near(goal.yaw,now.yaw);return}
    const uw=Math.max(60,w-i.left-i.right),uh=Math.max(60,h-i.top-i.bottom)
    goal.tan=Math.tan((shot.lens??28)*RAD/2);goal.roll=0
    goal.high=1.06*h*Math.max(shot.height/uh,shot.width/uw)
    goal.x=(i.left-i.right)/2;goal.y=(i.top-i.bottom)/2
    if(keep)return
    const [x,y,z]=shot.from
    goal.yaw=near(Math.atan2(x,z),now.yaw);goal.pitch=Math.atan2(y,Math.hypot(x,z))
  }
  fit(shot,{seconds=1.5,keep=false}={}){
    const {now}=this
    Object.assign(this,{shot,untouched:true,spin:[0,0]})
    this.aside.set(0,0,0)
    if(shot.at)this.here.copy(shot.at())
    this.frame(keep)
    if(!shot.through)this.goal.at.copy(this.here)
    if(this.calm)seconds=Math.min(seconds,.01)
    this.flight=seconds>0?{t:0,seconds,from:{...now,at:now.at.clone()}}:null
    if(!seconds)this.land()
  }
  land(){const {goal:g,now:n}=this;n.at.copy(g.at);n.high=g.high;for(const k of FREE)n[k]=g[k];this.flight=null}
  get flying(){return !!this.flight}

  turn(dx,dy){
    if(this.shot?.through){this.pull=(this.pull??0)+Math.hypot(dx,dy);if(this.pull<7)return;this.pull=0;this.loose()} // a trembling finger leaves the photograph alone
    super.turn(dx,dy)
  }
  // From the photograph's place out into the room: same view, but now it turns with the visitor's hand.
  loose(){
    const s=this.shot
    if(!s?.through)return
    const p=s.anchor;this.shot={at:p,height:1,width:1,from:[0,0,1]};this.here.copy(p());this.aside.copy(this.goal.at).sub(this.here);this.goal.roll=0;this.untouched=false;this.flight=null
    s.left?.()
  }
  zoom(factor,x=0,y=0){
    if(this.shot.zoom)return this.shot.zoom(factor,x,y)
    const {goal:g,camera:c,w,h}=this,to=clamp(g.high*factor,Math.max(.045,.17*2*g.tan),3.4),k=to/g.high
    this.a.set(1,0,0).applyQuaternion(c.quaternion);this.b.set(0,1,0).applyQuaternion(c.quaternion)
    this.aside.addScaledVector(this.a,(x*w/2-g.x)/h*g.high*(1-k)).addScaledVector(this.b,(y*h/2+g.y)/h*g.high*(1-k)).clampLength(0,1.2)
    g.high=to
    this.untouched=false
  }

  step(dt){
    const {goal:g,now:n,camera:c,shot,here}=this
    if(this.spin[0]||this.spin[1]){
      g.yaw+=this.spin[0]*dt;g.pitch=clamp(g.pitch+this.spin[1]*dt,-.6,1.3)
      const f=Math.exp(-dt*4.2);this.spin=this.spin.map(v=>Math.abs(v*f)<.01?0:v*f)
    }
    if(shot.through)this.frame()
    else{
      // Like somebody who holds the camera: it follows what she does, a moment later, and leaves her small movements alone.
      if(shot.at){const to=shot.at(),off=here.distanceTo(to)/n.high;here.lerp(to,1-Math.exp(-dt*(shot.quick??3.2)*(1+(12*off)**2)))} // the further she gets from the middle, the quicker
      g.at.copy(here).add(this.aside)
      g.at.y=clamp(g.at.y,.02,2.2)
    }
    const f=this.flight
    if(f){
      f.t=Math.min(1,f.t+dt/f.seconds)
      const k=smooth(f.t),r=g.high/f.from.high
      n.high=f.from.high*r**k
      // Coming closer and moving aside at once goes straight at the place only when both belong together.
      n.at.lerpVectors(f.from.at,g.at,Math.abs(r-1)<.02?k:(1-r**k)/(1-r))
      for(const q of FREE)n[q]=mix(f.from[q],g[q],k)
      if(f.t>=1)this.flight=null
    }else if(shot.through)this.land()
    else{
      const k=1-Math.exp(-dt*11)
      n.at.lerp(g.at,k);n.high*=(g.high/n.high)**k
      for(const q of FREE)n[q]+=(g[q]-n[q])*k
    }
    this.place()
  }
  place(){
    const {now:n,camera:c,w,h}=this,dist=n.high/(2*n.tan),e=Math.cos(n.pitch)
    c.position.set(n.at.x+dist*e*Math.sin(n.yaw),Math.max(.03,n.at.y+dist*Math.sin(n.pitch)),n.at.z+dist*e*Math.cos(n.yaw))
    c.lookAt(n.at)
    if(n.roll)c.rotateZ(n.roll)
    c.near=dist>1?.05:.02
    c.fov=2*Math.atan(n.tan)/RAD
    c.aspect=w/h
    c.setViewOffset(w,h,-n.x,-n.y,w,h) // also works out the projection
    c.updateMatrixWorld()
  }
  // Where a point of the world is on the page, in pixels.
  spot(p){this.a.copy(p).project(this.camera);return [(this.a.x+1)/2*this.w,(1-this.a.y)/2*this.h]}
}
