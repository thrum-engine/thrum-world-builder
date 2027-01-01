// The camera circles a point, glides to a framing, and keeps whatever is under the pointer in place while zooming.
// Insets are the parts of the page covered by controls; the character is centred in what is left.

const clamp=(x,a,b)=>Math.min(b,Math.max(a,x))

export class Rig{
  constructor(T,camera){
    Object.assign(this,{T,camera,w:1,h:1,inset:{left:0,right:0,top:0,bottom:0}})
    this.goal={at:new T.Vector3(0,1.4,0),yaw:.28,pitch:.05,dist:1}
    this.now={at:new T.Vector3(0,1.4,0),yaw:.28,pitch:.05,dist:1}
    this.spin=[0,0]
    this.a=new T.Vector3();this.b=new T.Vector3()
  }

  size(w,h,inset=this.inset){
    Object.assign(this,{w,h,inset})
    const c=this.camera
    c.aspect=w/h
    c.setViewOffset(w,h,(inset.right-inset.left)/2,(inset.bottom-inset.top)/2,w,h)
    if(this.shot&&this.untouched)this.fit(this.shot,true,true)
  }

  // shot is {at, width, height, from}. keep holds on to the side the visitor turned to.
  fit(shot,ease=true,keep=false){
    const {w,h,inset:i,goal}=this,tan=Math.tan(this.camera.fov*Math.PI/360),uw=Math.max(60,w-i.left-i.right)/w,uh=Math.max(60,h-i.top-i.bottom)/h
    this.shot=shot
    this.untouched=true
    goal.at.copy(shot.at)
    goal.dist=Math.max(shot.height/(2*tan*uh),shot.width/(2*tan*w/h*uw))*1.06
    if(!keep){
      const [x,y,z]=shot.from,yaw=Math.atan2(x,z)
      goal.yaw=yaw+2*Math.PI*Math.round((this.now.yaw-yaw)/(2*Math.PI))
      goal.pitch=Math.atan2(y,Math.hypot(x,z))
    }
    this.spin=[0,0]
    if(!ease){this.now.at.copy(goal.at);Object.assign(this.now,{yaw:goal.yaw,pitch:goal.pitch,dist:goal.dist})}
  }

  // Pixels of drag.
  turn(dx,dy){
    const k=2.6/Math.min(this.h,900)
    this.goal.yaw-=dx*k
    this.goal.pitch=clamp(this.goal.pitch+dy*k,-.6,1.3)
    this.untouched=false
  }
  fling(vx,vy){const k=2.6/Math.min(this.h,900);this.spin=[clamp(-vx*k,-5,5),clamp(vy*k,-3,3)]}
  still(){this.spin=[0,0]}

  // factor below 1 comes closer; x and y are -1..1 on the canvas.
  zoom(factor,x=0,y=0){
    const g=this.goal,c=this.camera,to=clamp(g.dist*factor,.17,7),k=to/g.dist,tan=Math.tan(c.fov*Math.PI/360)
    const ox=(this.inset.right-this.inset.left)/this.w,oy=(this.inset.top-this.inset.bottom)/this.h
    this.a.set(1,0,0).applyQuaternion(c.quaternion);this.b.set(0,1,0).applyQuaternion(c.quaternion)
    g.at.addScaledVector(this.a,(x+ox)*tan*c.aspect*g.dist*(1-k)).addScaledVector(this.b,(y+oy)*tan*g.dist*(1-k))
    g.at.x=clamp(g.at.x,-.9,.9);g.at.y=clamp(g.at.y,.02,2.1);g.at.z=clamp(g.at.z,-.7,.7)
    g.dist=to
    this.untouched=false
  }

  step(dt){
    const {goal:g,now:n,camera:c}=this,k=1-Math.exp(-dt*11)
    if(this.spin[0]||this.spin[1]){
      g.yaw+=this.spin[0]*dt;g.pitch=clamp(g.pitch+this.spin[1]*dt,-.6,1.3)
      const f=Math.exp(-dt*4.2);this.spin=this.spin.map(v=>Math.abs(v*f)<.01?0:v*f)
    }
    n.at.lerp(g.at,k)
    n.yaw+=(g.yaw-n.yaw)*k;n.pitch+=(g.pitch-n.pitch)*k
    n.dist*=(g.dist/n.dist)**k
    const e=Math.cos(n.pitch)
    c.position.set(n.at.x+n.dist*e*Math.sin(n.yaw),Math.max(.03,n.at.y+n.dist*Math.sin(n.pitch)),n.at.z+n.dist*e*Math.cos(n.yaw))
    c.lookAt(n.at)
    c.updateMatrixWorld()
  }
}
