// What every page with a character on it does in the same way: the pointer that touches them, pours, blows and turns the view, and the clock that moves them on.
// Words and buttons are the page's own. playground.js has the studies' panel, showcase/main.js the face for visitors; both hand in what differs between them.

import * as T from 'three'

const clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),TOGETHER=160,STILL=9

function moveView(rig,held,dt){
  if(held.size)rig.turn(((held.has('ArrowLeft')?1:0)-(held.has('ArrowRight')?1:0))*420*dt,((held.has('ArrowUp')?1:0)-(held.has('ArrowDown')?1:0))*300*dt)
  rig.step(dt)
}

// tool():       what a finger on the character does: 'touch', 'water', 'air', 'comb' in the hair, or 'light' wherever it is. Null: it turns the view there as well.
// reach(tool,topic,hit): whether that tool does something at this place on the character. Where it does not, the finger turns the view. Left out: everywhere.
// runs():       whether the clock may go on
// began():      a finger has come down
// each(dt,t):   before anybody moves
// posed(dt,t):  the bones are where clip, face and presence want them, and may still be changed
// drawn():      the picture is there, and can be read until this returns
// glance:       seconds for which the eyes stay with a pointer that has stopped moving
export class Play{
  constructor({canvas,renderer,features,cost,tool,reach=()=>true,runs=()=>true,began,each,posed,drawn,glance=4}){
    Object.assign(this,{canvas,renderer,features,cost,tool,reach,runs,began,each,posed,drawn,glance,stage:null,rig:null,clock:0,paused:false,fingers:new Map(),held:new Set(),lookEnds:0,last:0})
    this.plane=new T.Plane();this.spot=new T.Vector3();this.gone=new T.Vector3();this.flat=new T.Vector3()
    canvas.addEventListener('pointerdown',e=>{
      const f={id:e.pointerId,x:e.clientX,y:e.clientY,touch:e.pointerType==='touch',t:e.timeStamp,turns:e.button===1||e.button===2}
      if(!this.stage||!this.room(f))return
      canvas.setPointerCapture(e.pointerId)
      canvas.focus({preventScroll:true})
      this.down(f)
    })
    canvas.addEventListener('pointermove',e=>{
      if(!this.stage)return
      const f=this.fingers.get(e.pointerId)
      if(!f){if(e.pointerType!=='touch')this.gazeAt(this.at(e.clientX,e.clientY));return}
      if(!f.touch&&!e.buttons){this.up(e.pointerId,e.timeStamp);return} // the button came up in another window
      this.slide(e.pointerId,e.clientX,e.clientY,e.timeStamp)
    })
    for(const k of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(k,e=>this.up(e.pointerId,e.timeStamp))
    canvas.addEventListener('pointerleave',()=>{if(this.stage&&!this.fingers.size)this.stage.look.on=false})
    canvas.addEventListener('contextmenu',e=>e.preventDefault())
    canvas.addEventListener('wheel',e=>{
      if(!this.stage)return
      e.preventDefault()
      const d=e.deltaY*(e.deltaMode===1?33:e.deltaMode===2?400:1),p=this.at(e.clientX,e.clientY)
      this.rig.zoom(Math.exp(clamp(d*(e.ctrlKey?.011:.0018),-.5,.5)),p.x,p.y)
    },{passive:false})
    // Safari's trackpad pinch would otherwise zoom the page.
    let pinch=1
    for(const k of ['gesturestart','gesturechange','gestureend'])document.addEventListener(k,e=>{e.preventDefault();if(k==='gesturestart')pinch=1;else if(k==='gesturechange'&&this.stage&&!navigator.maxTouchPoints){const p=this.at(e.clientX,e.clientY);this.rig.zoom(pinch/e.scale,p.x,p.y);pinch=e.scale}},{passive:false})
    addEventListener('keyup',e=>this.held.delete(e.key))
    addEventListener('blur',()=>this.held.clear())
    requestAnimationFrame(now=>this.frame(now))
  }

  at(x,y){return {x:2*x/innerWidth-1,y:1-2*y/innerHeight}}
  point(f,out){const r=this.stage.aim(f.x,f.y).ray;return r.intersectPlane(f.plane,out)??out.copy(f.start)}

  // ---- fingers, a visitor's or one that the page itself puts there. What they touch decides: the character, or the space beside them.
  room(f){const n=this.fingers.size;return !(n>1||(n&&!f.touch))}
  down({id,x,y,touch=false,t=performance.now(),turns=false}){
    const {stage,rig,features}=this,p=this.at(x,y),f={id,...p,px:x,py:y,x0:x,y0:y,t0:t,v:[0,0],role:'camera',touch},others=[...this.fingers.values()],tool=this.tool()
    this.fingers.set(id,f)
    rig.still()
    this.began?.(f)
    // Two fingers that land together are the camera. One that lands later is a second hand.
    const first=others[0]
    if(first&&(first.role==='camera'||(t-first.t0<TOGETHER&&Math.hypot(first.px-first.x0,first.py-first.y0)<STILL))){
      this.release(first,true)
      first.role=f.role='pinch'
      f.span=first.span=Math.hypot(first.px-f.px,first.py-f.py)
      return f
    }
    if(turns||!tool)return f
    if(tool==='light'){f.role='light';return f}
    if(tool==='comb'){if(stage.others.hair?.fingers?.take(stage.aim(p.x,p.y).ray))f.role='comb';return f}
    const hit=stage.pick(p.x,p.y),{topic,distance}=features.touched(stage.aim(p.x,p.y),hit?.t)
    if(!topic||!this.reach(tool,topic,hit))return f
    f.role=tool
    f.hand=others.some(o=>o.hand===0)?1:0
    f.start=stage.ray.ray.at(distance,new T.Vector3())
    f.plane=new T.Plane().setFromNormalAndCoplanarPoint(stage.camera.getWorldDirection(this.gone),f.start)
    if(tool==='touch'){
      if(topic==='body')stage.touch.take(f.hand,hit,stage.ray.ray)
      else Object.assign(stage.hands[f.hand],{on:true,kind:'press',topic,held:0}),stage.hands[f.hand].from.copy(f.start),stage.hands[f.hand].point.copy(f.start),stage.hands[f.hand].pull.set(0,0,0)
    }
    stage.look.on=true
    return f
  }
  slide(id,x,y,t=performance.now()){
    const f=this.fingers.get(id),{rig,stage}=this
    if(!f)return
    const dx=x-f.px,dy=y-f.py,dt=Math.max(1,t-(f.t??f.t0))/1000
    Object.assign(f,this.at(x,y),{px:x,py:y,t})
    f.v=[f.v[0]*.6+.4*dx/dt,f.v[1]*.6+.4*dy/dt]
    if(f.role==='camera')rig.turn(dx,dy)
    else if(f.role==='pinch'){
      const two=[...this.fingers.values()].filter(o=>o.role==='pinch')
      if(two.length<2)return
      const span=Math.hypot(two[0].px-two[1].px,two[0].py-two[1].py),mid=this.at((two[0].px+two[1].px)/2,(two[0].py+two[1].py)/2)
      if(f.span>20&&span>20)rig.zoom(f.span/span,mid.x,mid.y)
      for(const o of two)o.span=span
      rig.turn(dx/2,dy/2)
    }
    else if(f.role==='light'){stage.light.angle=((stage.light.angle+dx*.45+540)%360)-180;stage.light.height=clamp(stage.light.height-dy*.3,-15,80);stage.light.place()}
  }
  release(f,cancel){
    const {stage}=this
    if(f.role==='touch'){
      const h=stage.hands[f.hand]
      h.topic==='body'?stage.touch.drop(f.hand):Object.assign(h,{on:false,topic:null})
    }
    if(f.role==='water')stage.water.stop(cancel)
    if(f.role==='air')stage.wind.jet.speed=0
    if(f.role==='comb')stage.others.hair?.fingers?.drop()
  }
  up(id,t=performance.now()){
    const f=this.fingers.get(id)
    if(!f)return
    this.fingers.delete(id)
    if(!this.stage)return
    if(f.role==='pinch'){const o=[...this.fingers.values()][0];if(o){o.role='camera';o.v=[0,0]}}
    else if(f.role==='camera'){if(t-(f.t??0)<60&&Math.hypot(...f.v)>120)this.rig.fling(...f.v)}
    else this.release(f)
    if(!this.fingers.size&&f.touch)this.stage.look.on=false
  }
  // Eyes follow the pointer. It counts as being a little in front of the face, so they never cross on it.
  gazeAt(p){
    const {stage}=this,l=stage.look,r=stage.aim(p.x,p.y).ray,face=stage.face(),d=Math.max(.25,stage.camera.position.distanceTo(face)*.55)
    l.target.copy(r.origin).addScaledVector(r.direction,d)
    l.on=true
    this.lookEnds=this.clock+this.glance
  }

  // ---- the clock
  frame(now){
    requestAnimationFrame(t=>this.frame(t))
    if(!this.stage||!this.runs()||this.paused){this.last=now;return}
    const dt=clamp((now-this.last)/1000,0,.05)
    this.cost.begin(now-this.last)
    this.last=now
    const l=this.stage.lens;l.gather=!l.fixed // frames that follow one another add up (lens.js); a picture that somebody asks for stands by itself
    try{this.tick(dt,true)}finally{l.gather=false}
  }
  tick(dt,draw){
    if(!draw)return this.move(dt)
    const {cost,features}=this
    cost.open()
    try{this.move(dt);features.draw(()=>this.stage.render())}finally{cost.close(this.stage)}
    features.check()
    this.drawn?.()
  }
  move(dt){
    const s=this.stage,{features,rig,held,spot,gone}=this
    if(this.inspect?.()){
      // A paused comparison still allows turning the view. Advancing
      // muscles, contacts, cloth or even blinks here would change the pose.
      moveView(rig,held,dt)
      s.after(0,this.clock)
      this.posed?.(0,this.clock)
      return
    }
    const clock=this.clock+=dt
    s.effort=this.cost.effort
    if(s.look.on&&clock>this.lookEnds&&!this.fingers.size)s.look.on=false
    this.each?.(dt,clock)
    s.before(dt,clock)
    features.early(dt,clock)
    this.posed?.(dt,clock)
    s.pose()
    for(const f of this.fingers.values()){
      if(f.role==='touch'){
        const h=s.hands[f.hand]
        this.point(f,spot)
        if(h.topic==='body')s.touch.follow(f.hand,s.camera,2*(f.px-f.x0)/innerWidth,-2*(f.py-f.y0)/innerHeight)
        else if(h.on){h.point.copy(spot);h.pull.copy(spot).sub(h.from);h.held+=dt;if(h.pull.length()>.0035)h.kind='pull'}
        // A touch on the face is too near to look at. Let Presence keep
        // the eyes on the visitor, using the same near limit as its mind.
        if(h.topic==='body'&&h.point.distanceTo(s.eyesAt())<=.17)s.look.on=false
        else{s.look.target.copy(spot).addScaledVector(s.camera.position.clone().sub(spot).normalize(),.12);s.look.on=true}
      }else if(f.role==='comb')s.others.hair.fingers.drag(s.aim(f.x,f.y).ray)
      else if(f.role==='water'){s.water.pour(s.aim(f.x,f.y).ray,this.point(f,spot),clock)}
      else if(f.role==='air'){
        const r=s.aim(f.x,f.y).ray,hit=s.pick(f.x,f.y),reach=hit?.t??f.start.distanceTo(r.origin),back=Math.min(reach-.02,.34)
        s.wind.blow(gone.copy(r.origin).addScaledVector(r.direction,reach-back),this.flat.copy(r.direction),24,hit?back:0)
      }
    }
    s.air(dt,clock)
    features.late(dt,clock)
    moveView(rig,held,dt)
    s.after(dt,clock)
  }

  // ---- For tests: stop the clock, or run it by hand in even steps whatever the browser is doing with the page.
  hold(on){this.paused=on}
  advance(seconds,rate=60){for(let i=0,n=Math.round(seconds*rate);i<n;i++)this.tick(1/rate,i===n-1);return this.clock}
  // Runs frames flat out and waits for the graphics card, so it says what the page can do even in a hidden tab, where the browser holds its clock back.
  // whole is the time from one finished picture to the next, script the part of it this page's own code takes, best what is left when nobody else
  // is using the machine: the fastest twentieth of many short runs. Milliseconds.
  async bench(frames=180){
    const {renderer,cost,features}=this,was=this.paused,gl=renderer.getContext(),px=new Uint8Array(4),wait=()=>gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,px),L=[],G=[]
    this.paused=true;cost.hold=true
    wait()
    for(let i=0;i<frames;i+=6){
      const start=performance.now()
      for(let k=0;k<6;k++){const t=performance.now();this.tick(1/60,true);L.push(performance.now()-t)}
      wait()
      G.push((performance.now()-start)/6)
      await new Promise(r=>setTimeout(r))
    }
    this.paused=was;cost.hold=false
    const at=(l,p)=>+l.sort((a,b)=>a-b)[Math.floor(p*(l.length-1))].toFixed(1),s=renderer.domElement
    return {best:at(G,.05),whole:at(G,.5),slow:at(G,.95),script:at(L,.5),fps:Math.round(1000/at(G,.5)),pixels:`${s.width}x${s.height}`,on:[...features.list.values()].filter(f=>f.state==='on').map(f=>f.topic).join(' ')}
  }
}
