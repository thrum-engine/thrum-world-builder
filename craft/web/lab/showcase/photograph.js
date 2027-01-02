// Her photograph and the live Ciara in one picture: the same camera, the same lens, the same light, and a line to draw between the two. Cameras and lamps were
// worked out from the photographs by thrum_pipeline/sculpt/joint/portrait.py. web/lab/beside.js shows the same pairs as a measuring tool.


const clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),ease=(a,b,x)=>{const t=clamp((x-a)/(b-a),0,1);return t*t*(3-2*t)},WIDER=1.25,DEG=180/Math.PI

// ---- how she sits for it: still, eyes where the photograph has them, arms hanging. The sculpt's own arms stand out to the sides, which widens the shoulders and
// turns the sleeves to the light.
export class Sitting{
  constructor(stage){
    const {T}=stage
    Object.assign(this,{stage,on:false,hang:0,shot:null,x:new T.Vector3(),y:new T.Vector3(),z:new T.Vector3(),q:new T.Quaternion(),up:new T.Quaternion()})
    this.limbs=['Left','Right'].map(k=>['Arm','ForeArm','Hand'].map(n=>stage.actor.getObjectByName(k+n))).filter(l=>l.every(Boolean))
    this.rest=new Map(this.limbs.flat().map(b=>[b,b.quaternion.clone()]))
  }
  begin(shot){
    const {stage}=this
    if(!this.on){this.on=true;stage.play('Still')}
    this.shot=shot;stage.portrait=true
    this.sight()
  }
  end(){
    if(!this.on)return
    this.on=false;this.stage.portrait=false;this.stage.look.on=false
    const gaze=this.stage.others.eyes?.gaze;if(gaze)gaze.on=false
    this.stage.play('Idle')
  }
  // Before the bones move: she looks into the camera.
  each(){if(this.on){const {look,camera}=this.stage;look.on=true;look.target.copy(camera.position)}}
  // The photograph shows where both pupils are. The line of sight through each meets the eyeball there.
  sight(){
    const eyes=this.stage.others.eyes,{shot}=this,q=shot.camera
    if(!eyes?.gaze)return
    eyes.gaze.on=false
    if(shot.view==='side'){Object.assign(eyes.gaze,{on:true,yaw:0,pitch:0});return} // in profile she looks past the camera
    if(!shot.pupils||!eyes.forms)return
    const high=Math.tan(q.fov_y_deg*Math.PI/360),sum=[0,0,0]
    for(const e of eyes.forms){
      const [u,v]=shot.pupils[e.centre[0]>0?1:0],h=(2*u-1)*high*q.aspect,k=(1-2*v)*high // her left is on +x
      const d=q.right.map((r,i)=>r*h+q.up[i]*k-q.back[i]),l=Math.hypot(...d),c=q.position.map((p,i)=>p-e.centre[i]),deep=(eyes.about.eye.limbus+.4)*e.size*.001 // the cornea lifts the pupil a little
      const b=c.reduce((s,x,i)=>s+x*d[i]/l,0),far=b*b-c.reduce((s,x)=>s+x*x,0)+deep*deep,t=-b-Math.sqrt(Math.max(0,far))
      c.forEach((x,i)=>sum[i]+=(x+d[i]/l*t)/deep/2)
    }
    const m=Math.hypot(...sum)
    Object.assign(eyes.gaze,{on:true,yaw:Math.atan2(sum[0],sum[2])*DEG,pitch:Math.asin(sum[1]/m)*DEG})
  }
  // After everybody who moves bones, before they are posed.
  posed(dt){
    this.hang=clamp(this.hang+(this.on?dt/.8:-dt/1.1),0,1)
    const a=ease(0,1,this.hang),{x,y,z,q,up,rest}=this
    if(!a)return
    for(const [arm,fore,hand] of this.limbs){
      const was=[arm.quaternion.clone(),fore.quaternion.clone()]
      for(const [bone,end,out,ahead] of [[arm,fore,.13,-.03],[fore,hand,.09,.16]]){
        bone.quaternion.copy(rest.get(bone));bone.updateWorldMatrix(true,true)
        x.setFromMatrixPosition(end.matrixWorld).sub(y.setFromMatrixPosition(bone.matrixWorld)).normalize()
        z.set(Math.sign(x.x)*out,-1,ahead).normalize()
        bone.parent.getWorldQuaternion(up);q.setFromUnitVectors(x,z)
        bone.quaternion.premultiply(up).premultiply(q).premultiply(up.invert())
      }
      if(a<1){arm.quaternion.slerpQuaternions(was[0],q.copy(arm.quaternion),a);fore.quaternion.slerpQuaternions(was[1],q.copy(fore.quaternion),a)}
    }
  }
}

// ---- the picture and its line
export class Photograph{
  // page: {left,right,top,bottom}, what the words of the page take away at each side; live: the canvas she is drawn on
  constructor({root,line,live,home,book}){
    Object.assign(this,{root,line,live,home,book,img:root.querySelector('img'),name:null,shot:null,stage:null,view:null,split:1,to:1,sweep:null,shown:false,page:{left:0,right:0,top:0,bottom:0},w:innerWidth,h:innerHeight,near:{k:1,x:0,y:0},rect:{x:0,y:0,w:1,h:1}})
    let grip=null
    const down=e=>{if(e.button)return;grip={x:e.clientX,split:this.split};e.currentTarget.setPointerCapture(e.pointerId);this.sweep=null;if(e.currentTarget===line)line.focus({preventScroll:true})}
    const move=e=>{if(grip)this.set(grip.split+(e.clientX-grip.x)/this.rect.w)}
    for(const el of [root,line]){
      el.addEventListener('pointerdown',down);el.addEventListener('pointermove',move)
      for(const k of ['pointerup','pointercancel','lostpointercapture'])el.addEventListener(k,()=>{grip=null})
    }
    line.addEventListener('keydown',e=>{
      const step={ArrowLeft:-.03,ArrowDown:-.03,ArrowRight:.03,ArrowUp:.03,PageDown:-.15,PageUp:.15,Home:-2,End:2}[e.key]
      if(step){e.preventDefault();e.stopPropagation();this.sweep=null;this.set(this.split+step)}
    })
  }
  get names(){return Object.keys(this.book)}
  url(name){return this.home+this.book[name].picture}

  // The picture itself, before anybody stands behind it.
  async put(name){
    const next=new Image();next.src=this.url(name);await next.decode()
    this.name=name;this.shot=this.book[name]
    this.img.src=next.src;await this.img.decode().catch(()=>{})
    // A photograph on white paper has no edge on a white page. One with a room behind it lies there as a picture, with room around it.
    const c=new OffscreenCanvas(24,24),g=c.getContext('2d',{willReadFrequently:true});g.drawImage(next,0,0,24,24)
    const px=g.getImageData(0,0,24,24).data,row=[...Array(12).keys()].flatMap(j=>[px[4*24*j+1],px[4*(24*j+23)+1]])
    this.open=Math.min(...row)>240
    this.near={k:1,x:0,y:0}
    this.lay()
  }
  size(w,h,page){Object.assign(this,{w,h,page});this.lay()}
  lay(){
    if(!this.shot)return
    const {w,h,page:p,near:n}=this,{aspect}=this.shot.camera,wide=Math.max(120,w-p.left-p.right),floor=h-p.bottom,edge=this.open?0:Math.min(28,h*.03)
    const high=Math.min(this.open?floor:floor-p.top-2*edge,(this.open?WIDER:1)*wide/aspect),size=[high*aspect,high]
    const base={x:p.left+(wide-size[0])/2,y:this.open?floor-high:p.top+edge+(floor-p.top-2*edge-high)/2}
    // Closer, and never further off than its own edge.
    const reach=[(n.k-1)*size[0]/2,(n.k-1)*size[1]/2];n.x=clamp(n.x,-reach[0],reach[0]);n.y=clamp(n.y,-reach[1],reach[1])
    this.rect={x:base.x-reach[0]+n.x,y:base.y-reach[1]+n.y,w:size[0]*n.k,h:size[1]*n.k}
    const r=this.rect
    Object.assign(this.root.style,{left:r.x+'px',top:r.y+'px',width:r.w+'px',height:r.h+'px'})
    this.root.classList.toggle('framed',!this.open)
    this.draw()
  }
  set(split){this.split=clamp(split,0,1);this.draw()}
  draw(){
    const {rect:r,split:s,line,root,w,h,page}=this,x=r.x+r.w*s
    root.style.clipPath=s>=1?'none':`inset(0 ${(r.w*(1-s)).toFixed(1)}px 0 0)`
    Object.assign(line.style,{left:clamp(x,0,w)+'px',height:h-page.bottom+'px'})
    line.setAttribute('aria-valuenow',Math.round(100*s))
    line.style.setProperty('--room',Math.round(Math.min(r.w*s,x-page.left))+'px')
    // The live one begins at the line, also above and below the photograph. While the line leaves on the left she comes in there, too.
    if(this.live)this.live.style.clipPath=this.shown&&s>0?`inset(0 0 0 ${Math.max(0,x-r.x*(1-ease(0,.2,s))).toFixed(1)}px)`:''
  }
  // Moves the line there by itself.
  slide(to,seconds=1.6){if(!seconds){this.sweep=null;this.set(to);return}this.sweep={from:this.split,to,t:0,seconds}}
  show(on){this.shown=on;this.root.classList.toggle('here',on);if(!on)this.lined(false);if(this.shot)this.draw()}
  lined(on){this.line.classList.toggle('here',on);this.line.tabIndex=on?0:-1}
  step(dt){
    const s=this.sweep
    if(!s)return
    s.t=Math.min(1,s.t+dt/s.seconds)
    this.set(s.from+(s.to-s.from)*ease(0,1,s.t))
    if(s.t>=1){this.sweep=null;s.done?.()}
  }

  // ---- for the camera (view.js): where the photograph's own camera stood, and the whole window seen through it. It belongs to her head, so it goes where that goes.
  get through(){return this._through??=()=>{
    const {stage,shot,rect:r,w,h}=this,q=shot.camera,at=v=>stage.follow('Head',v),o=at(q.position),way=v=>at(q.position.map((a,i)=>a+v[i])).sub(o).normalize()
    const right=way(q.right),back=way(q.back),far=o.clone().sub(at(stage.eyeRest)).dot(back),flat=Math.hypot(back.x,back.z)
    const side=[back.z/flat,0,-back.x/flat],over=[back.y*side[2],back.z*side[0]-back.x*side[2],-back.y*side[0]],dot=(a,v)=>a[0]*v.x+a[1]*v.y+a[2]*v.z
    return {at:o.addScaledVector(back,-far),dist:far,yaw:Math.atan2(back.x,back.z),pitch:Math.asin(clamp(back.y,-1,1)),roll:Math.atan2(dot(over,right),dot(side,right)),
      tan:Math.tan(q.fov_y_deg*Math.PI/360)*h/r.h,x:r.x+r.w/2-w/2,y:r.y+r.h/2-h/2}
  }}
  get anchor(){return this._anchor??=()=>this.stage.face()}
  zoom(factor,x,y){
    const n=this.near,k=clamp(n.k/factor,1,9),r=this.rect,px=(x+1)/2*this.w-(r.x+r.w/2),py=(1-y)/2*this.h-(r.y+r.h/2)
    n.x+=px*(1-k/n.k);n.y+=py*(1-k/n.k);n.k=k
    this.lay()
  }
  // As a framing for the camera.
  get framing(){return this._framing??={through:this.through,anchor:this.anchor,zoom:(...a)=>this.zoom(...a),left:()=>this.left?.()}}
}
