// The one place sound goes through. Browsers allow none before the visitor's first touch, so everybody waits for `ready`.

export class Sound{
  constructor(T,camera){
    this.camera=camera
    this.context=null
    this.out=null
    this.level=.8
    this.muted=false
    this.ready=new Promise(done=>{this.done=done})
    this.v=[new T.Vector3(),new T.Vector3(),new T.Vector3()]
  }

  // Call from inside a click, tap or key. Safe to call again.
  start(){
    if(this.context){if(this.context.state==='suspended')this.context.resume();return}
    const Context=globalThis.AudioContext??globalThis.webkitAudioContext
    if(!Context)return
    try{if(navigator.audioSession)navigator.audioSession.type='playback'}catch{} // on an iPhone, heard with the ring switch off
    const c=this.context=new Context({latencyHint:'interactive'}),limit=c.createDynamicsCompressor()
    this.out=c.createGain()
    Object.entries({threshold:-10,knee:8,ratio:8,attack:.004,release:.18}).forEach(([k,v])=>{limit[k].value=v})
    this.out.connect(limit).connect(c.destination)
    this.volume(this.level)
    c.resume()
    this.done({context:c,out:this.out})
  }

  volume(level,muted=this.muted){
    this.level=level;this.muted=muted
    // Ears hear loudness roughly as the square of the slider.
    if(this.out)this.out.gain.setTargetAtTime(muted?0:level*level,this.context.currentTime,.02)
  }

  at(point){
    if(!this.context)return null
    const p=new PannerNode(this.context,{panningModel:'HRTF',distanceModel:'inverse',refDistance:.8,rolloffFactor:.7,positionX:point.x,positionY:point.y,positionZ:point.z})
    p.connect(this.out)
    return p
  }

  // The moment being heard, not the one being computed: speakers and headphones run behind.
  now(){
    const c=this.context
    if(!c)return 0
    const s=c.getOutputTimestamp?.()
    return s?.contextTime>0?s.contextTime+(performance.now()-s.performanceTime)/1000:c.currentTime-(c.outputLatency||c.baseLatency||0)
  }

  step(){
    const c=this.context,L=c?.listener
    if(!L)return
    const [p,f,u]=this.v
    this.camera.getWorldPosition(p);this.camera.getWorldDirection(f);u.set(0,1,0).applyQuaternion(this.camera.quaternion)
    if(L.positionX){for(const [k,v] of [['positionX',p.x],['positionY',p.y],['positionZ',p.z],['forwardX',f.x],['forwardY',f.y],['forwardZ',f.z],['upX',u.x],['upY',u.y],['upZ',u.z]])L[k].value=v}
    else{L.setPosition(p.x,p.y,p.z);L.setOrientation(f.x,f.y,f.z,u.x,u.y,u.z)}
  }
}
