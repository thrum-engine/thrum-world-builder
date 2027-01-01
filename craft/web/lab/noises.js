// What wind and water sound like, made on the spot: no recordings, nothing to download or to license.

export class Noises{
  constructor(sound){this.sound=sound;sound.ready.then(()=>this.build())}

  build(){
    const c=this.c=this.sound.context,out=this.sound.out,n=2*c.sampleRate,b=this.hiss=c.createBuffer(1,n,c.sampleRate),d=b.getChannelData(0)
    // Pink noise, looped without a seam.
    let x=0,y=0,z=0
    const raw=new Float32Array(n+4000)
    for(let i=0;i<raw.length;i++){const w=Math.random()*2-1;x=.997*x+.029*w;y=.985*y+.032*w;z=.95*z+.048*w;raw[i]=(x+y+z+.05*w)*1.6}
    for(let i=0;i<n;i++){const f=Math.min(1,i/4000);d[i]=raw[i]*Math.sqrt(f)+(i<4000?raw[n+i]*Math.sqrt(1-f):0)}
    const strand=(type,f,q)=>{const s=c.createBufferSource(),l=c.createBiquadFilter(),g=c.createGain();s.buffer=b;s.loop=true;l.type=type;l.frequency.value=f;l.Q.value=q;g.gain.value=0;s.connect(l).connect(g).connect(out);s.start(0,Math.random()*2);return {l,g}}
    this.breeze=strand('lowpass',300,.4);this.whistle=strand('bandpass',900,2.5);this.dryer=strand('bandpass',1900,.6);this.stream=strand('bandpass',2600,.8)
    const m=c.createOscillator(),mg=this.motor=c.createGain();m.type='sawtooth';m.frequency.value=118;mg.gain.value=0
    const l=c.createBiquadFilter();l.type='lowpass';l.frequency.value=700;m.connect(l).connect(mg).connect(out);m.start()
  }

  // Called every frame with how hard each blows or pours, 0..1.
  step({breeze,dryer,pour}){
    const {c}=this
    if(!c||c.state!=='running')return
    const t=c.currentTime,to=(p,v,s=.12)=>p.setTargetAtTime(v,t,s)
    to(this.breeze.g.gain,.5*breeze**1.4,.3);to(this.breeze.l.frequency,180+700*breeze,.3)
    to(this.whistle.g.gain,.10*breeze**3,.3);to(this.whistle.l.frequency,600+900*breeze,.4)
    to(this.dryer.g.gain,.55*dryer,.1);to(this.motor.gain,.034*dryer,.1);to(this.stream.g.gain,.32*pour,.06)
  }

  // A drop: the little ring of the bubble it traps. Larger ones are lower. Volume in cubic millimetres.
  drip(mm3,speed=1.5,at=null){
    const {c}=this
    if(!c||c.state!=='running'||(this.last??0)>c.currentTime-.012)return
    this.last=c.currentTime
    const t=c.currentTime,o=c.createOscillator(),g=c.createGain(),f=Math.min(6500,3260/(.62*Math.cbrt(Math.max(mm3,1))*.9)),loud=Math.min(.16,.018*Math.cbrt(mm3)*speed)
    o.frequency.setValueAtTime(f*.8,t);o.frequency.exponentialRampToValueAtTime(f*1.6,t+.05)
    g.gain.setValueAtTime(0,t);g.gain.linearRampToValueAtTime(loud,t+.004);g.gain.exponentialRampToValueAtTime(1e-4,t+.07+.05*Math.random())
    o.connect(g).connect(at?this.sound.at(at):this.sound.out);o.start(t);o.stop(t+.16)
  }

  // A glass of water in the face.
  splash(size=1){
    const {c}=this
    if(!c||c.state!=='running')return
    const t=c.currentTime+.1,s=c.createBufferSource(),l=c.createBiquadFilter(),g=c.createGain()
    s.buffer=this.hiss;l.type='bandpass';l.Q.value=.5;l.frequency.setValueAtTime(3200,t);l.frequency.exponentialRampToValueAtTime(700,t+.5)
    g.gain.setValueAtTime(0,t);g.gain.linearRampToValueAtTime(.9*size,t+.02);g.gain.exponentialRampToValueAtTime(1e-3,t+.7)
    s.connect(l).connect(g).connect(this.sound.out);s.start(t,Math.random());s.stop(t+.8)
    for(let i=0;i<9;i++)setTimeout(()=>this.drip(10+60*Math.random(),2),180+700*Math.random())
  }
}
