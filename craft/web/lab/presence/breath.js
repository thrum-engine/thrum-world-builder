// Breath: in through the nose while quiet, quickly before a sentence, let out along the words, held while something matters.
//
// At rest about 14 a minute. In speech: in within .57 s, out over 4 to 5 s, .7 s between two stretches of talk (spontaneous speech, Wang and others 2010). Listeners
// breathe faster and more shallowly than people left alone, a cycle of about 3.3 s (Rochet-Capellan and Fuchs 2013). Quiet breath moves the upper
// ribs 2.3 mm, the lower ribs 3.1 mm and the belly 9 mm (Kaneko 2013); standing, less belly and more ribs, which is by eye.

import {clamp,ease} from './rig.js'
import {Stroke,wait} from './motion.js'

// How far she is out of breath, 0 to 1: up while the body works, down again when it rests, to a tenth within half a minute. Work is the pace over the ground, and
// how fast the hips go up and down, which is what hopping on the spot costs. Pace against effort and all times are by eye.
const PACE=[[0,0],[.6,.12],[1.3,.25],[2.6,.6],[4,1]] // metres a second, effort
export class Effort{
  x=0;was=null;bounce=0
  step(dt,speed,height){
    const v=this.was==null||dt<=0?0:Math.min(2.5,Math.abs(height-this.was)/dt);this.was=height
    this.bounce+=(v*v-this.bounce)*(1-Math.exp(-dt/.7))
    let work=clamp((Math.sqrt(this.bounce)-.3)/.9) // walking .2 m/s, running .5, hopping 1
    for(let i=1;i<PACE.length;i++){const [a,x]=PACE[i-1],[b,y]=PACE[i];if(speed>=a)work=Math.max(work,x+(y-x)*clamp((speed-a)/(b-a)))}
    return this.x+=(work-this.x)*(1-Math.exp(-dt/(work>this.x?8:13)))
  }
}

export class Breath{
  constructor(random,habit=random){Object.assign(this,{random,air:new Stroke(.1),state:'out',until:.8,effort:0,held:0,own:.9+.2*habit(),nextSigh:45+70*random(),time:0,level:.1,plan:null})}
  // How full, from 0 (let out) to 1 (an ordinary breath); a sigh or a run goes past 2.
  in(size,T){this.state='in';this.air.go(size,T);this.until=this.time+T}
  out(to,T){this.state='out';this.air.go(to,T);this.until=this.time+T}
  // Before talking: enough air for what is to be said, ready just before the voice.
  ready(seconds,T){this.in(clamp(.9+.22*seconds,1,2.1),clamp(T,.28,.62));this.state='talk'}
  speak(seconds){this.state='talk';this.air.go(.08,Math.max(.4,seconds));this.until=this.time+seconds+.15}

  // hear: 0..1 how closely she listens. wish: {rate, deep, hold} from the mood. shake: laughter. moving: how far out of breath, from Effort
  step(dt,{hear=0,wish=null,shake=0,moving=0}={}){
    const {random,air}=this,t=this.time+=dt
    this.effort=moving
    const hold=wish?.hold??0
    if(hold>.5&&this.state!=='talk'){this.until+=dt;this.held+=dt}
    else{
      this.held=0;air.step(dt)
      if(t>=this.until&&this.state!=='talk'||t>this.until+.3){
        const rate=(14.2*this.own*(1+1.7*this.effort)+3.4*hear)*(wish?.rate??1),cycle=60/rate,deep=(1+1.5*this.effort-.22*hear)*(wish?.deep??1) // 29 a minute after an easy run, 38 after a hard one
        if(this.state==='out'){this.state='rest';this.until=t+cycle*(.05+.16*random())*(1-.8*this.effort)}
        else if(this.state==='rest'||this.state==='talk'){
          const sigh=t>this.nextSigh&&this.effort<.2
          if(sigh)this.nextSigh=t+wait(random,95,.3,50,200)
          this.sigh=sigh
          this.in(sigh?2.2:deep*(.84+.32*random()),sigh?1.9:cycle*(.37+.05*random()))
        }else this.out(sighing(this)?-.12:.02+.06*random(),this.sigh?2.5:cycle*(.46+.07*random()))
      }
    }
    // Laughter pushes the air out in bursts.
    this.level=air.x-.55*shake
    this.speed=air.v
    return this.level
  }
}
const sighing=b=>b.sigh

// Where a breath moves the trunk, in the resting body: ribs forward and up at the breastbone, outward and up at the sides, the belly forward.
// h: 0 at the hip joints, 1 at the shoulder joints. ring: the trunk at that height. Writes metres for an ordinary breath into out[o..o+2] and returns how far that is.
export function swell(x,h,z,ring,out,o=0,size=1){
  const {mid,deep,wide}=ring,trunk=1-ease(1.04,1.22,Math.abs(x)/wide) // nothing on the arms, which stand beside the trunk in the resting pose
  const f=trunk*ease(.05,.75,(z-mid)/deep),b=trunk*ease(.1,.8,(mid-z)/deep),q=trunk*ease(.3,.95,Math.abs(x)/wide),s=Math.sign(x)
  const belly=ease(.08,.30,h)*(1-ease(.40,.60,h)),low=ease(.38,.56,h)*(1-ease(.70,.94,h)),top=ease(.62,.86,h)*(1-ease(1.0,1.18,h))
  out[o]=size*s*q*(.0010*belly+.0027*low+.0006*top)
  out[o+1]=size*(.0010*low*Math.max(f,q)+.0023*top*(.35*trunk+.65*f))
  out[o+2]=size*(f*(.0058*belly*(1-.35*q)+.0028*low+.0027*top)-b*.0005*low)
  return Math.hypot(out[o],out[o+1],out[o+2])
}
