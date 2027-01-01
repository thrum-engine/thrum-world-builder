// Where she looks, and how eyes, head and chest share the way there.
//
// Eyes jump and hold; they never glide unless what they look at moves. Jump: 21 ms and 2.2 ms for each degree. The head comes along only when the way is long
// (beyond 20 to 25 degrees), sets off a little later, takes its time and does not go all the way. Meanwhile the eyes turn back in the head so that the
// gaze stays where it is. Blinks go with 97% of gaze shifts beyond 33 degrees (Evinger and others 1994). How much of the way the head takes is by eye.
//
// Angles in degrees, in the space the character stands in: side is towards the character's left, up is up.

import {clamp,ease,mix} from './rig.js'
import {Stroke,bell,wait} from './motion.js'

const DEG=180/Math.PI,TURN={side:35,up:25,down:31} // how far an eye turns in its socket
export const HEAD={side:62,up:26,down:36}          // and a head on its chest
// A target behind a turning actor goes out of reach. Let go before the shortest
// turn to it switches sides. An eye can track the first part of the arc by itself.
export const inReach=radians=>ease(HEAD.side+TURN.side,TURN.side,Math.abs(radians)*DEG)
// What is left to the eyes once the head has come to rest: with somebody one talks to little, at a passing glance nearly all.
const LEFT={face:a=>Math.min(a,3+.09*a),thing:a=>Math.min(a,9+.16*a),glance:a=>Math.min(a,21+.12*a)}
export function directionTo(from,to,heading=0){
  const x=to.x-from.x,y=to.y-from.y,z=to.z-from.z,a=Math.atan2(x,z)-heading
  return [(heading?Math.atan2(Math.sin(a),Math.cos(a)):a)*DEG,Math.atan2(y,Math.hypot(x,z))*DEG]
}
export const far=(a,b)=>Math.hypot((a[0]-b[0])*Math.cos((a[1]+b[1])/2/DEG),a[1]-b[1])

export class Gaze{
  constructor(random){
    Object.assign(this,{random,time:0,g:[0,0],aim:[0,0],from:[0,0],jumpAt:-1,span:.03,ready:0,was:null,slip:[0,0],nextSlip:.6,manner:'face',goal:[0,0],since:0,jumps:0})
    this.heading=0;this.head=[new Stroke(),new Stroke()];this.chest=new Stroke()
    this.headAt=null;this.headGoal=[0,0];this.lastHead=0
  }
  // A new thing to look at. manner: face, thing or glance. late: how long the head waits, in seconds. Returns how far it is, in degrees.
  to(direction,manner='thing',{late=null,slow=1}={}){
    const a=far(direction,this.g),{random,time}=this
    this.manner=manner;this.goal=direction.slice();this.was=null
    this.jump(direction,a)
    this.slow=slow
    this.headAt=time+(late??(a>25?.02+.05*random():.08+.17*random()))
    return a
  }
  jump(to,a=far(to,this.g)){
    // A long jump falls a little short, and a small one follows.
    const short=a>9?.93+.05*this.random():1
    this.from=[...this.g];this.aim=[mix(this.g[0],to[0],short),mix(this.g[1],to[1],short)]
    this.jumpAt=this.time;this.span=.021+.0022*Math.min(a,60);this.ready=this.time+this.span+(short<1?.12+.06*this.random():.15+.1*this.random());this.jumps++
  }
  headTo(direction,T=null){
    const a=Math.hypot(...direction),left=LEFT[this.manner](a),k=a>1e-3?1-left/a:0
    this.headGoal=[clamp(direction[0]*k,-HEAD.side-14,HEAD.side+14),clamp(direction[1]*k*(direction[1]<0?.82:.74),-HEAD.down,HEAD.up)]
    const way=far(this.headGoal,[this.head[0].x,this.head[1].x]),time=T??(.27+.0115*way)*(this.slow??1)*(.92+.2*this.random())
    this.head[0].go(this.headGoal[0],time);this.head[1].go(this.headGoal[1],time*1.06)
    const y=Math.abs(this.headGoal[0]);this.chest.go(Math.sign(this.headGoal[0])*clamp((y-32)*.42,0,15),time*1.5)
    this.lastHead=this.time;this.seen=direction.slice()
    return time
  }

  // direction: where the thing is now. It may move. Returns where the gaze is.
  step(dt,direction){
    const t=this.time+=dt,{random,g,was}=this
    const moved=was&&dt?[clamp(direction[0]-was[0],-45*dt,45*dt),clamp(direction[1]-was[1],-45*dt,45*dt)]:[0,0]
    this.was=direction.slice();this.goal=direction
    if(this.jumpAt>=0){
      this.aim[0]+=moved[0];this.aim[1]+=moved[1]
      const s=clamp((t-this.jumpAt)/this.span),e=s*s*s*(10-15*s+6*s*s)
      g[0]=mix(this.from[0],this.aim[0],e);g[1]=mix(this.from[1],this.aim[1],e)
      if(s>=1)this.jumpAt=-1
    }else{
      g[0]+=.94*moved[0];g[1]+=.94*moved[1] // following something that moves, never quite well enough
      const off=far(direction,[g[0]-this.slip[0],g[1]-this.slip[1]])
      if(t>this.ready&&off>.9){this.slip=[0,0];this.jump(direction)}
      else if(t>this.nextSlip){ // even a steady gaze makes tiny jumps
        this.slip=[.22*bell(random),.17*bell(random)];this.jump([direction[0]+this.slip[0],direction[1]+this.slip[1]]);this.nextSlip=t+wait(random,.65,.5,.25,2.4)
      }
    }
    if(this.headAt!=null&&t>=this.headAt){this.headAt=null;this.headTo(direction)}
    else if(this.headAt==null&&t-this.lastHead>.45&&far(direction,this.seen??direction)>4.5)this.headTo(direction) // it has moved on, or she has
    this.head[0].step(dt);this.head[1].step(dt);this.chest.step(dt)
    return g
  }
  // Turns the gaze into an angle of the eyes in the head. inverse: the head's turn undone. Returns [side, up].
  eyes(v,inverse){
    const [s,u]=this.g,c=Math.cos(u/DEG),a=s/DEG+this.heading
    v.set(Math.sin(a)*c,Math.sin(u/DEG),Math.cos(a)*c).applyQuaternion(inverse)
    const side=Math.atan2(v.x,v.z)*DEG,up=Math.asin(clamp(v.y,-1,1))*DEG
    const see=inReach(Math.acos(clamp(v.z,-1,1)))
    return [see*clamp(side,-TURN.side,TURN.side),see*clamp(up,-TURN.down,TURN.up)]
  }
  get turning(){return this.jumpAt>=0||this.head[0].busy}
}

// When she blinks: uneven gaps, many short and a few long, about 17 a minute alone, 26 while talking (Bentivoglio and others 1997), fewer while listening closely.
export class Blinks{
  constructor(random,tell){Object.assign(this,{random,tell,time:0,next:1.2+2*random(),last:-9,count:0,asked:0})}
  // How often is a matter of the whole: blinks that a word or a turn of the gaze brings along (`asked`, a minute's worth) come out of the same number.
  gap(rate){return wait(this.random,60/Math.max(rate-this.asked,.22*rate)*.86,.55,1,14)}
  now(rate=17,full,asked=true){if(this.time-this.last<.3)return false;if(asked)this.asked+=3;this.last=this.time;this.count++;this.tell(full);this.next=this.time+(this.random()<.03?.42:this.gap(rate));return true}
  // Somebody else has shut the eyes, a feeling or a film: it counts as one of hers.
  saw(rate){this.asked+=3;this.last=this.time;this.next=Math.max(this.next,this.time+this.gap(rate))}
  // The longer the way, the surer a shift of the gaze comes with one.
  shift(a,rate){return this.time-this.last>.9&&this.random()<ease(6,36,a)*.97&&this.now(rate)} // away and back within a second takes one blink, not two
  // held: somebody else sees to it for now. What falls due meanwhile does not come at the very moment she has her eyes to herself again.
  step(dt,rate,held=false){this.time+=dt;this.asked*=Math.exp(-dt/20);if(this.time>this.next){if(held)this.next=this.time+.5+2.2*this.random();else this.now(rate,undefined,false)}}
}
