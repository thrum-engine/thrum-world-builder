// How living things get from one place to another: in single strokes that start and end gently, with stillness in between. Not one endless wave.

const TAU=2*Math.PI

// One value that goes to a goal in a stroke of T seconds, from whatever place, speed and acceleration it has now (the smoothest such path).
export class Stroke{
  constructor(x=0){this.x=x;this.v=0;this.a=0;this.goal=x;this.left=0;this.t=0;this.T=0;this.from=[x,0,0];this.c=[0,0,0]}
  go(goal,T=.6){
    const d=goal-this.x,{v,a}=this
    this.from=[this.x,v,a];this.goal=goal;this.T=T;this.t=0
    this.c=[(20*d-12*v*T-3*a*T*T)/(2*T**3),(-30*d+16*v*T+3*a*T*T)/(2*T**4),(12*d-6*v*T-a*T*T)/(2*T**5)]
    return this
  }
  set(x){this.x=this.goal=x;this.v=this.a=0;this.T=0;return this}
  get busy(){return this.t<this.T}
  ahead(s){const t=Math.min(this.T,this.t+s);if(t>=this.T)return this.goal;const [x,v,a]=this.from,[p,q,r]=this.c;return x+v*t+a*t*t/2+t**3*(p+t*(q+t*r))} // where it will be in s seconds
  step(dt){
    if(this.t>=this.T)return this.x
    const t=this.t=Math.min(this.T,this.t+dt),[x,v,a]=this.from,[p,q,r]=this.c
    if(t>=this.T){this.v=this.a=0;return this.x=this.goal}
    this.x=x+v*t+a*t*t/2+t**3*(p+t*(q+t*r));this.v=v+a*t+t*t*(3*p+t*(4*q+5*t*r));this.a=a+t*(6*p+t*(12*q+20*t*r))
    return this.x
  }
}

// Many values at once that follow a goal which may itself be moving, such as a hand on a hip: what is left of the way there fades in one stroke.
const MOST=700 // degrees a second
export class Follow{
  constructor(n){this.n=n;this.x=new Float32Array(n);this.was=new Float32Array(n);this.v=new Float32Array(n);this.off=new Float32Array(n);this.rush=new Float32Array(n);this.T=new Float32Array(n).fill(1e-3);this.t=0;this.fresh=true}
  // pace: how long each value takes, in seconds. soon: where the goal will be after 1/60 s, if it is already moving.
  // No joint is faster than MOST: should a goal ever jump, a value must not run away with the speed of that jump.
  go(goal,pace,soon=goal){
    for(let k=0;k<this.n;k++){this.off[k]=this.x[k]-goal[k];this.rush[k]=Math.min(MOST,Math.max(-MOST,this.v[k]-60*(soon[k]-goal[k])));this.T[k]=Math.max(.05,pace(k))}
    this.t=0
  }
  step(dt,goal){
    if(this.fresh){this.fresh=false;this.x.set(goal);this.was.set(goal);this.off.fill(0);this.rush.fill(0)}
    this.t+=dt
    for(let k=0;k<this.n;k++){
      const T=this.T[k],s=Math.min(1,this.t/T),d=this.off[k],w=this.rush[k]*T
      // from d, moving at w, to nothing at rest
      const rest=s>=1?0:d*(1-s*s*s*(10-15*s+6*s*s))+w*(s-s*s*s*(6-8*s+3*s*s))
      this.x[k]=goal[k]+rest
      if(dt>0)this.v[k]=(this.x[k]-this.was[k])/dt
      this.was[k]=this.x[k]
    }
    return this.x
  }
}

// The same for a turn, which has no angles to trip over: what is left of the way there, as a turn, fades in one stroke.
export class FollowTurn{
  constructor(T){const Q=()=>new T.Quaternion(),V=()=>new T.Vector3();Object.assign(this,{x:Q(),was:Q(),q:Q(),off:V(),rush:V(),v:V(),T:1e-3,t:0,fresh:true})}
  log(q,out){if(q.w<0)q.set(-q.x,-q.y,-q.z,-q.w);const n=Math.hypot(q.x,q.y,q.z),k=n<1e-7?2:2*Math.atan2(n,q.w)/n;return out.set(q.x*k,q.y*k,q.z*k)}
  exp(x,y,z,out){const a=Math.hypot(x,y,z),k=a<1e-7?.5:Math.sin(a/2)/a;return out.set(x*k,y*k,z*k,Math.cos(a/2))}
  set(q){this.x.copy(q);this.was.copy(q);this.off.set(0,0,0);this.rush.set(0,0,0);this.v.set(0,0,0);this.fresh=false}
  go(goal,T,soon=goal){
    this.log(this.q.copy(goal).invert().multiply(soon),this.rush).multiplyScalar(-60);this.rush.add(this.v)
    this.log(this.q.copy(goal).invert().multiply(this.x),this.off);this.T=Math.max(.05,T);this.t=0
  }
  step(dt,goal){
    if(this.fresh)this.set(goal)
    this.t+=dt
    const {off:o,rush:w,T}=this,s=Math.min(1,this.t/T),a=s>=1?0:1-s*s*s*(10-15*s+6*s*s),b=s>=1?0:T*(s-s*s*s*(6-8*s+3*s*s))
    this.x.copy(goal).multiply(this.exp(o.x*a+w.x*b,o.y*a+w.y*b,o.z*a+w.z*b,this.q)).normalize()
    if(dt>0)this.log(this.q.copy(this.was).invert().multiply(this.x),this.v).divideScalar(dt)
    this.was.copy(this.x)
    return this.x
  }
}

// The small unrest of a body held upright: waves that never fall into step, so it does not come round again. Its spread is 1.
export class Unrest{
  constructor(random,low,high,n=7){this.w=Array.from({length:n},(_,i)=>{const f=low*(high/low)**((i+random())/n);return [TAU*f,TAU*random(),(low/f)**.45]});const s=Math.sqrt(this.w.reduce((s,q)=>s+q[2]**2/2,0));for(const q of this.w)q[2]/=s}
  at(t){let s=0;for(const [w,p,a] of this.w)s+=a*Math.sin(w*t+p);return s}
}

// Waits as living things have them: mostly near the middle, now and then much longer.
export const wait=(random,middle,spread=.45,least=0,most=1e9)=>{let u=0;while(u===0)u=random();return Math.min(most,Math.max(least,middle*Math.exp(spread*Math.sqrt(-2*Math.log(u))*Math.cos(TAU*random()))))}
export const bell=random=>{let u=0;while(u===0)u=random();return Math.max(-2.2,Math.min(2.2,Math.sqrt(-2*Math.log(u))*Math.cos(TAU*random())))}

// Deals from a list without repeating itself: what came lately waits, the longer ago the better its chance.
export class Deck{
  constructor(random){this.random=random;this.last=new Map()}
  pick(options,t,rest=120,again=.02){ // options: {name: weight}. again: how readily something comes back before `rest` seconds are over
    let sum=0;const list=Object.entries(options).map(([k,w])=>{const age=(t-(this.last.get(k)??-1e9))/rest,p=w*(age>=1?1:again*age**2);sum+=p;return [k,p]})
    let u=this.random()*sum
    for(const [k,p] of list){u-=p;if(u<=0){this.last.set(k,t);return k}}
    return list.at(-1)[0]
  }
}

// The same numbers for the same name, so that every person has habits of their own and keeps them.
export function habits(name){let h=2166136261;for(const c of name){h^=c.charCodeAt(0);h=Math.imul(h,16777619)}return ()=>{h=Math.imul(h^h>>>15,2246822507);h=Math.imul(h^h>>>13,3266489909);h^=h>>>16;return (h>>>0)/4294967296}}
