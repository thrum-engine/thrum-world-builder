// How hard each muscle works, from what the movement needs: gravity and acceleration of every body part, and the push of the floor.
// Joint by joint, no solver: about 0.05 ms. The numbers say where they come from. P published, G a guess to be replaced.

import {vec} from './moves.js'
const {add,sub,mul,dot,cross,len,unit,mix}=vec

// Share of body mass, and how far along the segment its centre lies. P, de Leva 1996, mean of men and women, written from memory: check before relying on it.
const PARTS=[
  ['Hips','Spine1',.17,.4],['Spine1','Neck',.26,.5],['Head','Head',.07,0],
  ...['Left','Right'].flatMap(s=>[[s+'Arm',s+'ForeArm',.027,.58],[s+'ForeArm',s+'Hand',.0155,.457],[s+'Hand',s+'HandMiddle2',.006,.6],[s+'UpLeg',s+'Leg',.145,.39],[s+'Leg',s+'Foot',.0455,.44],[s+'Foot',s+'ToeBase',.0135,.5]])
]
// Newton metres at full effort for a man of 75 kg. G, round textbook figures; scaled by lean mass below.
const MOST={kneeOut:220,kneeIn:110,hipBack:250,hipFore:150,hipOut:130,hipIn:150,ankleDown:160,ankleUp:45,elbowIn:72,elbowOut:55,armUp:65,armFore:75,armIn:90,armBack:90,trunkBack:270,trunkFore:170,trunkSide:160,neck:30}

export class Effort{
  constructor(about){
    Object.assign(this,{about,at:Object.fromEntries(about.names.map((n,i)=>[n,i])),n:about.muscles.length})
    this.kinds=Object.fromEntries(about.muscles.map((m,i)=>[m,i]))
    const {kg,fat}=about.size
    this.kg=kg
    this.lean=Math.min(1.25,Math.max(.6,kg*(1-fat)/62)) // strength follows the weight of what is not fat
    this.work=new Float32Array(2*this.n)
    this.parts=PARTS.map(([a,b,share,t])=>({a:this.at[a],b:this.at[b],m:share*kg,t,name:a,was:null,v:null,acc:[0,0,0]}))
    this.asked={}
    this.grip={Left:0,Right:0};this.sits=0
    const below=(name)=>{const j=this.at[name],l=[];this.parts.forEach((p,i)=>{for(let k=p.a;k>=0;k=about.parent[k])if(k===j){l.push(i);break}});return l}
    this.below={}
    for(const s of ['Left','Right'])for(const n of ['Arm','ForeArm','Hand','UpLeg','Leg','Foot'])this.below[s+n]=below(s+n)
    this.below.Spine1=below('Spine1');this.below.Neck=[2]
    // The sculpt shows somebody who stands, so what standing takes is in its shape already.
    const place=new Float32Array(4*about.names.length),turn=new Float32Array(place.length)
    about.pivot.forEach((p,j)=>{place.set(p,4*j);turn[4*j+3]=1})
    for(let i=0;i<60;i++)this.step(place,turn,1/60)
    this.stands=this.work.slice();this.reset()
  }
  /// How far muscle i has changed its shape against the sculpt: 1 for all of it, below 0 when it is slacker than in standing.
  swell(i){return bulge(this.work[i])-bulge(this.stands[i])}

  // place: joint positions (4 a joint), turn: their turns, dt in seconds, floor: height of the ground, plant: which of the two feet stand, if the clip knows. A swinging foot passes too low over the floor to tell by its height.
  // borne: what a seat bears of each part of the body, two rows a part, as flesh.rs has it
  step(place,turn,dt,floor=0,plant=[1,1],borne=null){
    if(!(dt>0))return
    const P=j=>[place[4*j],place[4*j+1],place[4*j+2]],J=n=>P(this.at[n]),R=(n,v)=>{const j=4*this.at[n],q=[turn[j],turn[j+1],turn[j+2]],w=turn[j+3],t=mul(cross(q,v),2);return add(add(v,mul(t,w)),cross(q,t))}
    const G=[0,-9.81,0],soft=1-Math.exp(-dt/.028)
    let all=[0,0,0],com=[0,0,0]
    for(const p of this.parts){
      p.c=p.a===p.b?add(P(p.a),R('Head',[0,.05,.02])):add(mul(P(p.a),1-p.t),mul(P(p.b),p.t))
      if(p.was&&dt>0){
        const v=mul(sub(p.c,p.was),1/dt),a=p.v?mul(sub(v,p.v),1/dt):[0,0,0]
        const l=len(a),k=l>60?60/l:1
        p.acc=add(mul(p.acc,1-soft),mul(a,k*soft));p.v=v
      }
      p.was=p.c
      p.f=mul(sub(G,p.acc),p.m) // what this part's weight and inertia pull with
      all=add(all,p.f);com=add(com,mul(p.c,p.m/this.kg))
    }
    // The floor answers with the whole of it, shared between the feet that stand by how near each is to being under the body.
    const feet=['Left','Right'].map(s=>{const [a,t]=[s+'Foot',s+'ToeBase'].map(J),[ra,rt]=[s+'Foot',s+'ToeBase'].map(n=>this.vec(n)),low=Math.min(a[1]-ra[1],t[1]-rt[1])-floor;return {s,a,t,low,on:Math.max(0,1-Math.max(0,low-.004)/.012),rise:a[1]-t[1]-ra[1]+rt[1],toe:t[1]-rt[1]-floor}})
    // A swinging foot can pass as low as a standing one, so the clip's word counts if it fits. If no foot is down, the lower one carries what there is to carry, which in a leap is nothing.
    if(feet.some((f,i)=>plant[i]&&f.on))feet.forEach((f,i)=>{f.on*=plant[i]})
    else if(!feet.some(f=>f.on)){const f=feet[feet[0].low<feet[1].low?0:1];f.on=1;f.gap=f.low}
    for(const f of feet)f.flat=1-Math.min(1,Math.max(0,f.toe-(f.gap??0)-.004)/.025)
    // A seat takes 0.78 of the weight off the feet (P, Moes 2007, 20 people on a hard one), all of that once she rests on it with a tenth of herself. The flesh says where it pushes.
    const on=[1,6,12].map(p=>{const w=borne?.[8*p+7]??0;return w>0?{f:[0,1,2].map(d=>borne[8*p+d]),p:[4,5,6].map(d=>borne[8*p+d]/w)}:null}),lies=on.reduce((a,o)=>a+(o?.f[1]??0),0)
    this.sits+=(Math.min(1,Math.max(0,lies)/(.981*this.kg))-this.sits)*(1-Math.exp(-dt/.08))
    const whole=Math.max(0,-all[1]),up=whole*(1-.78*this.sits),push=.78*this.sits*whole/Math.max(lies,1),[l,r]=feet
    const line=sub(r.a,l.a),way=Math.min(1,Math.max(0,((com[0]-l.a[0])*line[0]+(com[2]-l.a[2])*line[2])/Math.max(1e-6,line[0]*line[0]+line[2]*line[2])))
    // A foot gives its weight away while its heel comes up, so there is none left when it leaves the floor. Two feet on tiptoe share as before.
    const [gl,gr]=feet.map(f=>{const k=Math.min(1,Math.max(0,(f.rise-.01)/.06));return f.on*(1-.97*k*k*(3-2*k))}),parts=(a,b)=>[a/(a+b),b/(a+b)]
    const due=(1-way)*gl+way*gr>1e-6?parts((1-way)*gl,way*gr):parts(gl,gr)
    // Weight moves over from foot to foot, it does not jump the moment a heel touches.
    const now=this.stood?1-Math.exp(-dt/.05):1,stood=this.stood??=[...due];for(const i of [0,1])stood[i]+=(due[i]-stood[i])*now
    const share=stood[0]*l.on+stood[1]*r.on>1e-6?parts(stood[0]*l.on,stood[1]*r.on):due
    // Each foot presses a little ahead of its ankle, and both shift from there until the whole lies under the body's weight. A raised heel leaves only the ball to stand on, raised toes only the heel,
    // and with the whole foot down nobody stands on the back of the heel: the ankle would have to hold it.
    for(const f of feet){f.heel=add(f.a,mul(sub(f.t,f.a),-.35));f.d=sub(f.t,f.heel);f.up=Math.min(1,Math.max(0,f.rise/.025));f.p=add(f.heel,mul(f.d,.45))}
    const off=sub(com,mix(l.p,r.p,share[1]))
    for(const f of feet){const x=.45+(off[0]*f.d[0]+off[2]*f.d[2])/Math.max(1e-6,f.d[0]*f.d[0]+f.d[2]*f.d[2]);f.p=add(f.heel,mul(f.d,Math.max(f.up,Math.min(.1+.9*f.flat,Math.max(.2*f.flat,x)))));f.p[1]=floor+(f.gap??0)}
    // Nobody tumbles: fore and aft the floor's push points a little above the body's middle, so a foot set down ahead brakes and one left behind pushes on.
    // Sideways the floor grips feet that stand apart, as hard as leaves the two hips least to do. What one foot gets the other gives.
    const [sx,,sz]=R('Hips',[1,0,0]),side=unit([sx,0,sz]),tall=Math.max(.4,com[1]-floor+.2),bears=feet.map((f,i)=>up*share[i]),hips=feet.map(f=>J(f.s+'UpLeg'))
    const high=hips.map(h=>Math.max(.2,h[1]-floor)),tips=feet.map((f,i)=>dot(sub(f.p,hips[i]),side)*bears[i]),most=.6*Math.min(...bears)
    const grip=Math.min(most,Math.max(-most,(high[1]*tips[1]-high[0]*tips[0])/(high[0]*high[0]+high[1]*high[1])))
    feet.forEach((f,i)=>{
      const aim=[com[0]-f.p[0],0,com[2]-f.p[2]],over=-(all[0]*side[0]+all[2]*side[2])*share[i]*.8+(i?-grip:grip)
      f.f=add(add(mul(sub(aim,mul(side,dot(aim,side))),bears[i]*(1-this.sits)/tall),mul(side,over*(1-this.sits))),[0,bears[i],0])
    })
    this.feet=feet.map(f=>f.f[1])
    const load=(joint,parts,foot)=>{const j=J(joint);let m=[0,0,0];for(const i of parts){const p=this.parts[i];m=add(m,cross(sub(p.c,j),p.f))}if(foot)m=add(m,cross(sub(foot.p,j),foot.f));return m}
    const want=new Float32Array(2*this.n),k=this.lean,give=(s,name,v)=>{const i=this.kinds[name]+(s==='Right'?this.n:0);want[i]+=Math.max(0,v)}
    for(const [si,s] of [[0,'Left'],[1,'Right']]){
      const o=s==='Left'?1:-1,h=this.about.hinge
      const knee=dot(load(s+'Leg',this.below[s+'Leg'],feet[si]),R(s+'Leg',h[s+'Leg'])) // above 0 the load bends the knee
      // What would push a straight knee further back is held by its ligaments.
      const straight=dot(R(s+'UpLeg',unit(sub(this.vec(s+'Leg'),this.vec(s+'UpLeg')))),R(s+'Leg',unit(sub(this.vec(s+'Foot'),this.vec(s+'Leg'))))),held=Math.min(1,Math.max(.1,(1-straight)/.045)) // all muscle from 17 degrees on
      const out=Math.max(0,knee)/(MOST.kneeOut*k),into=held*Math.max(0,-knee)/(MOST.kneeIn*k)
      const thigh=on[1+si],hip=add(load(s+'UpLeg',this.below[s+'UpLeg'],feet[si]),thigh?mul(cross(sub(thigh.p,J(s+'UpLeg')),thigh.f),push):[0,0,0]),X=R('Hips',[1,0,0]),Z=R('Hips',[0,0,1]),hx=dot(hip,X),hz=dot(hip,Z)*o
      const back=Math.max(0,-hx)/(MOST.hipBack*k),fore=Math.max(0,hx)/(MOST.hipFore*k),apart=Math.max(0,-hz)/(MOST.hipOut*k),close=Math.max(0,hz)/(MOST.hipIn*k)
      const F=J(s+'Foot'),across=unit(cross([0,1,0],sub(J(s+'ToeBase'),F))),ankle=dot(load(s+'Foot',this.below[s+'Foot'],feet[si]),across)
      const down=Math.max(0,-ankle)/(MOST.ankleDown*k),lift=Math.max(0,ankle)/(MOST.ankleUp*k)
      give(s,'Quadriceps',out+.35*fore+.12*into)
      give(s,'Hamstrings',.55*back+.8*into+.15*out)
      give(s,'Gluteus',back+.25*apart);give(s,'HipSide',apart+.15*back);give(s,'Adductors',close+.2*back)
      give(s,'Calf',down+.25*into);give(s,'Shin',lift+.1*down)
      const elbow=dot(load(s+'ForeArm',this.below[s+'ForeArm']),R(s+'ForeArm',h[s+'ForeArm'])),bend=Math.max(0,-elbow)/(MOST.elbowIn*k),open=Math.max(0,elbow)/(MOST.elbowOut*k)
      // Bent far, the arm muscles work against each other a little even with nothing to lift.
      const u=R(s+'Arm',unit(sub(this.vec(s+'ForeArm'),this.vec(s+'Arm')))),l=R(s+'ForeArm',unit(sub(this.vec(s+'Hand'),this.vec(s+'ForeArm')))),fold=Math.max(0,.35-dot(u,l))*.42,fist=this.grip[s]
      give(s,'Biceps',bend+fold+.1*open+.12*fist);give(s,'Triceps',open+.15*bend+.25*fold)
      const arm=load(s+'Arm',this.below[s+'Arm']),cx=R('Spine2',[1,0,0]),cz=R('Spine2',[0,0,1]),ax=dot(arm,cx),az=dot(arm,cz)*o
      const raise=Math.max(0,-az)/(MOST.armUp*k),drop=Math.max(0,az)/(MOST.armIn*k),ahead=Math.max(0,ax)/(MOST.armFore*k),behind=Math.max(0,-ax)/(MOST.armBack*k),height=Math.max(0,dot(u,R('Spine2',[0,1,0]))+.35)
      give(s,'Deltoid',raise+.8*ahead+.3*behind+.28*height);give(s,'Pectoral',.5*ahead+drop);give(s,'Back',behind+drop);give(s,'Trapezius',.7*raise+.25*height)
      give(s,'Flexors',.12*bend+.5*fist);give(s,'Extensors',.12*bend+.25*fist+.05)
      const trunk=load('Spine1',this.below.Spine1),tx=dot(trunk,X),tz=dot(trunk,Z)*o
      give(s,'Spinal',Math.max(0,tx)/(MOST.trunkBack*k)+.02);give(s,'Abdominals',Math.max(0,-tx)/(MOST.trunkFore*k)+.2*fore+.03);give(s,'Obliques',Math.max(0,tz)/(MOST.trunkSide*k)+.15*fore+.03)
      const neck=load('Neck',this.below.Neck),face=R('Head',[0,0,1]),ahead_=R('Spine2',[0,0,1]),aside=dot(face,R('Spine2',[1,0,0]))*-o,yaw=Math.max(0,Math.atan2(aside,Math.max(.2,dot(face,ahead_))));give(s,'NeckSide',Math.max(0,-dot(neck,X))/(MOST.neck*k)+.45*Math.min(1,yaw/.9))
    }
    // A closing hand works the forearm, and the face turns with the neck muscle of the other side.
    for(const s of ['Left','Right'])this.grip[s]=this.fist(P,s)
    // Force builds in about 40 ms and fades in about 80.
    for(let i=0;i<want.length;i++){const v=Math.min(1,want[i])||0,d=v-this.work[i];this.work[i]+=d*(1-Math.exp(-dt/(d>0?.04:.08)))}
    return this.work
  }
  fist(P,s){
    const bend=f=>{const [a,b,c]=[1,2,3].map(k=>P(this.at[`${s}Hand${f}${k}`]));return Math.acos(Math.min(1,Math.max(-1,dot(unit(sub(b,a)),unit(sub(c,b))))))*180/Math.PI}
    const v=Math.min(1,Math.max(0,((bend('Middle')+bend('Ring'))/2-38)/45));return v*v*(3-2*v)
  }
  vec(n){return this.about.pivot[this.at[n]]}
  reset(){for(const p of this.parts){p.was=null;p.v=null;p.acc=[0,0,0]}this.stood=null;this.sits=0;this.work.fill(0)}
}
/// Most of a muscle's change of shape happens in the first third of its effort (P, Hodges 2003).
export const bulge=a=>1-Math.exp(-4.5*a)
