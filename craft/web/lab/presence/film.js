// Gestures out of a film. The motion study turns the film of somebody talking into a clip of the whole body; here it is cut where the hands come to rest, so that
// every single movement, both arms with chest and head, can be laid on the stressed word of any line. Nothing is named by hand: a filmed movement stands for
// whatever written gesture (SAID in arms.js) it ends most like. Where a sentence has its stresses as far apart as the film has its movements, the next one of the film
// follows, as people gesture in phrases too. As long as there is no film, the written ones do it alone.

import {ANGLES,ARM,SIDES,clamp,mix} from './rig.js'

const AGAIN=70 // seconds before the same movement may come back
const RATE=60,DEG=180/Math.PI,H=ARM.length
const SPINE=['Hips','Spine','Spine1','Spine2'],LIMB=['Shoulder','Arm','ForeArm','Hand']
const NEAR=[1,1,.55,.9,.5,.35] // what counts when two arm poses are compared: forward, out, turn, elbow, palm, wrist
const yaw=q=>2*Math.atan2(q.y,q.w)
// How much a hand points: the index finger straight and the other three bent. 1 in one that does, a third or less in an open one.
const points=(f,o=0)=>{const bent=k=>Math.max(0,f[o+4*k]+f[o+4*k+1]+f[o+4*k+2]);return Math.min(1,Math.max(0,((bent(2)+bent(3)+bent(4))/3-bent(1))/90))}

// Many numbers a sample, each smoothed in time. s: samples, as the width of a bell.
function smooth(track,width,from,to,s){
  const n=track.length/width,r=Math.ceil(2.5*s),k=Array.from({length:r+1},(_,i)=>Math.exp(-i*i/(2*s*s))),out=track.slice()
  for(let i=0;i<n;i++)for(let c=from;c<to;c++){let v=0,w=0;for(let j=-r;j<=r;j++){const q=Math.min(n-1,Math.max(0,i+j)),m=k[Math.abs(j)];v+=m*track[q*width+c];w+=m}out[i*width+c]=v/w}
  track.set(out)
}

export class Reel{
  // clips: [{sampler, long}] as the motion study plays them. said: the written gestures.
  constructor(rig,clips,said){
    this.rig=rig;this.cuts=[];this.tracks=[];this.seen=new Map()
    for(const c of clips)this.read(c,said)
  }

  // The whole clip as arm angles, chest and head, in the terms of rig.js.
  read({sampler,long},said){
    const {rig}=this,{T}=rig,n=Math.floor(long*RATE)+1,V=()=>new T.Vector3(),Q=()=>new T.Quaternion(),E=new T.Euler(),up=new T.Vector3(0,1,0)
    const arm=[0,1].map(()=>new Float32Array(n*ANGLES)),body=new Float32Array(n*6),hand=[0,1].map(()=>new Float32Array(n*3)),high=[0,1].map(()=>new Float32Array(n))
    const names=[...SPINE,'Neck','Head',...SIDES.flatMap(S=>LIMB.map(l=>S+l))],q=Object.fromEntries(names.map(k=>[k,Q()])),p=Object.fromEntries(names.map(k=>[k,V()])),parent={Spine:'Hips',Spine1:'Spine',Spine2:'Spine1',Neck:'Spine2',Head:'Neck'}
    for(const S of SIDES)LIMB.forEach((l,i)=>{parent[S+l]=i?S+LIMB[i-1]:'Spine2'})
    const base=Q(),facing=Q(),turn=Q(),local=Q(),pole=V(),a=V(),g=new Float32Array(ANGLES),b=[[],[],[]]
    for(let k=0;k<n;k++){
      const t=k/RATE
      for(const name of names){
        if(!sampler.bone(name,t,local))local.identity()
        const u=parent[name]
        if(u){q[name].copy(q[u]).multiply(local);p[name].copy(rig.at[name]).sub(rig.at[u]).applyQuaternion(q[u]).add(p[u])}else{q[name].copy(local);p[name].copy(rig.at[name])}
      }
      const chest=q.Spine2;facing.setFromAxisAngle(up,yaw(q.Hips));base.setFromAxisAngle(up,yaw(chest)).slerp(chest,.35)
      const angles=(turn,o)=>{E.setFromQuaternion(turn,'YXZ');body[6*k+o]=E.y*DEG;body[6*k+o+1]=E.x*DEG;body[6*k+o+2]=E.z*DEG}
      facing.invert();angles(turn.copy(facing).multiply(chest),0);angles(turn.copy(facing).multiply(q.Head),3)
      SIDES.forEach((S,i)=>{
        const s=i?-1:1,shoulder=p[S+'Arm'],F=rig.arms[i].fingers
        rig.reach(i,shoulder,p[S+'Hand'],turn.copy(q[S+'Hand']).multiply(local.copy(rig.arms[i].rest.hand).invert()),pole.copy(p[S+'ForeArm']).sub(shoulder),base,g,true)
        if(sampler.bone(S+'Shoulder',t,local)){E.setFromQuaternion(local,'XYZ');g[7]=s*E.z*DEG;g[8]=-s*E.y*DEG}else g[7]=g[8]=0
        F.forEach((f,j)=>{ // each joint as a turn about its own axis
          const o=H+4*j,about=(axis,w=local)=>2*Math.atan2(w.x*axis.x+w.y*axis.y+w.z*axis.z,w.w)*DEG,get=J=>{if(!sampler.bone(J,t,local))local.identity();if(local.w<0)local.set(-local.x,-local.y,-local.z,-local.w)}
          get(f.J[0])
          if(f.across){const x=about(f.across),y=about(f.close),c=f.across.dot(f.close),d=Math.max(.2,1-c*c);g[o]=(x-c*y)/d;g[o+1]=(y-c*x)/d;get(f.J[1]);g[o+2]=about(f.axes[1]);get(f.J[2]);g[o+3]=about(f.axes[2])}
          else{g[o]=about(f.axes[0]);g[o+3]=about(f.spread);get(f.J[1]);g[o+1]=about(f.axes[1]);get(f.J[2]);g[o+2]=about(f.axes[2])}
        })
        if(k)for(const c of [1,2]){const was=arm[i][(k-1)*ANGLES+c];while(g[c]-was>180)g[c]-=360;while(was-g[c]>180)g[c]+=360}
        arm[i].set(g,k*ANGLES)
        a.copy(p[S+'Hand']).sub(p.Spine2).applyQuaternion(turn.copy(chest).invert());hand[i].set([a.x,a.y,a.z],3*k)
        high[i][k]=(shoulder.y-p[S+'Hand'].y)/(rig.arms[i].upper+rig.arms[i].fore) // 1: hanging straight down
      })
    }
    // A film trembles a little; nobody's arm does so above some six times a second, and fingers are seen worst of all.
    for(const i of [0,1]){smooth(arm[i],ANGLES,0,H,1.6);smooth(arm[i],ANGLES,H,ANGLES,4);smooth(hand[i],3,0,3,1.6)}
    smooth(body,6,0,6,1.6)
    // Fingers a film does not show stay as they are written.
    const seen=[0,1].map(i=>{let v=0;for(let k=0;k<n;k+=6)for(let c=H+4;c<ANGLES;c+=4)v=Math.max(v,Math.abs(arm[i][k*ANGLES+c]));return v>8})
    const track={n,arm,body,seen};this.tracks.push(track)

    // ---- cut: a movement goes from where the quicker hand sets off to where it has arrived, and rests until the next one sets off
    const speed=[0,1].map(i=>{const v=new Float32Array(n);for(let k=1;k<n-1;k++)v[k]=Math.hypot(...[0,1,2].map(c=>hand[i][3*(k+1)+c]-hand[i][3*(k-1)+c]))*RATE/2;smooth(v,1,0,1,2.5);return v}),S=speed[0].map((v,k)=>Math.max(v,speed[1][k]))
    const tops=[];for(let k=1;k<n-1;k++)if(S[k]>.28&&S[k]>=S[k-1]&&S[k]>S[k+1]){
      const was=tops.at(-1);if(was!=null){let low=was;for(let j=was;j<k;j++)if(S[j]<S[low])low=j;if(S[low]>.55*Math.min(S[was],S[k])){if(S[k]>S[was])tops[tops.length-1]=k;continue}}
      tops.push(k)
    }
    const lowest=(a,b)=>{let m=a;for(let k=a;k<=b;k++)if(S[k]<S[m])m=k;return m},cuts=tops.map((top,i)=>{
      let a=lowest(i?tops[i-1]:0,top),b=lowest(top,tops[i+1]??n-1)
      let from=top,hit=top;while(from>a&&S[from]>.12*S[top])from--;while(hit<b&&S[hit]>.22*S[top])hit++
      return {from,top,hit,quick:S[top]}
    })
    cuts.forEach((c,i)=>{
      c.rest=(cuts[i+1]?.from??n-1)-c.hit;c.T=(c.hit-c.from)/RATE
      const up=[0,1].map(j=>arm[j][c.hit*ANGLES+3]>42&&high[j][c.hit]<.86),far=[0,1].map(j=>{let s=0;for(let k=c.from;k<c.hit;k++)s+=speed[j][k]/RATE;return s})
      if(!up.some(Boolean)||c.T<.16||c.T>1.5||c.quick>3.2)return
      const lead=up[0]&&up[1]?+(far[1]>far[0]):up[0]?0:1;if(far[lead]<.07)return
      // Which written gestures it ends most like.
      const at=c.hit*ANGLES,like=Object.entries(said).map(([name,m])=>[name,Math.sqrt(NEAR.reduce((s,w,j)=>s+w*Math.min(60,Math.abs(arm[lead][at+j]-(m.a[ARM[j]]??0)))**2,seen[lead]?(60*(points(arm[lead],at+H)-points(m.f)))**2:0)/5.3)]).sort((a,b)=>a[1]-b[1])
      const cut={...c,track,up,lead,both:up[0]&&up[1],like,names:like.filter(l=>l[1]<Math.max(16,1.15*like[0][1])).map(l=>l[0]).slice(0,3),next:null,gap:0},was=this.cuts.at(-1)
      if(was?.track===track&&cuts[i-1].hit===was.hit&&was.hit+was.rest===cut.from&&was.lead===lead&&was.rest<.9*RATE)was.next=cut,was.gap=(cut.hit-was.hit)/RATE // the film goes on with it, and the same hand
      this.cuts.push(cut)
    })
  }

  // A filmed movement that can stand for this written one and has not been seen for a while, or null. taken: those the same line has already.
  pick(name,t,random,taken){
    const free=this.cuts.filter(c=>c.names.includes(name)&&this.fresh(c,t,taken));if(!free.length)return null
    const c=free[Math.floor(random()*free.length)];taken?.add(c);return c
  }
  fresh(c,t,taken){return !taken?.has(c)&&t-(this.seen.get(c)??-1e9)>AGAIN}
  has(name,t,taken){return this.cuts.some(c=>c.names.includes(name)&&this.fresh(c,t,taken))}
  // The movement that followed this one in the film, if there are about as many seconds for it as there were; or null.
  after(cut,gap,t,taken){const c=cut?.next;return c&&this.fresh(c,t,taken)&&gap>.68*cut.gap&&gap<2.1*cut.gap+.15?c:null}
  // For the word at `hit`, with stresses before it: [movement, stress] after which the film goes on with one that suits the word. wants: {name: weight}
  before(stresses,hit,wants,t,random,taken){
    const list=[];for(const c of this.cuts)if(c.next&&this.fresh(c,t,taken))for(const s of stresses)if(this.after(c,hit-s.t,t,taken))list.push([c,s,Math.max(...c.next.names.map(n=>wants[n]??0))])
    let u=random()*list.reduce((s,l)=>s+l[2],0);for(const l of list){u-=l[2];if(u<=0)return l}return null
  }

  // Arm i of a cut, `at` samples into its film, into g. flip: seen in a mirror, which only swaps the arms, as angles mean the same on both.
  arm(cut,i,flip,at,g){
    const {track}=cut,j=flip?1-i:i,k=clamp(at,0,track.n-1.001),a=Math.floor(k),u=k-a,A=track.arm[j]
    for(let c=0;c<ANGLES;c++)g[c]=mix(A[a*ANGLES+c],A[(a+1)*ANGLES+c],u)
    return track.seen[j]
  }
  // How chest and head have moved since sample `from`, degrees: chest yaw, pitch, roll, head yaw, pitch, roll.
  body(cut,flip,from,at,out){
    const {track}=cut,k=clamp(at,0,track.n-1.001),a=Math.floor(k),u=k-a,B=track.body
    for(let c=0;c<6;c++)out[c]=(mix(B[6*a+c],B[6*(a+1)+c],u)-B[6*from+c])*(flip&&c%3!==1?-1:1)
    return out
  }
}
