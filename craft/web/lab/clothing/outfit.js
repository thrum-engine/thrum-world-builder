// A dressed character: the tables the tailor wrote (thrum_pipeline/sculpt/joint/clothing/pack.py), the solver, and the rules of one frame.
// It knows nothing of three.js or the page, so a worker and a Node test run exactly this.

import {Clear} from './clear.js'
import {hemsOf,openingsOf,threadsOf} from './measure.js'
import {Solver,unpack} from './solver.js'

const TABLES=['skinRest','skinBone','skinWeight','skinRing','skinFace','skinMask','skinSoft','skinArea','skinBroad','patch','tri','taut','fold','far','touch','touchRing','layer','clothRing','rim','light','weigh','heft','grip','tag','clothBone','clothWeight','clothDeep','ownAt','pin','web']
const STEP=.0014 // seconds in a small step, twelve to a frame. Cloth resists only as much as m/h2 allows: with long steps it is rubber and never folds
const LONGEST=.0022 // and at most: with longer ones a tight band flutters itself apart. What the steps of a frame cannot cover, the cloth rides along with the body
const FASTEST=5  // metres a second at which cloth follows by itself. Beyond that it rides too
// Where the hips or the end of a limb get further than this at once (metres, and metres a second for the time gone by), nobody moved: the body was
// put into another pose, and the clothes are put on afresh. Else a hand would sweep through the hem.
const JUMP={hips:[.35,3],limb:[.12,9]}
const STIFF=.62  // a hem keeps at least this share of its distance to the cloth 45 mm further in
const DRAWN=1.22  // times its cut length a thread may be in the picture
// A top with a waist can ride up over the bust, when arms are raised for instance, and would stay there until somebody pulls it down. So it gets heavier below the
// chest while its hem is too high, and only then: from so many metres, up to so many times its weight at so many. A hem that only bounces is left alone: what
// counts is the lowest it was for as long as this, in seconds.
const TUG={from:.012,full:.045,most:8,after:.6}
const LOST=.8 // seconds an arm may be out of its sleeve, or a leg out of its shorts, before the clothes are put on afresh. It does not happen in any film they were tried in
const COARSE=.17,FINE=.065 // how far apart the air is sampled: for a breeze, and for a dryer's narrow jet

export class Outfit{
  static async open(wasm,head,buffer){return new Outfit(await Solver.load(wasm),head,unpack(head,buffer))}

  constructor(solver,head,arrays){
    Object.assign(this,{solver,head,arrays,n:head.points,ns:head.skin,on:head.garments.map(()=>true),held:null,time:0})
    const s=solver
    s.make('joints',16*head.joints);s.make('joints0',16*head.joints)
    this.clear=new Clear(arrays,head.arms);this.J=new Float32Array(16*head.joints)
    for(const k of TABLES)if(arrays[k]?.length)s.make(k,arrays[k])
    for(const k of ['at','speed','faces','ownFaces'])s.make(k,this.n)
    s.make('wet',this.n);s.make('pressed',this.n)
    for(const k of ['skinAt','skinFaces','skinMoved'])s.make(k,this.ns)
    const hems=hemsOf(head,arrays),struts=new Uint32Array(4*hems.length),least=new Float32Array(struts.buffer)
    hems.forEach((h,k)=>{struts[4*k]=h.i;struts[4*k+1]=h.j;least[4*k+2]=STIFF*h.l})
    s.make('strut',struts)
    this.legs=arrays.web?.length?head.legs:[];if(this.legs.length)s.make('legs',this.legs.length)
    s.make('skinLoad',this.ns);s.make('veil',this.ns)
    s.make('limb',head.limbs.length)
    this.hips=16*Math.max(0,head.bones.indexOf('Hips'))
    this.dry=arrays.light.slice()
    this.openings=openingsOf(head,arrays);this.lost=0;this.looked=0
    const own=arrays.ownAt,m=head.measures,pinned=new Set();for(let r=0;r<(arrays.pin?.length??0);r+=8)pinned.add(arrays.pin[r])
    this.tops=head.garments.flatMap(({points:[a,b]})=>{
      const hem=[],below=[];let high=0
      for(let i=a;i<b;i++){const y=own[4*i+1];high=Math.max(high,y);if(y<m.chest_y-.04)below.push(i);if(arrays.clothDeep[i]<1e-6&&y<m.waist_y&&Math.abs(own[4*i])<.3)hem.push(i)}
      return high>m.armpit_y&&hem.length&&!hem.some(i=>pinned.has(i))?[{hem,below,tug:0,ride:0,least:9,since:0}]:[]
    })
  }

  // From here on `joints` are the body's as drawn, and `J` those the clothes meet, with the arms clear of the trunk.
  pose(joints,dt){
    const s=this.solver,J=this.clear.turn(joints,this.J,dt)
    s.joints.set(J);s.joints0.set(joints)
    return J
  }

  // Put everything on, at rest. It is put on in the pose it was sewn in, and the body then goes over into this one, before anybody sees it.
  // Put on in any other pose, the shoulders would pull at the whole shirt at once and throw its hem up.
  start(joints){
    const {solver:s,arrays:a}=this,sewn=this.sewn(joints),J=this.pose(sewn),flesh=s.skinMoved.slice()
    s.skinMoved.fill(0)
    s.ownAt.set(a.ownAt);s.touch.set(a.touch);s.taut?.set(new Uint32Array(a.taut.buffer,a.taut.byteOffset,a.taut.length))
    if(a.layer?.length)s.layer.set(a.layer)
    this.pins()
    s.dress()
    s.rest()
    this.limbs(J)
    s.ready()
    s.dents('near').set(a.near);s.dents('wide').set(a.wide)
    s.pose(true)
    const drag=s.get('drag'),way=this.furthest(sewn,joints),frames=way>.02?Math.min(45,Math.ceil(way/.022)):0,at=new Float32Array(joints.length)
    s.set({calm:1,pace:12,walk:3,drag:12,meetX:0,meetZ:0,pushX:0,pushZ:0,seat:0})
    for(let f=1;f<=frames+10;f++){
      const u=Math.min(1,f/Math.max(1,frames)),e=u*u*(3-2*u)
      if(f<=frames){for(let i=0;i<at.length;i++)at[i]=sewn[i]+(joints[i]-sewn[i])*e;this.limbs(this.pose(at,1/60));s.pose()}
      if(f===frames+1){s.skinMoved.set(flesh);s.pose()} // soft skin may stand elsewhere than where the clothes were sewn
      s.frame(1/60)
    }
    s.rest()
    s.set({drag})
    s.hide(9)
    s.undress()
    this.was=joints.slice()
  }

  // The pose the clothes were sewn in, with the hips where they are now.
  sewn(joints){
    const P=this.arrays.pose,h=this.hips
    if(!P)return joints
    const H=joints.subarray(h,h+16),Q=P.subarray(h,h+16),turn=new Float32Array(12),out=new Float32Array(P.length) // H times the inverse of Q
    for(let r=0;r<3;r++){
      for(let c=0;c<3;c++)turn[3*c+r]=H[r]*Q[c]+H[4+r]*Q[4+c]+H[8+r]*Q[8+c]
      turn[9+r]=H[12+r]-(turn[r]*Q[12]+turn[3+r]*Q[13]+turn[6+r]*Q[14])
    }
    for(let j=0;j<P.length;j+=16)for(let c=0;c<4;c++)for(let r=0;r<4;r++)out[j+4*c+r]=r===3?+(c===3):turn[r]*P[j+4*c]+turn[3+r]*P[j+4*c+1]+turn[6+r]*P[j+4*c+2]+(c===3?turn[9+r]:0)
    return out
  }
  // How far the end of any limb is from here to there.
  furthest(A,B){
    let most=0
    for(const {joint,b:[x,y,z]} of this.head.limbs){const m=16*joint;most=Math.max(most,Math.hypot(...[0,1,2].map(i=>(B[m+i]-A[m+i])*x+(B[m+4+i]-A[m+4+i])*y+(B[m+8+i]-A[m+8+i])*z+B[m+12+i]-A[m+12+i])))}
    return most
  }

  // A garment that is off stays where it was and touches nothing.
  wear(k,on){this.on[k]=on;this.pins()}
  pins(){
    const {solver:s,head,arrays:a}=this,off=i=>head.garments.some((g,k)=>!this.on[k]&&i>=g.points[0]&&i<g.points[1])
    const light=s.light
    for(let i=0;i<this.n;i++)light[i]=off(i)?0:this.dry[i]
    if(a.layer?.length){const l=s.layer,gap=new Float32Array(l.buffer,l.byteOffset,l.length),had=new Float32Array(a.layer.buffer,a.layer.byteOffset,a.layer.length);for(let i=0;i<l.length;i+=4)gap[i+2]=off(l[i])||off(l[i+1])?-9:had[i+2]}
  }

  limbs(J){
    const L=this.solver.limb,put=(L,o,m,p,r)=>{for(let i=0;i<3;i++)L[o+i]=J[m+i]*p[0]+J[m+4+i]*p[1]+J[m+8+i]*p[2]+J[m+12+i];L[o+3]=r}
    this.head.limbs.forEach((l,k)=>{
      const m=16*l.joint
      for(const [o,p,r] of [[8*k,l.a,l.ra],[8*k+4,l.b,l.rb]])put(L,o,m,p,r)
    })
    const G=this.legs.length&&this.solver.legs
    this.legs.forEach((l,k)=>{put(G,8*k,16*l.joint,l.a,l.ra);put(G,8*k+4,16*l.joint,l.b,l.rb)})
  }

  // The wind over the whole outfit, on a coarse box: at(point, out) as the stage gives it. Null is calm.
  air(at,fine){
    const s=this.solver
    if(!at){s.set({calm:1});return}
    const x=s.at,lo=[1e9,1e9,1e9],hi=[-1e9,-1e9,-1e9],gap=fine?FINE:COARSE
    for(let i=0;i<4*this.n;i+=20)for(let k=0;k<3;k++){const v=x[i+k];if(v<lo[k])lo[k]=v;if(v>hi[k])hi[k]=v}
    const N=lo.map((v,k)=>Math.max(2,Math.ceil((hi[k]-v+.04)/gap)+1)),p={x:0,y:0,z:0},out=this.gust??={x:0,y:0,z:0,set(a,b,c){this.x=a;this.y=b;this.z=c;return this}},cells=N[0]*N[1]*N[2]
    if((this.cells??0)<cells){s.make('air',cells);this.cells=cells}
    const A=s.air
    let o=0
    for(let k=0;k<N[2];k++)for(let j=0;j<N[1];j++)for(let i=0;i<N[0];i++,o+=4){p.x=lo[0]-.02+i*gap;p.y=lo[1]-.02+j*gap;p.z=lo[2]-.02+k*gap;at(p,out);A[o]=out.x;A[o+1]=out.y;A[o+2]=out.z}
    s.set({calm:0,airX:lo[0]-.02,airY:lo[1]-.02,airZ:lo[2]-.02,airGap:gap,airNx:N[0],airNy:N[1],airNz:N[2]})
  }

  // A finger takes hold of the cloth around a point in the world. Null lets go.
  grab(point,to){
    const s=this.solver
    if(!point){if(this.held){s.make('grab',0);this.held=null}return}
    if(!this.held){
      const x=s.at,near=[]
      for(let i=0;i<this.n;i++){const d=Math.hypot(x[4*i]-point[0],x[4*i+1]-point[1],x[4*i+2]-point[2]);if(d<.022&&s.light[i])near.push([d,i])}
      near.sort((a,b)=>a[0]-b[0])
      const top=this.head.garments.findIndex(g=>near.length&&near[0][1]>=g.points[0]&&near[0][1]<g.points[1]),g=this.head.garments[top],own=near.filter(([,i])=>g&&i>=g.points[0]&&i<g.points[1]).slice(0,7)
      if(!own.length)return
      s.make('grab',new Float32Array(own.flatMap(([,i])=>[x[4*i]-point[0],x[4*i+1]-point[1],x[4*i+2]-point[2],i])))
      s.set({grabX:point[0],grabY:point[1],grabZ:point[2]})
      s.raw.take_hold()
      this.held=point
    }
    const pull=[0,1,2].map(k=>to[k]-this.held[k]),l=Math.hypot(...pull),k=Math.min(1,.28/Math.max(l,1e-6))
    s.set({grabX:this.held[0]+pull[0]*k,grabY:this.held[1]+pull[1]*k,grabZ:this.held[2]+pull[2]*k})
  }

  jumped(J,dt){
    const w=this.was,h=this.hips+12
    return !w||Math.hypot(J[h]-w[h],J[h+1]-w[h+1],J[h+2]-w[h+2])>JUMP.hips[0]+JUMP.hips[1]*dt||this.furthest(w,J)>JUMP.limb[0]+JUMP.limb[1]*dt
  }

  // The hand that pulls a shirt down again. `up`: how upright its wearer is.
  settle(dt,up){
    const {ownAt:x,weigh}=this.solver,{ownAt:own,weigh:usual}=this.arrays
    for(const t of this.tops){
      let ride=0;for(const i of t.hem)ride+=x[4*i+1]-own[4*i+1]
      t.least=Math.min(t.least,ride/t.hem.length)
      if((t.since+=dt)>=TUG.after/2){t.ride=Math.min(t.least,t.last??9);t.last=t.least;t.least=9;t.since=0}
      const to=TUG.most*Math.min(1,Math.max(0,(t.ride-TUG.from)/(TUG.full-TUG.from)))*Math.max(0,up),tug=t.tug+(to-t.tug)*Math.min(1,dt/.15)
      if(Math.abs(tug-t.tug)<1e-3&&tug<.01)continue
      t.tug=tug
      for(const i of t.below)weigh[i]=usual[i]*(1+tug)
    }
  }

  // One frame. `joints`: 16 numbers a bone, resting space to world. `moved`: what the flesh does to each skin point (see SKIN_MOVED). `wet`: 0 to 1 a cloth point.
  // `meet`: the air that comes towards somebody who walks on the spot, metres a second along x and z. `push`: how much faster that gets, metres a second squared.
  // `seat`: the block she sits on, as stage.motion.seat has it.
  step(dt,joints,{wind=null,fine=false,grab=null,wet=null,moved=null,most=14,meet=null,push=null,seat=null}={}){
    const s=this.solver
    if(this.jumped(joints,dt))this.start(joints)
    this.was.set(joints)
    this.limbs(this.pose(joints,dt))
    if(moved)s.skinMoved.set(moved)
    if(wet)s.wet.set(wet)
    const pace=Math.min(most,Math.max(4,Math.round(dt/STEP))),left=Math.min(dt,pace*LONGEST)
    s.pose()
    const ride=1-left*Math.min(1/dt,FASTEST/Math.max(s.raw.reach(),1e-6))
    if(ride>.02)s.raw.carry(ride,left)
    this.air(wind,fine)
    this.grab(grab?.from,grab?.to)
    s.set({pace,walk:3,meetX:meet?.[0]??0,meetZ:meet?.[1]??0,pushX:push?.[0]??0,pushZ:push?.[1]??0,seat:seat?.high??0,...seat&&{seatFront:seat.front,seatX:seat.x,seatWide:seat.wide,seatDeep:seat.deep,seatYaw:seat.yaw??0}})
    s.frame(ride>.02?left:dt)
    s.hide(dt)
    s.undress()
    this.settle(dt,joints[this.hips+5])
    this.time+=dt
    if((this.looked+=dt)>.2){this.lost=this.openings.round(s.at,s.joints,this.on).length?this.lost+this.looked:0;this.looked=0;if(this.lost>LOST){this.start(joints);this.lost=0}}
  }
}

// The other half, for whoever draws: takes cloth in the body's resting space and puts it on the body as it stands now.
export class Dresser{
  // fine: it can also say how the cloth is squeezed as it lies there.
  static async open(wasm,head,arrays,fine=false){
    const s=await Solver.load(wasm),d=new Dresser()
    s.make('joints',16*head.joints)
    for(const k of ['clothBone','clothWeight','ownAt'])s.make(k,arrays[k])
    for(const k of ['at','faces','ownFaces'])s.make(k,head.points)
    const threads=threadsOf(arrays),far=new Uint32Array(4*threads.length),most=new Float32Array(far.buffer)
    threads.forEach(([i,j,l],k)=>{far[4*k]=i;far[4*k+1]=j;most[4*k+2]=DRAWN*l;most[4*k+3]=(DRAWN*l)**2})
    s.make('far',far)
    s.make('clothRing',arrays.clothRing);s.make('rim',arrays.rim)
    if(fine){s.make('tri',arrays.tri);s.make('crease',head.points).fill(0)}
    d.whole=fine
    d.solver=s
    return d
  }
  // How cloth is squeezed is told by its folds, so for that they stay as they are.
  dress(joints){const s=this.solver;s.joints.set(joints);s.dress();if(!this.whole)s.raw.unfold?.();s.raw.relax?.()}
}
