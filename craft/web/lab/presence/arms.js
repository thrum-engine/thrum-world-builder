// What her arms and hands do: hang loosely, take hold of each other, rest on a hip, and move along with a thought.
//
// Every pose is a list of angles (rig.js). A pose that touches something is worked out afresh in every frame from where that something is now, so a
// hand on a breathing, shifting hip stays on it. Going from one pose to another is one stroke, the shoulder a little ahead of the fingers.

import {FINGERS,ANGLES,ARM,armOf,clamp,ease} from './rig.js'
import {Deck,Follow,FollowTurn,Stroke,bell,wait} from './motion.js'

// Fingers, degrees. Thumb: across the palm, towards the index, two joints. Others: three joints and the spread. Never even, never straight.
const LOOSE=[5,24,9,12, 20,28,12,1, 26,35,16,0, 31,38,18,-1, 34,34,18,-4],GRIP=[36,-6,16,14, 34,44,20,3, 39,50,24,0, 42,50,24,-2, 40,44,22,-5],
  CLASP=[34,8,18,16, 30,40,18,3, 34,46,20,0, 38,48,20,-2, 40,46,20,-5],OPEN=[8,-12,8,14, 7,15,8,5, 20,26,12,0, 25,31,14,-1, 17,25,12,-8],FLAT=[10,-6,8,10, 7,10,6,4, 16,19,9,0, 20,23,11,-1, 13,18,9,-7],POINT=[30,10,24,26, 6,12,6,2, 46,62,30,0, 54,66,32,-2, 56,60,30,-5],
  WIDE=[0,-22,4,4, 3,9,5,8, 10,16,7,1, 14,19,8,-3, 7,14,7,-13]

// Movements that go with speech, one arm, seen from the chest. `both`: how readily the other hand joins in, and `other`: with what, if not the same. In the film of Ciara
// talking both hands are up most of the time, one leading and the other lower.
export const SAID={
  open:{a:{flex:20,out:15,turn:-15,elbow:82,palm:-54,wrist:-10,side:-3},f:OPEN,both:.6},
  offer:{a:{flex:30,out:10,turn:-6,elbow:63,palm:-62,wrist:-14,side:-1},f:OPEN,both:.5},
  wide:{a:{flex:16,out:27,turn:-26,elbow:66,palm:-52,wrist:-16,side:-4},f:WIDE,both:.75},
  size:{a:{flex:23,out:16,turn:4,elbow:86,palm:-6,wrist:-8,side:2},f:OPEN,both:.95},
  beat:{a:{flex:17,out:11,turn:12,elbow:80,palm:-14,wrist:4,side:3},f:LOOSE,both:.3},
  self:{a:{flex:27,out:16,turn:58,elbow:112,palm:4,wrist:16,side:0},f:FLAT,both:.15,other:'beat'},
  stop:{a:{flex:35,out:14,turn:6,elbow:84,palm:66,wrist:-44,side:0},f:FLAT,both:.5},
  away:{a:{flex:25,out:30,turn:-24,elbow:56,palm:24,wrist:-20,side:-6},f:OPEN,both:.25,other:'beat'},
  count:{a:{flex:28,out:12,turn:10,elbow:98,palm:-22,wrist:-4,side:2},f:POINT,both:.45,other:'beat'},
  draw:{a:{flex:20,out:12,turn:26,elbow:92,palm:-44,wrist:14,side:0},f:LOOSE,both:.4}
}
const HANGS=/^(hang|lent)$/,UP=/^(free|film)$/,SECOND=/^(holds|elbow|behindholds)$/ // the second hand follows what the first one does
const DOES={hang:['hang','hang'],together:['held','holds'],front:['held','holds'],hip:['hip','hang'],elbow:['elbow','lent'],thigh:['thigh','hang'],behind:['behind','behindholds'],thighs:['thigh','thigh']}
const ARCS=[[0,0],[16,6],[0,16],[30,12],[12,28],[-14,22],[46,20],[24,42],[-24,38]] // degrees forward and out in the middle of a stroke
const CARRY=10 // degrees a forearm may stand further out than the upper arm: 11 to 16 is usual when an arm hangs stretched
const PRESS=9 // mm an arm may press into the flesh it lies against
export const BEAT=.22 // seconds from the start of a small stroke to its lowest point
const HALF=[10,10,12,38,-8] // a half-raised arm, which smaller gestures stay nearer to
const SWIVEL=[0,14,-14,28,-28,42,-42,58,-58] // degrees an elbow can be moved about the line from shoulder to hand
// Clasped low in front: how straight the arms are, 1 is stretched, and how many centimetres the hands keep off her, the lowest and closest first.
const LOW=[[.955,0],[.935,0],[.915,0],[.895,0],[.915,1.5],[.875,0],[.895,1.5],[.855,0],[.875,2.5],[.855,2.5],[.855,4],[.83,4],[.83,6]]
const ROW=.025,ROWS=26,COL=.04,COLS=10,TOP=.12 // the relief of her front, in metres: rows down from TOP below the shoulders, columns from her right to her left
// Shoulder, elbow, hand, fingers: how long each takes against the whole.
const PACE=k=>k<3?.94:k===3?1:k<7?1.14:k<9?.8:1.22+.03*(k%4)

export class Arms{
  constructor(rig,random,{marks,habit=random,room=.12}){
    const {T}=rig,V=()=>new T.Vector3(),Q=()=>new T.Quaternion()
    Object.assign(this,{rig,random,marks,time:0,deck:new Deck(random),kind:'hang',room:room*57.3})
    this.own={out:7.5+3*habit(),turn:9+8*habit(),elbow:18+7*habit(),palm:3+11*habit(),flex:2+4*habit(),right:habit()<.88,size:.85+.4*habit()}
    this.arm=[0,1].map(i=>({i,f:new Follow(ANGLES),turn:new FollowTurn(T),aimed:Q(),upper:Q(),goal:new Float32Array(ANGLES),now:null,do:'hang',free:new Float32Array(ANGLES),vary:new Follow(ANGLES),to:new Float32Array(ANGLES),came:'',beats:[],hanging:0,push:0,off:0,hide:0,bad:0,sunk:[-1,-1,-1,-1,-1],up:[0,0,0,0,0],raise:[0,0,0,0,0],next:1+3*random(),idle:4+8*random(),play:null,open:0,front:0,step:0,lift:0,rise:0,give:[0,0,1,1],carry:0,bow:0,bent:0,need:0,hang:1,swing:[0,0,0,0],was:null,v:V(),turns:{upper:Q(),fore:Q(),hand:Q()},shoulder:V(),elbow:V(),wrist:V(),tip:V(),knuckle:V(),palmOut:V(),miss:0,swivel:0,spin:0,lend:0,lending:0,end:new Float32Array(ANGLES),endTurn:Q(),finger:LOOSE.map(()=>3.2*bell(random))}))
    this.until=5+6*random()
    this.t={a:V(),b:V(),c:V(),d:V(),e:V(),n:V(),p:V(),q:Q(),r:Q(),x:V(),y:V(),g:new Float32Array(ANGLES)}
    this.reel=null;this.body=new Follow(6);this.still=new Float32Array(6) // what is filmed, and what chest and head do along with it
    this.cannot=new Map();this.high=false;this.ahead=0;this.long=.955;this.clear=0;this.off=0;this.rub=0
  }

  fingers(set,out,i,much=1){const own=this.arm[i].finger;for(let k=0;k<20;k++)out[ARM.length+k]=set[k]+own[k]*much}

  // ---- where a pose wants arm i, for this frame
  pose(i,kind,ctx,g){
    const {rig,marks:M,own,t:x,arm}=this,A=rig.arms[i],{s}=A,a=arm[i],o=1-i
    if(UP.test(kind)||HANGS.test(kind))a.miss=0
    if(kind==='free'){g.set(a.free);return}
    if(kind==='film'){this.filmed(i,this.reel.at,g);return}
    if(HANGS.test(kind)){ // a lent arm lies a little forward and inward, for the other hand to take hold of
      const l=kind==='lent'?a.lend:0
      g[0]=own.flex+1.16*l;g[1]=own.out;g[2]=own.turn+(l&&42);g[3]=own.elbow+1.12*l;g[4]=own.palm;g[5]=5;g[6]=-5;g[7]=-1.5;g[8]=3.4
      this.fingers(LOOSE,g,i);return
    }
    const {a:P,b:along,c:palm,d:pole,e:wrist,n,q}=x,at=(v,lift)=>{ctx.skin(v,P,n);return P.addScaledVector(n,lift)},thick=M.hands[i].palm
    const back=v=>v.applyQuaternion(ctx.facing) // written for somebody facing forward, turned with the hips
    const over=ctx.top?h=>M.gap(h):()=>[0,0,0],off=x.y // what a loose top adds between hand and skin
    // The middle of the palm goes to P, with the hand turned as `along` and `palm` say.
    const put=(set,lift,fore)=>{
      rig.grip(i,along.normalize(),palm.addScaledVector(along,-palm.dot(along)).normalize(),q)
      wrist.copy(P).addScaledVector(along,-.72*A.hand).addScaledVector(palm,-thick)
      if(a.swivel)pole.applyAxisAngle(x.y.copy(wrist).sub(ctx.shoulder[i]).normalize(),s*a.swivel/57.3)
      a.miss=rig.reach(i,ctx.shoulder[i],wrist,q,pole.normalize(),ctx.base,g);g[7]=lift;g[8]=fore
      this.fingers(set,g,i,.8)
    }
    if(kind==='hip'){at(M.hip[i],.010+a.lift);const o=over(.30);P.add(back(off.set(s*o[1],0,.3*o[0])));along.set(-.42*s,-.62,.62);palm.copy(n).negate();back(along);pole.set(.95*s,-.05,-.42);back(pole);put([-35,10,18,9, 13,23,9,8, 14,21,6,1, 13,15,4,-4, 7,19,6,-10],3,1);return}
    if(kind==='thigh'){at(M.thigh[i],.011+a.lift);along.set(-.10*s,-.97,.16);palm.copy(n).negate();back(along);pole.set(.75*s,-.3,-.75);back(pole);put([-22,1,-2,6, -2,8,3,6, -3,10,3,4, 0,12,3,-3, 5,13,4,-9],-1,4);return}
    if(kind==='held'||kind==='holds'){ // one hand in the other, low in front, or at the waist with the elbows bent
      const me=kind==='held'?i:o,m=rig.arms[me].s,L=(rig.arms[me].upper+rig.arms[me].fore),S=ctx.shoulder[me],{high}=this
      const F=ctx.skin(high?M.belly:M.low,x.p,n);if(high)F.add(back(off.set(0,0,over(.34)[0]+this.ahead+this.clear)))
      if(kind==='held'){
        // As low as both arms come with their elbows a little bent, and just off the clothes.
        if(high)P.copy(F).add(back(off.set(m*.012,0,.024))).setY(F.y-.035)
        else{
          const f=this.relief(ctx),low=(S,s,ahead)=>f.mid.y-S.y+Math.sqrt(Math.max(.01,(this.long*L)**2-(S.x-f.mid.x-f.side.x*s-f.out.x*ahead)**2-(S.z-f.mid.z-f.side.z*s-f.out.z*ahead)**2)) // how far below the shoulders a wrist there is
          let ahead=.16,y=.4;for(let k=0;k<4;k++){y=Math.min(low(S,m*.05,ahead+.01),low(ctx.shoulder[1-me],-m*.05,ahead+.05));ahead=this.stands(f,y-.01,y+.13,.07)+.008+this.ahead+this.clear}
          P.copy(f.mid).addScaledVector(f.out,ahead).addScaledVector(f.side,m*.012);P.y-=y+.055
        }
        high?along.set(-.80*m,-.24,.42):along.set(-.52*m,-.84,.02);palm.set(.10*m,high?.45:.06,-1);back(along);back(palm);pole.set(.8*m,-.25,-.55);back(pole);put(LOOSE,-.5,5)
      }else{
        const h=arm[o],up=x.x.copy(h.wrist).sub(h.knuckle).normalize(),dorsal=palm.copy(h.palmOut).negate() // out of the back of the held hand
        P.copy(h.wrist).addScaledVector(up,-.62*rig.arms[o].hand+this.rub).addScaledVector(dorsal,M.hands[o].back+.002)
        palm.copy(dorsal).negate();high?along.set(.80*m,-.30,.30):along.set(.74*m,-.62,-.02);back(along);pole.set(.85*s,-.2,-.5);back(pole);put(CLASP,-.5,5)
      }
      return
    }
    if(kind==='elbow'){ // the hand lies on the other forearm, below its elbow
      const h=arm[o],down=x.x.copy(h.wrist).sub(h.elbow).normalize();n.set(.66*s,.05,.54);back(n);n.addScaledVector(down,-n.dot(down)).normalize()
      const at=.134,[r0,r1]=M.thick[o];P.copy(h.elbow).addScaledVector(down,at).addScaledVector(n,r0+(r1-r0)*clamp((at/rig.arms[o].fore-.25)/.67)+.001);palm.copy(n).negate();along.set(-.90*s,.13,.08);back(along);pole.set(.75*s,-.41,.54);back(pole);put([34,0,20,20, 22,38,18,4, 26,42,20,0, 30,44,20,-3, 32,42,20,-7],1,7);return
    }
    if(kind==='behind'||kind==='behindholds'){
      const F=ctx.skin(M.back,x.p,n).add(back(off.set(0,0,-over(.20)[2]))),me=kind==='behind'
      P.copy(F);P.y-=me?.02:-.035;P.z-=me?.026:.052;P.x+=s*(me?.01:-.01);along.set(-.50*s,-.86,0);palm.set(0,-.08,me?-1:1);back(along);back(palm);pole.set(.95*s,-.1,-.2);back(pole);put(me?LOOSE:GRIP,-1,-7);return
    }
    if(kind==='chest'){at(M.chest[i],.012);along.set(-.80*s,.42,-.06);palm.copy(n).negate();back(along);pole.set(.55*s,-.8,-.25);back(pole);put(FLAT,0,6);return}
  }

  // The pose with everything small on top: how the limb happens to lie just now, and the shoulders on a breath.
  aim(i,ctx,g){
    const a=this.arm[i],v=a.vary.x,touching=!HANGS.test(a.do)&&!UP.test(a.do)
    this.pose(i,a.do,ctx,g)
    for(let k=0;k<ANGLES;k++)g[k]+=v[k]*(k<ARM.length?touching?0:1:touching?.55:1)
    g[7]+=ctx.breath?.lift??0;for(let f=0,o=ARM.length;f<5;f++,o+=4)if(a.up[f]){const u=a.up[f];if(f){g[o]-=.72*u;g[o+1]-=.4*u}else{g[o]-=.35*u;g[o+2]-=.6*u;g[o+3]-=.35*u}} // fingers that lie on the cloth
    // Fidgeting: the fingers close one after the other and let go again.
    if(a.play&&a.play.what==='fingers')for(let f=0;f<5;f++){const q=(this.time-a.play.t-.075*(f?4-f:1))/a.play.T,v=q>0&&q<1?a.play.size*Math.sin(Math.PI*q)**2*Math.sin(Math.PI*a.play.n*q)**2:0;for(let j=0;j<3;j++)g[ARM.length+4*f+j]+=v*(f?[.75,1,.5][j]:[.5,0,.6][j])}
  }

  // Where the angles g put arm i.
  lay(i,g,ctx,upper,carry=0){
    const a=this.arm[i],A=this.rig.arms[i]
    this.rig.armTurns(i,g,ctx.base,a.turns,upper,carry)
    a.shoulder.copy(ctx.shoulder[i]);a.elbow.set(0,-A.upper,0).applyQuaternion(a.turns.upper).add(a.shoulder);a.wrist.set(0,-A.fore,0).applyQuaternion(a.turns.fore).add(a.elbow)
    a.knuckle.set(0,-A.hand,0).applyQuaternion(a.turns.hand).add(a.wrist);a.tip.set(0,-1.75*A.hand,0).applyQuaternion(a.turns.hand).add(a.wrist)
    a.palmOut.set(-A.s,0,0).applyQuaternion(a.turns.hand)
  }
  // How far she stands out ahead of her shoulders, skin or whatever is worn over it as it hangs just now, in rows and columns: what clasped hands rest against, and forearms pass before.
  relief(ctx,anew=false){
    const {marks:M,t:{x,y}}=this,f=this.front??={at:-9,seen:-9,to:new Float32Array(ROWS*COLS),y:new Float32Array(ROWS*COLS),x:new Float32Array(ROWS*COLS),mid:this.t.x.clone(),out:this.t.x.clone(),side:this.t.x.clone()},t=this.time
    f.mid.copy(ctx.shoulder[0]).add(ctx.shoulder[1]).multiplyScalar(.5);f.out.set(0,0,1).applyQuaternion(ctx.facing);f.side.set(1,0,0).applyQuaternion(ctx.facing)
    if(anew||t-f.at>.3||t<f.at){
      f.at=t;f.to.fill(0)
      for(let k=0;k<ROWS;k++){
        const h=M.height(ctx.rest(x.copy(f.mid).setY(f.mid.y-TOP-ROW*(k+.5))).y),R=M.profile(Math.min(h,1.1),ctx.top&&!ctx.cloth&&h>.22),Y=M.Y(h) // where nobody knows the clothes, a top is taken to end at the hips
        for(let c=0;c<COLS;c++){const w=(c+.5-COLS/2)*COL,q=1-(w/R.wide)**2;if(q>0)f.to[k*COLS+c]=ctx.posed(y.set(w,Y,R.mid+R.deep*Math.sqrt(q))).sub(f.mid).dot(f.out)}
      }
      if(ctx.cloth){
        const {at:X,parts}=ctx.cloth,{mid:m,out:u,side:s}=f
        for(const [from,to] of parts)for(let p=4*from;p<4*to;p+=4){
          const k=Math.floor((m.y-TOP-X[p+1])/ROW);if(k<0||k>=ROWS)continue
          const a=X[p]-m.x,b=X[p+2]-m.z,c=Math.floor((a*s.x+b*s.z)/COL+COLS/2);if(c<0||c>=COLS)continue
          const d=a*u.x+b*u.z;if(d>f.to[k*COLS+c])f.to[k*COLS+c]=d
        }
      }
    }
    if(anew){f.x.set(f.to);f.y.set(f.to)}else if(t>f.seen){const k=1-Math.exp(-(t-f.seen)/.11);for(let i=0;i<f.x.length;i++){f.y[i]+=k*(f.to[i]-f.y[i]);f.x[i]+=k*(f.y[i]-f.x[i])}} // in two steps, so that a new measure does not set the hands off with a jerk
    f.seen=t
    return f
  }
  // The furthest she stands out between two depths below the shoulders, |aside| up to `wide`. What lies a little above or below counts less the further off it is: if it counted in full from
  // a certain height on, hands resting at just that height would jump forward and back.
  stands(f,from,to,wide){
    let v=0
    for(let k=clamp(Math.floor((from-TOP)/ROW)-3,0,ROWS-1),l=clamp(Math.floor((to-TOP)/ROW)+3,0,ROWS-1);k<=l;k++){
      const off=.8*Math.max(0,from-TOP-ROW*(k+1),TOP+ROW*k-to)
      for(let c=0;c<COLS;c++)if(Math.abs(c+.5-COLS/2)*COL<wide)v=Math.max(v,f.x[k*COLS+c]-off)
    }
    return v
  }
  // How far the hand i and the half of the forearm above it would have to come forward to pass before all of it, in metres; below 0 there is room. The upper half goes past her side.
  before(i,ctx){
    const f=this.relief(ctx),a=this.arm[i],[r0,r1]=this.marks.thick[i];let need=-1
    for(let k=3;k<9;k++){
      const v=k/6,q=k<7?this.t.y.copy(a.elbow).lerp(a.wrist,v):this.t.y.copy(k>7?a.tip:a.knuckle),r=k<7?.8*(r0+(r1-r0)*v):.012;q.sub(f.mid)
      const w=q.dot(f.side)/COL+COLS/2-.5,c=clamp(Math.round(w),0,COLS-1),row=clamp(Math.floor((-q.y-TOP)/ROW),0,ROWS-1);if(Math.abs(w+.5-COLS/2)*COL>.13)continue
      need=Math.max(need,(f.x[row*COLS+c]+r-q.dot(f.out))/Math.max(.45,Math.min(1,v))) // near the elbow the hand has to go further for the same room
    }
    return need
  }
  // How deep elbow and forearm of arm i are inside the trunk, in metres. The trunk is taken as an ellipse at every height.
  dips(i,ctx,hand=false){ // hand: that too, for one that is in the air and has no business on the clothes
    const {marks:M}=this,a=this.arm[i],[r0,r1]=M.thick[i],top=ctx.top&&!(this.trying||/^(held|holds)$/.test(a.do)&&!this.high);let worst=0 // clasped hands go by the clothes as they are, not by a guess
    for(let k=0;k<(hand?8:6);k++){
      const f=.17*k,q=ctx.rest(k<6?this.t.y.copy(a.elbow).lerp(a.wrist,f):this.t.y.copy(k>6?a.tip:a.knuckle)),h=M.height(q.y);if(h<-.1||h>.95)continue
      const R=M.profile(h,top),r=k<6?.75*(r0+(r1-r0)*f):.014,x=Math.abs(q.x)/(R.wide+r),z=Math.abs(q.z-R.mid)/(R.deep+r)
      if(x*x+z*z<1)worst=Math.max(worst,Math.min((R.deep+r)*(Math.sqrt(1-x*x)-z),(R.wide+r)*(Math.sqrt(1-z*z)-x)))
    }
    return worst
  }
  // How far a raised hand would have to give way, in metres, for whoever she talks to to see her eyes and mouth past it. sight: {from, face}, set by mind.js.
  hides(i){
    const s=this.sight;if(!s)return 0
    const a=this.arm[i],u=this.t.x.copy(s.from).sub(s.face),n=u.length();u.divideScalar(n||1);let worst=0
    for(const p of [a.wrist,a.knuckle,a.tip]){const d=this.t.y.copy(p).sub(s.face);d.y+=.045;const f=d.dot(u);if(f>.03&&f<n)worst=Math.max(worst,.165-d.addScaledVector(u,-f).length())}
    return worst
  }
  // Which way a hand must give for all its fingers to be outside the clothes, in metres: [away from the body, forward (or back, below nothing), room towards the body,
  // room backward]. Along the cloth, not only aside: whoever has a hand in front of wide shorts moves it forward. cloth: {at, faces: four numbers a point, as drawn, parts: [[first, last]]}
  // joint: 4 the finger tips, 1 the knuckles. Leaves in a.sunk how far inside each of them is.
  beside(i,cloth,aside,ahead,give,joint=4){
    give[0]=give[1]=0;give[2]=give[3]=1;if(!cloth)return give
    const {bones,arms}=this.rig,{at:X,faces:N,parts}=cloth,a=this.arm[i],H=arms[i].S+'Hand',thick=joint>1?.009:.013,m=bones[H+'Middle1'].matrixWorld.elements
    if(!a.by||this.time>a.look){ // which points of the cloth are near is looked up anew now and then
      a.look=this.time+.25+.1*i;a.by=[]
      for(const [from,to] of parts)for(let p=4*from;p<4*to;p+=4)if((X[p]-m[12])**2+(X[p+1]-m[13])**2+(X[p+2]-m[14])**2<.026)a.by.push(p)
    }
    a.sunk.fill(-1)
    for(let n=0;n<5;n++){
      const f=FINGERS[n],e=bones[H+f+(n||joint>1?joint:2)].matrixWorld.elements;let near=.0036,k=-1
      for(const p of a.by){const d=(X[p]-e[12])**2+(X[p+1]-e[13])**2+(X[p+2]-e[14])**2;if(d<near){near=d;k=p}}
      if(k<0||e[13]<X[k+1]-.02)continue // nothing near, or below the hem
      const lack=a.sunk[n]=thick-(e[12]-X[k])*N[k]-(e[13]-X[k+1])*N[k+1]-(e[14]-X[k+2])*N[k+2],x=N[k]*aside.x+N[k+2]*aside.z,z=N[k]*ahead.x+N[k+2]*ahead.z,flat=Math.max(.3,x*x+z*z)
      if(lack>0){give[0]=Math.max(give[0],lack*x/flat);if(Math.abs(lack*z/flat)>Math.abs(give[1]))give[1]=lack*z/flat}
      if(x>.25)give[2]=Math.min(give[2],Math.max(0,-lack)/x);if(z>.25)give[3]=Math.min(give[3],Math.max(0,-lack)/z)
    }
    return give
  }
  // How this body gets into a pose without an arm passing through it: elbows further out or down, the held arm further forward. Returns what is left over, in mm.
  settle(does,ctx){
    const {arm}=this,{g}=this.t,low=this.trying=does.includes('held')&&!this.high;if(low)this.relief(ctx,true)
    const order=SECOND.test(does[0])?[1,0]:[0,1],keep=arm.map(a=>['elbow','wrist','knuckle','tip','palmOut'].map(k=>a[k].clone()).concat(a.turns.upper.clone(),a.turns.fore.clone(),a.turns.hand.clone()))
    let best=1e9,pick;const ends=[g.slice(),g.slice()],clasp=does.includes('held')
    const ways=does.includes('lent')?[10,18,26,34]:low?LOW:clasp?[0,2,4,6]:[0] // degrees forward, or centimetres off the body
    for(let w=0;w<ways.length;w++){
      const way=ways[w],lend=low?way[1]:way;if(low)this.long=way[0]
      let sum=(low?.9*w:(clasp?1:.1)*lend)+(does.includes('lent')?Math.max(0,lend-18):0);if(clasp)this.ahead=lend/100 // an arm held out like a sleepwalker's is no way to stand: whoever cannot reach the other elbow without it does something else
      for(const i of order){
        const a=arm[i];a.lend=lend;a.swivel=0
        let low=1e9,at=0
        for(const v of HANGS.test(does[i])?[0]:SWIVEL){
          a.swivel=v;this.pose(i,does[i],ctx,g);this.lay(i,g,ctx)
          const c=HANGS.test(does[i])?0:(low?1000*Math.max(0,this.before(i,ctx)):0)+Math.max(0,1000*this.dips(i,ctx)-(ctx.top?2:PRESS))+1.5*a.miss+.03*Math.abs(v)+.35*Math.max(0,g[2]-72)+.2*Math.max(0,-22-g[1])
          if(c<low){low=c;at=v}
          if(c<2.5)break
        }
        a.swivel=at;this.pose(i,does[i],ctx,g);this.lay(i,g,ctx);ends[i].set(g);sum+=low
      }
      if(sum<best){best=sum;pick=[lend,arm.map(a=>a.swivel),ends.map(e=>e.slice()),this.long]}
      if(best<5)break
    }
    arm.forEach((a,i)=>{['elbow','wrist','knuckle','tip','palmOut'].forEach((k,j)=>a[k].copy(keep[i][j]));['upper','fore','hand'].forEach((k,j)=>a.turns[k].copy(keep[i][5+j]));a.lend=pick[0];a.swivel=pick[1][i];a.end.set(pick[2][i])});if(clasp)this.ahead=pick[0]/100;if(low)this.long=pick[3]
    this.trying=false
    return best
  }

  // Both arms to a pose; side: the hand that does it. T: seconds of the stroke, or worked out from how far the hand has to go. False if this body cannot do it the way it stands now.
  go(kind,ctx,{side=this.random()<.5?0:1,T=null,slow=1}={}){
    const does=side?[...DOES[kind]].reverse():[...DOES[kind]],was=this.arm.map(a=>[a.lend,a.swivel,a.end.slice()]),{high,ahead,clear,long}=this
    this.high=kind==='front';this.clear=0
    if(kind!=='hang'&&this.settle(does,ctx)>13){this.cannot.set(kind+side+!!ctx.top,this.time+40);this.arm.forEach((a,i)=>{[a.lend,a.swivel]=was[i];a.end.set(was[i][2])});Object.assign(this,{high,ahead,clear,long});return false} // refused: an arm on its way goes on to where it was going
    this.kind=kind;this.side=side
    ;[side,1-side].forEach((i,k)=>this.send(i,does[i],ctx,T,slow*(k&&kind!=='hang'?1.12:1),kind!=='hang'))
    return true
  }
  // settled: `end` already says where this arm will come to rest.
  send(i,does,ctx,T=null,slow=1,settled=false){
    const a=this.arm[i],g=a.end
    if(HANGS.test(does)&&!HANGS.test(a.do))a.open=Math.max(a.open,2)
    a.came=a.do;a.do=does;a.lift=a.rise=a.spin=a.lending=0;if(!settled)this.aim(i,ctx,g)
    this.rig.armTurns(i,g,ctx.base,a.turns)
    const x=this.t.x.set(0,-this.rig.arms[i].upper,0).applyQuaternion(a.turns.upper).add(this.t.p.set(0,-this.rig.arms[i].fore,0).applyQuaternion(a.turns.fore)).add(a.shoulder),far=x.distanceTo(a.wrist)
    const turn=2*Math.acos(Math.min(1,Math.abs(this.rig.upper(i,g,a.aimed).dot(a.turn.x)))) // a hand that comes round the body has further to go than the straight line
    const time=T??clamp(Math.max(.42+1.15*far,.40+.62*turn,.45+.0085*Math.abs(g[3]-a.f.x[3]))*slow*(/^behind/.test(a.came)?1.3:1),.35,1.9) // from behind the back there is no hurrying
    this.stroke(i,g,k=>time*PACE(k))
  }
  stroke(i,g,pace){
    const a=this.arm[i];a.end.set(g);this.straight(i)
    a.f.go(g,pace);a.turn.go(this.rig.upper(i,g,a.endTurn),pace(0));a.arc=ARCS[0]
    if(this.ctx){a.arc=this.round(i,g);const longer=1+(Math.abs(a.arc[0])+a.arc[1])/130;a.turn.T*=longer;for(let k=0;k<9;k++)a.f.T[k]*=longer} // the long way round takes longer
  }
  // Called away while on its way round something: the arm goes on from there, and as fast as it was.
  straight(i){
    const a=this.arm[i];if(!a.arcNow)return
    const [flex,out,rush,wide]=a.arcNow,{x,v}=a.turn
    x.premultiply(this.lean(i,flex,out,this.t.r));v.add(this.t.x.set(-rush/57.3,0,this.rig.arms[i].s*wide/57.3).applyQuaternion(this.t.r.copy(x).invert()));a.arcNow=null
  }
  // How far forward or out the arm has to swing on its way so that it goes round the body and not through it. on: where the goal is by then, if it moves: (s, g) for s from 0 to 1.
  round(i,g,on=null){
    const a=this.arm[i],{turn,f}=a,end=(this.q2??=this.t.r.clone()).copy(a.endTurn),keep=['elbow','wrist','knuckle','tip','palmOut'].map(k=>a[k].clone()).concat(a.turns.upper.clone(),a.turns.fore.clone(),a.turns.hand.clone()),{r}=this.t,y=(this.way??=new Float32Array(ANGLES)),q=(this.q1??=r.clone())
    let best=1e9,pick=ARCS[0]
    for(const arc of ARCS){
      let deep=0
      for(const s of [.2,.35,.5,.65,.8]){
        if(on){on(s,g);this.rig.upper(i,g,end)}
        const k=1-s*s*s*(10-15*s+6*s*s);for(let j=3;j<9;j++)y[j]=g[j]+f.off[j]*k
        turn.exp(turn.off.x*k,turn.off.y*k,turn.off.z*k,q)
        this.lay(i,y,this.ctx,this.lean(i,arc[0]*Math.sin(Math.PI*s)**2,arc[1]*Math.sin(Math.PI*s)**2,r).multiply(end).multiply(q))
        deep=Math.max(deep,1000*this.dips(i,this.ctx))
      }
      const press=this.ctx.top?3:PRESS,c=Math.max(0,deep-press)+.06*(Math.abs(arc[0])+arc[1]);if(c<best){best=c;pick=arc}if(deep<press)break
    }
    ;['elbow','wrist','knuckle','tip','palmOut'].forEach((k,j)=>a[k].copy(keep[j]));['upper','fore','hand'].forEach((k,j)=>a.turns[k].copy(keep[5+j]))
    return pick
  }
  // The body has moved since the arm came to rest and presses against it: the elbow gives way, and a lent arm comes further forward.
  ease(i,ctx,dt){
    const a=this.arm[i],o=this.arm[1-i],now=1000*this.dips(i,ctx),press=ctx.top?2:PRESS,soon=Math.min(1,dt/.09);let v=0
    if(now>=press+2){
      const was=a.swivel,keep=[a.elbow.clone(),a.wrist.clone()],{g}=this.t,at=v=>{a.swivel=v;this.pose(i,a.do,ctx,g);this.lay(i,g,ctx);return 1000*this.dips(i,ctx)}
      const less=at(was-8),more=at(was+8);v=Math.min(less,more)<now-.4?(less<more?-1:1):0
      a.swivel=was;a.elbow.copy(keep[0]);a.wrist.copy(keep[1]);this.lay(i,a.now,ctx,a.upper,a.bent)
    }
    // Neither sets off nor stops at once.
    a.spin+=(45*v-a.spin)*soon;o.lending+=((o.do==='lent'&&now>press+5?18:0)-o.lending)*soon
    if(Math.abs(a.spin)>.05)a.swivel=clamp(a.swivel+a.spin*dt,-72,72);if(o.lending>.05)o.lend=Math.min(36,o.lend+o.lending*dt)
  }
  // The upper arm so many degrees further forward and out than it would be.
  lean(i,flex,out,q){return q.setFromEuler((this.E??=new this.rig.T.Euler()).set(-flex/57.3,0,this.rig.arms[i].s*out/57.3,'ZXY'))}
  both(name){return SAID[name].both}
  other(name){return SAID[name].other??name}
  // The hand that talks: mostly the better one, unless it has something to do that the other has not.
  leading(){const {arm,own,random}=this,r=own.right?1:0,busy=i=>!HANGS.test(arm[i].do)&&!UP.test(arm[i].do);return busy(r)&&!busy(1-r)?1-r:random()<.74?r:1-r}
  // The other hand while one talks: it stays where it leans on the body, but cannot go on holding a hand that has left.
  free(i,ctx){const d=this.arm[i].do;if(/held|holds|elbow|behind|free|film|lent/.test(d))this.send(i,'hang',ctx,null,1.15)}
  // A hand that has said its piece sinks back, part of the way to where it hangs.
  sink(by,T=.65+.35*this.random()){
    if(this.reel?.more)return
    if(this.reel&&this.reel.at>=this.reel.cut.hit)this.cut()
    for(const a of this.arm){if(a.do!=='free'||!this.ctx||a.turn.t<a.turn.T)continue;const {g}=this.t;this.pose(a.i,'hang',this.ctx,g);for(let k=0;k<ANGLES;k++)a.free[k]+=(g[k]-a.free[k])*by;this.aim(a.i,this.ctx,a.goal);this.stroke(a.i,a.goal,k=>T*(k<4?1:1.12))}
  }
  // A small stroke down on a stressed word, by whichever hand is up.
  // It is lowest BEAT seconds from now: the hand lifts a little first.
  // Nor does it come back to quite the same place: a hand that talks is never held still.
  pulse(size){for(const a of this.arm)if(a.do==='free'||a.do==='film'&&this.reel.at>=this.reel.cut.hit){
    const k=.6+.5*Math.min(1.2,size);a.beats.push({t:this.time+BEAT,size:Math.min(1.4,size)})
    ;[2.6,2.8,7,5,8,5,2.4].forEach((v,j)=>{a.to[j]=k*v*bell(this.random)})
    if(this.ctx&&a.now){ // never into her own body
      const {g}=this.t;a.do==='film'?this.filmed(a.i,this.reel.at,g):g.set(a.free);for(let j=0;j<9;j++)g[j]+=a.to[j];this.lay(a.i,g,this.ctx)
      if(1000*this.dips(a.i,this.ctx,true)>1){a.to[0]=Math.abs(a.to[0]);a.to[1]=Math.abs(a.to[1]);a.to[2]=-Math.abs(a.to[2])}
      this.lay(a.i,a.now,this.ctx,a.upper,a.bent)
    }
    a.vary.go(a.to,()=>BEAT+.10+.08*this.random());a.next=this.time+1.3+1.4*this.random()
  }}
  // A movement that goes with a word, on arm i, to be there in T seconds. size: 1 is ordinary.
  say(i,name,T,size=1){
    const m=SAID[name],a=this.arm[i],g=a.free,{random}=this,H=ARM.length
    if(this.reel){if(this.reel.at<this.reel.cut.hit)return;this.cut()} // nobody drops a gesture half way for the next one
    // From behind the back a hand comes down to her side first. That is a movement in itself; the next thought gets its gesture.
    if(this.ctx&&/^behind/.test(a.do)){this.send(i,'hang',this.ctx,null,.95);return}
    if(/^behind/.test(a.came)&&a.turn.t<.85*a.turn.T)return
    if(a.do==='free'&&a.turn.t<.75*a.turn.T)return
    ARM.forEach((k,j)=>{g[j]=(m.a[k]??0)})
    for(let j=0;j<5;j++)g[j]=HALF[j]+(g[j]-HALF[j])*clamp(size,.35,1.25)
    g[0]+=3.5*bell(random);g[1]+=2.5*bell(random);g[2]+=6*bell(random);g[3]+=8*bell(random);g[4]+=7*bell(random);g[5]+=5*bell(random);g[7]=.6+.8*size;g[8]=2+2*random()
    this.fingers(m.f,g,i,1.2);for(let f=0;f<5;f++){const own=4.5*bell(random);for(let j=0;j<4;j++)g[H+4*f+j]+=f&&j===3?1.4*bell(random):own*[1,1.1,.6,.5][j]+1.5*bell(random)} // every finger a little on its own
    a.came=a.do;a.do='free';a.tired=0
    if(this.ctx){
      // Written on a slim body: on a broad one the arm goes further out until it is clear of the trunk.
      for(let k=0;k<12;k++){this.lay(i,g,this.ctx);if(1000*this.dips(i,this.ctx,true)>=(this.ctx.top?2:PRESS)){g[0]+=3;g[1]+=4;g[2]-=6}else if(this.hides(i)>0){g[1]+=1.5;g[2]-=2.5;g[3]-=4}else break}
      const goal=this.t.p.copy(a.wrist);this.lay(i,a.now??g,this.ctx,a.upper,a.bent)
      T=Math.max(T,.30+.52*goal.distanceTo(a.wrist)) // nobody's hand is faster than about two metres a second when they talk
    }
    this.aim(i,this.ctx??{},a.goal);this.stroke(i,a.goal,k=>T*(k<4?1:k<7?1.06:k<9?.85:1.12))
    this.kind='talk'
  }

  // ---- movements out of a film (film.js)
  // Where arm i is in the film, `at` samples into it.
  filmed(i,at,g){
    const {film,cut,flip,size,off}=this.reel
    if(!film.arm(cut,i,flip,at,g))this.fingers(OPEN,g,i)
    for(let c=0;c<5;c++)g[c]=HALF[c]+(g[c]-HALF[c])*size
    for(let c=0;c<3;c++)g[c]+=off[i][c]
  }
  // A filmed movement led by arm i, to be there in T seconds. What the arms still have of their old place dies away on top of the film. False if it cannot be now.
  // Where the film itself goes on with this movement, there is no break: the film runs on. more: another one of it will follow, and the hands wait for that.
  film(i,film,cut,T,size=1,more=false){
    const {arm,ctx}=this,{g}=this.t,r=this.reel,on=!!r&&r.film===film&&r.cut.next===cut,flip=on?r.flip:cut.lead!==i,all=[0,1].filter(j=>cut.up[flip?1-j:j]),mine=all.filter(j=>!(on&&arm[j].do==='film'))
    if(!ctx||r&&!on&&r.at<r.cut.hit||mine.some(j=>/^behind/.test(arm[j].do)||/^behind/.test(arm[j].came)&&arm[j].turn.t<.85*arm[j].turn.T||arm[j].do==='free'&&arm[j].came!=='film'&&arm[j].turn.t<.75*arm[j].turn.T))return false
    const next=on?{...r,cut,more,held:0}:{film,cut,flip,more,start:cut.from,at:cut.from,v:0,w:0,held:0,size:clamp(size<.9?size+.08:1+.25*(size-1),.4,1.1),off:[[0,0,0],[0,0,0]],give:[[0,0,0],[0,0,0]],way:[0,1].map(()=>[0,1,2].map(()=>new Stroke()))},aside=[] // off: how far aside of the film the arm is, to be clear of body and face
    this.reel=next;let far=0
    for(const j of all){
      const a=arm[j],off=next.off[j],was=off.slice();let shy=0
      // Filmed on this body, but in other clothes and without a breath: clear of the trunk all the way.
      for(let k=0;k<12;k++){
        let deep=0,hides=0;for(const u of [.5,.75,1,1.5,2]){this.filmed(j,u>1?cut.hit+(u-1)*cut.rest:cut.from+u*(cut.hit-cut.from),g);this.lay(j,g,ctx);deep=Math.max(deep,1000*this.dips(j,ctx,true));if(u>=1)hides=Math.max(hides,this.hides(j))}
        if(deep>=(ctx.top?2:PRESS)){off[0]+=3;off[1]+=4;off[2]-=5}else if(hides>0){off[0]-=1.5;off[1]+=2.5;off[2]-=3.5;shy++}else break
      }
      this.lay(j,a.now??g,ctx,a.upper,a.bent);aside[j]=off.slice();next.off[j]=was;far=Math.max(far,shy)
    }
    this.reel=r;if(far>6)return false // with this hand it would be before her face
    if(on)Object.assign(r,{cut,more,held:0});else{if(r)this.cut();this.reel=next;for(const j of all)next.off[j]=aside[j].slice()}
    const now=this.reel // where an arm is in the film already, it gives way in one stroke, by the time the word comes
    if(mine.length&&!on){ // the hands join the film where they are nearest to it, so that nobody lowers a hand to lift it again
      const here=mine.map(j=>{const a=arm[j];this.lay(j,a.now??g,ctx,a.upper,a.bent);return a.wrist.clone()}),away=at=>Math.max(...mine.map((j,n)=>{this.filmed(j,at,g);this.lay(j,g,ctx);return arm[j].wrist.distanceTo(here[n])}))
      let best=1e9;for(let u=0;u<.75;u+=.08){const at=Math.round(cut.from+u*(cut.hit-cut.from)),d=away(at)+.05*u;if(d<best){best=d;now.at=now.start=at}}
      T=Math.max(T,.30+.52*away(cut.hit));mine.forEach(j=>this.lay(j,arm[j].now??g,ctx,arm[j].upper,arm[j].bent))
    }
    now.due=this.time+T;for(const j of all)now.way[j].forEach((w,c)=>{const to=aside[j][c]-now.give[j][c];mine.includes(j)?w.set(to):w.go(to,.9*T)})
    for(const j of mine){
      const a=arm[j],soon=this.soon??=g.slice(),{r}=this.t,at=now.at;a.came=a.do;a.do='film';a.tired=0
      now.at=at+now.v;this.aim(j,ctx,soon);now.at=at;this.aim(j,ctx,g);a.end.set(g);this.straight(j)
      a.f.go(g,k=>(k<9?.85:.7)*T,soon);a.turn.go(this.rig.upper(j,g,a.endTurn),.85*T,this.rig.upper(j,soon,r))
      a.arc=this.round(j,g,(s,g)=>{now.at=at+.85*s*s*(1.7-.7*s)*(cut.hit-at);this.aim(j,ctx,g)});now.at=at
    }
    for(const j of [0,1])if(!cut.up[flip?1-j:j])this.free(j,ctx)
    film.seen.set(cut,this.time);film.used=(film.used??0)+1;if(!on)this.body.go(this.still,()=>.6*T);this.kind='talk'
    return true
  }
  // The film ends: the hands stay where it has left them and go on as after any other gesture. run: they come to rest by themselves, as nothing else moves them now.
  cut(run=false){
    const {g}=this.t
    for(const a of this.arm)if(a.do==='film'){this.filmed(a.i,this.reel.at,a.free);a.came='film';a.do='free';a.tired=0;if(run){this.straight(a.i);a.arc=ARCS[0];this.aim(a.i,this.ctx,g);a.end.set(g);a.f.go(g,()=>.34);a.turn.go(this.rig.upper(a.i,g,a.endTurn),.34)}}
    this.reel=null;this.body.go(this.still,()=>1.1)
  }
  // What chest and head do along with a filmed movement: chest yaw, pitch, roll, head yaw, pitch, roll, in degrees.
  roll(dt){
    const r=this.reel,to=this.along??=new Float32Array(6);to.fill(0)
    if(r){
      // The film sets off gently, arrives with the word, runs on at its own pace while the hands rest in it, and stands if more of it is still to come.
      const {hit,rest}=r.cut,over=r.at>=hit+rest,want=r.at<hit?clamp((hit-r.at)/(60*Math.max(.04,r.due-this.time)),.35,1.9):over?0:1
      const h=Math.min(dt,.03),q=24;r.w+=h*(q*q*(want-r.v)-2*q*r.w);r.v=Math.max(0,r.v+h*r.w);r.at+=60*dt*r.v;if(over)r.held+=dt
      if(over&&(!r.more||r.held>1.8)||!this.arm.some(a=>a.do==='film'))this.cut(true)
      else{for(const j of [0,1])for(let c=0;c<3;c++)r.off[j][c]=r.way[j][c].step(dt)+r.give[j][c];r.film.body(r.cut,r.flip,r.start,r.at,to);for(let c=0;c<6;c++)to[c]=clamp(r.size*to[c],c<3?-9:-13,c<3?9:13)}
    }
    return this.body.step(dt,to)
  }

  // ctx: {shoulder:[2], base, facing, skin(v,point,normal), breath, still, drive:[2] how the shoulders speed up}
  step(dt,ctx){
    const {rig,random,marks:M}=this,t=this.time+=dt,{T}=rig;this.ctx=ctx
    // The body has moved away under a hand, and the arm would have to go through it: down it comes.
    if(this.arm.some(a=>a.bad>.3)){this.arm.forEach(a=>{a.bad=0});this.go('hang',ctx,{slow:1.15});this.until=t+4+5*random()}
    this.rub=0;for(const {play:q} of this.arm)if(q?.what==='rub'){const u=clamp((t-q.t)/q.T);this.rub=q.size*Math.sin(2*Math.PI*q.n*u)*Math.sin(Math.PI*u)**.5}
    for(const i of SECOND.test(this.arm[0].do)?[1,0]:[0,1]){ // whoever is held goes first
      const a=this.arm[i],A=rig.arms[i],{s}=A,x=this.t
      // ---- small changes of a limb at rest: now and then it lies a little differently
      if(t>a.next){
        const k=1-.8*(ctx.still??0),to=a.to,curl=5.5*bell(random)
        ;[2,.6,3,3,5,4,2.4,.5,.7].forEach((v,j)=>{to[j]=k*v*bell(random)});for(let f=0;f<5;f++){const own=3.4*bell(random);for(let j=0;j<4;j++)to[ARM.length+4*f+j]=k*(j===3&&f?1.2*bell(random):(curl+own)*(f?1:.5))}
        a.vary.go(to,()=>.45+.6*random());a.next=t+wait(random,3.6,.5,1.1,11)
      }
      a.vary.step(dt,a.to)
      // ---- hands are seldom idle: the fingers play, or one hand strokes the other
      if(a.play&&t>a.play.t+a.play.T+.4)a.play=null
      if(!a.play&&t>a.idle){a.idle=t+wait(random,9,.6,2.5,30);if((ctx.still??0)<.5&&a.do!=='free'&&a.turn.t>a.turn.T&&dt>0)a.play=/^(holds|behindholds)$/.test(a.do)?{t,what:'rub',T:1.8+2.4*random(),n:1+Math.floor(3*random()),size:.007+.010*random()}:{t,what:'fingers',T:.9+1.5*random(),n:1+Math.floor(2.4*random()),size:10+14*random()}}
      const g=a.goal
      if(a.do==='free'&&a.turn.t>a.turn.T&&a.tired<12){const d=dt*5;a.tired+=d;a.free[3]-=d;a.free[0]-=.4*d} // held up, an arm slowly sinks
      this.aim(i,ctx,g)
      rig.upper(i,g,a.aimed)
      // On its way an arm heads for where the pose will be, not for where the other hand happens to be just now.
      const o=this.arm[1-i],done=a.do==='film'?1:Math.min(a.turn.t/a.turn.T,SECOND.test(a.do)&&o.turn.T?o.turn.t/o.turn.T:1);if(done<1){const k=ease(.5,1,done);for(let j=3;j<ANGLES;j++)g[j]=a.end[j]+(g[j]-a.end[j])*k;a.aimed.slerp(this.t.r.copy(a.endTurn),1-k)}
      {const h=Math.min(dt,.04),k=8.5;a.hanging+=h*(k*k*((HANGS.test(a.do)?1:0)-a.hang)-2*k*a.hanging);a.hang=clamp(a.hang+h*a.hanging)} // sets off gently
      // ---- a hanging arm is a weight on a string: it lags when the shoulder sets off, and swings out
      const w=a.swing,W=5.2,D=3.1,h=Math.min(dt,.04)
      w[1]+=h*(-W*W*w[0]-D*w[1]-clamp(ctx.drive[i].z,-2.5,2.5)*92);w[0]+=h*w[1];w[3]+=h*(-W*W*w[2]-D*w[3]-clamp(ctx.drive[i].x,-2.5,2.5)*s*92);w[2]+=h*w[3]
      const y=a.now??=new Float32Array(ANGLES);y.set(a.f.step(dt,g))
      const turn=a.turn.step(dt,a.aimed),n=a.hang,u=a.turn.t/a.turn.T,arc=u<1?Math.sin(Math.PI*u)**2:0,rush=Math.PI/a.turn.T*Math.sin(2*Math.PI*u);a.arcNow=arc&&a.arc?[arc*a.arc[0],arc*a.arc[1],rush*a.arc[0],rush*a.arc[1]]:null;let flex=n*(clamp(w[0],-14,14)+a.front)+arc*(a.arc?.[0]??0);const out=n*(clamp(w[2],-8,10)+a.open)+arc*(a.arc?.[1]??0);a.bent=n*a.carry
      y[3]+=n*clamp(-.35*w[0],-5,6)
      if(a.beats.length){let v=0;for(const b of a.beats){const q=t-b.t;v+=b.size*(Math.exp(-((q/.075)**2))-.55*Math.exp(-(((q+.05)/.08)**2))-.35*Math.exp(-(((q-.22)/.11)**2)))}a.beats=a.beats.filter(b=>t-b.t<.65);y[3]-=13*v;flex+=3.5*v;y[5]-=8*v}
      y[3]=y[3]>118?118+14*Math.tanh((y[3]-118)/14):Math.max(3,y[3]) // an elbow has an end
      this.lean(i,flex,out,a.upper).multiply(turn)
      // ---- where that puts it
      this.lay(i,y,ctx,a.upper,a.bent)
      if(dt>0&&!HANGS.test(a.do)&&a.turn.t>a.turn.T){
        if(!UP.test(a.do)){this.ease(i,ctx,dt);a.bad=1000*this.dips(i,ctx)>PRESS+7?a.bad+dt:0}
        else{ // the body or the shirt has come nearer: the arm gives way
          const c=this.beside(i,ctx.cloth,x.a.set(s,0,0).applyQuaternion(ctx.facing),x.b.set(0,0,1).applyQuaternion(ctx.facing),a.give),deep=Math.max(1000*this.dips(i,ctx,true)-(ctx.top?2:PRESS),1000*Math.max(c[0],c[1]))
          a.off+=(clamp(deep,0,20)-a.off)*Math.min(1,dt/.08);const to=a.do==='film'?this.reel.give[i]:a.free;to[0]+=a.off*dt*(c[1]>c[0]?2:1);to[1]+=1.3*a.off*dt
          a.hide+=(this.hides(i)-a.hide)*Math.min(1,dt/.1);to[1]+=320*a.hide*dt;to[2]-=420*a.hide*dt // she or the visitor has moved, and now it is before her face
        }
      }else a.off=0
      // ---- keep it off the hips: how much further out it would have to hang
      if(a.hang>.02&&dt>0){
        let need=-9
        const out=x.a.set(s,0,0).applyQuaternion(ctx.facing),r=M.thick[i]
        for(const v of M.flank[i]){
          // The limb is a rod with round ends. Skin that comes into its way counts little by little, or the arm would jump aside.
          const p=ctx.skin(v,x.b,null),[q0,q1,r0,r1]=p.y>a.wrist.y?[a.elbow,a.wrist,r[0],r[1]]:[a.wrist,a.tip,r[1]*.8,.011],f=(q0.y-p.y)/((q0.y-q1.y)||1),on=clamp(f)
          if(f<-.3||f>1.3)continue
          const c=x.c.copy(q0).lerp(q1,on),R=r0+(r1-r0)*on,gap=x.d.copy(c).sub(p),along=gap.dot(out);gap.addScaledVector(out,-along)
          if(f===on)gap.y=0
          const d=gap.length();if(d>R+.012)continue
          const lack=(Math.sqrt(Math.max(0,R*R-Math.min(d,R)**2))+.009-along)/Math.max(.12,a.shoulder.y-p.y)*57.3
          need=Math.max(need,lack>0?lack*(1-ease(R-.012,R+.012,d)):lack)
        }
        // Out of the clothes the way people with wide hips do it: forward, and aside from the elbow first; what is left from the shoulder.
        const [wide,far,inward,behind]=this.beside(i,ctx.cloth,out,x.b.set(0,0,1).applyQuaternion(ctx.facing),a.give),lack=57.3*(wide||-inward),long=a.shoulder.distanceTo(a.knuckle),pace=x=>x>0?x/.07:Math.max(x,-6)/.9,soon=1-Math.exp(-dt/.03)
        a.bow+=(pace(lack/a.elbow.distanceTo(a.knuckle))-a.bow)*soon
        a.carry=clamp(a.carry+a.bow*dt,0,CARRY);if(a.carry>.98*CARRY)need=Math.max(need,lack/long)
        const back=57.3*far/long,rest=-a.front;a.step+=((back?back/.07:rest>0?Math.min(rest,6)/.9:-Math.min(-rest,6,57.3*behind/long)/.9)-a.step)*soon;a.front=clamp(a.front+a.step*dt,-6,14)
        a.need=need
        a.push+=(pace(need)-a.push)*soon
        a.open=clamp(a.open+a.push*dt,0,26)
      }
      // Clasped hands, and a hand on hip or thigh, keep off the clothes as they hang just now.
      if(dt>0&&/^(held|hip|thigh)$/.test(a.do)){
        const off=(j,joint=4)=>this.beside(j,ctx.cloth,x.a.set(j?-1:1,0,0).applyQuaternion(ctx.facing),x.b.set(0,0,1).applyQuaternion(ctx.facing),this.arm[j].give,joint),speed=need=>need>0?need/.12:Math.max(need,-.02)/1.2,soon=1-Math.exp(-dt/.05)
        if(a.do==='held'){let need=-1;for(const j of [0,1]){const g=off(j);need=Math.max(need,g[1]>0?g[1]:-g[3],this.high?-1:this.before(j,ctx))}this.off+=(speed(need)-this.off)*soon;this.clear=clamp(this.clear+this.off*dt,0,.06)}
        else{ // the knuckles say how far off the hand lies, and every finger lies down on the cloth by itself
          const g=off(i,1);a.rise+=(speed(Math.max(g[0],Math.abs(g[1]))||-Math.min(g[2],g[3]))-a.rise)*soon;a.lift=clamp(a.lift+a.rise*dt,0,.045);off(i,4)
        }
      }
      if(dt>0){const lies=/^(hip|thigh)$/.test(a.do),soon=1-Math.exp(-dt/.06);for(let f=0;f<5;f++){const d=a.sunk[f],v=!lies?-60:d>0?820*d/.15:d>-.006?0:-14;a.raise[f]+=(v-a.raise[f])*soon;a.up[f]=clamp(a.up[f]+a.raise[f]*dt,0,28)}}
    }
  }

  // While nobody needs the hands: something new every now and then.
  live(ctx,{still=0,calm=0}={}){
    const t=this.time
    if(t<this.until||still>.6||ctx.shifting||this.arm.some(a=>a.turn.t<a.turn.T))return // not while the weight goes over: where the hands would rest is on the move. And one thing after the other
    // First what kind of thing, then which hand: two ways of clasping them are still the same idle thing to do, and nobody does one thing three times running.
    const {random}=this,able=k=>!(this.cannot.get(k+!!ctx.top)>t),was=this.kind,idle={clasp:['together'],elbow:['elbow'],hip:['hip'],thigh:['thigh'],behind:['behind']},mine=Object.keys(idle).find(k=>idle[k].includes(was))
    const kinds=/behind|hip|elbow/.test(was)?{hang:1}:was==='hang'?{clasp:1.6,elbow:1.2,hip:.65,thigh:.8,behind:.22}:{hang:1.5,elbow:.7,thigh:.5,clasp:.5} // from behind the back or from the hip the arms come down first
    delete kinds[mine];for(const k in kinds)kinds[k]*=this.likes?.[k]??1;for(const k in kinds)if(k!=='hang'&&!idle[k].some(q=>able(q+0)||able(q+1)))delete kinds[k]
    const what=this.deck.pick(kinds,t,60,1),ways=what==='hang'?['hang']:idle[what].flatMap(q=>[q+0,q+1]).filter(able),pick=ways[Math.floor(random()*ways.length)],kind=pick.replace(/\d$/,''),side=/\d$/.test(pick)?+pick.at(-1):undefined
    if(!this.go(kind,ctx,{side,slow:1.12+.2*random()+.3*calm}))return
    this.until=t+(kind==='hang'?wait(random,10,.45,4,24):wait(random,11,.42,5,26))
  }
}
