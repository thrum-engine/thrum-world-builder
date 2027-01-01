// Hands that bend like hands. A skeleton turns the bones, and skin that simply averages between two of them gets thin and round at a joint and runs into itself.
//
// Here every joint of a finger is a hinge about its true axis, which lies nearer the back than the palm. On the back the skin runs straight, round the axis and straight
// on, so knuckles stand out and the finger is straight between them. On the inner side both halves keep their shape and meet in the plane that halves the angle: a fold,
// soft in a finger that is hardly bent, sharp in a fist. The flesh that has no room there swells the pads on both sides, and the ball of the palm under the little finger. The skeleton keeps its own joints. The axis moves over to the true
// place while a joint closes, so a hand that rests, holds or points has its finger tips where the bones have them.
//
// Then what touches: every finger, the palm and the ball of the thumb keep to their own side of the middle between them, so what presses together meets in one face. The
// resting hand says how far the skin lies from each bone and how high the palm is; a point that lies deeper in another part than in its own moves until both are the same.
//
// All of it is measured on the hand itself when the page loads. Light and shade follow, as it happens where points are bent. The nails ride along (nails.js).

const FINGERS=['Thumb','Index','Middle','Ring','Pinky'],mm=1000,DEG=Math.PI/180
const DEPTH=[[0,.42,.42],[.36,.42,.42]] // how deep under its back a joint turns, in shares of the thickness there: thumb (its root is no hinge), fingers
const MOVES=[42*DEG,85*DEG]     // over which bend the axis goes from where the skeleton has it to where it truly lies
const GIVES=[[20,14],[.45,.45],[.42,.26]] // how far the skin gives before and beyond a joint: mm at the knuckles, else in shares of the bones. Beyond the last joint begins the nail
const ROUNDER=[6,2.2]           // mm by which the turn of the skin on the back is wider than round the bare axis: knuckles, other joints
const EVEN=.35                  // the skin is longer over a bent joint; how much of its share in that the round part takes. The rest comes from the straight parts beside it
const SOFT=[25*DEG,70*DEG]      // up to the first bend a joint is a soft curve, from the second on a corner
const WIDER=.12                 // by how much the inner half of a finger gets wider when a joint is shut
const SWELL=.06,FULL=[4,1.2,6],REACH=[8,30] // flesh for which a shut joint has no room swells the segments on both sides: how much of it, up to how many mm (a finger, the palm, its ball under the little finger), and from where to where along the segment that fades
const HELD=.6                   // at the crease itself the skin is held to the bone: by how much less it swells there
const PEAK=.6,SINK=2.8          // mm: how far a knuckle stands out of a fist beyond what it does at rest, and how far the skin beside it sinks where there is no bone
const LANE=7                    // mm: how sharply the back of the hand is shared out among the knuckles
const ALONG=8,ROUND=12,CAP=3    // samples along a bone, round it, and of those along it how many go over the end of a finger
const BLUR=1.2,NEAR=3.5         // mm: over how much skin a sample is taken, and how far it may lie from any
const WIDE=10                   // samples of the palm each way
const LOW=-2,HIGH=29            // mm that a byte spans, from a bone to its skin
const DOWN=-24,UP=42            // and for the heights of the palm, which end far below it
const DEEP=[8,11],MOST=4.5      // mm: fingers that lie deeper in each other than this are a fault of the pose and stay as they are; and as far as any point may go for touching
const PRESS=3                   // mm: how deep a finger tip goes into the palm when a hand closes
const LIES=[18,.8]              // the thumb of a shut hand closes its last joint by at most so many degrees until its pad lies on the other fingers, so many mm deep
const APART=.8                  // of the thickness of two fingers together: nearer than this their middle lines never come
const FROM=[10,34]              // mm beyond the wrist, over which the hand's own way of bending takes over from the body's
const GAP=.1                    // mm between a point and the middle it stops at
const f=x=>`(${Number(x).toFixed(6)})`,v3=a=>`vec3(${a.map(f).join(',')})`
const sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],len=a=>Math.hypot(...a),unit=a=>{const l=len(a)||1;return a.map(x=>x/l)},more=(a,b,k)=>a.map((x,i)=>x+k*b[i])
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),step=(a,b,x)=>{const t=clamp((x-a)/(b-a),0,1);return t*t*(3-2*t)},TURN=2*Math.PI
const bytes=(a,low,high)=>a.map(x=>Math.round(clamp((x-low)/(high-low),0,1)*255))
const words=b=>{const out=[];for(let i=0;i<b.length;i+=16){const w=[0,1,2,3].map(k=>`${((b[i+4*k]??0)|(b[i+4*k+1]??0)<<8|(b[i+4*k+2]??0)<<16|(b[i+4*k+3]??0)<<24)>>>0}u`);out.push(`uvec4(${w})`)}return out}

// How a hand closes, for whoever poses one: `curl` 0 is flat, .25 at rest, 1 a fist. Every joint has its own share and the thumb comes last. The angles of the fist are
// read from photographs of one: towards the middle finger, about itself, then the three joints. Where skin meets skin before that, the finger stops by itself (see below).
const FIST={Index:[8,10,80,102,64],Middle:[0,7,84,104,63],Ring:[2,-1,88,104,62],Pinky:[-1,-4,91,104,62]}
const LOOSE={Index:[2,.72],Middle:[0,.88],Ring:[-4,.98],Pinky:[-8,1]} // the same of a hand at rest: how far it closes up to the middle finger, and its share of what the others bend
const THUMB=[[12,-19,58],[25,0,3],[45,0,0]],EASY=[[10,-22,-10],[8,0,0],[12,0,0]] // of a fist and at rest: about its own bending line, about the way its pad faces, about itself
const ZERO=[0,0,0,1],back=q=>[-q[0],-q[1],-q[2],q[3]],by=(q,v)=>{const t=cross(q,v),r=cross(q,t);return v.map((x,i)=>x+2*(q[3]*t[i]+r[i]))}
const between=(a,b,s)=>{let d=a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];const e=d<0?-1:1;d=Math.min(Math.abs(d),1);const w=Math.acos(d),n=Math.sin(w),x=n<1e-5?1-s:Math.sin((1-s)*w)/n,y=n<1e-5?s:Math.sin(s*w)/n;return a.map((v,i)=>x*v+e*y*b[i])} // from one turn to another
const spin=(a,deg)=>{const h=deg*DEG/2,s=Math.sin(h);return [a[0]*s,a[1]*s,a[2]*s,Math.cos(h)]},times=(a,b)=>[a[3]*b[0]+a[0]*b[3]+a[1]*b[2]-a[2]*b[1],a[3]*b[1]-a[0]*b[2]+a[1]*b[3]+a[2]*b[0],a[3]*b[2]+a[0]*b[1]-a[1]*b[0]+a[2]*b[3],a[3]*b[3]-a[0]*b[0]-a[1]*b[1]-a[2]*b[2]]
// The turns of a finger's three joints against the bone before, as quaternions in the resting hand. at: where the hand's joints are at rest, by name ('' the wrist, 'Index1' …), way: 1 left, -1 right.
export function curled(finger,curl,at,way){
  const from=finger==='Thumb'?2:1,d=unit(sub(at(finger+(from+1)),at(finger+from))),palm=unit(cross(sub(at('Middle1'),at('')),sub(at('Index1'),at('Pinky1')))).map(v=>v*way),across=unit(sub(at('Pinky1'),at('Index1')))
  const flat=unit(more(palm,d,-dot(palm,d)))
  if(finger==='Thumb'){
    const pad=unit(cross(cross(d,more(palm.map(v=>.75*v),across,.65)),d)),line=cross(d,pad),late=step(.62,1,curl),rest=clamp(curl/.2,0,1)*(1-late)
    return THUMB.map((v,k)=>{const r=v.map((x,i)=>(late*x+rest*EASY[k][i])*(i?way:1));const w=line.map((_,c)=>line[c]*r[0]+pad[c]*r[1]+d[c]*r[2]),a=len(w);return a>1e-6?spin(w.map(x=>x/a),a):[0,0,0,1]})
  }
  const [near,lean,...bent]=FIST[finger],[gather,share]=LOOSE[finger],line=cross(d,flat),c=Math.sign(curl)*Math.abs(curl)**.8,early=share+(1-share)*step(.25,1,curl),shut=step(.2,1,curl),side=near*shut+gather*(1-shut)*clamp(curl/.2,0,1)
  return bent.map((v,k)=>{const q=spin(line,v*c*early*[1.12,1.12,.62][k]**(1-shut));return k?q:times(times(spin(palm,way*side),spin(d,way*lean*shut)),q)})
}

// Where the joints of one hand truly turn. P: where the skeleton has them, by name; the end of a finger is its fourth.
function axes(X,N,part,own,P,way){
  const hand=P(''),across=unit(sub(P('Pinky1'),P('Index1'))),flat=unit(cross(sub(P('Middle1'),hand),sub(P('Index1'),P('Pinky1')))).map(v=>v*way),list=[]
  const middle=a=>a.length?(a.sort((x,y)=>x-y),a[a.length>>1]):NaN
  FINGERS.forEach((F,g)=>{
    const d=unit(sub(P(F+2),P(F+1))),inner=g?flat:unit(cross(cross(d,flat.map((v,i)=>v*.75+across[i]*.65)),d))
    for(let k=0;k<3;k++){
      const p=P(F+(k+1)),on=unit(sub(P(F+(k+2)),p)),w=k?unit(more(on,unit(sub(p,P(F+k))),1)):on,e=unit(more(inner,w,-dot(inner,w))),a=cross(w,e),share=DEPTH[g?1:0][k];let q=p
      if(share)for(let r=0;r<3;r++){
        const to=[[],[],[],[]]
        for(const v of own){
          if(k&&((part[v]-1)/3|0)!==g||k&&!part[v])continue
          const c=sub(X(v),q);if(Math.abs(dot(c,w))>2.2)continue
          const i=dot(c,e),s=dot(c,a),n=N(v),ni=dot(n,e),ns=dot(n,a)
          if(Math.abs(s)<3&&Math.abs(ni)>.3&&i*ni>0)to[i<0?0:1].push(Math.abs(i))
          if(Math.abs(i)<3&&Math.abs(ns)>.3&&s*ns>0)to[s>0?2:3].push(Math.abs(s))
        }
        const [b,u,l,m]=to.map(middle);if(b+u>0)q=more(q,e,share*(b+u)-b);if(k&&l+m>0)q=more(q,a,(l-m)/2)
      }
      list.push({p,q,w,way:w})
    }
  })
  return list
}

const flat_=(P,way)=>unit(cross(sub(P('Middle1'),P('')),sub(P('Index1'),P('Pinky1')))).map(v=>v*way) // which way the palm faces

// One hand at rest. X, N: points and normals; part: 0 the palm, 1 to 15 the bones of the fingers from the thumb's first on; P: the true axes.
function measure(X,N,part,own,P,way){
  const hand=P(''),y=unit(sub(P('Middle1'),hand)),flat=unit(cross(sub(P('Middle1'),hand),sub(P('Index1'),P('Pinky1')))).map(v=>v*way),bones=[]
  for(const F of FINGERS)for(let k=0;k<3;k++){
    const i=bones.length,first=1+i-k,a=P(F+(k+1)),line=sub(P(F+(k+2)),a),w=unit(line),e=unit(more(flat,w,-dot(flat,w))),o=cross(w,e),cap=k===2,rows=cap?ALONG-CAP:ALONG,near=[]
    let L=len(line)
    for(const v of own)if(part[v]>=first&&part[v]<first+3){const d=sub(X(v),a),t=dot(d,w),r=more(d,w,-t);near.push({t,r,wide:len(r),n:N(v)})}
    if(cap){const side=near.filter(p=>p.t>.35*L&&p.t<.75*L).map(p=>p.wide).sort((a,b)=>a-b);L=Math.max(4,Math.max(...near.map(p=>p.t))-(side[side.length>>1]??6))} // the bone stops where a ball fits into the end of the finger
    const step=L/(rows-1),sum=new Float64Array(ALONG*ROUND),all=new Float64Array(ALONG*ROUND)
    for(const p of near){
      if(p.t<-6||!cap&&(p.t>L+6||dot(p.n,p.r)<.2*p.wide))continue
      const over=cap?Math.max(p.t-L,0):0,far=Math.hypot(p.wide,over),at=over>0?rows-1+Math.atan2(over,p.wide)/(Math.PI/2)*CAP:Math.min(p.t/L,1)*(rows-1),angle=Math.atan2(dot(p.r,o),dot(p.r,e))
      const mid=Math.round(angle/TURN*ROUND),span=Math.ceil(NEAR/(p.wide*TURN/ROUND+1e-6))
      for(let r=0;r<ALONG;r++){
        const da=(at-r)*(r<rows?step:far*Math.PI/2/CAP);if(Math.abs(da)>NEAR)continue
        const top=cap&&r===ALONG-1,many=top||2*span+1>=ROUND
        for(let i=many?0:mid-span,end=many?ROUND-1:mid+span;i<=end;i++){
          const c=(i%ROUND+ROUND)%ROUND;let q=angle-c/ROUND*TURN;q-=TURN*Math.round(q/TURN);const db=top?0:q*p.wide,d2=da*da+db*db
          if(d2<NEAR*NEAR){const h=Math.exp(-d2/2/BLUR/BLUR);sum[r*ROUND+c]+=h*far;all[r*ROUND+c]+=h}
        }
      }
    }
    const R=Array.from(sum,(s,j)=>all[j]?s/all[j]:0)
    fall(R,LOW,(j,q)=>{const c=Math.abs(j%ROUND-q%ROUND);return Math.hypot(((j/ROUND|0)-(q/ROUND|0))*step,Math.min(c,ROUND-c)/ROUND*TURN*9)},1.2)
    bones.push({a,w,e,o,L,cap,R:bytes(R,LOW,HIGH).map(b=>LOW+b/255*(HIGH-LOW))})
  }
  // The palm, as heights over a plane through the wrist.
  const z=unit(more(flat,y,-dot(flat,y))),x=cross(y,z),lie=[]
  for(const v of own)if(part[v]===0&&dot(N(v),z)>.35){const d=sub(X(v),hand);lie.push([dot(d,x),dot(d,y),dot(d,z)])}
  const lo=[0,1].map(c=>Math.min(...lie.map(p=>p[c]))),hi=[0,1].map(c=>Math.max(...lie.map(p=>p[c]))),wide=lo.map((l,c)=>(hi[c]-l)/(WIDE-1)),H=[]
  for(let i=0;i<WIDE;i++)for(let j=0;j<WIDE;j++){let s=0,n=0;for(const p of lie){const d=(p[0]-lo[0]-i*wide[0])**2+(p[1]-lo[1]-j*wide[1])**2;if(d<16){const h=Math.exp(-d/8);s+=h*p[2];n+=h}}H.push(n?s/n:0)}
  fall(H,DOWN,(j,q)=>Math.hypot(((j/WIDE|0)-(q/WIDE|0))*wide[0],(j%WIDE-q%WIDE)*wide[1]),1.5)
  return {bones,palm:{o:hand,x,y,z,lo,hi,H:bytes(H,DOWN,UP).map(b=>DOWN+b/255*(UP-DOWN))}}
}
// Where a finger grows out of the hand it has no skin of its own on some sides. There the numbers fall away, so that nothing jumps.
function fall(R,low,far,slope){const had=R.map(r=>r!==0);R.forEach((r,j)=>{if(had[j])return;let best=low;R.forEach((q,i)=>{if(had[i])best=Math.max(best,q-slope*far(i,j))});R[j]=best})}

// How deep a point lies in the skin round one bone, and in the palm: the same sums as in the shader below. The point as it would be if that bone were at rest.
function inBone(b,p){
  const d=sub(p,b.a),t=dot(d,b.w);if(t<-20||t>b.L+20||dot(d,d)>(b.L+20)**2)return -20 // far away
  const v=more(d,b.w,-clamp(t,0,b.L)),r=len(v),rows=b.cap?ALONG-CAP:ALONG,over=Math.max(t-b.L,0),c=((Math.atan2(dot(v,b.o),dot(v,b.e))/TURN+1)%1)*ROUND
  const g=Math.min(b.cap&&over>0?rows-1+Math.atan2(over,len(more(v,b.w,-over)))/(Math.PI/2)*CAP:clamp(t/b.L,0,1)*(rows-1),ALONG-1-1e-6),i=g|0,u=g-i,j=(c|0)%ROUND,s=c-(c|0),k=(j+1)%ROUND,q=(r,c)=>b.R[r*ROUND+c]
  return (q(i,j)*(1-s)+q(i,k)*s)*(1-u)+(q(i+1,j)*(1-s)+q(i+1,k)*s)*u-r
}
function inPalm(palm,p){
  const d=sub(p,palm.o),at=[dot(d,palm.x),dot(d,palm.y)],h=dot(d,palm.z);if(h<=-4)return -30
  const g=at.map((a,c)=>clamp((a-palm.lo[c])/(palm.hi[c]-palm.lo[c]),0,1-1e-6)*(WIDE-1)),[i,j]=g.map(Math.floor),[u,s]=[g[0]-i,g[1]-j],q=(i,j)=>palm.H[i*WIDE+j]
  return (q(i,j)*(1-s)+q(i,j+1)*s)*(1-u)+(q(i+1,j)*(1-s)+q(i+1,j+1)*s)*u-h-1.5*at.reduce((n,a,c)=>n+Math.max(palm.lo[c]-a,a-palm.hi[c],0),0)
}
const deep=({bones,palm},p)=>({U:bones.map(b=>inBone(b,p)),palm:inPalm(palm,p)})
const free=(U,g)=>g?Math.max(U[3*g+1],U[3*g+2]):U[2],whole=(U,g)=>Math.max(U[3*g],U[3*g+1],U[3*g+2]) // what of a finger stands clear of the hand; the thumb's middle bone lies along the palm by nature

// For whoever rides on a finger: where its bones are, in the hand's own resting frame, in mm.
export const RIDE=`uniform vec4 handG[30],handT[30];
vec3 handBy(vec4 q,vec3 v){return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);}
`
const pars=hands=>{
  const B=hands.flatMap(h=>h.bones),A=hands.flatMap(h=>h.axes),tube=B.flatMap(b=>words(bytes(b.R,LOW,HIGH))),lies=hands.flatMap(h=>words(bytes(h.palm.H,DOWN,UP))),row=(kind,name,list)=>`const ${kind} ${name}[${list.length}]=${kind}[${list.length}](${list.join(',')});`
  const v4=(a,w)=>`vec4(${[...a,w].map(f).join(',')})`
  return `
attribute vec2 handIs;uniform float handOn; // 0: nothing here; else 1 + the part + 16 for the right hand + 32 times which other part it lies in at rest + 256 where the numbers describe the skin, and behind the point how deep, in 16 mm. Then which two knuckles it goes with, and how much with the first
#ifdef USE_SKINNING
${RIDE}uniform vec4 handTurn[30],handAt[30]; // each joint: about which axis and how far it is turned; where it turns
${row('int','handFirst',hands.map(h=>h.first))}
${row('vec4','handWay',A.map(j=>v4(j.way,j.before)))} // which way the finger goes there; how far the skin gives before the joint
${row('float','handPast',A.map(j=>f(j.past)))}
${row('vec4','handA',B.map(b=>v4(b.a,b.L)))} // where a bone begins, how long it is
${row('vec4','handW',B.map(b=>v4(b.w,b.cap?1:0)))} // which way it goes, whether the finger ends there
${row('vec3','handE',B.map(b=>v3(b.e)))} // which way its inner side faces
${row('uvec4','handR',tube)}
${row('vec3','handP',hands.flatMap(({palm:p})=>[v3(p.o),v3(p.x),v3(p.y),v3(p.z)]))}
${row('vec4','handSpan',hands.map(({palm:p})=>v4(p.lo.concat(p.hi[0]),p.hi[1])))}
${row('uvec4','handH',lies)}
vec3 handSpin(vec3 h,float a,vec3 v){float c=cos(a);return v*c+cross(h,v)*sin(a)+h*(dot(h,v)*(1.-c));}
void handSoft(inout vec3 q,inout vec3 n,int i,float share){float a=handTurn[i].w*share;q=handAt[i].xyz+handSpin(handTurn[i].xyz,a,q-handAt[i].xyz);n=handSpin(handTurn[i].xyz,a,n);}
void handHinge(inout vec3 q,inout vec3 n,vec3 y,int i,bool knuckle){ // q, n: a point and which way it faces, as the joints beyond have left them; y: where it is at rest
  float th=handTurn[i].w;if(th<1e-3)return;
  vec3 h=handTurn[i].xyz,p=handAt[i].xyz,w=handWay[i].xyz,u=normalize(w-h*dot(w,h)),e=cross(h,u),d=y-p,was=q-y;float t=dot(d,u),b=-dot(d,e),l=dot(d,h),a0=handWay[i].w,a1=handPast[i],R=b,r=0.; // was: what moves a point besides the turn
  if(b<0.){
    float x=clamp((abs(t)-${f(REACH[0])})/${f(REACH[1]-REACH[0])},0.,1.),tied=${f(HELD)}*exp(-t*t/16.),fade=(1.-x*x*(3.-2.*x))*(1.-tied),half_=.5*min(th,1.9),full=knuckle?mix(mix(${f(FULL[1])},${f(FULL[2])},abs(handAt[i].w)>1.5?smoothstep(-4.,5.,l*sign(handAt[i].w)):0.),${f(FULL[0])},smoothstep(-6.,6.,t)):${f(FULL[0])},k=full*(1.-exp(-${f(SWELL)}/full*b*b*tan(half_)))*smoothstep(0.,3.,-b);
    was+=k*fade*e+${f(WIDER)}*sin(half_)*sin(half_)*fade*smoothstep(0.,4.,-b)*l*h;n=normalize(n+(6.*x*(1.-x)/${f(REACH[1]-REACH[0])}*sign(t)-tied*t/8.)*k*u*max(dot(n,e),0.));
  }else{
    if(knuckle){ // knuckles stand out, and between them, where there is no bone, the skin sinks
      float up=smoothstep(.436,1.396,th)*smoothstep(0.,5.,b)*exp(-(t+2.)*(t+2.)/81.),none=1.-smoothstep(0.,5.,l*sign(handAt[i].w)),p1=exp(-l*l/30.25),p2=exp(-l*l/49.),k=(${f(PEAK)}*p1-${f(SINK)}*none*(1.-p2))*up;
      was-=k*e;n=normalize(n+max(-dot(n,e),0.)*(2.*l*(${f(PEAK)}*p1/30.25+${f(SINK)}*none*p2/49.)*up*h+2.*(t+2.)/81.*k*u));
    }
    R+=(knuckle?${f(ROUNDER[0])}:${f(ROUNDER[1])})*smoothstep(0.,6.,b);r=(R-b)*tan(.5*th);
  }
  if(t>=a1){q=p+handSpin(h,th,d+was);n=handSpin(h,th,n);}
  else if(t<=-a0)q=y+was;
  else{
    float a=t>0.?th:0.,far=t;
    if(b>0.){float L=max(R,1e-5)*th,A=a0+a1,on=A-2.*r,own=L/(1.+${f(EVEN)}*((on+L)/A-1.)),s=on/max(A-own,1e-3),x=t+a0-(a0-r)/s;far=x<0.?s*x:max(s*(x-own),0.);a=th*clamp(x/own,0.,1.);} // straight, round, straight on
    float soft=1.-smoothstep(${f(SOFT[0])},${f(SOFT[1])},th),turned=th*smoothstep(-a0,a1,t);vec3 m=n; // a joint that is hardly bent turns the skin little by little
    q=p-u*r+e*(R-b)+handSpin(h,a,was+h*l+u*far-e*R);n=handSpin(h,a,n);
    if(soft>0.){q=mix(q,p+handSpin(h,turned,was+d),soft);n=normalize(mix(n,handSpin(h,turned,m),soft));}
  }
  if(b<0.&&abs(t)<30.){ // the fold
    vec3 m=handSpin(h,.5*th,u);float side=t>0.?1.:-1.,s=side*dot(q-p,m),g=((2.2*(1.-smoothstep(.611,1.484,th))+.3)*smoothstep(${f(SOFT[0])},${f(SOFT[1])},th)+1e-3)*smoothstep(0.,2.5,-b)+1e-4,z=sqrt(s*s+g*g);
    q+=side*.5*(z-s)*m;n=normalize(n+m*dot(n,m)*(1./max(.5+.5*s/z,.06)-1.));
  }
}
float handByte(uint w,int i){return float((w>>uint(8*(i&3)))&255u);}
float handTubeAt(int i){return ${f(LOW)}+handByte(handR[i>>4][(i>>2)&3],i)*${f((HIGH-LOW)/255)};}
float handFlatAt(int s,int i,int j){int k=i*${WIDE}+j;return ${f(DOWN)}+handByte(handH[${Math.ceil(WIDE*WIDE/16)}*s+(k>>4)][(k>>2)&3],k)*${f((UP-DOWN)/255)};}
vec4 handTube(int i,vec3 x){ // which way is out of this bone's skin, and how deep x lies in it
  vec3 d=handBy(handG[i]*vec4(-1.,-1.,-1.,1.),x-handT[i].xyz)-handA[i].xyz,w=handW[i].xyz;float t=dot(d,w),L=handA[i].w;vec3 v=d-clamp(t,0.,L)*w;float r=length(v),over=max(t-L,0.);
  vec2 q=vec2(dot(v,handE[i]),dot(v,cross(w,handE[i])));float c=(abs(q.x)+abs(q.y)>1e-4?atan(q.y,q.x)*${f(1/TURN)}:0.)*${ROUND}.;if(c<0.)c+=${ROUND}.;
  float g=handW[i].w>.5?(over>0.?${ALONG-CAP-1}.+atan(over,length(q))*${f(CAP/(Math.PI/2))}:clamp(t/L,0.,1.)*${ALONG-CAP-1}.):clamp(t/L,0.,1.)*${ALONG-1}.;
  int a=min(int(g),${ALONG-2}),b=int(c)%${ROUND},e=(b+1)%${ROUND},o=${ALONG*ROUND}*i+${ROUND}*a;float s=fract(c);
  return vec4(handBy(handG[i],v/max(r,1e-4)),mix(mix(handTubeAt(o+b),handTubeAt(o+e),s),mix(handTubeAt(o+${ROUND}+b),handTubeAt(o+${ROUND}+e),s),g-float(a))-r);
}
float handFlat(int s,vec3 x){
  vec3 d=x-handP[4*s];vec2 at=vec2(dot(d,handP[4*s+1]),dot(d,handP[4*s+2])),lo=handSpan[s].xy,hi=handSpan[s].zw,g=clamp((at-lo)/(hi-lo),0.,.999999)*${WIDE-1}.,u=fract(g),out_=max(max(lo-at,at-hi),0.);float h=dot(d,handP[4*s+3]);int i=int(g.x),j=int(g.y);
  return h>-4.?mix(mix(handFlatAt(s,i,j),handFlatAt(s,i,j+1),u.y),mix(handFlatAt(s,i+1,j),handFlatAt(s,i+1,j+1),u.y),u.x)-h-1.5*(out_.x+out_.y):-30.;
}
#endif`
}

const code=`#ifdef USE_SKINNING
if(handIs.x>.5&&handOn>.5){
  int is=int(handIs.x)-1,p=is&15,s=(is>>4)&1,in_=((is>>5)&7)-1,first=handFirst[s],at=15*s,f=p>0?(p-1)/3:-1,k=p>0?(p-1)%3:-1;float had=fract(handIs.x)*16.;
  mat4 H=getBoneMatrix(float(first)),move=mat4(0.);float all[5]=float[5](0.,0.,0.,0.,0.);vec2 part=vec2(0.); // how much of the skin here hangs on each finger, and on the thumb beyond its first and second joint
  for(int i=0;i<4;i++){int b=int(skinIndex[i]+.5)-first-1;if(b>=0&&b<20){float w=skinWeight[i];all[b/4]+=w;if(b<4)part+=w*vec2(b>0,b>1);move+=w*(H-getBoneMatrix(skinIndex[i]));}}
  vec3 y=position*1000.,x=y,n=normal;
  if(all[0]>1e-4){ // the ball of the thumb is soft all over: there each point turns by its share
    vec3 q=y,m=normal;if(all[0]>.5)handHinge(q,m,y,at+2,false);
    vec3 a=q,b=m;float mine=smoothstep(.55,.9,all[0]);handSoft(a,b,at+1,part.x);if(mine>0.)handHinge(q,m,y,at+1,false);q=mix(a,q,mine);m=mix(b,m,mine);
    handSoft(q,m,at,all[0]);x+=q-y;n+=m-normal;
  }
  int lanes=int(handIs.y);float much=fract(handIs.y)*1.002004,rest=1.-smoothstep(.1,.6,all[0]);
  if(lanes>0)for(int j=0;j<2;j++){
    int g=j==0?lanes/5:lanes%5;float l=(j==0?much:1.-much)*rest;if(g==0||l<.003)continue;
    vec3 q=y,m=normal;if(all[g]>.5){handHinge(q,m,y,at+3*g+2,false);handHinge(q,m,y,at+3*g+1,false);}
    handHinge(q,m,y,at+3*g,true);x+=l*(q-y);n+=l*(m-normal);
  }
  if((is&256)>0&&handOn<1.5){ // what presses together meets in the middle
    vec3 up=handP[4*s+3],was=x;float can=1.;
    for(int turn_=0;turn_<4;turn_++){
      vec4 U[15];for(int i=0;i<15;i++)U[i]=handTube(at+i,x);
      float P=handFlat(s,x),best=-1000.;vec4 own=vec4(up,P);vec3 way=up,out_=up;
      if(f>=0){own=U[3*f];if(U[3*f+1].w>own.w)own=U[3*f+1];if(U[3*f+2].w>own.w)own=U[3*f+2];}
      for(int g=0;g<5;g++)if(g!=f){
        vec4 q=U[3*g+2];if((f>=0||g>0)&&U[3*g+1].w>q.w)q=U[3*g+1];if(f>=0&&U[3*g].w>q.w)q=U[3*g];
        float d=q.w-own.w-(in_==g?had:0.);if(d>best){best=d;way=q.xyz;}
      }
      if(k==2||k==1&&f>0){float t=U[3*f+2].w;if(f>0)t=max(t,U[3*f+1].w);float d=P-t-(in_==5?had:0.);if(d>best){best=d;way=up;}}
      if(f>0&&k!=1){vec4 q=U[3*f+2-k];float d=q.w-U[3*f+k].w-(in_==6?had:0.);if(d>best){best=d;way=q.xyz;}}
      best+=${f(GAP)};if(best<=0.)break;
      if(turn_==0)can=1.-smoothstep(${f(DEEP[0])},${f(DEEP[1])},best);
      if(can<=0.)break;
      if(f<0){out_=way;way=normalize(way-2.*up);}else out_=way; // the palm gives way downwards, it is not pushed aside
      x+=way*clamp(best/max(dot(way,out_-own.xyz),.6),0.,4.);
    }
    was=x-was;x=x-was+was*min(can,${f(MOST)}/max(length(was),1e-4));
  }
  // The soft body mends the same joints in its own way (softbody.js). From the wrist on this here takes over.
  vec4 plain=skinWeight.x*(boneMatX*vec4(position,1.))+skinWeight.y*(boneMatY*vec4(position,1.))+skinWeight.z*(boneMatZ*vec4(position,1.))+skinWeight.w*(boneMatW*vec4(position,1.));
  float mine=max(smoothstep(${f(FROM[0])},${f(FROM[1])},dot(y-handP[4*s],handP[4*s+2])),smoothstep(.05,.5,all[0]));
  transformed+=mine*(plain.xyz-transformed)+(move*vec4(position,1.)).xyz+mat3(H)*(x-y)*.001;
  bend+=facing-normalize(normalize((turn+mat3(move))*normal)+mat3(H)*(n-normal))-mine*bend;
}
#endif`

export function hands({T,stage,u}){
  const {skeleton,body,tier}=stage,nothing={step(){},dispose(){}},names=skeleton.bones.map(b=>b.name),G=body.geometry,{position,normal,skinIndex,skinWeight}=G.attributes,n=position.count
  const M=new T.Matrix4(),pivot=skeleton.boneInverses.map(m=>new T.Vector3().setFromMatrixPosition(M.copy(m).invert()).toArray().map(x=>x*mm)),SIDES=['Left','Right']
  const first=SIDES.map(s=>names.indexOf(s+'Hand'))
  if(tier==='phone'||first.some((a,s)=>a<0||FINGERS.some((F,g)=>[0,1,2,3].some(k=>names[a+1+4*g+k]!==`${SIDES[s]}Hand${F}${k+1}`))))return nothing
  const X=v=>[position.getX(v)*mm,position.getY(v)*mm,position.getZ(v)*mm],N=v=>[normal.getX(v),normal.getY(v),normal.getZ(v)],part=new Int8Array(n).fill(-1),share=new Map(),is=new Float32Array(2*n),lists=[[],[]]
  for(let v=0;v<n;v++){
    let b=0;const w=[0,0,0,0,0];let s=-1
    for(let i=0;i<4;i++){const j=skinIndex.getComponent(v,i),q=skinWeight.getComponent(v,i);if(q>skinWeight.getComponent(v,b))b=i;if(q>0)for(let t=0;t<2;t++)if(j>=first[t]&&j<first[t]+21){s=t;if(j>first[t])w[(j-first[t]-1)>>2]+=q}}
    if(s<0)continue
    const q=skinIndex.getComponent(v,b)-first[s]-1;part[v]=q<0||q>=20?0:1+3*(q>>2)+Math.min(q&3,2);share.set(v,w);lists[s].push(v)
  }
  const part_=(v,g)=>part[v]>0&&((part[v]-1)/3|0)===g&&(part[v]-1)%3>0
  const both=lists.map((own,s)=>{
    const P=k=>pivot[names.indexOf(SIDES[s]+'Hand'+k)],way=s?-1:1,A=axes(X,N,part,own,P,way),true_=k=>{const F=FINGERS.findIndex(F=>k.startsWith(F)),i=+k.slice(-1);return F<0||i===4?P(k):A[3*F+i-1].q},h=measure(X,N,part,own,true_,way),{palm}=h
    A.forEach((j,i)=>{const F=FINGERS[i/3|0],k=i%3,long=k=>len(sub(true_(F+(k+1)),k?true_(F+k):P('')));Object.assign(j,k?{before:GIVES[k][0]*long(k),past:GIVES[k][1]*long(k+1)}:{before:GIVES[0][0],past:GIVES[0][1]})
      j.way=k?unit(more(unit(sub(true_(F+(k+2)),j.q)),unit(sub(j.q,true_(F+k))),1)):unit(sub(true_(F+(k+2)),j.q))})
    A.forEach((j,i)=>{const g=i/3|0,to={1:2,4:3}[g];j.outer=!(i%3)&&to?Math.sign(dot(cross(j.way,unit(more(flat_(P,way),j.way,-dot(flat_(P,way),j.way)))),sub(j.q,A[3*to].q)))*(g===4?2:1):0}) // the first and the last knuckle have a neighbour on one side only
    const hand=P(''),roads=[1,2,3,4].map(g=>({q:A[3*g].q,w:unit(sub(A[3*g].p,hand))}))
    for(const v of own){
      const x=X(v),w=share.get(v),g=roads.map(r=>{const d=sub(x,r.q),t=dot(d,r.w);return Math.exp(-(dot(d,d)-t*t)/LANE/LANE)+1e-9}),sum=g.reduce((a,b)=>a+b,0),left=clamp(1-w[1]-w[2]-w[3]-w[4],0,1)
      const lane=g.map((q,i)=>w[i+1]+left*q/sum),top=[0,1,2,3].sort((a,b)=>lane[b]-lane[a]),near=top.slice(0,2).some(i=>w[i+1]>0||lane[i]>.003&&dot(sub(x,roads[i].q),roads[i].w)>-32)
      if(near)is[2*v+1]=5*(top[0]+1)+(lane[top[1]]>.003?top[1]+1:0)+Math.min(lane[top[0]]/(lane[top[0]]+lane[top[1]]),1)*.998
      const does=w[0]>0||near||dot(sub(x,hand),palm.y)>FROM[0];let touches=part[v]>0||dot(N(v),palm.z)>.35,had=0,at=0 // of the hand itself only what faces the fingers
      if(touches){
        const {U,palm:P}=deep(h,x),g=part[v]?(part[v]-1)/3|0:-1,k=part[v]?(part[v]-1)%3:-1,mine=g<0?P:whole(U,g),there=FINGERS.map((_,o)=>o===g?-9:(g<0?free(U,o):whole(U,o))-mine)
        there.push(k===2||k===1&&g>0?P-free(U,g):-9,g>0&&k!==1?U[3*g+2-k]-U[3*g+k]:-9)
        if(mine<-1.5)touches=false // skin that the numbers do not describe stays as it is
        else{at=there.reduce((b,d,i)=>d>there[b]?i:b,0);had=clamp(there[at]+GAP,0,15.9)}
      }
      if(does||touches)is[2*v]=1+part[v]+16*s+(had>0?32*(at+1)+Math.round(had/16*2048)/2048:0)+(touches?256:0)
    }
    // For what the hand does by itself: some points of the inner side of each finger's last two bones, the ends of the fingers and how thick they are.
    const across=unit(sub(P('Pinky1'),P('Index1'))),tips=FINGERS.map((F,g)=>{const all=own.filter(v=>part_(v,g)&&dot(N(v),h.bones[3*g+(part[v]-1)%3].e)>.2);return all.filter((_,i)=>i%Math.ceil(all.length/28)===0).map(v=>[(part[v]-1)%3,X(v)])})
    const thick=FINGERS.map((_,g)=>{const R=h.bones[3*g+1].R,c=ROUND/4;let sum=0;for(let r=1;r<ALONG-1;r++)sum+=R[r*ROUND+c]+R[r*ROUND+3*c];return sum/(ALONG-2)/2})
    return {...h,axes:A,first:first[s],P,hand,across,tips,thick,ends:FINGERS.map(F=>P(F+4))}
  })
  G.setAttribute('handIs',new T.BufferAttribute(is,2))
  const on=u.handOn={value:1};for(const k of ['handTurn','handAt','handG','handT'])u[k]={value:new Float32Array(120)}
  const uniforms=Object.fromEntries(['handOn','handTurn','handAt','handG','handT'].map(k=>[k,u[k]])),off=stage.deform('skin',{uniforms,pars:pars(both),code})
  // How each joint is turned against the bone before it, and from that where every bone of a finger comes to lie in the hand's own resting frame.
  const Q=new T.Quaternion(),turnOf=i=>{Q.setFromRotationMatrix(M.extractRotation(skeleton.bones[i].matrixWorld));return [Q.x,Q.y,Q.z,Q.w]}
  const place=(h,g,turns)=>{
    let G=[0,0,0,1],o=h.hand,p0=h.hand;const out=[]
    for(let k=0;k<3;k++){
      const j=h.axes[3*g+k],q=turns[3*g+k],a=2*Math.atan2(len(q.slice(0,3)),q[3]),to=DEPTH[g?1:0][k]?step(MOVES[0],MOVES[1],a):0,p=j.p.map((c,m)=>c+to*(j.q[m]-c))
      o=o.map((v,i)=>v+by(G,sub(p,p0))[i]);G=times(G,q);const r=by(G,p);out.push({a,p,o,G,T:sub(o,r)});p0=p
    }
    out.end=more(by(G,sub(h.ends[g],p0)),o,1);return out
  }
  const posed=(place,points)=>points.map(([k,x])=>more(by(place[k].G,x),place[k].T,1))
  // What a hand does by itself, whatever the clip says. None of it touches the skeleton.
  function manners(h,turns,at){
    // Two neighbours never run through each other: whose bones come too near is moved aside, both by half.
    for(let g=1;g<4;g++){
      const A=[at[g][1].o,at[g][2].o,at[g].end],B=[at[g+1][1].o,at[g+1][2].o,at[g+1].end],need=APART*(h.thick[g]+h.thick[g+1]);let gap=99
      for(const [P,S] of [[A,B],[B,A]])for(const p of P)for(let k=0;k<2;k++){const l=sub(S[k+1],S[k]),t=clamp(dot(sub(p,S[k]),l)/dot(l,l),0,1);gap=Math.min(gap,len(sub(p,more(S[k],l,t))))}
      if(gap<need)for(const [f,side] of [[g,-1],[g+1,1]]){
        const arm=sub(at[f][2].o,at[f][0].o),long=len(arm),sign=Math.sign(dot(cross(h.palm.z,arm),h.across))*side
        turns[3*f]=times(spin(h.palm.z,sign*Math.min((need-gap)/2/long/DEG,14)),turns[3*f]);at[f]=place(h,f,turns)
      }
    }
    // A finger that closes stops where its skin meets the palm.
    for(let g=1;g<5;g++)if(at[g][0].a+at[g][1].a+at[g][2].a>150*DEG){
      const own=turns.slice(3*g,3*g+3),press=s=>{own.forEach((q,k)=>turns[3*g+k]=between(ZERO,q,s));at[g]=place(h,g,turns);return Math.max(...posed(at[g],h.tips[g]).map(x=>inPalm(h.palm,x)))}
      if(press(1)>PRESS){let a=.6,b=1;for(let i=0;i<6;i++){const m=(a+b)/2;if(press(m)>PRESS)b=m;else a=m}press(a)}
    }
    // The thumb lies on what it meets.
    const reach=at[0].end;if([1,2,3].some(g=>[at[g][1].o,at[g][2].o,at[g].end].some(p=>len(sub(p,reach))<30))){
      const own=turns[2],line=h.bones[2].o,pad=h.tips[0].filter(p=>p[0]===2),others=[1,2,3].flatMap(g=>[0,1,2].map(k=>({b:h.bones[3*g+k],q:back(at[g][k].G),t:at[g][k].T})))
      const deep=a=>{turns[2]=times(spin(line,a),own);at[0]=place(h,0,turns);let best=-20;for(const x of posed(at[0],pad))for(const o of others)best=Math.max(best,inBone(o.b,by(o.q,sub(x,o.t))));return best-LIES[1]}
      const now=deep(0),shut=step(150*DEG,230*DEG,Math.min(...[1,2].map(g=>at[g][0].a+at[g][1].a+at[g][2].a))),end=now<0?LIES[0]*shut*(1-step(4,9,-now)):0
      if(end){let a=0,b=end;if(deep(end)<=0)a=end;else for(let i=0;i<6;i++){const m=(a+b)/2;if(deep(m)>0)b=m;else a=m}deep(a)}
    }
  }
  const api={uniforms,both,step(){
    both.forEach((h,s)=>{
      const turns=[];let last=null
      for(let i=0;i<15;i++){if(i%3===0)last=turnOf(h.first);const now=turnOf(h.first+1+4*(i/3|0)+i%3),q=times(back(last),now);turns.push(q[3]<0?q.map(x=>-x):q);last=now}
      const at=FINGERS.map((_,g)=>place(h,g,turns));manners(h,turns,at)
      at.forEach((f,g)=>f.forEach((b,k)=>{const i=4*(15*s+3*g+k),q=turns[3*g+k],l=len(q.slice(0,3));u.handTurn.value.set(l>1e-7?[q[0]/l,q[1]/l,q[2]/l,b.a]:[1,0,0,0],i);u.handAt.value.set(b.p,i);u.handAt.value[i+3]=h.axes[3*g+k].outer;u.handG.value.set(b.G,i);u.handT.value.set(b.T,i)}))
    })
  },dispose(){off();G.deleteAttribute('handIs');for(const k in uniforms)delete u[k]}}
  api.step()
  return api
}
