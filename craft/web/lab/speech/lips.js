// From millimetres to a mouth. A sound asks for lips this far apart, corners this far in, a jaw this low; here the most likely face that does it is
// found among all faces Google's head model knows. Then the lips are closed exactly for m, b, p, and the lower lip laid on this character's own
// front teeth for f and v, whatever mood the face is in. Pure numbers in and out, so it also runs in Node.
//
// Everything is linear: a face is 64 numbers, and each number moves each point of the lips a fixed distance. So "touch" is a small set of
// equations, solved once when the character arrives; closing the lips then costs one multiplication a frame.

const STATIONS=7,AXES={x:0,y:1,z:2}
// f and v, in mm. The lower lip hardly leaves its place: its inside comes to rest on the cutting edge of the upper front teeth, its rim stands ABOVE
// that edge and AHEAD of it. The upper lip rises by LIFT, and the lips stay almost shut towards the corners. When the mouth feature is there, it
// sets the last bit itself, on the teeth it has fitted.
const ABOVE=1,AHEAD=.3,LIFT=1.8,ASIDE=[.2,.8]
const FLAT=.5 // corners pulled out by 1 mm draw the lips this much flatter against the teeth
const RAISE=2.2 // as soon as the mouth opens, the upper lip goes up by this much and shows the teeth, for a wide “ah” as for a “t”. Rounded lips come down a little instead

// The places on the lips, read from the shared file: rows(k numbers) of mm per number.
export class Lips{
  // space: what loadFace() of face.js returns as `space`. rest: the body's resting vertices. teeth: the upper teeth's. All in metres.
  constructor(space,rest,teeth){
    const {about,low,face,where,measures}=space,n=this.n=about.regions.low[0],first=this.first=about.numbers.length-n,points=low.length/3/n
    const slots=new Map();face.forEach((v,i)=>slots.set(v,where[3*i+2]))
    this.move=(place,axis)=>{
      const v=about.places[place],s=slots.get(v),out=new Float64Array(n)
      if(s===undefined||s<0)throw new Error(`The face data does not hold “${place}”.`)
      for(let k=0;k<n;k++)out[k]=low[3*(points*k+s)+AXES[axis]]*about.scale[first+k]*1000
      return out
    }
    this.at=(place,axis)=>rest[3*about.places[place]+AXES[axis]]*1000
    const m=about.measures.indexOf('jaw drop'),drop=this.drop=Float64Array.from({length:n},(_,k)=>measures[m*about.numbers.length+first+k])
    const jaw=about.shapes.indexOf('JawOpen'),c=about.channels.indexOf('jaw')
    this.jawShape=Float64Array.from({length:n},(_,k)=>space.shapes[(jaw*about.channels.length+c)*about.numbers.length+first+k]) // JawOpen = 1
    this.jawMm=about.jaw_mm
    const less=(a,b)=>a.map((v,k)=>v-b[k]),mean=(...r)=>r[0].map((_,k)=>r.reduce((s,q)=>s+q[k],0)/r.length)
    const gapY=[],gapZ=[]
    for(let i=0;i<STATIONS;i++){gapY.push(less(this.move('rimUp'+i,'y'),this.move('rimLow'+i,'y')));gapZ.push(less(this.move('rimUp'+i,'z'),this.move('rimLow'+i,'z')))}
    Object.assign(this,{gapY,gapZ})

    // ---- shaping: opening, corners, forward, jaw. The nose stays where it is; the rest of the face does what faces do.
    const hold=(names,axes,loose)=>names.flatMap(p=>[...axes].map(a=>[this.move(p,a),loose]))
    this.shaper=new Fit([
      [drop,.2],[mean(gapY[2],gapY[3],gapY[4]),.2],[this.move('mouthLeft','x'),.4],[this.move('mouthRight','x').map(v=>-v),.4],
      [this.move('lipTop','z'),.4],[this.move('lipBottom','z'),.4],[mean(gapY[0],gapY[6]),.4],[less(this.move('mouthLeft','y'),this.move('mouthRight','y')),.3],
      [mean(...[2,3,4].map(i=>this.move('rimUp'+i,'y'))),.3],...hold(['nose'],'xyz',.5)])
    // ---- closing: the lips meet along their whole width as they do at rest; corners, cheeks and chin stay
    const still=[...hold(['mouthLeft','mouthRight','cheekLeft','cheekRight','alarLeft','alarRight'],'xyz',.5),...hold(['chin'],'xyz',1),[drop,.15],...hold(['lipTop','lipBottom'],'z',.6)]
    this.closer=new Fit([...gapY.map(r=>[r,.04]),...gapZ.map(r=>[r,.12]),...still])
    // ---- lower lip to the edge of the upper front teeth
    this.tucked=[2,3,4]
    this.tuckRows=this.tucked.flatMap(i=>[this.move('rimLow'+i,'y'),this.move('rimLow'+i,'z')])
    this.tuckGoals=new Float64Array(this.tuckRows.length+7)
    const above=[...this.tucked.map(i=>this.move('rimUp'+i,'y')),gapY[0],gapY[1],gapY[5],gapY[6]]
    this.tuckGoals.set([LIFT,LIFT,LIFT,ASIDE[0],ASIDE[1],ASIDE[1],ASIDE[0]],this.tuckRows.length)
    this.tucker=new Fit([...this.tuckRows.map(r=>[r,.08]),...above.map(r=>[r,.3]),...hold(['mouthLeft','mouthRight','cheekLeft','cheekRight','alarLeft','alarRight'],'xyz',.8),[drop,.15]])
    this.tuckRows.push(...above)
    // ---- what the jaw does to the lips by itself, per mm: it swings back as it drops, and takes the lower lip along
    const follow=(place,axis)=>{const m=this.move(place,axis);let s=0;for(let k=0;k<n;k++)s+=m[k]*this.jawShape[k];return s/this.jawMm}
    this.swing=[follow('lipTop','z'),follow('lipBottom','z')]
    this.bite(teeth)
    this.wide=(this.at('mouthLeft','x')-this.at('mouthRight','x'))/49 // this mouth against the average one
    this.want=new Float64Array(12);this.miss=new Float64Array(64)
  }

  // These upper teeth, in metres: how far the rim of the lower lip has to go for f and v. Call again when somebody fits better teeth.
  bite(teeth,above=ABOVE,ahead=AHEAD){
    const edge=edgeOf(teeth,this.at('rimUp3','x'))
    this.tucked.forEach((i,k)=>{const e=edge(this.at('rimLow'+i,'x'));this.tuckGoals[2*k]=e.y+above-this.at('rimLow'+i,'y');this.tuckGoals[2*k+1]=e.z+ahead-this.at('rimLow'+i,'z')})
  }

  // {jaw, open, wide, forward} in mm on an average mouth -> 64 numbers. wide: each corner outwards. forward: pushed out, beyond what the jaw does.
  shape(g,out){
    const w=this.want,s=this.wide,round=Math.min(1,Math.max(0,-g.wide/3.5)),ahead=(g.forward-FLAT*Math.max(0,g.wide))*s
    const up=(RAISE*(1-Math.exp(-Math.max(0,g.open)/2.5))+.2*Math.max(0,g.wide))*(1-round)-round
    w[0]=g.jaw;w[1]=(g.open+.8*Math.max(0,up))*s;w[2]=w[3]=g.wide*s;w[4]=ahead+this.swing[0]*g.jaw;w[5]=ahead+this.swing[1]*g.jaw;w[8]=up*s
    // Near the corners two thirds as far apart as in the middle. Rounding brings them together there: quite for a small "oo", less for a wide "or".
    w[6]=w[1]*Math.max(0,.66-.18*Math.max(0,-g.wide)*Math.min(1,Math.max(.35,1.5-g.open/10)))
    out.fill(0)
    return this.shaper.add(w,1,out)
  }

  // Adds to `out` what closes the lips (seal, press) or lays the lower lip on the teeth (tuck), given that `base` is there as well.
  touch(out,base,seal,press,tuck,recorded=0){
    const {n,miss}=this,dot=r=>{let s=0;for(let k=0;k<n;k++)s+=r[k]*(out[k]+base[k]);return s}
    if(seal<=0&&tuck<=0)return out
    const a=Math.min(1,seal),b=Math.min(1-a,tuck)
    miss.fill(0)
    for(let i=0;i<STATIONS;i++){miss[i]=-.45*press-dot(this.gapY[i]);miss[STATIONS+i]=-dot(this.gapZ[i])}
    const other=(this.other??=new Float64Array(64)).fill(0)
    if(b>0)for(let i=0;i<this.tuckRows.length;i++)other[i]=(this.tuckGoals[i]-dot(this.tuckRows[i]))*(i<2*this.tucked.length?1:1-recorded)
    if(a>0)this.closer.add(miss,a,out)
    if(b>0)this.tucker.add(other,b,out)
    return out
  }

  // What a face does to the lips, in mm: the opening at seven places, how far the lower lip is from the edge of the teeth, the jaw.
  read(psi){
    const dot=r=>{let s=0;for(let k=0;k<this.n;k++)s+=r[k]*psi[k];return s}
    const t=this.tuckRows.map((r,i)=>dot(r)-this.tuckGoals[i])
    return {gap:this.gapY.map(dot),depth:this.gapZ.map(dot),tooth:this.tucked.map((_,i)=>[t[2*i],t[2*i+1]]),jaw:dot(this.drop),wide:(dot(this.move('mouthLeft','x'))-dot(this.move('mouthRight','x')))/2,forward:(dot(this.move('lipTop','z'))+dot(this.move('lipBottom','z')))/2}
  }
}

// The most likely face in which each row comes out as wanted, to within its own looseness.
class Fit{
  constructor(rows){
    const m=rows.length,n=rows[0][0].length,A=rows.map(r=>r[0]),M=Array.from({length:m},(_,i)=>Float64Array.from({length:m},(_,j)=>{let s=i===j?rows[i][1]**2:0;for(let k=0;k<n;k++)s+=A[i][k]*A[j][k];return s}))
    // Gain = Aᵀ M⁻¹, by Cholesky.
    for(let i=0;i<m;i++)for(let j=0;j<=i;j++){let s=M[i][j];for(let k=0;k<j;k++)s-=M[i][k]*M[j][k];M[i][j]=i===j?Math.sqrt(s):s/M[j][j]}
    this.n=n;this.m=m;this.gain=new Float64Array(n*m)
    for(let c=0;c<n;c++){
      const x=Float64Array.from({length:m},(_,i)=>A[i][c])
      for(let i=0;i<m;i++){for(let k=0;k<i;k++)x[i]-=M[i][k]*x[k];x[i]/=M[i][i]}
      for(let i=m-1;i>=0;i--){for(let k=i+1;k<m;k++)x[i]-=M[k][i]*x[k];x[i]/=M[i][i]}
      this.gain.set(x,c*m)
    }
  }
  add(want,share,out){const {n,m,gain}=this;for(let c=0,q=0;c<n;c++){let s=0;for(let i=0;i<m;i++,q++)s+=gain[q]*(want[i]||0);out[c]+=share*s}return out}
}

// The cutting edge of the upper front teeth: the lowest points near the middle, as a function of x.
function edgeOf(teeth,middle){
  const P=[];let front=-Infinity
  for(let i=0;i<teeth.length;i+=3){const p=[teeth[i]*1000,teeth[i+1]*1000,teeth[i+2]*1000];if(Math.abs(p[0]-middle)<11){P.push(p);front=Math.max(front,p[2])}}
  const near=P.filter(p=>p[2]>front-6)
  return x=>{const q=near.filter(p=>Math.abs(p[0]-x)<3.5),y=Math.min(...q.map(p=>p[1])),low=q.filter(p=>p[1]<y+.35);return {y,z:low.reduce((s,p)=>s+p[2],0)/low.length}}
}
