// The lower jaw as one hinge. Where it is follows from where the face has carried the underside of the chin, so teeth and skin cannot part.
// Opening turns about a point 32 mm below the jaw joint, which is the joint turning and sliding forward together, as measured in people.

import * as T from 'three'

const DEG=Math.PI/180,clamp=(x,a,b)=>Math.min(b,Math.max(a,x))
export const WIDEST=34 // degrees
const CLOSED=1 // degrees past touching that a film may ask for where its teeth are together. They cannot go there, but aiming at the touch itself leaves half of all closed moments a little open

// Weights for each column of the aims, so that every row of numbers times them comes near its aim. Few rows, many numbers: small weights are preferred,
// and a row that is less sure may miss its aim by more. Solves (R R' + soft) k = aims, weights = R' k.
export function ridge(rows,aims,sure,soft=.08){
  const n=rows.length,m=aims[0].length,A=rows.map((r,i)=>rows.map((q,j)=>{let s=0;for(let k=0;k<r.length;k++)s+=r[k]*q[k];return s+(i===j?soft/sure[i]:0)})),b=aims.map(a=>[...a])
  for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){const f=A[j][i]/A[i][i];if(!f)continue;for(let k=i;k<n;k++)A[j][k]-=f*A[i][k];for(let k=0;k<m;k++)b[j][k]-=f*b[i][k]}
  for(let i=n-1;i>=0;i--)for(let k=0;k<m;k++){for(let j=i+1;j<n;j++)b[i][k]-=A[i][j]*b[j][k];b[i][k]/=A[i][i]}
  return aims[0].map((_,c)=>{const w=new Float32Array(rows[0].length);rows.forEach((r,i)=>{for(let k=0;k<r.length;k++)w[k]+=b[i][c]*r[k]});return w})
}

// How soft that should be: whichever softness would have foretold each sure row best from all the others. Two dozen expressions want little of it, many moments of speech more.
export function softest(rows,aims,sure,tries=[.08,.3,1,3]){
  const n=rows.length,m=aims[0].length,known=sure.flatMap((s,i)=>s===1?[i]:[]);if(known.length<8)return tries[0]
  const near=rows.map(r=>rows.map(q=>{let s=0;for(let k=0;k<r.length;k++)s+=r[k]*q[k];return s}))
  let best=Infinity,out=tries[0]
  for(const soft of tries){
    const A=near.map((r,i)=>[...r.map((v,j)=>v+(i===j?soft/sure[i]:0)),...rows.map((_,j)=>+(i===j)),...aims[i]]),W=2*n+m // the matrix, its inverse, and what it makes of the aims
    for(let i=0;i<n;i++){const d=1/A[i][i];for(let k=i;k<W;k++)A[i][k]*=d;for(let j=0;j<n;j++)if(j!==i){const f=A[j][i];if(f)for(let k=i;k<W;k++)A[j][k]-=f*A[i][k]}}
    let miss=0;for(const i of known)for(let c=0;c<m;c++)miss+=(A[i][2*n+c]/A[i][n+i])**2
    if(miss<best)best=miss,out=soft
  }
  return out
}

// What moments that have been seen say about one that has not: each as much as it is like it. A straight line over the face's numbers went on past everything it had been taught and
// drew the lips of a broad smile three millimetres down. This lets go instead, and far from all of them says nothing. like: what each moment looks like, as numbers whose distance
// means something (millimetres), aims: what was asked for there, sure: how far to trust it. WIDE, SOFT: chosen on the films of ciara-v8 by leaving out eight whole ones.
const WIDE=6,SOFT=.125
export class Taught{
  constructor(like,aims,sure){
    const n=this.n=like.length,f=this.f=like[0].length,m=this.m=aims[0].length,K=Array.from({length:n},()=>new Float64Array(n)),W=aims.map(a=>Float64Array.from(a))
    this.like=new Float32Array(n*f);like.forEach((q,i)=>this.like.set(q,i*f))
    for(let i=0;i<n;i++)for(let j=0;j<=i;j++){let d=0;for(let k=0;k<f;k++)d+=(like[i][k]-like[j][k])**2;K[i][j]=Math.exp(-d/(2*WIDE*WIDE))+(i===j?SOFT/sure[i]+1e-9:0)}
    for(let i=0;i<n;i++)for(let j=0;j<=i;j++){const a=K[i],b=K[j];let s=a[j];for(let k=0;k<j;k++)s-=a[k]*b[k];a[j]=i===j?Math.sqrt(Math.max(s,1e-12)):s/b[j]} // Cholesky
    for(let i=0;i<n;i++){const a=K[i],w=W[i];for(let j=0;j<i;j++){const v=a[j],q=W[j];if(v)for(let c=0;c<m;c++)w[c]-=v*q[c]}for(let c=0;c<m;c++)w[c]/=a[i]}
    for(let i=n-1;i>=0;i--){const w=W[i];for(let c=0;c<m;c++)w[c]/=K[i][i];for(let j=0;j<i;j++){const v=K[i][j],q=W[j];if(v)for(let c=0;c<m;c++)q[c]-=v*w[c]}}
    this.weight=new Float32Array(n*m);W.forEach((w,i)=>this.weight.set(w,i*m))
  }
  static from(o){return Object.assign(Object.create(Taught.prototype),o)}
  say(at,out){
    const {n,f,m,like,weight}=this;out.fill(0)
    for(let i=0,o=0;i<n;i++,o+=f){let d=0;for(let k=0;k<f;k++){const e=at[k]-like[o+k];d+=e*e}if(d>16*WIDE*WIDE)continue;const w=Math.exp(-d/(2*WIDE*WIDE));for(let c=0,q=i*m;c<m;c++)out[c]+=w*weight[q+c]}
    return out
  }
}

// Going through all films of a person takes half a minute, so what jaw and lips learn from them is worked out once (mouth_learn.py) and read from one file: a line of
// JSON that says what follows, then the numbers. `of` tells which mouth it was learned for. For another one the page learns by itself again, and says so.
const LEARNS=1 // one more whenever the learning itself changes
export function mark({about,portrait}){
  const {sections,hues,tint_of,deepen,hue,...lies}=portrait??{};let h=2166136261
  for(const c of JSON.stringify([LEARNS,about.moods,about.pivot,about.shut,about.arrays,lies]))h=Math.imul(h^c.charCodeAt(0),16777619)
  return (h>>>0).toString(16)
}
export function pack(of,{jaw,lips},about={}){
  const parts=[],put=a=>{const at=parts.reduce((s,p)=>s+p.length,0);parts.push(Float32Array.from(a));return [at,a.length]},taught=t=>t&&{n:t.n,f:t.f,m:t.m,like:put(t.like),weight:put(t.weight)}
  const head={of,...about,pull:jaw.pull?.map(put)??null,fix:taught(lips.fix),thick:taught(lips.thick),drop:lips.drop&&{w:lips.drop.w,add:put(lips.drop.add)},crest:[...lips.crest]}
  let text=JSON.stringify(head);text+=' '.repeat((4-(new TextEncoder().encode(text).length+1)%4)%4)+'\n'
  return new Blob([text,...parts])
}
export function unpack(raw){
  const bytes=new Uint8Array(raw),end=bytes.indexOf(10)+1,head=JSON.parse(new TextDecoder().decode(bytes.subarray(0,end))),all=new Float32Array(raw,end),get=([at,n])=>all.subarray(at,at+n),taught=t=>t&&Taught.from({...t,like:get(t.like),weight:get(t.weight)})
  return {...head,pull:head.pull?.map(get)??null,fix:taught(head.fix),thick:taught(head.thick),drop:head.drop&&{w:head.drop.w,add:get(head.drop.add)}}
}

export class Jaw{
  constructor(data,rest,hinge){
    const {about,chin}=data
    this.pivot=new T.Vector3().fromArray(about.pivot)
    this.hinge=hinge
    this.chin=chin
    this.chinRest=new T.Vector3()
    for(const v of chin)this.chinRest.add(new T.Vector3(rest[4*v],rest[4*v+1],rest[4*v+2]))
    this.chinRest.divideScalar(chin.length)
    this.table=data.shut;this.forwards=about.shut.forward;this.sides=about.shut.side
    this.open=0;this.forward=0;this.side=0   // degrees, metres, metres: what the teeth do
    this.turn=new T.Matrix3();this.move=new T.Vector3() // resting body space: p -> turn*p+move
    this.q=new T.Quaternion();this.shift=new T.Vector3() // the same for the jaw bone, which turns about its own place
  }

  // Degrees at which teeth touch, for this forward and sideways place. Negative is further closed than at rest.
  touching(f,s){
    const {forwards:F,sides:S,table}=this,at=(a,v)=>{let i=0;while(i<a.length-2&&v>a[i+1])i++;return [i,clamp((v-a[i])/(a[i+1]-a[i]),0,1)]}
    const [i,a]=at(F,f),[j,b]=at(S,s),g=(m,n)=>table[m*S.length+n]
    return (1-a)*((1-b)*g(i,j)+b*g(i,j+1))+a*((1-b)*g(i+1,j)+b*g(i+1,j+1))
  }

  // Which turn and forward slide put the chin where the face wants it.
  read(chin,out={}){
    const {pivot:P,chinRest:C}=this,ay=C.y-P.y,az=C.z-P.z,by=ay+chin.y,bz=az+chin.z,r2=ay*ay+az*az
    const f=bz-Math.sqrt(Math.max(1e-6,r2-by*by)),slide=clamp(.6*f,-.0005,.004)
    out.open=(Math.atan2(bz-slide,by)-Math.atan2(az,ay))/DEG
    out.forward=slide;out.side=clamp(chin.x,-.006,.006)
    return out
  }

  // In an expression the skin of the chin is pulled as well, so the chin alone puts the lower teeth in the wrong place: her surprised face would hang
  // open eight degrees where her pictures show five. `measured` holds how far the teeth are apart in each expression this person was seen in
  // (mouth_moods.py). From those a small sum over the face's own numbers is learned that corrects the reading, and that says nothing about movements
  // which are the jaw's own. shape(name) gives the numbers of one expression, chinOf(numbers, out) where they take the chin. spoken: moments out of this
  // person's talking films (mouth_film.py), each with its own numbers. There the teeth are known where both rows were found, and guessed from the chin elsewhere.
  learn(measured,names,shape,chinOf,rest,spoken=[],known=null){
    if(known){this.pull=known.pull;return}
    const rows=[],aims=[],sure=[],c=new T.Vector3(),low=this.touching(0,0)
    for(const n of names){
      const s=shape(n);if(!s)continue
      const seen=n==='JawOpen'?null:measured?.[n] // an opening jaw is the jaw's own movement
      if(seen?.open!=null){const r=this.read(chinOf(s,c),{});rows.push(s);aims.push([Math.max(low,seen.open-rest)-r.open,-1e3*r.forward,-1e3*r.side]);sure.push(1)}
      else if(measured&&(n==='JawOpen'||!(n in measured)))rows.push(s),aims.push([0,0,0]),sure.push(.5)
    }
    for(const f of spoken){const r=this.read(chinOf(f.shape,c),{});rows.push(f.shape);aims.push([Math.max(low-CLOSED,f.open-rest)-r.open,-1e3*r.forward,-1e3*r.side]);sure.push(f.jaw_seen??(f.support<1.5&&f.lower_places>=20)?1:.4)}
    this.taught={rows,aims,sure};this.pull=sure.includes(1)?ridge(rows,aims,sure,softest(rows,aims.map(a=>[a[0]]),sure)):null
  }
  // still: the part of the numbers that is only how this person's face rests. The sculpt and the portrait know that better than any expression does.
  correct(psi,row,out,still){if(this.pull){const [a,f,d]=this.pull.map(w=>{let s=0;for(let k=0;k<w.length;k++)s+=w[k]*(psi[row+k]-(still?still[row+k]:0));return s});out.open+=clamp(a,-12,12);out.forward+=clamp(f,-4,4)*1e-3;out.side+=clamp(d,-4,4)*1e-3}return out}

  pose(open,forward,side){
    const E=this.E??=new T.Euler(),M=this.M??=new T.Matrix4(),v=this.v??=new T.Vector3()
    this.open=open;this.forward=forward;this.side=side
    this.q.setFromEuler(E.set(open*DEG,side/.09,0,'YXZ'))
    this.turn.setFromMatrix4(M.makeRotationFromQuaternion(this.q))
    this.move.copy(this.pivot).sub(v.copy(this.pivot).applyMatrix3(this.turn));this.move.z+=forward
    this.shift.copy(this.move).add(v.copy(this.hinge).applyMatrix3(this.turn)).sub(this.hinge)
  }

  // Settles what face, speech and sliders ask for against what teeth allow.
  settle(asked,{close=0,forward=0,side=0}){
    const f=clamp(asked.forward+.005*forward,-.001,.0055),s=clamp(asked.side+.005*side,-.006,.006),least=this.touching(Math.max(0,f),s)
    let a=clamp(asked.open,least,WIDEST)
    a+=(least-a)*close
    this.pose(a,f,s)
    this.closed=a<=least+.02
  }
}
