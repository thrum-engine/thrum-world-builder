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
  learn(measured,names,shape,chinOf,rest,spoken=[]){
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
