import {biteLimits} from './tissue.js'

// Shape-preserving cubic interpolation on the time map of this performance. Samples
// are camera down, exposure of each row, space between biting edges and
// the measured opening along the lips. Heights are in millimetres.
export const SAMPLE_WIDTH=160 // clock or weight, measured rays and registered motion
const bound=u=>Math.max(0,Math.min(1,u))
export function observation(rows,t,strength,out,source=null){
  if(!rows?.length||!(strength>0)){
    if(out?.surface)out.surface=null
    return null
  }
  let i=0,j=rows.length-1
  while(j-i>1){
    const k=(i+j)>>1
    if(rows[k][0]<t)i=k
    else j=k
  }
  const a=rows[i],b=rows[j],u=b[0]>a[0]?bound((t-a[0])/(b[0]-a[0])):0
  out[0]=bound(strength)
  if(source&&a.length===SAMPLE_WIDTH&&b.length===SAMPLE_WIDTH&&a[104]>0&&b[104]>0){
    out.surface={source,i,j,u,count:rows.length,a,b}
  }else if(out.surface)out.surface=null
  // Older recordings have no observation of the lip/enamel boundary.
  // Never reuse a previous reading's contact when the buffer is shared.
  if(out.length>104&&a.length<SAMPLE_WIDTH)out[104]=0
  if(out.length>82&&a.length<=82)out[82]=-1
  if(out.length>83&&a.length<102)out[83]=0
  if(out.length>=104&&a.length<104){out[102]=0;out[103]=0}
  // Harmonic mean of successive secants. No overshoot at a closure.
  const pre=rows[Math.max(i-1,0)],post=rows[Math.min(j+1,rows.length-1)]
  const h=b[0]-a[0],x=a[0]-pre[0],y=post[0]-b[0]
  function velocity(p,q,u,v){
    if(!(u>0&&v>0&&p*q>0))return 0
    return 3*(u+v)*p*q/((u+2*v)*q*u+(2*u+v)*p*v)
  }
  for(let k=1;k<a.length;k++){
    const d=b[k]-a[k],l=velocity(a[k]-pre[k],d,x,h),r=velocity(d,post[k]-b[k],h,y)
    out[k]=a[k]+u*d+u*(1-u)*((1-u)*(h*l-d)-u*(h*r-d))
  }
  return out
}

// A guide describes which sounds might need contact. In a recorded
// performance an open space or a visible row at the centre rules out a
// full seal. Between frames let contact come and go on the lip clock.
function touching(mm){
  const s=bound(mm/TOUCH_MM)
  return 1-s*s*(3-2*s)
}
export function contact(d,goal,out={},capture=null){
  // The quick, unsegmented camera preview is for checking the recorded
  // motion itself. The audio alignment is a prediction, not a contact
  // measurement. It can be a whole vowel late in rapid connected speech.
  if(!d&&capture?.detail===false){
    out.seal=0;out.press=0;out.tuck=0
    return out
  }
  const {seal,press,tuck}=goal
  const w=d?bound(d[0]):0
  if(!w){out.seal=seal;out.press=press;out.tuck=tuck;return out}
  const enamel=bound(Math.max(d[5],d[7]))
  const opening=Math.max(0,d[25],d[26],d[27])
  const edge=d[82]>=0?bound(d[82]):null
  const shut=touching(opening)*(1-enamel)
  out.seal=seal+w*(shut-seal)
  out.press=press*(1-w*(1-shut))
  // For f/v the visible upper edge must reach the lower lip. Exposure
  // and aperture share the centre ray. A gap under the incisor, or the
  // opposing row in view, rules out pulling the lip up against it.
  const atEdge=(1-bound(d[7]))*(1-shut)*(edge??(bound(d[5])*touching(d[26]-d[4])))
  out.tuck=tuck*(1-w*(1-atEdge))
  return out
}

// The red-to-skin boundary has its own motion. Measure it on the posed
// surface after correcting the two inner edges. Do not prescribe a lip
// thickness or transfer this speaker's shape to an uncaptured syllable.
export function readBorder(lips,d,extra,cover,limit){
  if(lips.recordedRim)return
  if(d?.[104]>0)return followBorder(lips,d,extra,cover,limit)
  if(!cover||!lips.borderRing||!d||d.length<102||!(d[83]>0&&d[0]>0&&d[2]<-.5&&d[76]>.5))return
  const [U,L]=lips.now,N=U.length,mid=N>>1,axis=p=>d[76]*p.x+d[77]*p.y+d[78]*p.z
  const at=i=>(axis(U[i])+axis(L[i]))/2
  // The recorded strips cover the original camera rays. A tracker
  // refinement is free to move the actual corner outside that interval.
  const registered=d[102]<0&&d[103]>0
  const lo=registered?at(mid)+d[102]*.001:at(0),width=registered?(d[103]-d[102])*.001:at(N-1)-lo
  if(!(width>0))return
  const middle=U[mid]
  const origin=.5*(below(d,L[mid],middle)+cover[mid]-cover[N+mid])
  const p=lips.probe??=middle.clone(),psi=lips.face.psi.subarray(lips.motion.row)
  // Fit the displacement at the measured rays. With a wide opening the
  // outer lip can pass the mouth corner. Extending an observed height to
  // that point would turn the corner into a shelf. The displacement,
  // instead, reaches zero at either end of the observed aperture.
  const offsets=lips.borderAdjust??=new Float32Array(N)
  const trace=lips.borderTrace??=new Float64Array(2*N)
  const shift=lips.borderShift??=new Float32Array(11)
  const mix=bound(d[83]*d[0])
  for(const k of [0,1]){
    offsets.fill(0);trace.fill(NaN);shift.fill(0)
    for(let i=1;i<N-1;i++){
      let weight=0,z=0,x=0
      for(const [v,e] of lips.borderRing[k][i]){
        const a=1/(e*e+1.e-7)
        lips.lies(v,psi,p,extra)
        z+=a*(below(d,p,middle)+(k?1:-1)*d[2]*e)
        x+=a*axis(p)
        weight+=a
      }
      if(weight){
        trace[i]=10*(x/weight-lo)/width
        trace[N+i]=z/weight
      }
    }
    let prev=0
    for(let i=1;i<N-1;i++){
      if(!Number.isFinite(trace[i]))continue
      if(prev&&trace[i]>trace[prev]){
        const l=Math.max(1,Math.ceil(trace[prev])),r=Math.min(9,Math.floor(trace[i]))
        for(let j=l;j<=r;j++){
          const t=(j-trace[prev])/(trace[i]-trace[prev])
          const y=trace[N+prev]+t*(trace[N+i]-trace[N+prev])
          const delta=(origin+.001*d[83+9*k+j]-y)/d[2]
          shift[j]=mix*Math.max(-limit,Math.min(limit,delta))
        }
      }
      prev=i
    }
    for(let i=1;i<N-1;i++){
      const u=trace[i]
      if(!(u>0&&u<10))continue
      const j=Math.floor(u)
      offsets[i]=shift[j]+(u-j)*(shift[j+1]-shift[j])
    }
    for(let i=1;i<N-1;i++){
      const delta=(offsets[i-1]+2*offsets[i]+offsets[i+1])*.25
      lips.brim[i][k?'y':'x']+=delta
    }
  }
}

// The camera rows are the derivatives of the projection in actor space.
// Constrain both image coordinates together. Turning a nod into a lip
// lift is particularly conspicuous around the two peaks of the bow.
function followLine(lips,d,cover){
  const {rest,now,pre}=lips, n=rest[0].length, m=n>>1
  if(lips.recordedRim){
    // Use the two edges of the same fitted field for the contact solve.
    const rim=lips.recordedRim
    for(let i=0;i<n;i++)for(let k=0;k<2;k++){
      const c=3*(k*n+i),p=now[k][i],r=rest[k][i],w=d[0]
      const dy=w*(r.y+rim[c+1]*.001-p.y)
      p.x+=w*(r.x+rim[c]*.001-p.x)
      p.y+=dy
      p.z+=w*(r.z+rim[c+2]*.001-p.z)
      pre[i][7]+=k?-dy:dy
    }
    return
  }
  const side=p=>d[76]*p.x+d[77]*p.y+d[78]*p.z
  const at=(v,i)=>.5*(side(v[0][i])+side(v[1][i]))
  const mid=at(rest,m)+.001*d[105],x=at(now,m)
  const left=at(now,0),right=at(now,n-1)
  const low=at(rest,0)+.001*(d[105]+d[107])-left
  const high=at(rest,n-1)+.001*(d[105]+d[108])-right
  const lo=mid+.001*d[102],span=.001*(d[103]-d[102])
  const det=d[76]*d[2]-d[77]*d[1],mix=d[0]
  if(!(span>0&&det<-.25&&left<x&&x<right))return
  // Only the gap is absolute. Apply displacements relative to the
  // actor's own contact curve. This preserves a curved or tilted seam.
  for(let i=0;i<n;i++){
    const f=at(now,i),centre=mid-x
    const width=bound((f-x)/((f<x?left:right)-x))*bound(d[81])
    const shift=centre+width*((f<x?low:high)-centre)
    const base=below(d,rest[1][i],rest[0][i])
    for(let k=0;k<2;k++){
      const p=now[k][i],sign=k?1:-1
      const s=(n-1)*bound((side(p)+shift-lo)/span),j=Math.min(n-2,Math.floor(s)),t=s-j
      const gap=.001*(d[10+j]+t*(d[11+j]-d[10+j]))
      const y=.001*(d[109+j]+t*(d[110+j]-d[109+j]))
      const open=1-touching(gap*1000)
      const goal=y+sign*(.5*(gap-open*base)+(cover?open*cover[k*n+i]:0))
      const down=goal-below(d,p,rest[k][i])
      const dy=mix*(d[76]*down-d[1]*shift)/det
      p.x+=mix*(d[2]*shift-d[77]*down)/det
      p.y+=dy
      pre[i][7]-=sign*dy
    }
  }
}

// Compare the material on the red/skin boundary to where that same
// material lay at rest. This keeps lip thickness independent of the
// visible aperture, including a closed press.
function followBorder(lips,d,extra,cover,limit){
  if(!cover||!lips.borderRing||!(d[83]>0&&d[0]>0&&d[2]<-.5&&d[76]>.5))return
  const {rest,face,shift:S}=lips,n=rest[0].length,m=n>>1
  const side=p=>d[76]*p.x+d[77]*p.y+d[78]*p.z
  const mid=(side(rest[0][m])+side(rest[1][m]))*.5+.001*d[105]
  const a=mid+.001*d[102],w=.001*(d[103]-d[102])
  if(!(w>0))return
  const p=lips.probe??=rest[0][m].clone(),q=lips.borderHome??=p.clone()
  const psi=face.psi.subarray(lips.motion.row)
  const offsets=lips.borderAdjust??=new Float32Array(n)
  const weight=d[83]*d[0]
  for(let k=0;k<2;k++){
    offsets.fill(0)
    for(let i=1;i<n-1;i++){
      let total=0,x=0,down=0
      for(const [v,e] of lips.borderRing[k][i]){
        lips.lies(v,psi,p,extra)
        const r=face.rest,o=4*v
        q.set(r[o]+S[o],r[o+1]+S[o+1],r[o+2]+S[o+2])
        const amount=1/(1.e-7+e*e)
        down+=amount*below(d,p,q)
        x+=amount*side(p)
        total+=amount
      }
      if(!total)continue
      const u=10*(x/total-a)/w
      if(!(u>0&&u<10))continue
      const j=Math.min(8,Math.max(1,Math.floor(u))),start=142+9*k+j-1
      const goal=.001*(d[start]+bound(u-j)*(d[start+1]-d[start]))
      const delta=(goal-down/total)/d[2]
      offsets[i]=bound(Math.min(u,10-u))*weight*Math.max(-limit,Math.min(limit,delta))
    }
    for(let i=1;i<n-1;i++)lips.brim[i][k?'y':'x']+=.25*(offsets[i-1]+2*offsets[i]+offsets[i+1])
  }
}

export const TOUCH_MM=.7

function below(d,a,b){
  return d[1]*(a.x-b.x)+d[2]*(a.y-b.y)+d[3]*(a.z-b.z)
}
function incisors(lips,jaw){
  const pair=lips.cutting??=lips.rest.map(x=>x[16].clone())
  for(let i=0;i<2;i++){
    const a=i?lips.data.edge_lower:lips.data.edge_upper,k=a.length/4|0
    const m=j=>(a[2*k-2+j]+a[2*k+j])/2
    pair[i].set(lips.axis[0],m(0),lips.axis[1]+m(1))
  }
  pair[1].applyMatrix3(jaw.turn).add(jaw.move)
  return pair
}
function correction(d,g,limits=null,k=0){
  // A pair yields a gap. Seeing just one row provides a lower bound.
  // A strip of tongue reaching the lower lip can strengthen that bound,
  // even when the upper row is hidden too. It must never close the jaw.
  const aperture=d[26],both=d[9]
  const upper=Math.max(0,d[5]-both),lower=Math.max(0,d[7]-both)
  const missing=upper*Math.max(0,aperture-d[4]-g)+lower*Math.max(0,aperture-d[6]-g)
  const hidden=limits?limits[2*k+1]*Math.max(0,limits[2*k]-g):0
  return both*(d[8]-g)+Math.max(missing,hidden)
}
// Project the lower incisor at the inferred jaw angle. When both edges
// are actually visible in this frame, the film also measures their gap.
// Return the jaw angle represented in the tracked face, before constraints.
export function readJaw(lips,jaw,asked,d){
  const limits=biteLimits(lips,d),surface=d?.surface
  const i=surface?.i,j=surface?.j
  const hidden=limits&&(limits[2*i+1]||limits[2*j+1])
  if(!d||!(d[5]||d[7]||hidden))return asked.open
  const projected=a=>{
    jaw.pose(a,asked.forward,asked.side)
    const [u,l]=incisors(lips,jaw)
    return below(d,l,u)*1000
  }
  const start=asked.open,g=projected(start),slope=projected(start+1)-g
  if(!(slope>0))return start
  let change
  if(hidden){
    // Solve each camera sample before mixing. A hidden tooth has no
    // observed height, so using its interpolated height on the next
    // sample would briefly invent a second cutting edge.
    const {a,b,u}=surface
    change=(1-u)*correction(a,g,limits,i)+u*correction(b,g,limits,j)
  }else change=correction(d,g)
  asked.open+=d[0]*change/slope
  return asked.open
}
// A closed mouth, an f or v, or the end of a word still needs the
// phonetic seal. Also avoid changing the corners by moving both lips
// together there when no front teeth are near them.
export function readLips(lips,d,seal,bite,extra,rim){
  if(!d||d[2]>-.5)return
  const {jaw,now:[U,L],pre}=lips,mid=U.length>>1,N=U.length
  const mix=d[0]
  if(!(mix>0))return
  if(d[104]>0)return followLine(lips,d,extra)
  const [u,l]=incisors(lips,jaw)
  const rise=d[2]
  const across=p=>d[76]*p.x+d[77]*p.y+d[78]*p.z
  const x=i=>(across(U[i])+across(L[i]))/2
  // Stretch the two halves independently around the two front teeth.
  const centre=x(mid),left=x(0)-centre,right=x(N-1)-centre
  const registered=d[102]<0&&d[103]>0
  const start=registered?centre+d[102]*.001:x(0)
  const span=registered?(d[103]-d[102])*.001:x(N-1)-start
  if(!(span>0))return
  // Evaluate the two edges where their own rays hit the image. Upper
  // vertices crowd towards the corners, lower ones spread across the
  // incisors. Using one abscissa samples the wrong side of a bend.
  const observed=(at,k=10)=>{
    const f=bound((at-start)/span)*(N-1),j=Math.min(N-2,Math.floor(f))
    return (d[k+j]+(f-j)*(d[k+j+1]-d[k+j]))*.001
  }
  const cover=(i,k)=>extra?extra[k*N+i]:0
  const centreGap=observed(centre)+cover(mid,0)+cover(mid,1)
  const top=below(d,u,U[mid])-d[4]*.001-cover(mid,0)+centreGap/2
  const bottom=below(d,l,L[mid])+d[6]*.001+cover(mid,1)-centreGap/2
  const h=below(d,L[mid],U[mid])*.5
  const target=((top-h)*d[5]+(bottom+h)*d[7])/Math.max(1,d[5]+d[7])
  const touch=below(d,u,L[mid])+rise*rim+h-centreGap/2
  const move=(1-seal)*(target+bite*(touch-target))
  const reach=d[81]*mix
  const base=observed(centre,43)-.5*(cover(mid,0)-cover(mid,1))
  const upper=at=>observed(at,43)-.5*observed(at)
  const lower=at=>observed(at,43)+.5*observed(at)
  // Keep the original central pair available until the last sample.
  for(let s=1;s<=N;s++){
    const i=(mid+s)%N, a=across(U[i]),b=across(L[i]),midX=(a+b)/2
    const end=i<mid?left:right
    const dx=reach>0&&Math.abs(end)>.001&&d[76]>.5
      ? reach*(midX-centre)/end*(.001*d[i<mid?79:80]-end)/d[76] : 0
    // A row of incisors constrains the centre of the seam. The two
    // corners are measured independently of the teeth. Interpolate the
    // central adjustment as the least-bending curve on either half:
    // zero slope at the middle and zero curvature at the observed end.
    const u=Math.abs(end)>1e-8?bound((midX-centre)/end):0
    const origin=move*(1-u*u*(1.5-.5*u))-base
    const aim=registered?d[76]*dx:0
    const du=origin+upper(a+aim)-cover(i,0)+h-below(d,U[i],U[mid])
    const dl=origin+lower(b+aim)+cover(i,1)-h-below(d,L[i],L[mid])
    // At closure the two controls refer to the same contact on a
    // continuous seam. The wet lips can slide together along that seam.
    const seam=origin+observed(midX+aim,43)-.5*(below(d,U[i],U[mid])+below(d,L[i],L[mid])+cover(i,0)-cover(i,1))
    const dyU=(mix*((1-seal)*du+seal*seam)-d[1]*dx)/rise
    const dyL=(mix*((1-seal)*dl+seal*seam)-d[1]*dx)/rise
    U[i].y+=dyU
    L[i].y+=dyL
    U[i].x+=dx
    L[i].x+=dx
    pre[i][7]+=dyU-dyL
  }
}

// The rolled edge projects past the line where the lips meet. Measure
// that additional coverage on the mesh, in the camera of the performance.
// Distances here refer to the current lip section, not the resting face.
export function silhouette(lips,d,extraJaw){
  if(!d||d[2]>-.5||!lips.inner)return null
  const n=lips.now[0].length,extra=lips.coverage??=new Float32Array(2*n),
      p=lips.probe??=lips.rest[0][0].clone(),psi=lips.face.psi.subarray(lips.motion.row)
  extra.fill(0)
  const across=d[76]>.5?p=>d[76]*p.x+d[77]*p.y+d[78]*p.z:p=>p.x
  for(const k of [0,1]){
    const row=lips.now[k],toward=k?-1:1
    for(let i=1;i<n-1;i++){
      const a=row[i-1],b=row[i+1],q=row[i]
      const dx=across(b)-across(a)
      if(dx<=0||d[i+10]<=0)continue
      const slope=below(d,b,a)/dx
      // Measure the contour relative to the control, on either side.
      // A stretched corner can leave the visible edge behind that point.
      let past=-Infinity
      for(const v of lips.inner[k][i]){
        lips.lies(v,psi,p,extraJaw)
        const x=across(p)-across(q)
        if(2*Math.abs(x)>dx)continue
        const reach=toward*(below(d,p,q)-slope*x)
        if(reach>past)past=reach
      }
      if(past!==-Infinity)extra[n*k+i]=past
    }
    const a=extra.subarray(k*n,(k+1)*n)
    let prev=0
    for(let j=1;j<n-1;j++){
      const c=a[j]
      a[j]=(prev+2*c+a[j+1])*.25
      prev=c
    }
  }
  return extra
}
