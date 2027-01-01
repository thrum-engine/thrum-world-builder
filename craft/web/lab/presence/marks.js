// Places on this body that hands go to, and how thick its hands are. All found on its own skin, by height and direction, nothing by hand.

const trunk=/^(Hips|Spine\d?|(Left|Right)UpLeg(Twist\d)?|(Left|Right)Shoulder)$/

// surface: position, normal, skinIndex, skinWeight of the resting body; names: the bones' names
export function marks(rig,{position:P,skinIndex:J,skinWeight:W},names){
  const {at}=rig,n=P.length/3,lead=new Uint8Array(n),low=at.LeftUpLeg.y,high=at.LeftArm.y,Y=h=>low+h*(high-low) // 0 hip joints, 1 shoulder joints
  for(let v=0;v<n;v++){let b=4*v;for(let k=1;k<4;k++)if(W[4*v+k]>W[b])b=4*v+k;lead[v]=J[b]}
  const on=new Uint8Array(names.length).map((_,i)=>+trunk.test(names[i])),body=[];for(let v=0;v<n;v++)if(on[lead[v]])body.push(v)
  // The outermost skin at a height, seen from the middle of the body in a direction: 0 is ahead, 90 out to the side, 180 behind.
  const deep=y=>{let a=1,b=-1;for(const v of body)if(Math.abs(P[3*v+1]-y)<.012&&Math.abs(P[3*v])<.05){a=Math.min(a,P[3*v+2]);b=Math.max(b,P[3*v+2])}return (a+b)/2}
  // How wide and how deep the trunk is at each height, 0 to 1.2, for the breath.
  const rows=25,ring=Array.from({length:rows},(_,i)=>{const y=Y(i/20);let a=9,b=-9,w=0;for(const v of body)if(Math.abs(P[3*v+1]-y)<.016){const x=Math.abs(P[3*v]),z=P[3*v+2];w=Math.max(w,x);if(x<.09){a=Math.min(a,z);b=Math.max(b,z)}}return b>a?{mid:(a+b)/2,deep:(b-a)/2,wide:w}:null})
  for(let i=1;i<rows;i++)ring[i]??=ring[i-1]
  // The same in a loose top: it falls straight down from where the chest is widest and deepest, and nothing pushes it in, because the cloth does not know about arms.
  const loose=ring.map((r,i)=>{if(!r||i/20>.95)return r;let f=r.mid+r.deep,b=r.mid-r.deep,w=r.wide;ring.forEach((q,j)=>{if(q&&j>i&&j/20<.86){f=Math.max(f,q.mid+q.deep-.004);b=Math.min(b,q.mid-q.deep+.004);if(j/20<.72)w=Math.max(w,q.wide-.01)}});return {mid:(f+b)/2,deep:(f-b)/2+.007,wide:w+.007}})
  const profile=(h,top=false)=>{const ring_=top?loose:ring,x=Math.min(rows-1.001,Math.max(0,h*20)),i=Math.floor(x),t=x-i,a=ring_[i]??ring.find(Boolean),b=ring_[i+1]??a;return {mid:a.mid+(b.mid-a.mid)*t,deep:a.deep+(b.deep-a.deep)*t,wide:a.wide+(b.wide-a.wide)*t}}
  // How far such a top stands off the skin at a height: in front, at the side, behind.
  const gap=h=>{const a=profile(h),b=profile(h,true);return [b.mid+b.deep-a.mid-a.deep,b.wide-a.wide,a.mid-a.deep-b.mid+b.deep]}
  const find=(h,angle,s=1,x0=0)=>{
    const y=Y(h),z0=deep(y),c=Math.cos(angle*Math.PI/180),d=s*Math.sin(angle*Math.PI/180);let best=-1,far=-1
    for(const v of body){
      if(Math.abs(P[3*v+1]-y)>.011)continue
      const x=P[3*v]-x0,z=P[3*v+2]-z0,r=x*d+z*c,off=Math.abs(x*c-z*d)
      if(r>0&&off<.02+.10*r&&r-1.5*off>far){far=r-1.5*off;best=v}
    }
    return best
  }
  const both=(h,angle,x0=0)=>[find(h,angle,1,x0),find(h,angle,-1,-x0)]
  const hands=rig.arms.map(({S,s,palm,hand:L})=>{
    const w=at[S+'Hand'],along=at[S+'HandMiddle1'].clone().sub(w).normalize(),i=names.indexOf(S+'Hand'),thumb=at[S+'HandIndex1'].clone().sub(at[S+'HandPinky1']).normalize()
    let front=0,back=0
    for(let v=0;v<n;v++){
      if(lead[v]!==i)continue
      const x=P[3*v]-w.x,y=P[3*v+1]-w.y,z=P[3*v+2]-w.z,t=(x*along.x+y*along.y+z*along.z)/L,l=x*thumb.x+y*thumb.y+z*thumb.z,d=x*palm.x+y*palm.y+z*palm.z
      if(t<.5||t>.95||Math.abs(l)>.016)continue
      front=Math.max(front,d);back=Math.max(back,-d)
    }
    return {palm:front,back}
  })
  // How thick the forearm is near the wrist and near the elbow, about its own line.
  const thick=rig.arms.map(({S})=>{
    const a=at[S+'ForeArm'],d=at[S+'Hand'].clone().sub(a),L=d.length(),r=[[],[]];d.normalize()
    const own=new Set(names.map((k,i)=>k.startsWith(S+'ForeArm')?i:-1))
    for(let v=0;v<n;v++)if(own.has(lead[v])){const x=P[3*v]-a.x,y=P[3*v+1]-a.y,z=P[3*v+2]-a.z,t=(x*d.x+y*d.y+z*d.z);const q=Math.sqrt(Math.max(0,x*x+y*y+z*z-t*t));if(t>.15*L&&t<.35*L)r[0].push(q);if(t>.85*L&&t<1.0*L)r[1].push(q)}
    return r.map(l=>l.sort((x,y)=>x-y)[Math.floor(.6*l.length)]??.03)
  })
  // Along each flank: what a hanging arm could run into, from the thigh up to the ribs.
  const flank=[1,-1].map(s=>[-.36,-.24,-.12,0,.12,.24,.36,.48,.60].flatMap(h=>[62,84,106].map(a=>find(h,a,s))).filter(v=>v>=0))
  return {Y,find,profile,gap,height:y=>(y-low)/(high-low),hands,thick,flank,
    low:find(.10,0),waist:find(.52,0),belly:find(.34,0),back:find(.05,180),hip:both(.30,66),chest:both(.86,16),
    // On the thigh as far down as these arms reach without stretching.
    thigh:rig.arms.map(({s,S,upper,fore,hand})=>{const a=at[S+'Arm'];let v=-1;for(let h=-.14;h<.1;h+=.02){v=find(h,38,s,.04*s);if(v>=0&&Math.hypot(P[3*v]-a.x,P[3*v+1]+.72*hand-a.y,P[3*v+2]-a.z)<.955*(upper+fore))break}return v})}
}
