// Adjacent fingers use the same widths as mocap.joints.Fingers. The only
// free angle for a finger is knuckle spread. The thumb can also oppose
// the palm. Preserve the recorded curl of each finger.
export function fingerClearance(rig,{position,skinWeight,skinIndex}){
  const {T,at,index}=rig
  const lead=new Uint16Array(position.length/3)
  for(let v=0;v<lead.length;v++){
    let j=4*v
    for(let i=j+1;i<4*v+4;i++)if(skinWeight[i]>skinWeight[j])j=i
    lead[v]=skinIndex[j]
  }
  const along=new T.Vector3(),v=new T.Vector3(),axis=new T.Vector3()
  // Match mocap.joints.Fingers. Each phalanx has its own radius,
  // measured over the middle of the bone to exclude a wide knuckle.
  function radii(J,lengths){
    return lengths.map((d,i)=>{
      const base=at[J[i]],samples=[],len=d.lengthSq()
      if(len<1e-12)return 0
      for(let j=0;j<lead.length;j++)if(lead[j]===index[J[i]]){
        const t=v.fromArray(position,3*j).sub(base).dot(d)/len
        if(t>.15&&t<.85)samples.push(v.addScaledVector(d,-t).length())
      }
      samples.sort((a,b)=>a-b)
      const n=samples.length
      return n ? .5*(samples[(n-1)>>1]+samples[n>>1]):0
    })
  }
  const hands=rig.arms.map(({fingers})=>{
    const across=at[fingers[1].J[0]].clone().sub(at[fingers[4].J[0]]).normalize()
    return fingers.map(({J,spread,across:opposition,close})=>{
      const base=at[J[0]],lengths=J.slice(1).map((n,i)=>at[n].clone().sub(at[J[i]]))
      along.copy(lengths[2]).normalize()
      axis.copy(across).addScaledVector(along,-along.dot(across)).normalize()
      let lo=Infinity,hi=-Infinity
      for(let j=0;j<lead.length;j++)if(lead[j]===index[J[2]]){
        const x=v.fromArray(position,3*j).dot(axis)
        lo=Math.min(lo,x);hi=Math.max(hi,x)
      }
      return {J,base,lengths,spread,across:opposition,close,r:radii(J,lengths),radius:hi>lo?(hi-lo)/2:0,points:[base,...lengths.map(()=>new T.Vector3())]}
    })
  })
  const rot=new T.Quaternion(),delta=new T.Quaternion(),ab=new T.Vector3(),ac=new T.Vector3()
  function pose(f,q){
    rot.identity()
    for(let i=0;i<3;i++){
      rot.multiply(q[f.J[i]])
      f.points[i+1].copy(f.lengths[i]).applyQuaternion(rot).add(f.points[i])
    }
  }
  const thumbAt=new T.Vector3(),gap=new T.Vector3(),radial=new T.Vector3(),u=new T.Vector3(),vline=new T.Vector3()
  const clamp=x=>Math.max(0,Math.min(1,x))
  // Segment to segment, including contact between the interiors of
  // two crossed phalanges. Leave thumbAt on the thumb and gap pointing
  // away from the finger.
  function closest(a,b,c,d){
    u.subVectors(b,a);vline.subVectors(d,c);gap.subVectors(a,c)
    const U=u.lengthSq(),V=vline.lengthSq(),K=u.dot(vline),A=u.dot(gap),B=vline.dot(gap)
    const determinant=U*V-K*K
    let x=determinant>1e-10*U*V?clamp((K*B-V*A)/determinant):0
    const y=clamp((K*x+B)/V)
    x=clamp((K*y-A)/U)
    thumbAt.copy(a).addScaledVector(u,x)
    gap.addScaledVector(u,x).addScaledVector(vline,-y)
    return gap.length()
  }
  function oppose(hand,q,solve){
    const f=hand[0]
    let worst=0,ga=0,gb=0
    // The metacarpal lies in the palm. Only the two free segments
    // need to clear the fingers while the thumb folds across them.
    for(let k=1;k<=3;k++){
      const other=hand[k]
      for(let i=1;i<3;i++)for(let j=0;j<3;j++){
        if(!(f.r[i]&&other.r[j]))continue
        const dist=closest(f.points[i],f.points[i+1],other.points[j],other.points[j+1])
        const lack=f.r[i]+other.r[j]+.001-dist
        if(lack<=worst)continue
        worst=lack
        if(!solve)continue
        if(dist>1e-8)gap.divideScalar(dist)
        else gap.crossVectors(u,vline).normalize()
        radial.subVectors(thumbAt,f.base)
        ga=axis.crossVectors(f.across,radial).dot(gap)
        gb=axis.crossVectors(f.close,radial).dot(gap)
      }
    }
    const norm=ga*ga+gb*gb
    if(solve&&worst>.00001&&norm>1e-12){
      const step=Math.min(worst/norm,.04/Math.sqrt(norm))
      q[f.J[0]].premultiply(delta.setFromAxisAngle(f.close,gb*step))
      q[f.J[0]].premultiply(delta.setFromAxisAngle(f.across,ga*step))
      pose(f,q)
    }
    return worst
  }
  function separate(hand,q,solve=true){
    for(const f of hand)pose(f,q)
    let worst=0
    for(let pass=0;pass<(solve?5:1);pass++){
      worst=0
      for(let k=1;k<=3;k++){
        const a=hand[k],b=hand[k+1],near=.97*(a.radius+b.radius)
        let limit=near*near,ga=0,gb=0
        // Closest point of each joint on its neighbour. For two neighbouring
        // extended digits the minimum is generally inside a phalanx.
        for(let side=0;side<2;side++){
          const f=side?b:a,g=side?a:b
          for(const p of f.points)for(let j=0;j<3;j++){
            const start=g.points[j]
            ab.subVectors(g.points[j+1],start)
            const t=Math.max(0,Math.min(1,ac.subVectors(p,start).dot(ab)/Math.max(1e-12,ab.lengthSq())))
            const d=ac.addScaledVector(ab,-t).lengthSq()
            if(d>=limit)continue
            limit=d
            const df=axis.crossVectors(f.spread,v.subVectors(p,f.base)).dot(ac)
            const dg=-axis.crossVectors(g.spread,v.subVectors(p,g.base)).dot(ac)
            ga=side?dg:df;gb=side?df:dg
          }
        }
        const dist=Math.sqrt(limit),lack=near-dist
        worst=Math.max(worst,lack)
        if(!solve||lack<.00001)continue
        const norm=ga*ga+gb*gb
        if(norm<1e-14)continue
        const scale=Math.min(lack*dist/norm,.04/Math.sqrt(norm))
        q[a.J[0]].premultiply(delta.setFromAxisAngle(a.spread,ga*scale))
        q[b.J[0]].premultiply(delta.setFromAxisAngle(b.spread,gb*scale))
        pose(a,q);pose(b,q)
      }
      worst=Math.max(worst,oppose(hand,q,solve))
      if(worst<.00001)break
    }
    return worst
  }
  return (i,q,solve)=>separate(hands[i],q,solve)
}
