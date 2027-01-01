// Nearest posed triangles on the body for arm, forearm and hand samples.
// Build the tree once in rest coordinates and refit its boxes every pose.
export function armClearance(s,T,maxDistance=.035){
  if(!Number.isFinite(maxDistance)||maxDistance<=0)throw Error('Invalid search distance')
  const u=s.surface,{position:R,skinIndex:J,skinWeight:W,index:I,p}=u
  const bones=s.skeleton.bones,names=bones.map(b=>b.name),side=['Left','Right']
  const rest=name=>new T.Vector3().setFromMatrixPosition(s.skeleton.boneInverses[names.indexOf(name)].clone().invert())
  const arms=side.map(k=>rest(k+'Arm')),axis=side.map((k,i)=>rest(k+'ForeArm').sub(arms[i]))
  if(axis.some(a=>!(a.lengthSq()>0)))throw Error('Missing upper arm axis')
  const point=new T.Vector3(),v=new T.Vector3(),q=new T.Vector3(),normal=new T.Vector3(),tri=new T.Triangle(),d=new T.Vector3()
  const lead=[],sites=Array.from({length:6},()=>[]),body=[],is=new Uint8Array(u.count),fs=[]
  for(let i=0;i<u.count;i++){
    let w=4*i
    for(let j=1;j<4;j++)if(W[i*4+j]>W[w])w=i*4+j
    const name=lead[i]=names[J[w]]
    if(/^(Hips|Spine|LeftUpLeg|RightUpLeg|LeftLeg|RightLeg|LeftFoot|RightFoot)/.test(name)){
      is[i]=1;body.push(i)
    }else if(/^(Left|Right)/.test(name)){
      const k=name.startsWith('Left')?0:1,tag=name.slice(side[k].length)
      if(tag.startsWith('Arm')){
        const fraction=point.fromArray(R,3*i).sub(arms[k]).dot(axis[k])/axis[k].lengthSq()
        if(fraction>.55)sites[3*k].push(i)
      }else if(tag.startsWith('ForeArm'))sites[3*k+1].push(i)
      else if(tag.startsWith('Hand'))sites[3*k+2].push(i)
    }
  }
  for(let j=0;j<I.length;j+=3)if(is[I[j]]&&is[I[j+1]]&&is[I[j+2]])fs.push(j)
  if(!fs.length||sites.some(a=>!a.length))throw Error('Missing arm or trunk samples')
  const bounds=[]
  function build(ids){
    const n={low:new T.Vector3(),high:new T.Vector3()}
    if(ids.length<=10)n.ids=ids
    else{
      const box=new T.Box3()
      for(const i of ids)box.expandByPoint(point.fromArray(R,3*I[i]))
      const span=box.getSize(v),a=span.x>=span.y&&span.x>=span.z?0:span.y>=span.z?1:2
      ids.sort((i,j)=>R[3*I[i]+a]-R[3*I[j]+a])
      const h=ids.length>>1
      n.left=build(ids.slice(0,h))
      n.right=build(ids.slice(h))
    }
    bounds.push(n)
    return n
  }
  const tree=build(fs)
  function refit(){
    for(const i of body){
      const o=u.pose(i)
      if(!Number.isFinite(p[o]+p[o+1]+p[o+2]))throw Error('Nonfinite posed trunk')
    }
    for(const n of bounds){
      if(n.ids){
        n.low.setScalar(Infinity);n.high.setScalar(-Infinity)
        for(const i of n.ids)for(let j=i;j<i+3;j++){
          point.fromArray(p,3*I[j])
          n.low.min(point);n.high.max(point)
        }
      }else{
        n.low.copy(n.left.low).min(n.right.low)
        n.high.copy(n.left.high).max(n.right.high)
      }
    }
  }
  let best,hit
  const location=new T.Vector3()
  function scan(n){
    if(v.copy(point).clamp(n.low,n.high).distanceToSquared(point)>best)return
    if(!n.ids){scan(n.left);scan(n.right);return}
    for(const f of n.ids){
      tri.a.fromArray(p,3*I[f])
      tri.b.fromArray(p,3*I[f+1])
      tri.c.fromArray(p,3*I[f+2])
      tri.closestPointToPoint(point,q)
      const dist=q.distanceToSquared(point)
      if(dist<best){
        best=dist;hit=f
        location.copy(q)
        tri.getNormal(normal)
      }
    }
  }
  // A vertex near the edge of the sampled region can be much farther
  // from that edge than it is behind the tangent plane. Count only the
  // normal component of penetration. Positive clearance is Euclidean.
  function measure(ids){
    let low=maxDistance
    for(const i of ids){
      point.fromArray(p,u.pose(i))
      if(!Number.isFinite(point.lengthSq()))throw Error('Nonfinite posed arm')
      hit=-1;best=maxDistance*maxDistance
      scan(tree)
      if(hit===-1)continue
      const dot=d.subVectors(point,location).dot(normal)
      low=Math.min(low,dot<0?dot:Math.sqrt(best))
    }
    return Math.round(low*1e6)/1000||0
  }
  return ()=>{
    refit()
    return sites.map(measure)
  }
}
