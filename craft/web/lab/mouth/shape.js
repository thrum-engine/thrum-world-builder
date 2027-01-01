// The skin round the lips as it lies at rest on the finished page, and how the camera of each portrait sees it, for thrum_pipeline/sculpt/joint/mouth_shape.py.
//   const f=await (await import('/lab/mouth/shape.js')).facts(beside,['face','head'])

const round=(a,n)=>Array.from(a,v=>+v.toFixed(n))

// looks: more portraits, of which only the picture and the camera are wanted.
export async function facts(beside,photos,looks=[]){
  const {stage,show,settle,hold,T}=beside,{lips,red}=stage.others.mouth,{data,face,motion:{row,n}}=lips
  hold(true);if(stage.others.expressions)stage.others.expressions.life.level=0
  const own=[],at=new Map(),wet=new Map(),p=new T.Vector3(),R=face.rest,S=lips.shift,key=v=>[0,1,2].map(k=>Math.round(1e6*(R[4*v+k]+S[4*v+k]))).join()
  data.vertex.forEach((v,i)=>{if(!(data.ink[4*i]>0)&&data.follow[4*i+3]>-.5){at.set(v,own.length);own.push([v,i])}})
  const index=red.index,tri=[],edge=new Set(),inner=new Set()
  data.vertex.forEach((v,i)=>{if(data.ink[4*i]>0)wet.set(key(v),v)})
  for(const [v] of own)if(wet.has(key(v)))inner.add(at.get(v)) // the lips' own edge, where the lining begins
  for(let t=0;t<index.length;t+=3){const f=[index[t],index[t+1],index[t+2]],q=f.map(v=>at.get(v));if(q.every(k=>k!==undefined))tri.push(...q);else for(const k of q)if(k!==undefined&&!inner.has(k))edge.add(k)}
  const views={},seen={}
  let pos=null
  for(const photo of new Set([...photos,...looks])){
    await show(photo,{light:'Photograph'});settle(.8)
    const c=stage.camera,i=stage.skeleton.bones.findIndex(b=>b.name==='Head'),M=new T.Matrix4().multiplyMatrices(stage.skeleton.bones[i].matrixWorld,stage.skeleton.boneInverses[i])
    if(looks.includes(photo)){const q=beside.pair();seen[photo]={hers:q.photo.toDataURL('image/png'),ours:q.ours.toDataURL('image/png')}}
    c.clearViewOffset();c.updateProjectionMatrix();c.updateMatrixWorld()
    const V=c.matrixWorldInverse.clone().multiply(M),P=c.projectionMatrix.clone().multiply(V),real=document.getElementById('real'),view={project:round(P.elements,8),view:round(V.elements,8),size:[real.naturalWidth,real.naturalHeight]}
    if(seen[photo])Object.assign(seen[photo],view)
    if(photos.includes(photo))views[photo]=view
    if(!pos){const now=lips.psi.slice(row,row+n);pos=own.flatMap(([v])=>{lips.lies(v,now,p);return round([p.x,p.y,p.z],7)})} // as the face rests, not as it was sculpted
  }
  const M4=red.map,C=red.clear,w=v=>Math.max(M4[4*v+3],1e-6),head=[],top=lips.rest[0][16].y
  for(let v=0;v<red.from.position.count;v++)if(Math.abs(R[4*v+1]-top)<.13&&R[4*v+2]>lips.rest[0][16].z-.13)head.push(...round([R[4*v]+S[4*v],R[4*v+1]+S[4*v+1],R[4*v+2]+S[4*v+2]],5))
  return {id:stage.id,vertex:Array.from(data.vertex),body:data.about.vertices,own:own.map(([,i])=>i),all:data.vertex.length,pos,tri,anchor:[...edge],inner:[...inner],line:own.map(([v])=>+(M4[4*v+3]>.01?M4[4*v+2]/w(v):.03).toFixed(6)),past:own.map(([v])=>+(M4[4*v+3]>.01?C[4*v+1]:.03).toFixed(6)),up:own.map(([v])=>+(M4[4*v+1]/w(v)).toFixed(3)),goes:own.map(([v])=>+(lips.follow[4*v+1]+lips.follow[4*v+2]).toFixed(3)),head,views,seen,mouth:[...lips.rest[0],...lips.rest[1]].map(q=>round([q.x,q.y,q.z],6))}
}
