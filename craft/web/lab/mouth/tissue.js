// The same exposure indices drive the measured lip contours and the
// interior of the fitted lip patch. The pack is keyed by source film,
// so a second voice can use a different clock with the very same field.
function requireField(ok){
  if(!ok)throw new Error('Invalid recorded lip surface. Rebuild the fitted mouth from its master recordings.')
}

export function recordings(data,capacity,points){
  const archive=data.about.tissue
  if(!archive)return null
  const {tissue_vertex:vertex,tissue_mix:mix}=data
  requireField(archive.version===1&&archive.recordings&&vertex instanceof Uint32Array&&mix instanceof Float32Array)
  const n=vertex.length,allowed=new Set(data.vertex)
  requireField(n>0&&mix.length===n&&mix.every(w=>w>0&&w<=1)&&vertex.every(v=>v<capacity&&allowed.delete(v)))
  const takes=new Map()
  for(const [key,{slot,frames}] of Object.entries(archive.recordings)){
    requireField(key&&Number.isSafeInteger(slot)&&slot>=0&&Number.isSafeInteger(frames)&&frames>0)
    const raw=data['tissue_pose_'+slot],rim=data['tissue_rim_'+slot]
    requireField(rim instanceof Float32Array&&rim.length===6*points*frames&&rim.every(Number.isFinite))
    const packed=raw instanceof Uint16Array
    requireField((packed||raw instanceof Float32Array&&raw.every(Number.isFinite))&&raw.length===3*n*frames)
    // Signed micrometres share the existing uint16 transport. A thin
    // triangle can require the full-precision field in millimetres.
    const pose=packed?new Int16Array(raw.buffer,raw.byteOffset,raw.length):raw
    const contact=data['tissue_contact_'+slot]
    if(contact!==undefined)requireField(contact instanceof Float32Array&&contact.length===2*points*frames&&
      contact.every(v=>Number.isFinite(v)&&v>=0&&v<=2))
    const limit=data['tissue_limit_'+slot]
    if(limit!==undefined)requireField(limit instanceof Float32Array&&limit.length===2*frames&&
      limit.every((v,i)=>Number.isFinite(v)&&v>=0&&(!(i%2)||v<=1)))
    const shade=data['tissue_shade_'+slot]
    if(shade!==undefined)requireField(shade instanceof Uint8Array&&shade.length===n*frames)
    takes.set(key,{frames,pose,rim,contact,limit,shade,scale:packed?1e-6:.001})
  }
  return {vertex,mix,takes,hasShade:[...takes.values()].some(t=>t.shade),contact:new Float32Array(2*points),rim:new Float32Array(6*points)}
}

function checkExposure(take,at){
  const {i,j,u,count}=at
  requireField(count===take.frames&&Number.isInteger(i)&&Number.isInteger(j)&&i>=0&&j>=i&&j<count&&u>=0&&u<=1)
}

export function biteLimits(lips,d){
  const at=d?.surface
  const take=at&&lips.recordings?.takes.get(at.source)
  if(!take?.limit)return null
  checkExposure(take,at)
  return take.limit
}

export function follow(lips,d){
  const table=lips.recordings,at=d?.surface
  const take=table&&at&&table.takes.get(at.source)
  if(!take||!(d[0]>0)){
    lips.recordedContact=null
    lips.shaded=false
    if(lips.recordedRim){
      lips.tissue.fill(0)
      lips.recordedRim=null
      lips.tissueMap.needsUpdate=true
    }
    return
  }
  checkExposure(take,at)
  const {i,j,u}=at
  const {vertex,mix,rim}=table,{pose,scale}=take,field=lips.tissue
  // Linear interpolation is a convex combination of two bounded
  // displacement gradients. A separate cubic at each vertex can turn
  // a triangle over between two safe exposures.
  for(let n=0,v=vertex.length,x=3*i*v,y=3*j*v;n<v;n++){
    const o=4*vertex[n]
    for(let k=0;k<3;k++){
      const a=pose[x++],b=pose[y++]
      field[o+k]=scale*(a+u*(b-a))
    }
    field[o+3]=mix[n]*d[0]
  }
  lips.shaded=!!take.shade
  if(take.shade){
    const values=take.shade,w=lips.fold
    for(let n=0,v=vertex.length,x=i*v,y=j*v;n<v;n++){
      const a=values[x++],b=values[y++]
      w[vertex[n]]=Math.round(d[0]*mix[n]*(a+u*(b-a)))
    }
    lips.foldMap.needsUpdate=true
  }
  for(let n=0,x=i*rim.length,y=j*rim.length;n<rim.length;n++){
    const a=take.rim[x++],b=take.rim[y++]
    rim[n]=a+u*(b-a)
  }
  lips.recordedContact=null
  if(take.contact){
    const c=table.contact
    for(let n=0,x=i*c.length,y=j*c.length;n<c.length;n++){
      const a=take.contact[x++],b=take.contact[y++]
      c[n]=1.+d[0]*(a+u*(b-a)-1.)
    }
    lips.recordedContact=c
  }
  lips.recordedRim=rim
  lips.tissueMap.needsUpdate=true
}
