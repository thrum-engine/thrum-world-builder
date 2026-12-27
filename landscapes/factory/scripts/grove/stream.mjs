// Browser and offline inspector share exactly one instance format and LOD rule.
// Records are little endian and sorted in 16 m cells, independent of load order.
export const stride=40
export function encode(placements,names,keys){
  const indices=new Map(names.map((s,i)=>[s,i]))
  const bytes=new ArrayBuffer(placements.length*stride),b=new DataView(bytes)
  for(const [i,p] of placements.entries()){
    const k=stride*i
    for(const [j,v] of [p.x,p.y,p.z,p.yaw].entries()){
      if(!Number.isFinite(v))throw Error('Nonfinite placement '+p.id)
      b.setFloat32(k+4*j,v,true)
    }
    for(let j=0;j<3;j++){
      if(!(p.scale[j]>=1/4096&&p.scale[j]<16))throw Error('Scale exceeds packing '+p.id)
      b.setUint16(k+16+2*j,Math.round(p.scale[j]*4096),true)
    }
    for(let j=0;j<2;j++)b.setInt16(k+22+2*j,Math.round(p.tilt[j]*16384),true)
    b.setUint8(k+26,Math.round(p.tone*128));b.setUint8(k+27,Math.round(p.range*128))
    if(!indices.has(p.asset)||indices.get(p.asset)>=65536)throw Error('Prototype '+p.asset)
    b.setUint16(k+28,indices.get(p.asset),true)
    b.setBigUint64(k+32,BigInt(keys[i]),true)
  }
  return new Uint8Array(bytes)
}
export function decode(buffer,names){
  if(buffer.byteLength%stride)throw Error('Truncated placement record')
  const b=new DataView(buffer)
  const list=[]
  for(let k=0;k<buffer.byteLength;k+=stride){
    const type=b.getUint16(k+28,true)
    if(!names[type])throw Error('Unknown prototype')
    list.push({x:b.getFloat32(k,true),y:b.getFloat32(k+4,true),z:b.getFloat32(k+8,true),yaw:b.getFloat32(k+12,true),
      scale:[b.getUint16(k+16,true)/4096,b.getUint16(k+18,true)/4096,b.getUint16(k+20,true)/4096],
      tilt:[b.getInt16(k+22,true)/16384,b.getInt16(k+24,true)/16384],
      tone:b.getUint8(k+26)/128,range:b.getUint8(k+27)/128,
      asset:names[type],key:b.getBigUint64(k+32,true).toString(),previous:-1})
  }
  return list
}
// Distance thresholds are specified in metres for a unit plant. The deadband
// prevents a stationary walker at a threshold from rebuilding a batch.
export function tier(d,entry,p,hysteresis=true){
  if(hysteresis&&p.previous>=0){
    const t=p.previous,low=t===0?0:entry.ranges[t-1]*p.range
    const high=t===entry.ranges.length?Infinity:entry.ranges[t]*p.range
    if(d>=.925*low&&d<1.075*high)return t
  }
  let i=0
  while(i<entry.ranges.length&&d>=entry.ranges[i]*p.range)i++
  return i
}

