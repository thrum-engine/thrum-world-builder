// Sample the underside of the actual mesh around the root. Use vertex
// positions, not image-space bounds. A probe is transformed in exactly the
// stored ZXY order. Only X/Y/Z positions affect the fit cache.
export function footprint(id,positions){
  const type=id.split('-')[0]
  const sword=/^fern-[2-6]$/.test(id)
  if(!sword&&!['rock','stump','column','maple','willow','glass'].includes(type)&&!/^tuft-[3-8]$/.test(id))return
  const p=[]
  // JSON serializes both signs of zero as 0. Normalize here, before
  // comparing support points from a GLB to the saved placement registry.
  for(let i=0;i<positions.length;i+=3)p.push([positions[i]+0,positions[i+1]+0,positions[i+2]+0])
  const low=p.reduce((a,v)=>Math.min(a,v[1]),Infinity)
  if(sword){
    const ring=p.filter(v=>Math.abs(v[1]-low/3)<1e-6)
    return [...new Map(ring.map(v=>[v.join('/'),v])).values()]
  }
  if(type==='glass'){
    // The shoulder lies 35% of the way down the rhizome. Compact plants
    // have differently scaled crowns but the same attachment topology.
    const shoulder=p.filter(v=>Math.abs(v[1]-.35*low)<1e-6)
    return [...new Map(shoulder.map(v=>[v.join('/'),v])).values()]
  }
  if(type==='tuft'){
    // Use real base vertices, including the outlying rooted blades. A sparse
    // support hull lets small grass patches fit both soil and gravel slopes.
    const bases=p.filter(v=>v[1]<=low+.0018)
    const points=new Set()
    for(let i=0;i<12;i++){
      const c=Math.cos(i*Math.PI/6),s=Math.sin(i*Math.PI/6)
      const reach=v=>v[0]*c+v[2]*s
      points.add(bases.reduce((v,w)=>reach(w)>reach(v)?w:v))
    }
    return [...points]
  }
  if(type==='willow'||type==='maple'){
    // One point at the low end of each distinct cane. The first mesh
    // surface contains the stem wood, including the root below grade.
    const all=p.filter(v=>v[1]<=low+.036).sort((a,b)=>a[1]-b[1])
    const tips=[]
    for(const v of all)if(!tips.some(a=>Math.hypot(a[0]-v[0],a[2]-v[2])<.038))tips.push(v)
    return tips
  }
  if(type==='column'){
    // Every outer edge of every prism is a potential open base.
    return [...new Map(p.filter(v=>v[1]<=low+.001).map(v=>[v.join('/'),v])).values()]
  }
  const cloud=p.filter(v=>v[1]<=(type==='rock'?low*.38:low+.12))
  const R=[0,2].map(j=>cloud.reduce((a,v)=>Math.max(a,Math.abs(v[j])),0))
  const probes=[]
  for(let i=0;i<12;i++){
    const angle=i*Math.PI/6
    const a=R[0]*.63*Math.cos(angle),b=R[1]*.63*Math.sin(angle)
    let best,d=Infinity
    for(const v of cloud){
      const e=(v[0]-a)**2+(v[2]-b)**2+.31*(v[1]-low)**2
      if(e<d){best=v;d=e}
    }
    probes.push(best)
  }
  return probes
}
export function gaps(p,points,ground){
  const [a,c]=p.tilt,b=p.yaw
  const sa=Math.sin(a),ca=Math.cos(a),sb=Math.sin(b),cb=Math.cos(b),sc=Math.sin(c),cc=Math.cos(c)
  return points.map(([x,y,z])=>{
    x*=p.scale[0];y*=p.scale[1];z*=p.scale[2]
    const u=x*cb+z*sb,v=z*cb-x*sb,w=y*ca-v*sa
    return (p.y+w*cc+u*sc)-ground(p.x+u*cc-w*sc,p.z+y*sa+v*ca)
  })
}
export function seatFoot(p,points,ground){
  const ds=gaps(p,points,ground)
  // Boulders may overhang. A cut column's open underside must stay buried.
  const rock=p.asset.startsWith('rock')
  const over=rock?ds.sort((a,b)=>a-b)[Math.ceil(ds.length*.82)-1]:Math.max(...ds)
  return Math.max(0,over+.014*p.scale[0]+.0015)
}
