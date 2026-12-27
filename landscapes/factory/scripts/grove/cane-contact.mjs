// A footprint under the clump misses individual stems leaning over a
// bank. Trace bark edges through soil at their actual yaw and scale.
// Compile just the basal section once. A petiole brushing a hillside
// higher in the crown should never stamp a root shadow on that hillside.
const sections=new WeakMap()
function section(part){
  if(sections.has(part))return sections.get(part)
  const {attributes:{POSITION:p},indices}=part
  const lines=new Map(),vertices=new Map()
  const key=i=>{
    const v=p.slice(3*i,3*i+3)
    const name=v.join('/')
    vertices.set(name,v)
    return name
  }
  for(let k=0;k<indices.length;k++){
    const a=indices[k],b=indices[k-k%3+(k+1)%3]
    if(Math.min(p[3*a+1],p[3*b+1])>.235)continue
    const l=key(a),r=key(b)
    if(l===r)continue
    const pair=l<r?[l,r]:[r,l]
    lines.set(pair.join(' '),pair)
  }
  // Seam vertices and triangle order have no bearing on the result.
  const sorted=[...vertices.keys()].sort(),order=new Map(sorted.map((key,i)=>[key,i*3]))
  const xyz=Float64Array.from(sorted.flatMap(k=>Array.from(vertices.get(k))))
  const pairs=[...lines.keys()].sort().flatMap(k=>lines.get(k).map(q=>order.get(q)))
  const result={xyz,pairs,v:new Float64Array(xyz.length)}
  sections.set(part,result)
  return result
}
export function caneContact(part,placement,ground){
  const {x,y,z,scale,yaw}=placement,c=Math.cos(yaw)*scale,s=Math.sin(yaw)*scale
  const {xyz,pairs,v}=section(part)
  for(let i=0;i<xyz.length;i+=3){
    const u=x+c*xyz[i]+s*xyz[i+2],w=z+c*xyz[i+2]-s*xyz[i]
    v[i]=u;v[i+1]=y+xyz[i+1]*scale-ground(u,w);v[i+2]=w
  }
  const points=[]
  for(let k=0;k<pairs.length;k+=2){
    const i=pairs[k],j=pairs[k+1],g=v[i+1],h=v[j+1]
    if((g<0)===(h<0))continue
    const t=g/(g-h),u=v[i]+t*(v[j]-v[i]),w=v[i+2]+t*(v[j+2]-v[i+2])
    const p=points.find(q=>Math.hypot(u-q[0],w-q[1])<.044*scale)
    if(p){p[2]++;p[0]+=(u-p[0])/p[2];p[1]+=(w-p[1])/p[2]}
    else points.push([u,w,1])
  }
  return points.map(([u,w])=>[u,w,Math.min(.13,.072*scale+.019),.72])
}

