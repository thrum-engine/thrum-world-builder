// Reconcile pedestrian approaches with terrain that the higher-priority
// road and pad solvers have already seated. Project the samples into a
// feasible cone between consecutive fixed points. A steep site whose
// endpoints cannot be connected within the limit remains measurable in
// pathProfiles, so the designer can lengthen it or use a flight of stairs.
import {sample} from '../world/terrain.mjs'
import {clamp,mix} from './math.mjs'

export function fitApproach(world,data,path,occupied,road){
  const [x0,z0]=world.grid.origin,{nx}=data
  const length=path.segments.reduce((sum,s)=>sum+s.length,0)
  const n=Math.ceil(length*2),step=length/n
  const heights=new Float64Array(n+1),anchors=[0]
  let start=0,s=0
  for(let i=0;i<=n;i++){
    const m=i*step
    while(s+1<path.segments.length&&start+path.segments[s].length<m)start+=path.segments[s++].length
    const seg=path.segments[s],t=(m-start)/seg.length
    const x=seg.x+seg.dx*t,z=seg.z+seg.dz*t,k=Math.round(z-z0)*nx+Math.round(x-x0)
    heights[i]=sample(data,world,x,z)
    if(i&&(occupied.has(k)||road.get(k)===1||i===n))anchors.push(i)
  }
  for(let j=1;j<anchors.length;j++){
    const a=anchors[j-1],b=anchors[j]
    const slope=Math.max(Math.abs(heights[b]-heights[a])/(b-a),Math.min(.29,.72*(path.maxGrade??1))*step)
    for(let i=a+1;i<b;i++){
      const remaining=(b-i)*slope
      heights[i]=clamp(heights[i],Math.max(heights[i-1]-slope,heights[b]-remaining),
        Math.min(heights[i-1]+slope,heights[b]+remaining))
    }
    for(let pass=0;pass<14;pass++){
      let left=heights[a]
      for(let i=a+1;i<b;i++){
        const y=heights[i]
        heights[i]=.25*(left+2*y+heights[i+1])
        left=y
      }
    }
  }
  return {level(m){
    const t=clamp(m/step,0,n),i=Math.min(n-1,Math.floor(t))
    return mix(heights[i],heights[i+1],t-i)
  }}
}
