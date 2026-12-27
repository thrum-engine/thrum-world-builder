import {sample} from './terrain.mjs'
export function inspect(r,d){
  const clearance=(x,z)=>sample(d,r,x,z)+z*r.river.fall
  const views=r.views.map(v=>({name:v.name,dryMetres:clearance(v.x,v.z)}))
  let grade=0,depth=Infinity,dry=Infinity
  const last=[]
  d.rows.forEach((s,j)=>{
    const z=r.grid.origin[1]+j*r.grid.step
    depth=Math.min(depth,-clearance(s.center,z))
    for(const edge of [-1,0,1]){
      const x=s.path+edge*r.trail.width/2,y=sample(d,r,x,z)
      dry=Math.min(dry,clearance(x,z))
      if(j) grade=Math.max(grade,Math.abs(y-last[edge])/Math.hypot(x-d.rows[j-1].path-edge*r.trail.width/2,r.grid.step))
      last[edge]=y
    }
  })
  return {views,minChannelDepth:depth,minTrailClearance:dry,maxTrailGrade:grade}
}
