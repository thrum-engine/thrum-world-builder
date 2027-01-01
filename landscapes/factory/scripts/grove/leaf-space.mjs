// Grow into the available space around nearby twigs. Approximate a curled
// blade with an oriented oval. Reserve the wood before expanding any buds,
// then score candidate directions against wood and already expanded leaves.
// The score is a placement heuristic, not a proof of mesh separation.
import {point,plus,clamp} from './math.mjs'

const step=.135,segmentLength=.052
function cell(p){
  return Math.floor(p.x/step)+1024*(Math.floor(p.z/step)+1024*Math.floor(p.y/step))
}
function frame({dir,across,face,size,curl,width},origin){
  const u=plus(dir,face,curl).normalize()
  const v=across
  const n=point().crossVectors(v,u)
  const c=plus(origin,dir,size*.564).addScaledVector(face,.245*curl*size)
  const l=.456*size,w=width*size
  return {u,v,n,c,l,w,pad:size*.04}
}
function intrusion(rod,obj){
  const a=rod[0],b=rod[1],r=rod[2]
  // Closest point on a branch/leaf axis in the scaled leaf frame.
  const {c,u,v,n,l,w,pad}=obj
  const x=a.x-c.x,y=a.y-c.y,z=a.z-c.z,dx=b.x-a.x,dy=b.y-a.y,dz=b.z-a.z
  // A segment outside the thin dimension at both ends, on the
  // same side, cannot enter the oval anywhere in between.
  const s=(x*n.x+y*n.y+z*n.z)/(pad+r),h=(dx*n.x+dy*n.y+dz*n.z)/(pad+r)
  if((s>1&&s+h>=1)||(s< -1&&s+h<=-1))return 0
  const p=(x*u.x+y*u.y+z*u.z)/(l+r),f=(dx*u.x+dy*u.y+dz*u.z)/(l+r)
  const q=(x*v.x+y*v.y+z*v.z)/(w+r),g=(dx*v.x+dy*v.y+dz*v.z)/(w+r)
  const t=clamp(-(p*f+q*g+s*h)/(f*f+g*g+h*h+1e-10))
  return Math.max(0,1-(p+f*t)**2-(q+g*t)**2-(s+h*t)**2)
}
function axes(a){
  const {c,u,v,w,l,pad}=a
  return [[plus(c,u,-l),plus(c,u,l),pad],[plus(c,v,-w),plus(c,v,w),pad]]
}
export class LeafSpace{
  constructor(){
    this.cells=new Map()
    this.stats={leaves:0,turns:0,woodBefore:0,woodAfter:0,contactBefore:0,contactAfter:0}
  }
  keep(at,obstacle){
    const k=cell(at),rows=this.cells.get(k)??[]
    rows.push(obstacle);this.cells.set(k,rows)
  }
  path(points,thickness){
    for(let i=1;i<points.length;i++){
      const a=points[i-1],b=points[i],count=Math.max(1,Math.ceil(a.distanceTo(b)/segmentLength))
      for(let j=0;j<count;j++){
        const rod=[a.clone().lerp(b,j/count),a.clone().lerp(b,(j+1)/count),thickness]
        // Every bud tests this segment repeatedly, along different headings.
        const axis=rod[1].clone().sub(rod[0])
        this.keep(rod[0].clone().lerp(rod[1],.5),{rod,axis,length2:Math.max(axis.lengthSq(),1e-10)})
      }
    }
  }
  // A leaf growing at the junction of two shoots has further to travel
  // before its blade clears the bark. Keep its petiole attached at the
  // bud and lengthen only the portion inside a crowded fork.
  petiole(origin,dir,across,face,size,{steps:choices=[.098,.139,.189,.241,.31,.375],pad=.0029,rest=false}={}){
    const k=cell(origin),rods=[],limit=(size*choices.at(-1)+.099)**2
    for(let y=-1;y<=1;y++)for(let z=-1;z<=1;z++)for(let x=-1;x<=1;x++){
      const rows=this.cells.get(k+x+1024*(z+1024*y))
      if(rows)for(const row of rows){
        if(row.rod&&row.rod[0].distanceToSquared(origin)<limit)rods.push(row)
      }
    }
    const p=point(),d=point()
    function blocked(heading,f,pad){
      p.copy(origin).addScaledVector(heading,f*size)
      for(const {rod,axis,length2} of rods){
        d.subVectors(p,rod[0])
        const t=clamp(d.dot(axis)/length2)
        if(d.addScaledVector(axis,-t).lengthSq()<(rod[2]+pad)**2)return true
      }
      return false
    }
    function span(heading){
      for(const f of choices)if(!blocked(heading,f,pad)&&!blocked(heading,f+.125,pad+.0014))return f
    }
    const direct=span(dir)
    if(direct&&direct<=choices[2])return direct
    let best=direct??(choices.at(-1)+.025),cost=direct??1,turn
    for(const a of [.22,.47,.74,1.05])for(const u of [across,face])for(const sign of [-1,1]){
      const angle=a*sign,heading=dir.clone().applyAxisAngle(u,angle)
      const reach=span(heading)
      if(reach&&reach+.14*a<cost){
        best=reach;cost=reach+.14*a;turn={axis:u.clone(),angle}
      }
    }
    // A bud enclosed between several large branches can stay dormant.
    // First check the gaps between the two orthogonal growth planes.
    if(rest&&!direct&&!turn){
      for(const a of [.51,.91,1.28])for(let i=0;i<16;i++){
        const theta=(i+.5)*Math.PI/8
        const u=across.clone().multiplyScalar(Math.cos(theta)).addScaledVector(face,Math.sin(theta))
        const reach=span(dir.clone().applyAxisAngle(u,a))
        if(reach&&reach+.14*a<cost){best=reach;cost=reach+.14*a;turn={axis:u,angle:a}}
      }
      if(!turn)return null
    }
    if(turn)for(const vector of [dir,across,face])vector.applyAxisAngle(turn.axis,turn.angle)
    return best
  }
  sprout(origin,base){
    const neighbours=[]
    const limit=base.size+.087
    // Rods are indexed by their midpoint but filtered by their start.
    // Include half a segment plus a rounding margin around the bud.
    // Visit only those cells, keeping the original encounter order.
    const span=limit+.5*segmentLength+1e-9
    const ix=Math.floor((origin.x-span)/step),jx=Math.floor((origin.x+span)/step)
    const iy=Math.floor((origin.y-span)/step),jy=Math.floor((origin.y+span)/step)
    const iz=Math.floor((origin.z-span)/step),jz=Math.floor((origin.z+span)/step)
    for(let y=iy;y<=jy;y++)for(let z=iz;z<=jz;z++)for(let x=ix;x<=jx;x++){
      const set=this.cells.get(x+1024*(z+1024*y))
      if(set)for(const obj of set){
        const p=obj.rod?obj.rod[0]:obj.leaf.c
        if(origin.distanceToSquared(p)<limit*limit)neighbours.push(obj)
      }
    }
    function evaluate(choice,shift,maximum=Infinity){
      const leaf=frame(choice,origin)
      let cross
      let wood=0,contact=0
      for(const row of neighbours){
        if(row.rod)wood+=intrusion(row.rod,leaf)
        else{
          if(leaf.c.distanceToSquared(row.leaf.c)>(leaf.l+row.leaf.l+.013)**2)continue
          cross??=axes(leaf)
          contact+=Math.max(intrusion(row.cross[0],leaf),intrusion(row.cross[1],leaf),
            intrusion(cross[0],row.leaf),intrusion(cross[1],row.leaf))
        }
        // Every further intrusion contributes a non-negative cost.
        if(5*wood+contact+shift>=maximum)return
      }
      return {choice,leaf,wood,contact,cost:5*wood+contact+shift}
    }
    const original=evaluate(base,0)
    let best=original
    // Keep an unopposed shoot, and let a constrained shoot lean, roll
    // or stop short. A leaf must still emerge on its original side.
    if(original.cost>.045){
      for(const [twist,tilt,roll,growth] of trials){
        const shift=.091*(Math.abs(tilt)+Math.abs(twist)+Math.abs(roll)*.4)+.47*(1-growth)
        if(shift>=best.cost)continue
        const dir=base.dir.clone().applyAxisAngle(base.face,twist)
        const across=base.across.clone().applyAxisAngle(base.face,twist)
        dir.applyAxisAngle(across,tilt)
        across.applyAxisAngle(dir,roll)
        const face=point().crossVectors(across,dir)
        const choice={...base,dir,across,face,size:base.size*growth}
        const q=evaluate(choice,shift,best.cost)
        if(q&&q.cost<best.cost)best=q
        if(best.cost<.046)break
      }
    }
    const report=this.stats
    report.leaves++;report.turns+=Number(best!==original)
    report.woodBefore+=original.wood
    report.woodAfter+=best.wood
    report.contactBefore+=original.contact
    report.contactAfter+=best.contact
    const {dir,across,face,size}=best.choice
    const reach=this.petiole(origin,dir,across,face,size)
    const leaf=frame(best.choice,plus(origin,dir,size*(reach-.098)))
    this.keep(leaf.c,{leaf,cross:axes(leaf)})
    return {...best.choice,reach}
  }
}
const trials=[
  [.11,.24,.14,1],[-.13,-.21,-.19,1],[.28,-.04,.24,1],[-.27,.09,-.22,1],
  [.14,-.43,.28,.97],[-.19,.44,-.28,.97],[.35,.27,-.32,.93],[-.34,-.29,.28,.93],
  [.14,.18,-.56,.86],[-.31,.27,.54,.88],[.03,-.57,.14,.82],[-.06,.59,-.34,.83]
]

