// A contact rule for plants with a broad, solid lower crown. Find a pose
// around the existing root. Solve in game metres against actual surfaces,
// separate from the backend's choice of how to represent an orientation.

const half=Math.PI
const turn=(a,b)=>Math.atan2(Math.sin(a-b),Math.cos(a-b))
export function pitchVectors(p,angle){
  const c=Math.cos(angle),s=Math.sin(angle)
  const out=new Float32Array(p.length)
  for(let i=0;i<p.length;i+=3){
    out[i]=c*p[i]+s*p[i+1]
    out[i+1]=c*p[i+1]-s*p[i]
    out[i+2]=p[i+2]
  }
  return out
}

// Keep the lowest and most outstretched part of each sector. Include a
// second support at half reach to catch pinching close to the stem.
export function spread(positions,shoulder){
  const points=[]
  let radius=0,span=0
  for(let i=0;i<positions.length;i+=3){
    const x=positions[i],y=positions[i+1],z=positions[i+2]
    const r=Math.hypot(x,z)
    radius=Math.max(r,radius)
    span=Math.max(span,Math.hypot(r,y))
    points.push({x,y,z,r,sector:Math.floor(Math.atan2(z,x)*18/half)})
  }
  const limits=new Map()
  for(const p of points){
    const band=Math.floor(2.5*p.r/radius)*40+p.sector
    for(const [i,slope] of [0,1.4].entries()){
      const k=band*2+i
      const gap=p.y-slope*p.r
      if(!limits.has(k)||limits.get(k).gap>gap)limits.set(k,{gap,p})
    }
  }
  const outline=Array.from(new Set(Array.from(limits.values(),v=>v.p)))
  const shape=outline.flatMap(p=>[p.x,p.y,p.z])
  const h=-Math.min(...shoulder.map(v=>v[1]))
  return {radius,span,h,form:angle=>({angle,crown:pitchVectors(shape,angle),base:pitchVectors(shoulder.flat(),angle),tips:pitchVectors(positions,angle)})}
}

function face(field,x,z,d){
  const near=field(x,z)
  let dx=0,dz=0
  for(let i=0;i<8;i++){
    const a=half*.25*i,u=Math.cos(a),v=Math.sin(a)
    const h=field(x+d*u,z+d*v)-near
    dx+=h*u;dz+=h*v
  }
  const slope=Math.hypot(dx,dz)/(4*d)
  return [Math.atan2(dz,-dx),Math.atan(slope)]
}

function solution({x,z,scale,yaw},model,forms,field,space,pass){
  const {h,radius,span}=model
  const depth=scale*h
  const [aspect,tilt]=face(field,x,z,Math.max(.058,radius*.46*scale))
  const centre=field(x,z)
  const unit=Math.max(.012,radius*scale)
  const clearance=size=>Math.max(.002,Math.min(.018,span*scale*size*.031))
  const bias=Math.sin(turn(yaw,aspect))*.37
  let best
  const weight=pass?18:9
  function trial(index,heading,size=1,u=x,v=z,top=centre){
    const length=scale*size
    const {angle,crown,base}=forms[index]
    const c=Math.cos(heading)*length,s=Math.sin(heading)*length
    const sample=(q,i)=>field(u+c*q[i]+s*q[i+2],v+c*q[i+2]-s*q[i])-length*q[i+1]
    let y=top+.48*depth*size
    for(let i=0;i<base.length;i+=3)y=Math.min(y,sample(base,i)-.0018)
    const bury=Math.max(0,top-y)
    const angleCost=Math.abs(angle-tilt*.81)+.23*Math.abs(turn(yaw,heading))
    const limit=clearance(size)
    const stop=best?best.loss*size*unit/weight+limit:Infinity
    let max=0,under=0,sum=0
    for(let i=0;i<crown.length;i+=3){
      const need=sample(crown,i)-y
      if(need<=0)continue
      if(need>stop)return
      if(need>max)max=need
      under++;sum+=need
    }
    const blocked=Math.max(0,max-limit)
    const move=Math.hypot(u-x,v-z)
    const loss=move*.24/unit+(blocked*weight/size+max*.49+sum*9/crown.length+bury*.72)/unit+under*.75/crown.length+angleCost*.017+.135*(1-size)
    if(!best||loss<best.loss)best={index,x:u,y,z:v,yaw:heading,loss,under,max,size,move}
  }
  trial(0,yaw)
  const initial=best.max
  if(initial>.0015){
    trial(0,yaw+half*.31)
    for(let i=1;i<forms.length;i++){
      const delta=Math.abs(forms[i].angle-tilt)
      if(delta>.51&&best.max<unit*.19)continue
      trial(i,aspect+bias)
      trial(i,aspect)
      if(best.max>.003){
        trial(i,aspect-.38)
        trial(i,aspect+.38)
      }
    }
  }
  if(best.max>Math.min(clearance(1),Math.max(.003,unit*.016))){
    // Crevices and boulder edges can be steeper at the tip than the
    // shoulder suggests. Test the other side of a ridge before curbing
    // growth. A shorter crown is appropriate only where space is scarce.
    for(const size of [1,.84,.67,.53]){
      if(size<1&&best.max<Math.min(clearance(best.size),Math.max(.009,unit*.03)))break
      const [edge]=face(field,x,z,Math.max(.045,radius*.81*scale*size))
      for(let i=0;i<forms.length;i++){
        if(!i){
          trial(0,yaw,size)
          for(const d of [1.71,-1.69,3.04])trial(0,yaw+d,size)
        }else{
          for(const d of [edge,aspect-.15,aspect+.15,edge-.58,edge+.58])trial(i,d,size)
        }
      }
    }
  }
  // A procedurally sown plant can establish itself slightly to one
  // side of the seed in a crevice. Keep the entire new growth disc
  // within the original reservation. Fixed anchors have no allowance.
  if(space>0&&best.max>clearance(best.size)){
    seek:for(const amount of [.14,.27,.45,.58]){
      const size=1-amount,reach=amount*space*.998
      for(let j=0;j<9;j++){
        const a=aspect+(j&1?-1:1)*Math.ceil(j/2)*2*half/9
        const u=Math.fround(x+reach*Math.cos(a)),v=Math.fround(z-reach*Math.sin(a))
        const top=field(u,v)
        if(Math.abs(top-centre)>reach*1.6+.022)continue
        const [normal]=face(field,u,v,Math.max(.038,radius*.48*scale*size))
        for(let i=0;i<forms.length;i++){
          for(const d of i?[normal,normal-.53,normal+.53]:[yaw,yaw+1.87])trial(i,d,size,u,v,top)
        }
        if(best.max<clearance(best.size)*.47)break seek
      }
    }
  }
  if(space>0&&best.max>clearance(best.size)){
    // Search a few intermediate growth directions on an uneven edge.
    // Nearby full poses are cheap to reject as soon as one tip collides.
    seek:for(const size of pass?[.87,.66,.54,.48,.41,.38,.32]:[.86,.69,.52,.409]){
      const reach=(1-size)*space*.998
      for(let j=0;j<(pass?48:21);j++){
        const a=aspect+pass*1.737+j*2.399963,step=reach*(j%3===0?.34:j%3===1?.71:1)
        const u=Math.fround(x+step*Math.cos(a)),v=Math.fround(z-step*Math.sin(a))
        const top=field(u,v)
        if(Math.abs(top-centre)>step*1.63+(pass?.102:.028))continue
        const [normal]=face(field,u,v,Math.max(.024,radius*.33*scale*size))
        for(let i=0;i<forms.length;i++){
          for(const d of i?[normal,normal-.29,normal+.29,aspect,aspect-.84,aspect+.84]:[yaw+a,yaw+1.23+a])trial(i,d,size,u,v,top)
        }
        if(best.max<clearance(best.size)*.79)break seek
      }
    }
  }
  return {...best,initial,aspect,tilt}
}

// The shortlist can miss a narrow ledge between sectors. Recheck the
// winning pose on the full outer leaf geometry across all representations.
// Add only the missed witnesses to the search for this particular site.
export function seatCrown(row,model,forms,field,space=0){
  let winner
  for(let pass=0;pass<6;pass++){
    const pose=solution(row,model,forms,field,space,pass)
    const {index,x,y,z,yaw,size}=pose
    const scale=row.scale*size,p=forms[index].tips,c=Math.cos(yaw)*scale,s=Math.sin(yaw)*scale
    const limit=Math.max(.0023,Math.min(.022,model.span*scale*.04))
    const blocked=[]
    let gap=pose.max
    for(let i=0;i<p.length;i+=3){
      const g=field(x+c*p[i]+s*p[i+2],z+c*p[i+2]-s*p[i])-y-scale*p[i+1]
      gap=Math.max(gap,g)
      if(g>Math.max(limit,pose.max+.0004))blocked.push({i,g})
    }
    const error=Math.max(0,gap-limit)/scale
    if(!winner||error<winner.error)winner={...pose,max:gap,error}
    if(!blocked.length&&(!space||!error||pass>=2))break
    const more=blocked.sort((a,b)=>b.g-a.g).slice(0,12)
    forms=forms.map(q=>({...q,crown:[...q.crown,...more.flatMap(({i})=>[q.tips[i],q.tips[i+1],q.tips[i+2]])]}))
  }
  return winner
}

