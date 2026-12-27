// The terrain is older than its debris. Test both representations of the
// fitted wood before resting thin sheets on it. Preserve an artist's anchor.
// Work in metres. Only overlapping footprints enter the narrow phase.
import {Box3,Euler,Matrix4,Vector3 as V} from 'three'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {pebbleChart,pebble,grainSite} from './clast.mjs'
import {conform} from './drape.mjs'

const cell=.36,pad=.00045
const slot=x=>Math.floor(x/cell)

function patch(p,i){
  const vertices=[]
  for(let j=0;j<p.length;j+=3)vertices.push(new V(p[j],p[j+1],p[j+2]))
  const faces=[]
  for(let j=0;j<i.length;j+=3){
    const a=vertices[i[j]],b=vertices[i[j+1]],c=vertices[i[j+2]]
    const x0=Math.min(a.x,b.x,c.x),z0=Math.min(a.z,b.z,c.z)
    const x1=Math.max(a.x,b.x,c.x),z1=Math.max(a.z,b.z,c.z)
    faces.push({a,b,c,x0,z0,x1,z1})
  }
  return {faces,vertices,box:new Box3().setFromPoints(vertices)}
}

function supports(models,registry,settled,cover){
  const groups=new Map(),templates=new Map(),cache=new Map()
  function visit(box,fn){
    for(let i=slot(box.min.x);i<=slot(box.max.x);i++)
      for(let j=slot(box.min.z);j<=slot(box.max.z);j++)fn(i+'/'+j)
  }
  for(const p of settled.values()){
    const entry=registry[p.asset]
    const mineral=p.asset.startsWith('rock-')
    if(!entry||!mineral&&!entry.twig&&p.asset!=='litter-0')continue
    if(!templates.has(p.asset)){
      const parts=entry.levels.flatMap(l=>models[l.name].parts)
      const bounds=new Box3()
      for(const q of parts)bounds.union(new Box3().setFromArray(q.attributes.POSITION))
      templates.set(p.asset,{parts,bounds})
    }
    const {parts,bounds}=templates.get(p.asset)
    const m=new Matrix4().makeRotationFromEuler(new Euler(p.tilt[0],p.yaw,p.tilt[1],'ZXY'))
      .scale(new V(...p.scale)).setPosition(p.x,p.y,p.z)
    const box=bounds.clone().applyMatrix4(m),entryAt={box,p,m,parts,mineral}
    visit(box,key=>{
      if(!groups.has(key))groups.set(key,[])
      groups.get(key).push(entryAt)
    })
  }
  const chart=pebbleChart()
  for(const page of cover?.product.layer.pages??[]){
    if(!page.counts[0])continue
    const bytes=readFileSync(join(cover.root,page.hash+'.bin'))
    for(let i=0;i<page.counts[0];i++){
      const p=grainSite(bytes,i),at=new V(...p.root)
      const box=new Box3(at,at).clone().expandByScalar(2.4*p.radius)
      const entryAt={box,p,mineral:true}
      visit(box,key=>{
        if(!groups.has(key))groups.set(key,[])
        groups.get(key).push(entryAt)
      })
    }
  }
  function geometry({m,parts,p,mineral}){
    if(cache.has(p))return cache.get(p)
    const v=[],indices=[],point=new V()
    if(!m){
      // A single stream record drives both near and far topology.
      // Test their union, including the coarse chords at the switch.
      const chip=pebble(chart,p)
      v.push(...chip.p)
      indices.push(...chip.faces,...chart.coarse)
    }
    for(const part of parts??[]){
      const offset=v.length/3,positions=part.attributes.POSITION
      for(let k=0;k<positions.length;k+=3)point.fromArray(positions,k).applyMatrix4(m).toArray(v,v.length)
      for(const i of part.indices)indices.push(offset+i)
    }
    const shape=patch(v,indices)
    shape.mineral=mineral
    // Keep the scratch geometry bounded even across a dense catchment.
    if(cache.size>=24)cache.delete(cache.keys().next().value)
    cache.set(p,shape)
    return shape
  }
  function drop(shape){
    shape.sheet=true
    visit(shape.box,key=>{
      if(!groups.has(key))groups.set(key,[])
      groups.get(key).push(shape)
    })
  }
  function nearby(box){
    const candidates=new Set()
    visit(box,key=>{
      for(const t of groups.get(key)??[])if(box.intersectsBox(t.box))candidates.add(t)
    })
    return [...candidates].map(q=>q.sheet?q:geometry(q))
  }
  return {nearby,drop}
}

const area=(a,b,q)=>(b.x-a.x)*(q.z-a.z)-(b.z-a.z)*(q.x-a.x)
// Each convex clipping step adds at most one corner. Reuse two small
// polygons across triangle pairs instead of allocating at every edge.
const polygon=()=>Array.from({length:7},()=>new V())
function clip(input,count,out,a,b,sign){
  let n=0,last=input[count-1],v=sign*area(a,b,last)
  for(let i=0;i<count;i++){
    const next=input[i],u=sign*area(a,b,next)
    if((u>=0)!==(v>=0))out[n++].copy(last).lerp(next,v/(v-u))
    if(u>=0)out[n++].copy(next)
    last=next;v=u
  }
  return n
}

// Clip a support triangle against the leaf in plan. Vertical separation is
// affine over the polygon, so the extrema occur at polygon vertices. This
// also catches a fine twig passing between all the samples on a broad leaf.
export function overlaps(leaf,wood){
  const constraints=[],temp=polygon(),q=polygon(),face=[]
  let crosses=0,under=false,above=false
  for(const f of leaf.faces){
    const {a,b,c,x0,x1,z0,z1}=f
    const d=area(a,b,c),side=Math.sign(d)
    if(Math.abs(d)<1e-14)continue
    const ab=b.distanceToSquared(a)-(b.y-a.y)**2
    const ac=c.distanceToSquared(a)-(c.y-a.y)**2
    const bc=c.distanceToSquared(b)-(c.y-b.y)**2
    for(const g of wood.faces){
      if(g.x1<x0||g.x0>x1||g.z1<z0||g.z0>z1)continue
      face[0]=g.a;face[1]=g.b;face[2]=g.c
      const first=clip(face,3,q,a,b,side)
      if(!first)continue
      const second=clip(q,first,temp,b,c,side)
      if(!second)continue
      const count=clip(temp,second,q,c,a,side)
      if(!count)continue
      let low=Infinity,high=-Infinity
      for(let j=0;j<count;j++){
        const p=q[j]
        const v=area(c,a,p)/d,w=area(a,b,p)/d,u=1-v-w
        const y=a.y+(b.y-a.y)*v+(c.y-a.y)*w
        const rise=p.y-y
        low=Math.min(low,rise);high=Math.max(high,rise)
        // Under a parabolic bend the actual triangle stays planar.
        // Store the difference between that chord and the smooth
        // surface. Without it a twig can reappear between vertices.
        constraints.push({x:p.x,z:p.z,rise:rise+pad*1.35,chord:u*v*ab+u*w*ac+v*w*bc})
      }
      if(low<pad&&high>-pad)crosses++
      if(low<0)under=true
      if(high>0)above=true
    }
  }
  // A small leaf can also be wholly enclosed by a solid boulder.
  if(wood.mineral&&under&&above&&!crosses)crosses++
  return {crosses,constraints}
}

export function sheet(model,pose,ground){
  const q={positions:[],indices:[],normals:[],uv:[]}
  const datum=model.tags.joints[0][1]
  for(const part of model.parts)conform(part,pose,datum,ground,q)
  return patch(q.positions,q.indices)
}

// Support the blade and its stalk with one shared bend and tilt.
// The lowest legal plane for a given tilt is the maximum rise at any
// corner or crossing. Minimise its height over the body of the blade and
// resist excessive tilt. The same shear preserves the joint and curl.
function bearings(leaf,contacts,floor){
  const c=leaf.vertices.reduce((v,p)=>v.add(p),new V()).multiplyScalar(1/leaf.vertices.length)
  const limits=[]
  for(const q of contacts)for(const a of q.constraints){
    const x=a.x-c.x,z=a.z-c.z
    limits.push({x,z,base:a.rise,delta:x*x+z*z+a.chord,rise:0})
  }
  for(const p of leaf.vertices){
    const x=p.x-c.x,z=p.z-c.z
    limits.push({x,z,base:floor(p.x,p.z)-p.y,delta:x*x+z*z,rise:0})
  }
  return {c,limits}
}

function support(leaf,{c,limits},floor,curve=0){
  let peakPoint=limits[0]
  for(const p of limits){
    p.rise=p.base+curve*p.delta
    if(p.rise>peakPoint.rise)peakPoint=p
  }
  // A constraint much lower than the highest one is redundant at
  // every allowed tilt. This matters on the scaly surface of a cone.
  const possible=limits.filter(a=>(a.rise-peakPoint.rise)**2<=.53**2*((a.x-peakPoint.x)**2+(a.z-peakPoint.z)**2))
  let best={u:0,v:0,cost:peakPoint.rise,h:peakPoint.rise}
  // A contact blocking a tilt also tends to block the next one.
  // Stop as soon as staying here is cheaper, keeping that witness.
  let edge=peakPoint
  const trySlope=(u,v)=>{
    const norm=u*u+v*v
    if(norm>.53*.53)return
    const penalty=.013*norm
    let h=edge.rise-edge.x*u-edge.z*v
    if(h+penalty>=best.cost)return
    for(let i=0;i<possible.length;i++){
      const a=possible[i],x=a.rise-a.x*u-a.z*v
      if(x>h){
        if(x+penalty>=best.cost){edge=a;return}
        h=x;edge=a
      }
    }
    const cost=h+penalty
    if(cost<best.cost)best={u,v,h,cost}
  }
  for(let step=.27;step>.002;step*=.5){
    const {u,v}=best
    for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++)if(i||j)trySlope(u+i*step,v+j*step)
  }
  const {h,u,v}=best,lift=(x,z)=>h+u*(x-c.x)+v*(z-c.z)-curve*((x-c.x)**2+(z-c.z)**2)
  const bed=(x,z)=>floor(x,z)+lift(x,z)
  let peak=0,gap=Infinity,motion=0
  for(const q of leaf.vertices){
    const rise=lift(q.x,q.z)
    gap=Math.min(gap,q.y+rise-floor(q.x,q.z))
    peak=Math.max(peak,rise)
    motion+=Math.abs(rise)
  }
  return {curve,bed,gap,peak,cost:motion/leaf.vertices.length+.011*(u*u+v*v)+.00031*curve*curve+1.08*gap+.064*peak+Math.max(0,peak-.043)*.45}
}


// Resolve each layer in a stable order so placing the same group in a
// different stream of cells or changing a draw batch never re-stacks it.
export function settleLeaves(models,registry,settled,leaves,ground,authored=new Set(),cover){
  const {nearby,drop}=supports(models,registry,settled,cover)
  const plans=new Map()
  const fixed=p=>authored.has(p.id)||!/^(shed|litter|sweep|strand|catch)\//.test(p.id)
  const contact=leaf=>{
    const others=nearby(leaf.box.clone().expandByScalar(pad))
    const hits=[]
    for(const t of others){
      const q=overlaps(leaf,t)
      if(q.crosses)hits.push({...q,sheet:t.sheet,mineral:t.mineral})
    }
    return hits
  }
  function plan(p,model){
    const original=sheet(model,p,ground)
    const before=contact(original)
    if(!before.length){drop(original);return}
    let best
    function tryRest(turn,dx=0,dz=0){
      const slip=Math.hypot(dx,dz),price=Math.abs(turn)*.005+slip*.236
      if(best&&price>=best.cost)return
      const pose=price?{...p,x:p.x+dx,z:p.z+dz,yaw:p.yaw+turn}:p
      const leaf=price?sheet(model,pose,ground):original
      const hits=price?contact(leaf):before
      const limits=hits.length?bearings(leaf,hits,ground):null
      let fit=hits.length?support(leaf,limits,ground):{curve:0,bed:ground,cost:0,gap:0,peak:0}
      if(fit.peak>.006&&(!best||fit.cost*.65+price<best.cost)){
        const size=leaf.box.getSize(new V()).length()
        for(const amount of [.14,.27,.39]){
          const test=support(leaf,limits,ground,amount/size)
          if(test.cost<fit.cost)fit=test
        }
      }
      if(best&&price+fit.cost>=best.cost)return
      const result=hits.length?sheet(model,pose,fit.bed):leaf
      const after=hits.length?contact(result).length:0
      const cost=price+fit.cost+after+Math.max(0,fit.gap-.003)*3
      if(!best||cost<best.cost)best={...fit,pose,turn,slip,cost,after,result}
    }
    tryRest(0)
    if(!fixed(p)){
      for(const turn of [-.31,.31,-.67,.67,-1.03,1.03,1.59,-1.59,2.1,-2.1,2.65,-2.65,Math.PI])tryRest(turn)
      // A loose leaf caught on a tall spike can slide by a fraction of
      // its span. Preserve the source ID and the original game record.
      if(best.gap>.002||best.peak>.037||best.after){
        const span=original.box.getSize(new V()).length()
        for(const scale of [.18,.33]){
          const r=Math.min(.07,span*scale)
          for(let k=0;k<8;k++){
            const angle=p.yaw+k*Math.PI/4
            tryRest(0,r*Math.sin(angle),r*Math.cos(angle))
          }
        }
      }
      if(best.gap>.0025||best.peak>.046||best.after){
        const span=original.box.getSize(new V()).length()
        for(let i=0;i<53&&(best.gap>.0025||best.peak>.046||best.after);i++){
          const a=p.yaw+2.39996323*i,r=Math.min(.079,span*(.21+.068*(i%4)))
          const turn=((i*.381967+1/3)%1-.5)*Math.PI*2
          tryRest(turn,r*Math.cos(a),r*Math.sin(a))
        }
      }
      // A leaf cannot rest on a near-vertical rock face. Give loose
      // material room to spill to the foot of the rock, in a local
      // search around its original bed. Ignore overhanging crowns without surface contact.
      const perched=()=>best.gap>.014||best.peak>.086||best.after
      if(perched()){
        const span=Math.min(.36,Math.max(.29,original.box.getSize(new V()).length()))
        for(const reach of [.35,.51,.73,1]){
          if(!perched())break
          const r=span*reach
          for(let k=0;k<16;k++){
            const angle=p.yaw+k*Math.PI/8
            tryRest(0,r*Math.sin(angle),r*Math.cos(angle))
            tryRest(1.7,r*Math.sin(angle),r*Math.cos(angle))
          }
        }
      }
    }
    const {result,...solution}=best
    drop(result)
    const wood=before.filter(q=>!q.sheet&&!q.mineral).length
    const mineral=before.filter(q=>q.mineral).length
    plans.set(p.key,{...solution,wood,mineral,leaves:before.length-wood-mineral})
    settled.set(p.key,best.pose)
  }
  const order=leaves.slice().sort(({p:a},{p:b})=>Number(fixed(b))-Number(fixed(a))||(a.key<b.key?-1:a.key>b.key?1:0))
  for(const {p,name} of order)plan(p,models[name])
  return plans
}
