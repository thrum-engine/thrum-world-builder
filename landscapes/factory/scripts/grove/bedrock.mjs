// The continuous part of a weathered outcrop. The block faces belong to a
// world-space fracture network, so a new export rect cuts the same stone.
// The upper surface is a plane fitted under the game's step clearance.
import {random,noise,point,mix,ramp,clamp} from './math.mjs'

export function fracture(seed,pitch,az){
  const c=Math.cos(az),s=Math.sin(az)
  const long=pitch*1.41,short=pitch*.73
  const toGrid=(x,z)=>[(x*c+z*s)/short,(z*c-x*s)/long]
  const toWorld=(x,z)=>point(c*x*short-s*z*long,0,s*x*short+c*z*long)
  function origin(i,j){
    const r=random('crack',seed,i,j)
    return [i+r(-.426,.426),j+r(-.437,.437)]
  }
  function split(i,j,centre){
    const [u,v]=centre
    let rim=[[-2,-2],[2,-2],[2,2],[-2,2]]
    // Work in the contracted space of the bed. The affine stretch back
    // into the world preserves both sides of each neighbouring joint.
    for(let dz=-2;dz<=2;dz++)for(let dx=-2;dx<=2;dx++){
      if(!dz&&!dx)continue
      const [m,n]=origin(i+dx,j+dz)
      const x=m-u,z=n-v,h=(x*x+z*z)*.5
      const clipped=[]
      let [a,b]=rim.at(-1),d=x*a+z*b-h
      for(const [f,g] of rim){
        const e=x*f+z*g-h
        if((d>0)!==(e>0))clipped.push([mix(a,f,d/(d-e)),mix(b,g,d/(d-e))])
        if(e<=0)clipped.push([f,g])
        a=f;b=g;d=e
      }
      rim=clipped
    }
    const clean=rim.filter(([x,z],k)=>{
      const [a,b]=rim[(k+1)%rim.length]
      return Math.hypot(a-x,b-z)>.069
    })
    return clean.map(([x,z])=>toWorld(x+u,z+v))
  }
  return {toGrid,toWorld,origin,split}
}

// Find every possible extremum of a plane over the piecewise-linear
// floor inside a convex footprint. Besides its corners, the candidates
// are interior grid nodes and cuts of an edge by a grid or diagonal line.
export function contactSamples(rim,grid,sample){
  const {step,origin:[ox,oz]}=grid
  const vertices=rim.map(({x,z})=>[(x-ox)/step,(z-oz)/step])
  const points=[]
  function add(i,j){
    const x=ox+i*step,z=oz+j*step
    points.push(point(x,sample(x,z),z))
  }
  let [u,v]=vertices.at(-1)
  for(const [x,z] of vertices){
    add(x,z)
    for(const [a,b] of [[u,x],[v,z],[u-v,x-z]]){
      const high=Math.max(a,b)
      for(let k=Math.floor(Math.min(a,b))+1;k<high;k++){
        const w=(k-a)/(b-a)
        add(mix(u,x,w),mix(v,z,w))
      }
    }
    u=x;v=z
  }
  const X=vertices.map(q=>q[0]),Z=vertices.map(q=>q[1])
  const right=Math.floor(Math.max(...X)),bottom=Math.floor(Math.max(...Z))
  for(let i=Math.ceil(Math.min(...X));i<=right;i++)for(let j=Math.ceil(Math.min(...Z));j<=bottom;j++){
    if(vertices.every(([x,z],k)=>{
      const [a,b]=vertices[(k+1)%vertices.length]
      return (i-x)*(b-z)<=(j-z)*(a-x)
    }))add(i,j)
  }
  return points
}

// Match the local fall in least squares, then rotate the exposed face a
// little toward the natural plane of the bedding. All corners and bevels
// remain in the convex footprint, below the same upper bound.
function face(samples,centre,r,stepHeight){
  let xx=0,zz=0,xz=0,xh=0,zh=0
  for(const p of samples){
    const x=p.x-centre.x,z=p.z-centre.z,h=p.y-centre.y
    xx+=x*x;zz+=z*z;xz+=x*z;xh+=x*h;zh+=z*h
  }
  const det=xx*zz-xz*xz
  if(det<1e-8)return
  const angle=r(.72,1.14)
  const u=(xh*zz-zh*xz)/det*angle+r(-.165,.165)
  const v=(zh*xx-xh*xz)/det*angle+r(-.118,.118)
  const d=p=>(p.x-centre.x)*u+(p.z-centre.z)*v
  const h=Math.min(...samples.map(p=>p.y-d(p)))+stepHeight*r(.67,.971)
  return p=>h+d(p)
}

// A contact field shared with the terrain material. Overlap neighbouring
// outcrops and carry exposed stone further in the direction of fall.
export function contact(stamps){
  const cell=4,index=new Map()
  for(const p of stamps){
    const R=4*p.radius
    for(let i=Math.floor((p.x-R)/cell);i<=Math.floor((p.x+R)/cell);i++)
      for(let j=Math.floor((p.z-R)/cell);j<=Math.floor((p.z+R)/cell);j++){
        const key=i+65536*j
        if(!index.has(key))index.set(key,[])
        index.get(key).push(p)
      }
  }
  return (x,z,grit)=>{
    const rows=index.get(Math.floor(x/cell)+65536*Math.floor(z/cell))
    if(!rows)return 0
    let field=0
    for(const p of rows){
      const dx=(x-p.x)/p.radius,dz=(z-p.z)/p.radius
      const d=Math.sqrt(dx*dx+dz*dz)-.29*clamp(dx*p.u+dz*p.v,0,3)
      field=Math.max(field,1-ramp(.55,2.89,d+.69*(grit-.71)))
    }
    return field
  }
}

// Older worlds select plates in the projection. When a biome records the
// bed, use that decision on every target and only fit the visible face here.
export function exposed(seed,i,j,x,z,ground,field){
  const fuzz=noise(x*.65,z*.66,seed+154)
  const cuts=field(x,z,fuzz)
  const u=ground(x+.5,z)-ground(x-.5,z),v=ground(x,z+.5)-ground(x,z-.5)
  const grade=Math.hypot(u,v)
  const wear=noise(x*.195,z*.242,seed+451)
  const depth=grade*.81+.387*cuts+.366*(wear-.46)+.33*(fuzz-.52)
  return random('beds',seed,i,j)()<ramp(.44,1.029,depth)
}

export function beds(source,ground,grid,height,field,tileFor,emit,options){
  const {scene:{world,patch:[l,t,r,b]}}=source
  const seed=world?.seed??1
  const {pitch=.81,strike=18}=options
  const {origin,toGrid,toWorld,split}=fracture(seed,pitch,strike*Math.PI/180)
  const corners=[toGrid(l,t),toGrid(r,t),toGrid(l,b),toGrid(r,b)]
  const X=corners.map(v=>v[0]),Z=corners.map(v=>v[1])
  const right=Math.ceil(Math.max(...X)),bottom=Math.ceil(Math.max(...Z))
  let count=0
  for(let j=Math.floor(Math.min(...Z));j<=bottom;j++)for(let i=Math.floor(Math.min(...X));i<=right;i++){
    const uv=origin(i,j),centre=toWorld(...uv)
    const {x,z}=centre
    if(x<l+pitch*2||z<t+pitch*2||x>=r-pitch*2||z>=b-pitch*2)continue
    centre.y=ground(x,z)
    const {river}=world??{}
    if(river&&river.enabled!==false&&centre.y<(river.datum??0)-z*river.fall+.128)continue
    if(!(source.plates?source.plates.has(i,j):exposed(seed,i,j,x,z,ground,field)))continue
    const r0=random('beds',seed,i,j)
    r0()
    const outer=split(i,j,uv)
    if(outer.length<3)continue
    const samples=contactSamples(outer,grid,ground)
    const cap=face(samples,centre,r0,height)
    if(!cap)continue
    const bevel=r0(.036,.103),cut=r0(.708,.97)
    const rings=[{ring:[],v:.911},{ring:[],v:r0(.48,.693)},{ring:[],v:r0(.079,.32)}]
    for(const p of outer){
      const a=p.clone().lerp(centre,r0(.018,.11))
      const q=p.clone().lerp(centre,1-cut+r0(.106,.29))
      a.y=cap(a)-bevel*r0(.33,1.82)
      q.y=cap(q)-r0(0,.036)
      const base=p.clone()
      base.y=Math.min(cap(base)-height,ground(p.x,p.z))-.081
      rings[0].ring.push(base)
      rings[1].ring.push(a)
      rings[2].ring.push(q)
    }
    if(!rings[2].ring.some(q=>q.y-ground(q.x,q.z)>.021)&&cap(centre)-centre.y<.024)continue
    emit(tileFor(x,z),rings,r0,true)
    count++
  }
  return count
}

// In exposed banks a detached vertical bundle reads as a row of posts.
// Split the protruding face of the intact shelf into tapered, inclined
// blocks instead. All layers are convex combinations of points in the
// game's existing exclusion, so this never changes a collision volume.
function split(rim,normal,cut){
  const cells=[[],[]]
  let a=rim.at(-1),d=a.dot(normal)-cut
  for(const p of rim){
    const h=p.dot(normal)-cut
    if((d<0)!==(h<0)){
      const q=a.clone().lerp(p,d/(d-h))
      cells[0].push(q)
      cells[1].push(q)
    }
    cells[h<0?0:1].push(p)
    a=p;d=h
  }
  return cells.map(ring=>ring.filter((p,k)=>p.distanceTo(ring[(k+1)%ring.length])>.055))
}
const direction=a=>point(Math.cos(a),0,Math.sin(a))
const core=ring=>ring.reduce((a,p)=>a.add(p),point()).divideScalar(ring.length)
function area(ring){
  let a=ring.at(-1),sum=0
  for(const b of ring){
    sum+=a.x*b.z-a.z*b.x
    a=b
  }
  return sum*.5
}
export function ledge(tile,p,solid,ground,weather,yaw,rise,emit){
  const {x,z,radius:R}=solid
  const rng=random('shelf',p.key)
  const n=Math.floor(rng(8,13)),phase=rng(0,6.28)
  const lip=direction(yaw+Math.PI+rng(-.36,.36))
  const strike=direction(p.yaw+rng(-.23,.23))
  const rim=Array.from({length:n},(_,i)=>{
    const a=phase+Math.PI*2*(i+rng(-.24,.24))/n
    const q=direction(a)
    return q.addScaledVector(lip,-q.dot(lip)*.127)
  })
  let pieces=[rim]
  const seams=Math.floor(rng(1,6))
  for(let i=0;i<seams;i++){
    const [front,...rest]=pieces.sort((a,b)=>area(b)-area(a))
    const across=direction(p.yaw+.5*Math.PI*(i%2)+rng(-.44,.44))
    const mid=core(front)
    const cuts=split(front,across,mid.dot(across)+rng(-.25,.25)*Math.sqrt(area(front)))
    if(cuts.every(r=>r.length>=3&&area(r)>.064))pieces=rest.concat(cuts)
  }
  const h=ground(x,z),front=clamp((h-p.y)/R)
  const lift=clamp((rise/R-front)*rng(.39,.92),.48,2.38)
  const exposed=lift*(1-.26*weather)
  const back=lip.clone().multiplyScalar(rng(.12,.48)).addScaledVector(strike,rng(-.29,.29))
  const dip=lip.clone().multiplyScalar(rng(-.04,.59)).addScaledVector(strike,rng(-.41,.4))
  const lean=clamp(rng(.075,.29)+weather*.16)
  for(const [j,cell] of pieces.entries()){
    const r=random('broken',p.key,j)
    const centre=core(cell)
    const ridge=exposed+r(-.48,.33)+.45*centre.dot(lip)
    const cap=Math.max(ridge,.28)
    const slope=dip.clone().addScaledVector(strike,r(-.48,.43)).addScaledVector(lip,r(-.36,.47))
    const top=cell.map(q=>h+R*(cap+q.dot(slope)+r(-.119,.096)))
    const min=Math.min(h,...cell.map(q=>ground(x+q.x*R,z+q.z*R)))-.28*R
    const rings=[]
    function layer(t,v,span,wobble,tilt){
      const ring=cell.map((q,i)=>{
        const local=q.clone().lerp(centre,span+r(-wobble,wobble))
        const b=local.lerp(back,tilt)
        return point(x+b.x*R,mix(min,Math.max(min+.27*R,top[i]),t),z+b.z*R)
      })
      rings.push({ring,v})
    }
    layer(0,.957,.013,.012,0)
    const shoulder=r(.43,.64)
    layer(shoulder,.879-.65*shoulder,.083,.061,lean*.14)
    if(cap>1.17&&r()<.72){
      layer(shoulder+.044,.838-.65*shoulder,.19,.09,lean*.21)
      layer(shoulder+.09,.793-.65*shoulder,.054,.04,lean*.28)
    }
    const erosion=r(.086,.251)
    layer(1-erosion,.069+erosion,.126,.112,lean*.68)
    layer(1,.052,r(.243,.473),.183,lean)
    emit(tile,rings,r)
  }
  return pieces.length
}
