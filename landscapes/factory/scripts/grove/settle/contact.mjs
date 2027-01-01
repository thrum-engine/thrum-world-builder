// Continuous collision for an upright rigid load falling along -Y. For two
// triangles, the vertical separation is affine over their common projection.
// Its extrema are on the vertices of that clipped polygon, including edge
// crossings with neither triangle's vertices inside the other.
import assert from 'node:assert/strict'
import {offset} from '../sdk/syntax.mjs'

const eps=1e-10
export const rounded=a=>+a.toFixed(6)
const cross=([x,z],[a,b],[u,v])=>(a-x)*(v-z)-(b-z)*(u-x)

export function triangle(a,b,c){
  const [x,y,z]=a,u=b[0]-x,v=b[2]-z,s=c[0]-x,t=c[2]-z
  const det=u*t-s*v
  // A wall has no area on which to rest. Lateral collision is handled by
  // the conservative plan envelopes before the vertical fall.
  if(Math.abs(det)<eps)return
  const p=b[1]-y,q=c[1]-y
  const A=(p*t-v*q)/det,B=(u*q-p*s)/det
  const points=[a,b,c].map(([x,,z])=>[x,z])
  if(det<0)points.reverse()
  return {points,x,y,z,A,B,lo:Math.min(y,b[1],c[1]),hi:Math.max(y,b[1],c[1]),
    x0:Math.min(x,b[0],c[0]),x1:Math.max(x,b[0],c[0]),z0:Math.min(z,b[2],c[2]),z1:Math.max(z,b[2],c[2])}
}

export function faces(model,at,yaw){
  const triangles=[]
  const [u,v,w]=model.pivot
  for(const {attributes:{POSITION:p},indices} of model.geometry){
    const points=[]
    for(let i=0;i<p.length;i+=3)points.push(offset(at,yaw,[p[i]+u,p[i+1]+v,p[i+2]+w]))
    for(let i=0;i<indices.length;i+=3){
      const face=triangle(points[indices[i]],points[indices[i+1]],points[indices[i+2]])
      if(face)triangles.push(face)
    }
  }
  assert(triangles.length,'No bearing surfaces in model')
  return triangles
}

function intersection(a,b){
  let poly=a.points
  for(let i=0;i<3&&poly.length;i++){
    const p=b.points[i],q=b.points[(i+1)%3]
    let prev=poly.at(-1),start=cross(p,q,prev)
    const next=[]
    for(const point of poly){
      const end=cross(p,q,point)
      if((start>=0)!==(end>=0)){
        const k=start/(start-end)
        next.push([prev[0]+k*(point[0]-prev[0]),prev[1]+k*(point[1]-prev[1])])
      }
      if(end>=0)next.push(point)
      start=end
      prev=point
    }
    poly=next
  }
  return poly
}

function hull(points){
  const sorted=points.sort(([x,z],[a,b])=>x-a||z-b)
  function half(list){
    const h=[]
    for(const p of list){
      while(h.length>1&&cross(h.at(-2),h.at(-1),p)<=eps)h.pop()
      h.push(p)
    }
    return h.slice(0,-1)
  }
  return [...half(sorted),...half(sorted.reverse())]
}

// Positive distance means the load line is strictly inside the polygon.
// A point or edge contact cannot support a freestanding stack.
export function stability(rim,point){
  if(rim.length<3)return -Infinity
  return Math.min(...rim.map((p,i)=>{
    const q=rim[(i+1)%rim.length]
    return cross(p,q,point)/Math.hypot(q[0]-p[0],q[1]-p[1])
  }))
}

const overlap=(a,b)=>a.x0<=b.x1&&a.x1>=b.x0&&a.z0<=b.z1&&a.z1>=b.z0
const height=(t,[x,z])=>t.y+t.A*(x-t.x)+t.B*(z-t.z)

export function drop(body,base,tolerance){
  const box={x0:Infinity,z0:Infinity,x1:-Infinity,z1:-Infinity}
  for(const tri of body){
    box.x0=Math.min(box.x0,tri.x0);box.z0=Math.min(box.z0,tri.z0)
    box.x1=Math.max(box.x1,tri.x1);box.z1=Math.max(box.z1,tri.z1)
  }
  const moving=body.slice().sort((a,b)=>a.lo-b.lo)
  const fixed=base.filter(tri=>overlap(box,tri)).sort((a,b)=>b.hi-a.hi)
  let first=-Infinity,pairs=0,touch=[]
  for(const a of fixed){
    if(a.hi-moving[0].lo<first-tolerance)break
    for(const b of moving){
      if(a.hi-b.lo<first-tolerance)break
      if(!overlap(a,b))continue
      pairs++
      for(const point of intersection(a,b)){
        const y=height(a,point)-height(b,point)
        if(y>first+tolerance)touch=[]
        first=Math.max(first,y)
        if(y>=first-tolerance)touch.push({point,y})
      }
    }
  }
  if(first===-Infinity)return
  const rim=hull(touch.filter(row=>row.y>=first-tolerance).map(row=>row.point))
  // A six-decimal SDK pose is rounded toward dry clearance, never into
  // the support. The resulting maximum gap is less than one micrometre.
  const y=Math.ceil(first*1e6)/1e6
  return {y,rim,pairs,gap_m:y-first}
}
