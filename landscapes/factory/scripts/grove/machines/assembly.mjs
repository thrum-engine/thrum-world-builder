// All loadable parts use true, unshifted pivots. A wheel and a winch
// rotor can be attached directly at a socket in the receiving SDK.
import assert from 'node:assert/strict'
import {BufferGeometry,BoxGeometry,Float32BufferAttribute,CylinderGeometry,Euler,Quaternion,Vector3,
  TorusGeometry,CatmullRomCurve3,TubeGeometry,SphereGeometry} from 'three'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'
import {mergeVertices} from 'three/addons/utils/BufferGeometryUtils.js'
import {workshop} from '../props/workshop.mjs'
import {finish} from './finish.mjs'

const vec=p=>new Vector3(...p)
const q=(e)=>e instanceof Quaternion?e:new Quaternion().setFromEuler(new Euler(...e))
const mid=arr=>arr.reduce((v,p)=>v.add(vec(p)),new Vector3()).divideScalar(arr.length)
const up=new Vector3(0,1,0)
const centre=[0,0,0]
export const both=[-1,1]

export function assembly(root,options){
  const use=[],bench=workshop(root,use,options.seed)
  const {doc}=bench
  function add(name,g,p=centre,rotation,along){
    finish(bench,use,name,options.palette)
    bench.add(name,g,p,rotation?q(rotation):null,along)
  }
  function box(name,p,dimensions,r=0,rotation){
    const [w,h,d]=dimensions
    assert(Math.min(w,h,d)>0,'Use positive box dimensions')
    const radius=Math.min(.46*Math.min(w,h,d),r)
    const g=radius?new RoundedBoxGeometry(w,h,d,1,radius):new BoxGeometry(w,h,d)
    add(name,g,p,rotation,dimensions.indexOf(Math.max(...dimensions)))
  }
  function between(a,b){
    const axis=vec(b).sub(vec(a)),length=axis.length()
    assert(length>1e-5,'Coincident beam endpoints')
    return {length,p:mid([a,b]).toArray(),rotation:new Quaternion().setFromUnitVectors(up,axis.normalize())}
  }
  function rod(name,a,b,radius,n=12,end=radius){
    const {length,p,rotation}=between(a,b)
    add(name,new CylinderGeometry(end,radius,length,n),p,rotation)
  }
  function bar(name,a,b,w,d=w,r=0){
    const {length,p,rotation}=between(a,b)
    box(name,p,[w,length,d],r,rotation)
  }
  function ring(name,p,r,t,rotation,segments=24){
    add(name,new TorusGeometry(r,t,6,segments),p,rotation)
  }
  function bulb(name,p,diameter,rotation,segments=12){
    add(name,new SphereGeometry(.5,segments,8).scale(...diameter),p,rotation)
  }
  function rope(name,points,r,n=points.length*2,sides=6){
    const curve=new CatmullRomCurve3(points.map(vec))
    const g=new TubeGeometry(curve,n,r,sides)
    const {uv,position}=g.attributes,length=curve.getLength()
    for(let i=0;i<uv.count;i++)uv.setXY(i,uv.getY(i)*3*r,uv.getX(i)*length*.58)
    // Whipped ends are solid even on a free painter. Reuse the exact
    // rim positions with an independent, planar cap normal.
    for(const end of [0,1]){
      const cap=new BufferGeometry(),at=end*n*(sides+1)
      const p=[...points[end?points.length-1:0]],tex=[.5,.5],idx=[]
      for(let j=0;j<sides;j++){
        const k=at+j,theta=2*Math.PI*j/sides
        p.push(position.getX(k),position.getY(k),position.getZ(k))
        tex.push(.5+.1*Math.cos(theta),.5+.1*Math.sin(theta))
        const a=j+1,b=(j+1)%sides+1
        if(end)idx.push(0,b,a)
        else idx.push(0,a,b)
      }
      cap.setAttribute('position',new Float32BufferAttribute(p,3))
      cap.setAttribute('uv',new Float32BufferAttribute(tex,2))
      cap.setIndex(idx)
      cap.computeVertexNormals()
      add(name,cap)
    }
    add(name,g)
  }
  // Sweep a rectangular section along a curved path. Preserve the edge
  // between adjacent faces and smooth each plank along its own length.
  function strake(name,sections,grain=0){
    const pos=[],uv=[],indices=[],centers=sections.map(mid)
    function face(rows,inside=centers[0]){
      const [a,b,c]=[vec(rows[0][0]),vec(rows[0][1]),vec(rows[1][0])]
      const outward=b.clone().sub(a).cross(c.clone().sub(a)).dot(a.clone().sub(inside))
      let s=0
      for(let j=0;j<rows.length;j++){
        const [p,r]=rows[j],idx=pos.length/3
        if(j)s+=vec(p).distanceTo(vec(rows[j-1][0]))
        const width=vec(p).distanceTo(vec(r))
        pos.push(...p,...r)
        uv.push(grain,s*.56,grain+width*2.7,s*.56)
        if(j){
          if(outward>0)indices.push(idx-2,idx-1,idx,idx,idx-1,idx+1)
          else indices.push(idx-2,idx,idx-1,idx,idx+1,idx-1)
        }
      }
    }
    for(let j=0;j<4;j++)face(sections.map(row=>[row[j],row[(j+1)%4]]))
    // At a bend the other end can be behind the cap. Test against the
    // neighbouring section even if the sweep turns through half a circle.
    for(const [row,inside] of [[sections[0],centers[1]],[sections.at(-1),centers.at(-2)]])
      face([[row[0],row[1]],[row[3],row[2]]],inside)
    const g=new BufferGeometry()
    g.setAttribute('position',new Float32BufferAttribute(pos,3))
    g.setAttribute('uv',new Float32BufferAttribute(uv,2))
    g.setIndex(indices)
    g.computeVertexNormals()
    add(name,g)
  }
  // Re-index the per-corner bevels before MikkTSpace creates tangents.
  // UV and normal seams remain distinct even at a shared position.
  const process=doc.processPart
  doc.processPart=part=>{
    // At right angles, rotated torus seams can differ from zero by
    // sin(2π)². Keep UV splits but give both copies the exact same edge.
    const p=part.attributes.POSITION
    for(let i=0;i<p.length;i++)if(Math.abs(p[i])<1e-25)p[i]=0
    const g=new BufferGeometry()
    for(const [k,data] of Object.entries(part.attributes))g.setAttribute(k,new Float32BufferAttribute(data,k==='TEXCOORD_0'?2:3))
    g.setIndex(Array.from(part.indices))
    const indexed=mergeVertices(g,1e-7)
    const attributes=Object.fromEntries(Object.entries(indexed.attributes).map(([k,a])=>[k,a.array]))
    return process({material:part.material,attributes,indices:indexed.index.array})
  }
  function save(name,sockets={}){
    for(const [id,translation] of Object.entries(sockets)){
      const index=doc.g.nodes.push({name:id,translation,extras:{socket:id}})-1
      doc.g.scenes[0].nodes.push(index)
    }
    return bench.save(name)
  }
  return {add,box,rod,bar,ring,bulb,rope,strake,save}
}
