// Analysis of Thrum's distant crowns at rest. The renderable is a
// camera-facing square with coverage reconstructed from a depth atlas.
// Use the actual capture directions and two lookups per contributing view.
// Only visit unchanged trees where something else is changing behind them.
import assert from 'node:assert/strict'
import {Vector3} from 'three'
import {enters} from './footprint.mjs'
import {nearPlane} from './solid-view.mjs'
import {coverage,dither,projected} from './foliage-detail.mjs'

const vec=a=>new Vector3(...a)
const cross=(a,b)=>new Vector3().crossVectors(a,b)
const up=vec([0,1,0]),east=vec([1,0,0])
const rad=Math.PI/180
const tables=new WeakMap()
function prepare(table){
  if(tables.has(table))return tables.get(table)
  const {views,triangles,pivot_m:[x,pivot,z]}=table
  assert(x===0&&z===0,'Expected a crown on the vertical growth axis')
  const height=Math.max(...views.map(v=>v.extent_m[1]))
  const radius=.5*Math.max(height,...views.map(v=>v.extent_m[0]))
  const directions=views.map(v=>vec(v.direction))
  const faces=triangles.map(ids=>{
    const [a,b,c]=ids.map(i=>directions[i]),edges=[cross(b,c),cross(c,a),cross(a,b)]
    const sign=Math.sign(a.dot(edges[0]))
    assert(sign,'Degenerate crown capture triangle')
    return {ids,edges:edges.map(e=>e.multiplyScalar(sign))}
  })
  const data={height,radius,pivot,faces}
  tables.set(table,data)
  return data
}

export function captures(table,eye){
  // The atlas triangulates a sphere in plant-local space. Intersect the
  // eye direction with that hull and keep the triangle's barycentric mix.
  for(const {ids,edges} of prepare(table).faces){
    const u=eye.dot(edges[0]),v=eye.dot(edges[1]),w=eye.dot(edges[2]),sum=u+v+w
    if(sum<=1e-8||Math.min(u,v,w)<-1e-5*sum)continue
    const a=Math.max(0,u),b=Math.max(0,v),c=Math.max(0,w)
    return [a,b,c].map((p,i)=>({view:table.views[ids[i]],weight:p/(a+b+c)})).filter(r=>r.weight>.001)
  }
  throw Error('Crown atlas does not enclose the viewing direction')
}

const dot=(axis,x,y,z)=>axis.x*x+axis.y*y+axis.z*z
function tile(v,u,t){
  const [x,y,w,h]=v.tile
  return x+Math.min(w-1,Math.floor(w*u))+(y+Math.min(h-1,Math.floor(h*t)))*v.stride
}
function opacity(v,x,y,z){
  const d=dot(v.direction,x,y,z)
  if(Math.abs(d)<1e-4)return 0
  const dx=dot(v.right,x,y,z)/d,dy=dot(v.up,x,y,z)/d
  let u=v.u-v.plane*dx,t=v.t-v.plane*dy
  if(u<0||u>1||t<0||t>1)return 0
  const a=tile(v,u,t)
  if(v.alpha[a]<3)return 0
  // Refine along the ray at the stored depth. Keep the first coverage
  // when the second sample falls outside the tile or into a gap.
  const shift=v.near+v.depth[a]*v.step
  u-=shift*dx;t-=shift*dy
  if(u>=0&&u<=1&&t>=0&&t<=1){
    const b=tile(v,u,t)
    if(v.alpha[b]>=3)return v.alpha[b]
  }
  return v.alpha[a]
}
function planes(d,masks,eye,angle,scale){
  const {data:alpha,width:stride}=masks.get(d.colour),{data:depth}=masks.get(d.data)
  const turn=axis=>vec(axis).applyAxisAngle(up,-angle)
  const local=eye.clone().applyAxisAngle(up,angle).normalize()
  return captures(d.table,local).map(({view,weight})=>{
    const {tile,extent_m:[w,h],depth_m:[a,b]}=view
    const direction=turn(view.direction),right=turn(view.right).divideScalar(w*scale),down=turn(view.up).divideScalar(-h*scale)
    return {weight,tile,alpha,depth,stride,direction,right,up:down,
      near:a*scale,step:(b-a)*scale/255,plane:eye.dot(direction),u:.5+eye.dot(right),t:.5+eye.dot(down)}
  })
}

// The same submitted eye is used on both sides. Only the decision to
// use the crown, made with the original pose and resolution, can change.
function draw(s,eye,r,d,yaw,scale,masks,target,id,w,h,rows,lo,other=null,otherLo=1){
  const unit=eye.clone().normalize(),right=cross(Math.abs(unit.y)>.99?east:up,unit).normalize()
  const vertical=cross(unit,right)
  let l=w,t=h,end=0,base=0
  for(const i of [-r,r])for(const j of [-r,r]){
    const x=i*right.x+j*vertical.x-eye.x,y=i*right.y+j*vertical.y-eye.y,z=i*right.z+j*vertical.z-eye.z
    const depth=s.fx*x+s.fy*y+s.fz*z
    if(depth<nearPlane){l=0;t=0;end=w-1;base=h-1;continue}
    const px=w*.5+s.focal*(x*s.rightX+z*s.rightZ)/depth,py=h*.5-s.focal*(x*s.upX+y*s.upY+z*s.upZ)/depth
    l=Math.min(l,px);end=Math.max(end,px);t=Math.min(t,py);base=Math.max(base,py)
  }
  l=Math.max(0,Math.ceil(l-.5));t=Math.max(0,Math.ceil(t-.5))
  end=Math.min(w-1,Math.floor(end-.5));base=Math.min(h-1,Math.floor(base-.5))
  if(l>end||t>base)return
  let layers
  const inverse=-1/eye.length()
  for(let j=t;j<=base;j++){
    const columns=rows?.[j]
    if(columns&&(!columns.length||columns[0]>end||columns.at(-1)<l))continue
    const b=(h*.5-j-.5)/s.focal,rx=s.fx+s.upX*b,ry=s.fy+s.upY*b,rz=s.fz+s.upZ*b
    const count=columns?columns.length:end-l+1
    for(let k=0;k<count;k++){
      const i=columns?columns[k]:l+k
      if(i<l)continue
      if(i>end)break
      const a=(i+.5-w*.5)/s.focal,x=rx+a*s.rightX,z=rz+a*s.rightZ,p=j*w+i
      const inv=dot(unit,x,ry,z)*inverse
      if(inv>1/nearPlane)continue
      // The view-dependent atlas sample is identical in both passes.
      // Only ownership of each pixel changes inside the blend interval.
      const noise=lo>0||other?dither(i,j):0
      const here=noise>=lo&&inv>target.depth[p]
      const there=other&&noise>=otherLo&&inv>other.depth[p]
      if(!here&&!there)continue
      if(Math.abs(dot(right,x,ry,z))>r*inv||Math.abs(dot(vertical,x,ry,z))>r*inv)continue
      layers??=planes(d,masks,eye,yaw*rad,scale)
      let cover=0
      for(const v of layers)cover+=v.weight*opacity(v,x,ry,z)
      if(cover<127.5)continue
      if(here){target.owner[p]=id;target.depth[p]=inv}
      if(there){other.owner[p]=id;other.depth[p]=inv}
    }
  }
}

export function crownChanges(batches,reg,s,previous,lines,diff,change){
  const {plants,masks}=reg,{w,h,old,next,common}=diff
  const occluders=[],sample={}
  for(const d of batches){
    const {pivot,height,radius}=prepare(d.table)
    const limit=height*360/Math.tan(29*rad)/d.threshold
    const [start,n]=d.bank
    const rules=reg.tiers?.index.get(d)
    for(let j=start*7;j<(start+n)*7;j+=7){
      const x=plants[j+2],z=plants[j+4],scale=plants[j+5],y=plants[j+3]+scale*pivot
      const slot=j/7,id=slot+1
      // The crown owns the final interval [lo, 1). A missing or
      // fully dissolved crown has no samples in either depth buffer.
      const lower=p=>{
        if(rules){
          const px=projected(p.referenceFocal,x-p.x,y-p.y,z-p.z,height,scale)
          return coverage(rules[slot-start],slot,px,reg.tiers.cutoffs,sample)?sample.lo:1
        }
        const depth=p.fx*(x-p.x)+p.fy*(y-p.y)+p.fz*(z-p.z)
        return depth>.05&&depth*p.adjust/scale>=limit?0:1
      }
      const lo=lower(s),was=lower(previous)
      if(lo===1&&was===1)continue
      const r=radius*scale
      const inside=enters(lines,x-s.x,y-s.y+(r-scale*pivot)*.5,z-s.z,r,(r+scale*pivot)*.5,r)
      if(lo!==was)change(id,{mesh:'crown-'+d.species,key:d.species.split('-')[0]},null,was<lo,false)
      if(!inside)continue
      const eye=new Vector3(s.x-x,s.y-y,s.z-z)
      if(lo!==was)draw(s,eye,r*1.35,d,plants[j+6],scale,masks,old,id,w,h,null,was,next,lo)
      else occluders.push({eye,r,d,yaw:plants[j+6],scale,lo})
    }
  }
  if(!occluders.length)return
  const rows=Array.from({length:h},()=>[])
  let covered=0
  for(let row=0,p=0;row<h;row++)for(let i=0;i<w;i++,p++){
    if(old.depth[p]>common.depth[p]||next.depth[p]>common.depth[p]){rows[row].push(i);covered++}
  }
  if(covered)for(const {eye,r,d,yaw,scale,lo} of occluders)
    draw(s,eye,r*1.35,d,yaw,scale,masks,common,0,w,h,rows,lo)
}
