// Settle a blade at its base after all of the shoots have grown. Keep the
// petiole, attachment and number of vertices. Apply the same turn to all
// tiers where this leaf survives so it doesn't snap back on a step away.
import {join} from 'node:path'
import {Quaternion,Vector3} from 'three'
import sharp from 'sharp'
import assert from 'node:assert/strict'
import {bladeTest} from './crossings.mjs'
import {fitBlades} from './blade-reduce.mjs'
import {fitCrease,transferBlades} from './blade-transfer.mjs'

const vec=(a,i)=>new Vector3().fromArray(a,i*3)
const fixed=(p,root,q,scale)=>p.sub(root).multiplyScalar(scale).applyQuaternion(q).add(root)
const radians=Math.PI/180
function clearPose(test,id,ps){
  const origin=ps[test.base]
  const along=ps[test.tip].clone().sub(origin).normalize()
  const across=ps[test.base+1].clone().sub(ps[test.base-1]).normalize()
  const normal=across.clone().cross(along).normalize()
  const axes=[across,normal,along,across.clone().add(normal).normalize(),across.clone().sub(normal).normalize()]
  const moved=ps.map(()=>new Vector3())
  // A cramped leaf can stop growing a little early instead of turning sharply.
  for(const [angle,scale] of [[4,1],[9,1],[16,1],[24,1],[8,.89],[16,.89],[34,1],[24,.89],[46,1],[34,.8],[46,.81],[57,1],[57,.8]]){
    for(const axis of axes)for(const sign of [-1,1]){
      const q=new Quaternion().setFromAxisAngle(axis,radians*angle*sign)
      for(let j=0;j<ps.length;j++)fixed(moved[j].copy(ps[j]),origin,q,scale)
      if(!test.inspect(id,moved,.105))return {q,angle,scale}
    }
  }
  // Strongly constrained axils may need simultaneous twist and lift.
  for(let i=0;i<96;i++){
    const z=(i+.5)/48-1,s=Math.sqrt(1-z*z),a=i*2.39996323
    const axis=normal.clone().multiplyScalar(z).addScaledVector(along,s*Math.cos(a)).addScaledVector(across,s*Math.sin(a)).normalize()
    const angle=[33,45,56][i%3],scale=i%5<2?.83:1
    const q=new Quaternion().setFromAxisAngle(axis,radians*angle)
    for(let j=0;j<ps.length;j++)fixed(moved[j].copy(ps[j]),origin,q,scale)
    if(!test.inspect(id,moved,.105))return {q,angle,scale}
  }
  // At a crowded branch fork a short juvenile blade may fit where an
  // adult one cannot. Keep the insertion and test the actual cutout.
  if(test.material==='salal'||test.material==='maple')for(const [angle,scale] of [[18,.69],[45,.69],[67,.9],[75,.74],[82,.61],[56,.51]]){
    for(let i=0;i<32;i++){
      const phase=i*2.39996323
      const axis=normal.clone().multiplyScalar(Math.cos(phase)).addScaledVector(across,Math.sin(phase))
      const q=new Quaternion().setFromAxisAngle(axis,radians*angle)
      for(let j=0;j<ps.length;j++)fixed(moved[j].copy(ps[j]),origin,q,scale)
      if(!test.inspect(id,moved,.105))return {q,angle,scale}
    }
  }
}

function apply(part,count,id,root,q,scale){
  for(let i=id*count;i<(id+1)*count;i++){
    fixed(vec(part.p,i),root,q,scale).toArray(part.p,3*i)
    vec(part.n,i).applyQuaternion(q).toArray(part.n,3*i)
  }
}
function attach(part,start,centre){
  if(centre===undefined)return vec(part.p,start+4) // maple
  const l=part.uv[2*start],r=part.uv[2*start+2]
  return vec(part.p,start).lerp(vec(part.p,start+1),(centre-l)/(r-l))
}
export async function settle(dir,family,kind){
  const file=join(dir,kind+'.cutout.png')
  const alpha=await sharp(file).extractChannel(3).raw().toBuffer({resolveWithObject:true})
  const charts=new Map()
  for(const models of family){
    relax(models,kind,alpha)
    if(kind==='maple'){
      models[1].tags.transfer=fitCrease(models[0].surfaces.maple,models[1].surfaces.maple,
        alpha,charts,{columns:3,rows:5,pin:4})
    }
    if(kind==='salal'||kind==='willow'){
      const full=models[0].surfaces[kind]
      for(const m of models.slice(1,kind==='salal'?2:3))
        m.tags.transfer=transferBlades(full,m.surfaces[kind],alpha,charts)
      fitBlades(models[0],kind,alpha)
    }
  }
  const parts=family.flat().map(m=>m.surfaces[kind]).filter(Boolean)
  const {width}=alpha.info
  const cells=kind==='willow'?1:2
  // Only horizontal whitespace is removed. Preserve every sampled pixel,
  // UV aspect in model space, the 4x4 block phase, and the original margins
  // above the leaf tip and below its stem. Consider every detail tier.
  const layout=trimWidth(parts,width,cells)
  if(!layout)return
  const {trim,span}=layout
  const pixels=await sharp(file).ensureAlpha().raw().toBuffer()
  const height=alpha.info.height,packed=Buffer.alloc(span*cells*height*4)
  for(let y=0;y<height;y++)for(let x=0;x<cells;x++){
    const i=4*(y*width+x*(width/cells)+trim)
    pixels.copy(packed,(y*cells+x)*span*4,i,i+4*span)
  }
  await sharp(packed,{raw:{width:span*cells,height,channels:4}}).png().toFile(file)
}

export function trimWidth(parts,width,cells){
  const w=width/cells
  let edge=w/2
  for(const {uv} of parts)for(let k=0;k<uv.length;k+=2){
    assert(uv[k]>=0&&uv[k]<=1,'Expected a non-repeating atlas')
    const pos=(uv[k]*cells%1)*w
    edge=Math.min(edge,pos,w-pos)
  }
  const trim=Math.floor((edge-12)/16)*16
  if(trim<=0)return
  const span=w-trim*2
  for(const {uv,i} of parts){
    const column=k=>Math.floor(uv[k*2]*cells)
    for(let k=0;k<i.length;k+=3)
      assert(column(i[k])===column(i[k+1])&&column(i[k])===column(i[k+2]),'A leaf crosses an atlas column')
    for(let k=0;k<uv.length;k+=2){
      const x=uv[k]*cells,c=Math.floor(x)
      uv[k]=(c+((x-c)*w-trim)/span)/cells
    }
  }
  return {trim,span}
}
export function relax(models,kind,alpha){
  const high=models[0],blade=high.surfaces[kind]
  const test=bladeTest(high.parts().map(p=>p.buffers()),new Map([[kind,alpha]]))
  const {base,count,total}=test
  assert(test.spans.every(s=>s.length===count),'Settle the authored leaves before reducing them')
  const levels=kind==='willow'?3:2
  const rest=models.slice(1,levels).map(model=>model.surfaces[kind])
  for(const layer of rest)assert.equal(layer.count%total,0)
  const stats={total,touched:0,turns:0,stunted:0,large:0,maxAngle:0}
  const targets=(high.tags.inspect||[]).filter(r=>r.name==='leaf'||r.name==='leaf-base'||r.name==='leaf-stem'||r.name==='petiole')
  const near=targets.map(r=>({r,d:Infinity,index:null}))
  const changed=new Map()
  for(let id=0;id<total;id++){
    const ps=test.points(id),root=vec(blade.p,count*id+base)
    for(const w of near){
      const p=new Vector3().fromArray(w.r.point)
      const d=w.r.name==='leaf'?ps[base].clone().lerp(ps[test.tip],.5).distanceToSquared(p):root.distanceToSquared(p)
      if(d<w.d){w.d=d;w.index=id}
    }
    if(!test.inspect(id,ps,.105))continue
    stats.touched++
    const pose=clearPose(test,id,ps)
    if(!pose)continue
    const {q,angle,scale}=pose
    changed.set(id,{q,root,scale})
    const centre=kind==='maple'?undefined:blade.uv[2*(count*id+base)]
    apply(blade,count,id,root,q,scale)
    for(const part of rest){
      const n=part.count/total
      apply(part,n,id,attach(part,id*n,centre),q,scale)
    }
    stats.turns++;stats.stunted+=Number(scale<1);stats.large+=Number(angle>=34);stats.maxAngle=Math.max(stats.maxAngle,angle)
  }
  for(const {r,index} of near){
    if(!changed.has(index))continue
    const {q,root,scale}=changed.get(index)
    for(const field of ['point','eye'])if(r[field])r[field]=fixed(new Vector3().fromArray(r[field]),root,q,scale).toArray()
  }
  high.tags.posture=stats
  return stats
}
