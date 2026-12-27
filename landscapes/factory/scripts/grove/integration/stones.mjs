// Review rigid and batched rock geometry. Count nearby, similarly sized
// copies with the same orientation. Check every rendered level against the
// controller's floor and conservative foot clearance. This samples vertices,
// so it can locate suspect rocks but cannot rule out every penetration.
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {readFileSync} from 'node:fs'
import {Matrix4,Quaternion,Vector3 as V} from 'three'
import {clusterAudit} from './stone-overlap.mjs'
import {arrays} from './root-clearance.mjs'
import {json,fileHash} from '../files.mjs'
import {floorAt} from '../reach.mjs'
import assert from 'node:assert/strict'

function dist(x,z,[u,v,a,b,r]){
  const X=a-u,Z=b-v,t=Math.min(1,Math.max(0,((x-u)*X+(z-v)*Z)/(X*X+Z*Z||1)))
  return Math.hypot(x-u-t*X,z-v-t*Z)-r
}
export function stones(dir){
  const nav=json(join(dir,'walk.json')),file=join(dir,'floor.f32')
  assert.equal(fileHash(file),nav.sha256)
  const raw=readFileSync(file),grid=new Float32Array(raw.buffer,raw.byteOffset,raw.byteLength/4)
  const [l,t,r,b]=nav.bounds
  const scene=json(join(dir,'probe.json')),data=new Map(),rows=[]
  const P=new V(),scale=new V(),rotation=new Quaternion()
  const crowding=clusterAudit()
  const batch={count:0,levels:0,high:0,exposed:0,floating:0,buried:0,vertices:0,failures:[]}
  const plants=readFileSync(join(dir,'plants.bin'))
  const bounds=(x,z)=>x>=l&&x<r&&z>=t&&z<b
  function inspect(M,index,tiers,key){
    M.decompose(P,rotation,scale)
    const root=P.toArray(),[x,,z]=root
    if(!bounds(x,z))return
    let local
    const quality=[]
    for(const name of tiers){
      if(!data.has(name))data.set(name,arrays(join(dir,'source',name+'.glb'))[0])
      const p=data.get(name)
      if(key!=null)batch.vertices+=p.length/3
      const crown=quality.length?null:[]
      let min=Infinity,top=-Infinity,gap=0,count=0,protrusion=0
      for(let i=0;i<p.length;i+=3){
        P.fromArray(p,i).applyMatrix4(M)
        const height=P.y-floorAt(nav,grid,P.x,P.z)
        min=Math.min(min,height);top=Math.max(top,height)
        if(crown&&height>.12)crown.push([P.x,P.z])
        if(height>nav.player.stepHeight&&bounds(P.x,P.z)){
          local??=nav.solids.filter(s=>dist(x,z,s)<4)
          let nearest=Infinity
          for(const s of local)nearest=Math.min(nearest,dist(P.x,P.z,s)-nav.player.radius)
          if(nearest>0){gap=Math.max(gap,height);protrusion=Math.max(protrusion,nearest);count++}
        }
      }
      if(crown)crowding.add(crown,root)
      quality.push({min,top,gap,count,protrusion:Number.isFinite(protrusion)?protrusion:'open'})
    }
    const tilt=Math.acos(Math.max(-1,Math.min(1,M.elements[5]/scale.y)))
    const row={index,mesh:tiers[0],root,scale:scale.x,rotation:rotation.clone(),tilt,quality}
    if(key==null)rows.push(row)
    else{
      batch.count++;batch.levels+=tiers.length
      if(quality.some(t=>t.top>nav.player.stepHeight))batch.high++
      const exposed=quality.some(t=>t.count),floating=quality.some(t=>t.min>.003)
      batch.exposed+=+exposed
      batch.floating+=+floating
      batch.buried+=+quality.every(t=>t.top<0)
      if(exposed||floating)batch.failures.push({...row,key})
    }
  }
  for(const [index,d] of scene.draws.entries()){
    if(!d.mesh.startsWith('mesh-rock-'))continue
    if(d.matrix){
      inspect(new Matrix4().fromArray(d.matrix.flat()),index,[d.mesh,...(d.alternatives?.levels??[]).map(([m])=>m)])
    }else if(d.bank&&d.band?.[2]===0){
      const [start,count]=d.bank
      // Prefixes differ per tier. A close rock should be valid in each
      // level where the renderer can select its instance.
      const levels=scene.draws.filter(v=>v.bank?.[0]===start&&v.mesh.startsWith('mesh-rock-'))
      const M=new Matrix4(),unit=new V()
      for(let j=0;j<count;j++){
        const off=(start+j)*28,n=k=>plants.readFloatLE(off+8+4*k)
        if(!bounds(n(0),n(2)))continue
        M.makeRotationY(-n(4)*Math.PI/180).scale(unit.setScalar(n(3))).setPosition(n(0),n(1),n(2))
        inspect(M,index,levels.filter(v=>v.bank[1]>j).map(v=>v.mesh),plants.readBigUInt64LE(off).toString())
      }
    }
  }
  let pairs=0,copies=0,same=0
  for(const [i,a] of rows.entries())for(const b of rows.slice(0,i)){
    if(Math.hypot(a.root[0]-b.root[0],a.root[2]-b.root[2])>18)continue
    pairs++
    if(a.mesh!==b.mesh||Math.abs(Math.log(a.scale/b.scale))>Math.log(1.25))continue
    same++
    if(a.rotation.angleTo(b.rotation)<Math.PI/7.2)copies++
  }
  const bad=rows.filter(q=>q.quality.some(k=>k.count)).sort((a,b)=>b.quality[0].gap-a.quality[0].gap)
  return {count:rows.length,pairs,copies,same,tilted:rows.filter(q=>q.tilt>.05).length,
    floating:rows.filter(q=>q.quality.some(k=>k.min>.003)).length,
    buried:rows.filter(q=>q.quality.every(k=>k.top<0)).length,exposed:bad.length,
    highest:bad[0],rows,batch,crowding:crowding.report()}
}
if(resolve(process.argv[1]??'')===fileURLToPath(import.meta.url)){
  console.log(JSON.stringify(stones(process.argv[2])))
}

