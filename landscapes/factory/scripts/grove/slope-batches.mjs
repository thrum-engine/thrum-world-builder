// Thrum has a yaw-only plant instance. Share a small set of leaned forms
// rather than baking unique geometry or submitting a rigid draw per plant.
// Rotate the normals with the skin and reuse the exact same wind chart.
import {join} from 'node:path'
import {readFileSync,writeFileSync,mkdirSync,renameSync,existsSync} from 'node:fs'
import {randomUUID} from 'node:crypto'
import {json,fileHash,sha,tools} from './files.mjs'
import {Matrix4,Vector3 as V} from 'three'
import assert from 'node:assert/strict'
import {arrays} from './integration/root-clearance.mjs'
import {substrate} from './substrate.mjs'
import {footprint} from './foot.mjs'
import {crownRadius} from './ecology.mjs'
import {bladeStation} from './cuticle.mjs'
import {spread,pitchVectors,seatCrown} from './inclination.mjs'

const rad=Math.PI/180
const physical=/^(scarp-|joint-|mesh-(?:column|stump|rock-[6-9])-)/
const rosette=/^mesh-glass-\d+-\d+-wax$/

// A browser atlas change can require a second projection of exactly
// the same solid geometry. Share only the solved poses. The bank layout,
// tilted meshes, attachments and runtime products are still built normally.
export function poseShelf({dir,cache,terrain,draws,angles,reserves}){
  const files=new Map()
  const solids=draws.filter(d=>physical.test(d.mesh)||rosette.test(d.mesh))
  for(const {mesh} of solids)if(!files.has(mesh))files.set(mesh,fileHash(join(dir,'source',mesh+'.glb')))
  const scripts=['slope-batches','inclination','lens','foot','ecology','substrate','integration/root-clearance','cuticle',
    'read','exhibit','apron','reach','walk','math','../../viewers/grove/relief.js','../world/terrain']
  const revision=scripts.map(name=>fileHash(join(tools,name.endsWith('.js')?name:name+'.mjs')))
  const key=sha(JSON.stringify([terrain,revision,angles,[...reserves],[...files],fileHash(join(dir,'floor.f32')),
    fileHash(join(dir,'plants.bin')),solids.map(d=>[d.mesh,d.bank,d.matrix,d.band])]))
  const path=join(cache,key+'.json')
  const poses=new Map()
  if(existsSync(path)){
    const saved=json(path)
    assert(saved.key===key&&saved.sha===sha(JSON.stringify(saved.rows)),'Changed crown poses')
    for(const [id,value] of saved.rows)poses.set(id,value)
  }
  let changed=false
  function pose(id,compute){
    if(poses.has(id))return poses.get(id)
    const result=compute()
    poses.set(id,result)
    changed=true
    return result
  }
  function finish(){
    if(!changed)return
    mkdirSync(cache,{recursive:true})
    const scratch=join(cache,'.'+randomUUID()+'.tmp'),rows=[...poses]
    writeFileSync(scratch,JSON.stringify({key,sha:sha(JSON.stringify(rows)),rows}))
    renameSync(scratch,path)
  }
  return {key,pose,finish}
}
function record(bank,i){
  const n=k=>bank.readFloatLE(i*28+8+k*4)
  return {x:n(0),y:n(1),z:n(2),scale:n(3),yaw:-n(4)*rad}
}

export function beds(dir,draws,bank,ground){
  const surface=substrate(ground)
  for(const d of draws){
    const name=d.mesh
    if(!physical.test(name))continue
    const put=matrix=>surface.place(name.startsWith('joint-')?'wood':'mineral',name,()=>arrays(join(dir,'source',name+'.glb')),matrix)
    if(d.matrix)put(new Matrix4().fromArray(d.matrix.flat()))
    else if(!d.bank)put()
    else if(d.band?.[2]===0){
      const [a,n]=d.bank
      for(let i=0;i<n;i++){
        const {x,y,z,scale,yaw}=record(bank,a+i)
        put(new Matrix4().makeRotationY(yaw).scale(new V().setScalar(scale)).setPosition(x,y,z))
      }
    }
  }
  return (x,z,hit)=>surface.height(x,z,undefined,hit)
}

export function slopeBatches(dir,draws,solids,registry,ground,saveMesh,angles=[0,20,39],instances=[],roots,share){
  const family=draws.filter(d=>d.bank&&rosette.test(d.mesh))
  if(!family.length)return
  const path=join(dir,'plants.bin'),root=join(dir,'source')
  const bank=readFileSync(path),out=Buffer.from(bank)
  const field=beds(dir,[...solids,...draws],bank,ground)
  const totals={angles,counts:angles.map(()=>0),solved:0,underBefore:0,underAfter:0,meshes:0,stunted:0,offsets:0,largest:0}
  const rewrites=new Map(),reserves=new Map()
  for(const p of instances){
    if(!/^glass\/-?\d+\/-?\d+$/.test(p.id))continue
    const amount=crownRadius('glass',Number(p.asset.split('-')[1]))
    reserves.set(p.key,amount*Math.max(0,p.scale[0]-.0004))
  }
  const shelf=share&&poseShelf({...share,dir,draws:[...solids,...draws],angles,reserves})
  if(shelf)totals.poses=shelf.key
  for(const d of family){
    if(d.band[2]!==0)continue
    const start=d.bank[0]
    const source=family.filter(g=>g.bank[0]===start)
    // Distant tiers can refer to additional placements beyond the near
    // tier. Preserve every prefix when splitting the bank by inclination.
    const count=Math.max(...source.map(q=>q.bank[1]))
    const type=d.mesh.match(/^mesh-(glass-\d+)-/)[1]
    const layers=source.map(q=>arrays(join(root,q.mesh+'.glb'),true,true))
    // The lower tiers use fewer points on the same shoulder. They can
    // straddle the edge of a rock even if all the close samples fit.
    const probes=[],base=new Map()
    for(const [p,,uv] of layers){
      for(const row of footprint(type,p))base.set(row.join('/'),row)
      for(let i=0;i<uv.length/2;i++){
        const t=bladeStation(uv[i*2],uv[i*2+1])
        if(t!==null&&t<=.55)probes.push(p[i*3],p[i*3+1],p[i*3+2])
      }
    }
    assert(base.size>=registry[type].foot.length&&probes.length)
    const model=spread(probes,[...base.values()])
    const forms=angles.map(a=>model.form(a*rad))
    const groups=angles.map(()=>[])
    for(let i=0;i<count;i++){
      const row=record(bank,start+i)
      const key=bank.readBigUInt64LE((start+i)*28).toString()
      const space=reserves.get(key)??0
      const solve=()=>seatCrown(row,model,forms,field,space)
      const best=shelf?shelf.pose(key,solve):solve()
      assert(best.move+best.size*space<=space+.00001,'Overstepped the seed reservation')
      if(i<d.bank[1]&&roots){
        const h=model.h*row.scale*best.size,angle=forms[best.index].angle
        roots.add({...best,h,angle,key},field,ground)
      }
      if(best.move)totals.offsets++
      totals.largest=Math.max(totals.largest,best.move)
      groups[best.index].push({i,...best})
      totals.solved++
      totals.stunted+=Number(best.size<1)
      totals.counts[best.index]++
      totals.underBefore+=Number(best.initial>.026)
      totals.underAfter+=Number(best.max>.026)
    }
    const emit=[]
    let cursor=start
    for(const [index,list] of groups.entries()){
      if(!list.length)continue
      const base=cursor
      for(const row of list){
        const off=(start+row.i)*28
        bank.copy(out,cursor*28,off,off+28)
        out.writeFloatLE(row.x,cursor*28+8)
        out.writeFloatLE(row.y,cursor*28+12)
        out.writeFloatLE(row.z,cursor*28+16)
        out.writeFloatLE(bank.readFloatLE(off+20)*row.size,cursor*28+20)
        out.writeFloatLE(-row.yaw/rad,cursor*28+24)
        cursor++
      }
      for(const [level,q] of source.entries()){
        const length=list.filter(e=>e.i<q.bank[1]).length
        if(!length)continue
        const batch={...q,bank:[base,length]}
        if(index){
          const a=forms[index].angle
          const [p,i,t,n]=layers[level]
          batch.mesh=q.mesh+'-lean'+index
          saveMesh(batch.mesh,root,pitchVectors(p,a),i,t,pitchVectors(n,a))
          totals.meshes++
        }
        emit.push(batch)
      }
    }
    assert.equal(cursor,start+count)
    for(const q of source){
      const n=emit.reduce((n,r)=>n+(r.band===q.band?r.bank[1]:0),0)
      assert.equal(n,q.bank[1],'A slope adjustment lost a detail tier')
    }
    for(const q of source)rewrites.set(q,q===d?emit:[])
  }
  const expanded=draws.flatMap(d=>rewrites.get(d)??[d])
  draws.splice(0,draws.length,...expanded)
  writeFileSync(path,out)
  shelf?.finish()
  return totals
}
