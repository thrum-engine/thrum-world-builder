// Independent of the placement algorithm. Sample the finished, rolled outer
// blade against the receiving floor and the top of solid geometry. A result
// under this height is a prompt to inspect for penetration, not proof of it.
import {fileURLToPath} from 'node:url'
import {mkdirSync,readFileSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {Vector3 as V,Matrix4} from 'three'
import {arrays} from './root-clearance.mjs'
import {floorAt} from '../reach.mjs'
import {fileHash,json,save} from '../files.mjs'
import {substrate} from '../substrate.mjs'
import assert from 'node:assert/strict'

export function crownAudit(dir,out){
  const scene=json(join(dir,'probe.json')),walk=json(join(dir,'walk.json'))
  const stream=join(dir,'floor.f32')
  assert.equal(walk.sha256,fileHash(stream))
  const raw=readFileSync(stream)
  const floor=new Float32Array(raw.buffer,raw.byteOffset,raw.byteLength/4)
  const ground=(x,z)=>floorAt(walk,floor,x,z)
  const [l,t,r,b]=walk.bounds
  const cover=substrate(ground)
  const file=mesh=>join(dir,'source',mesh+'.glb')
  const bank=readFileSync(join(dir,'plants.bin'))
  function rows(d,item,margin=0){
    const [start,count]=d.bank
    for(let i=0;i<count;i++){
      const at=28*(start+i)
      const n=k=>bank.readFloatLE(at+8+k*4),x=n(0),y=n(1),z=n(2)
      if(x<l-margin||x>=r+margin||z<t-margin||z>=b+margin)continue
      const scale=n(3)
      const matrix=new Matrix4().makeRotationY(-n(4)*Math.PI/180).scale(new V().setScalar(scale)).setPosition(x,y,z)
      item(matrix,{x,y,z,scale,key:bank.readBigUInt64LE(at).toString()})
    }
  }
  for(const d of scene.draws){
    const name=d.mesh
    const kind=name.startsWith('scarp-')?'cliff':name.startsWith('joint-')?'root':
      /^mesh-(rock-[6-9]|column|stump)-/.test(name)?'rock':null
    if(!kind)continue
    const place=matrix=>cover.place(kind,name,()=>arrays(file(name)),matrix)
    if(d.matrix)place(new Matrix4().fromArray(d.matrix.flat()))
    else if(d.bank){if(d.band?.[2]===0)rows(d,place,3)}
    else place()
  }
  const pos=new V(),contact={},observations=[]
  const levels=Array.from({length:3},()=>({samples:0,missing:0,shoulders:0,exposed:0,suspended:0,tests:0,under:0,buried:0,deep:0,relative:0,worstRatio:0,worst:0,dominant:{},warnings:[]}))
  for(const d of scene.draws){
    if(!d.bank||!d.mesh.startsWith('mesh-glass-'))continue
    const [p,,uv]=arrays(file(d.mesh),true)
    const level=+d.mesh.match(/-(\d+)-wax/)[1],data=levels[level]
    // UV strip tip at the upper gutter. The final strip holds only the crown.
    const probes=[],shoulders=[],base=[]
    for(let i=0;i<p.length/3;i++){
      const u=uv[2*i],v=uv[2*i+1]
      if(u>=.875&&v>=.5){
        base.push(i)
        const t=(v*1024-532)/472
        if(Math.abs(t-(.59+3.32*.049))<1e-5)shoulders.push(i)
        continue
      }
      if(v*2%1>.50)continue
      probes.push(i)
    }
    assert(probes.length>0)
    // An absolute clearance can hide a hole all the way through a small
    // plant. Use the actual swept length from attachment to furthest tip.
    const reach=probes.reduce((r,i)=>Math.max(r,Math.hypot(p[i*3],p[i*3+1],p[i*3+2])),0)
    rows(d,(matrix,row)=>{
      let min=Infinity,high=-Infinity
      for(const i of base){
        pos.fromArray(p,i*3).applyMatrix4(matrix)
        min=Math.min(min,pos.y-cover.height(pos.x,pos.z))
      }
      for(const i of shoulders){
        pos.fromArray(p,i*3).applyMatrix4(matrix)
        high=Math.max(high,pos.y-cover.height(pos.x,pos.z))
      }
      if(min>.003)data.suspended++
      if(!shoulders.length)data.missing++
      data.shoulders+=shoulders.length
      if(high>.003)data.exposed++
      const span=reach*row.scale,threshold=Math.max(.003,Math.min(.026,.046*span))
      let under=0,deep=0,relative=0,worst=0,kind='none',at
      for(const i of probes){
        pos.fromArray(p,i*3).applyMatrix4(matrix)
        const height=ground(pos.x,pos.z)
        const gap=cover.height(pos.x,pos.z,height,contact)-pos.y
        if(gap>.003)under++
        if(gap>.026)deep++
        if(gap>threshold)relative++
        if(gap>worst){kind=contact.kind;worst=gap;at=pos.toArray()}
      }
      data.samples++
      data.tests+=probes.length
      if(under)data.buried++
      if(deep)data.deep++
      data.worstRatio=Math.max(data.worstRatio,worst/span)
      const finding={...row,mesh:d.mesh,kind,deep,relative,threshold,span,under,probes:probes.length,worst,at}
      if(!level&&worst>0)observations.push(finding)
      if(relative){
        data.relative++
        data.dominant[kind]=(data.dominant[kind]??0)+1
        data.warnings.push(finding)
      }
      data.under+=under
      data.worst=Math.max(data.worst,worst)
    })
  }
  for(const data of levels)data.warnings.sort((a,b)=>b.worst-a.worst)
  const report={limits:walk.bounds,levels}
  if(out){
    const world=json(join(dir,'projection.json')).source.id
    mkdirSync(out,{recursive:true})
    const samples=[],used=new Set()
    const first=observations.sort((a,b)=>b.worst-a.worst)
    report.inspect=[]
    // Revisit both the deepest sample and the broadest loss in each
    // substrate. Reuse these exact poses to compare two deliveries.
    for(const category of ['ground','cliff','root','rock']){
      const rows=first.filter(w=>w.kind===category)
      if(!rows.length)continue
      const breadth=w=>(w.relative||w.under)/w.probes
      for(const row of [rows[0],rows.reduce((a,b)=>breadth(a)>breadth(b)?a:b)]){
        const {key,x,z,mesh,scale,at:bad}=row
        if(used.has(key))continue
        used.add(key)
        report.inspect.push(row)
        const y=cover.height(x,z)
        const a=Math.atan2(z-bad[2],x-bad[0])
        const wide=/^mesh-glass-[0-2]-/.test(mesh)
        const h=Math.max(.083,(wide?.54:.24)*scale)
        for(const [turn,height,back,focus] of [[.42,1.14,2.1,.61],[-.29,3.8,.82,.22],[1.94,.26,1.55,.14]]){
          const u=x+h*back*Math.cos(a+turn),v=z+h*back*Math.sin(a+turn)
          samples.push({key,kind:row.kind,eye:[u,Math.max(cover.height(u,v)+Math.min(.15,.43*h),y+h*height),v],
            at:[x,y+h*focus,z],fov:48})
        }
      }
    }
    save(join(out,'audit.json'),report)
    if(samples.length){
      save(join(out,'poses.json'),{world,renderer:'Diagnostic Thrum views of leaf clearance',fps:30,samples})
      save(join(out,'views.json'),{world,motion:'poses.json',frames:samples.map((_,frame)=>frame)})
    }
    return {out,world,samples:samples.length,levels:levels.map(({warnings,...q})=>q)}
  }
  return report
}
if(resolve(process.argv[1]??'')===fileURLToPath(import.meta.url)){
  console.log(JSON.stringify(crownAudit(resolve(process.argv[2]),process.argv[3]&&resolve(process.argv[3]))))
}
