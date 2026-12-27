// Sample the exported root meshes independently of the growth code. A
// mineral reservation can exceed the rendered rock. Report both tests.
// The points form a dense spot check, not a proof of triangle separation.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {fileHash,json} from '../files.mjs'
import {rootBed} from '../land.mjs'
import {beds} from '../slope-batches.mjs'
import {refined} from '../../../viewers/grove/relief.js'
import {arrays} from './root-clearance.mjs'

export function stoneAudit(dir,out=resolve(dir,'../..','products')){
  const {source,stats,receipts}=json(join(dir,'projection.json'))
  const {ground}=json(join(out,source.site,'scene.json'))
  const {hard}=rootBed(join(out,source.area),ground.land)
  assert(hard,'This scene has no surveyed stone')
  const {draws}=json(join(dir,'probe.json')),nav=json(join(dir,'walk.json'))
  for(const name of ['probe.json','floor.f32','plants.bin','walk.json'])
    assert.equal(fileHash(join(dir,name)),receipts[name])
  const file=readFileSync(join(dir,'floor.f32'))
  const raw=new Float32Array(file.buffer,file.byteOffset,file.byteLength/4)
  const [nx,nz]=nav.size
  const height=refined(()=>NaN,{...nav,nx,nz},raw)
  const placed=draws.filter(d=>/^(scarp-|mesh-(?:column|rock-[6-9])-)/.test(d.mesh))
  const rock=beds(dir,placed,readFileSync(join(dir,'plants.bin')),height)
  const [l,t,r,b]=nav.bounds
  const audit={trees:stats.contacts,triangles:0,tests:0,visible:0,insideReserve:0,aboveStone:0,cuts:0}
  const worst={}
  function mark(kind,x,y,z,h,depth=0){
    audit[kind]++
    if(!worst[kind]||worst[kind].h<h)worst[kind]={x,y,z,h,depth}
  }
  function test(x,y,z){
    if(x<l||x>=r||z<t||z>=b)return
    audit.tests++
    const g=height(x,z),h=y-g
    assert(Number.isFinite(h))
    if(h<=.004)return
    audit.visible++
    if(hard(x,z))mark('insideReserve',x,y,z,h)
    const m=rock(x,z)-g
    if(m>.01)mark('aboveStone',x,y,z,h,m)
    if(m-h>.001)mark('cuts',x,y,z,h,m)
  }
  for(const {mesh} of draws)if(mesh.startsWith('joint-')){
    const [p,i]=arrays(join(dir,'source',mesh+'.glb'))
    audit.triangles+=i.length/3
    for(let k=0;k<p.length;k+=3)test(p[k],p[k+1],p[k+2])
    // A lip can enter and leave a ribbon between two correct cross sections.
    for(let k=0;k<i.length;k+=3){
      const a=i[k]*3,b=i[k+1]*3,c=i[k+2]*3
      test((p[a]+p[b]+p[c])/3,(p[a+1]+p[b+1]+p[c+1])/3,(p[a+2]+p[b+2]+p[c+2])/3)
      for(let j=0;j<3;j++){
        const u=i[k+j]*3,v=i[k+(j+1)%3]*3
        if(u>v)continue
        test((p[u]+p[v])*.5,(p[u+1]+p[v+1])*.5,(p[u+2]+p[v+2])*.5)
      }
    }
  }
  assert.equal(stats.rootTriangles,audit.triangles)
  if(audit.triangles)assert(audit.visible)
  return {...audit,worst}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  for(const file of process.argv.slice(2))console.log(JSON.stringify({dir:file,...stoneAudit(resolve(file))}))
}

