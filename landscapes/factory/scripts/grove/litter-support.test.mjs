import test from 'node:test'
import assert from 'node:assert/strict'
import {settleLeaves,sheet,overlaps} from './litter-support.mjs'
import {leafSurface} from './drape.mjs'
import {shellContacts} from './crossings.mjs'

const floor=()=>0
const leaf=(id,key,x=0)=>({name:'leaf',p:{x,y:0,z:0,key,id,asset:'litter-10',yaw:.1,tilt:[0,0],scale:[1,1,1]}})
const part=(material,POSITION,indices)=>({material,indices,attributes:{POSITION,
  NORMAL:POSITION.map((_,i)=>Number(i%3===1)),TEXCOORD_0:Array(POSITION.length/3*2).fill(0)}})
const leafPart=part('maple',[0,0,0, .085,0,0, .085,0,.112, 0,0,.112],[0,2,1,0,3,2])
const splinter=part('bark',[.047,-.03,.024, .053,.017,.024, .051,.014,.089],[0,1,2])
const clean=part('bark',[.047,.048,.024, .053,.029,.024, .051,.024,.089],[0,1,2])
const models={leaf:{parts:[leafPart],tags:{joints:[[0,0,0]]}},twig:{parts:[splinter]},arch:{parts:[clean]}}
function plan(leaves,authored=new Set(),lods=['arch','twig']){
  const wood={...leaf('catch/branch','9').p,asset:'log',yaw:0}
  const settled=new Map([[wood.key,wood]])
  const registry={log:{twig:true,levels:lods.map(name=>({name}))}}
  return settleLeaves(models,registry,settled,leaves,floor,authored)
}

test('a splinter in only the second tier passes between vertices but cannot pierce the final blade',()=>{
  const entry=leaf('strand/1','2'),{p}=entry
  const rest=plan([entry],new Set([p.id]))
  const q=rest.get('2')
  assert.equal(q.wood,1)
  assert.equal(q.after+q.slip+Math.abs(q.turn),0)
  assert(q.peak>.012)
  assert.equal(plan([entry],new Set(),['arch']).size,0)
  const audit=(rest)=>{
    let count
    const mesh=(name,dir,vertices,i,uv,normals)=>{
      assert(normals.every(Number.isFinite))
      const fitted=part('maple',vertices,i)
      count=shellContacts([fitted,splinter]).joins.length
      return i.length/3
    }
    const {stats}=leafSurface([entry],models,floor,'.',mesh,mesh=>({mesh}),1,rest)
    assert.equal(stats.triangles,2)
    return count
  }
  assert(audit()>0)
  assert.equal(audit(rest),0)
})

test('overlapping sheets settle in an order independent of the input, without sliding an authored leaf',()=>{
  const a=leaf('strand/1','1'),b=leaf('strand/2','2',.029),leaves=[a,b]
  const before=JSON.stringify(leaves)
  const top=(l,plan)=>{
    const q=plan.get(l.p.key)
    return sheet(models.leaf,q?.pose??l.p,q?.bed??floor)
  }
  const scores=plan(leaves,new Set([b.p.id]),[])
  const swapped=plan([b,a],new Set([b.p.id]),[])
  assert(!scores.has('2'))
  assert.equal(scores.get('1').leaves,1)
  assert(overlaps(top(a,new Map()),top(b,new Map())).crosses>0)
  assert.equal(overlaps(top(a,scores),top(b,scores)).crosses,0)
  assert.deepEqual(top(a,swapped),top(a,scores))
  assert.equal(JSON.stringify(leaves),before)
})
test('distant ground leaves keep the original tilt, material and geometry',()=>{
  assert.equal(plan([leaf('litter/3','3',5)]).size,0)
})

test('the drape sees the exact packed pebble shape and the rock behind it, keeping a deliberate orientation',async t=>{
  const {mkdtempSync,writeFileSync,rmSync}=await import('node:fs')
  const {join}=await import('node:path')
  const {tmpdir}=await import('node:os')
  const {sha}=await import('./files.mjs')
  const {encodeScatter}=await import('./scatter.mjs')
  const root=mkdtempSync(join(tmpdir(),'grove-supported-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const bytes=encodeScatter([{x:.054,y:-.002,z:.05,radius:.022,height:.52,width:.73,
    phase:.4,material:0,dx:0,dz:0,angle:.5}])
  const hash=sha(bytes)
  writeFileSync(join(root,hash+'.bin'),bytes)
  const cover={root,product:{layer:{pages:[{hash,counts:[1,0,0]}]}}}
  const entry=leaf('shed/loose','12')
  const keep=new Set([entry.p.id])
  const settled=new Map()
  const plan=settleLeaves(models,{},settled,[entry],floor,keep,cover).get('12')
  assert.equal(plan.mineral,1)
  assert.equal(plan.wood+plan.after+plan.slip+Math.abs(plan.turn),0)
  assert(plan.peak>.006&&plan.peak<.039)
  assert.equal(settled.get('12').yaw,entry.p.yaw)
  const rock={...entry.p,asset:'rock-1',yaw:0,key:'212'}
  const registry={'rock-1':{levels:[{name:'twig'}]}}
  const pose=settleLeaves(models,registry,new Map([['212',rock]]),[entry],floor,keep).get('12')
  assert.equal(pose.mineral,1)
  assert.equal(pose.after+pose.slip,0)
})
