import test from 'node:test'
import assert from 'node:assert/strict'
import {crossing,strandline} from './strandline.mjs'

test('survey triangle contours cross only the two changing edges',()=>{
  const a={x:0,z:0,d:1},b={x:1,z:0,d:-1},c={x:1,z:1,d:-1}
  for(const pts of [[a,b,c],[c,a,b],[b,c,a]]){
    const [p,q,len]=crossing(...pts)
    assert.equal(len,.5)
    assert.equal(p[0],.5)
    assert.equal(q[0],.5)
  }
  assert.equal(crossing(b,c,{...a,d:-.2}),null)
})
function beach(bounds,level=0,strength=1.5){
  const list=[]
  const dy=(x,z)=>.109*(Math.abs(x-.84*Math.sin(z*.27))-2.3)
  const bank=(x,z)=>({dy:dy(x,z),y:dy(x,z)+level-z*.02,dx:.1,dz:0,slope:.11,shore:Math.abs(x)-2.3})
  strandline({level:z=>x=>dy(x,z),bank,strength,seed:144,litter:[1,3,4,0,2,5,9,10,11],
    nearest:(x,z)=>Math.hypot(x-4,z-6)-.65,
    density:(x,z)=>z< -17?0:1,allowed:(x,z)=>z<14||z>=18,
    put:(id,asset,x,z,s,yaw,options)=>list.push({id,asset,x,z,s,yaw,dy:dy(x,z),y:options.y})},bounds)
  return list.sort((a,b)=>a.id.localeCompare(b.id))
}

test('two water marks span page seams and respect exclusions and local water level',()=>{
  const full=[-8,-24,8,24]
  const all=beach(full)
  const split=[[-8,-24,3.8,1.3],[3.8,-24,8,1.3],[-8,1.3,3.8,24],[3.8,1.3,8,24]]
  assert.deepEqual(split.reverse().flatMap(b=>beach(b)).sort((a,b)=>a.id.localeCompare(b.id)),all)
  assert(all.length>90)
  assert.equal(new Set(all.map(p=>p.id)).size,all.length)
  assert(all.some(p=>p.id.startsWith('strand/0/')))
  assert(all.some(p=>p.id.startsWith('strand/1/')))
  assert(all.every(p=>p.z>=-17&&(p.z<14||p.z>=18)&&p.dy>=.002&&p.dy<.37))
  assert(all.every(p=>Math.hypot(p.x-4,p.z-6)>.65))
  const shifted=beach(full,152)
  assert.deepEqual(shifted.map(p=>p.id),all.map(p=>p.id))
  assert(shifted.every((p,i)=>Math.abs(p.y-all[i].y-152)<.00001))
  const lower=beach(full,0,.4)
  const ids=new Set(all.map(p=>p.id))
  assert(lower.length>0&&lower.length<all.length&&lower.every(p=>ids.has(p.id)))
  assert.deepEqual(beach(full,0,0),[])
  assert.throws(()=>beach(full,0,4))
})

