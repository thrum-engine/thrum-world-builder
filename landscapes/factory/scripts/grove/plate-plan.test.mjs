import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,writeFileSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {fracture} from './bedrock.mjs'
import {planPlates,readPlates} from './plate-plan.mjs'
import {landReader} from './land.mjs'
import {outcrops} from './escarpment.mjs'

const world={seed:703,grid:{origin:[-8,-8],width:16,length:16}}
const settings={pitch:.81,strike:-73}
const slope=(x,z)=>1.14*x+.072*Math.sin(1.43*z)
const options={world,patch:[-8,-8,8,8],solids:[],game:{player:{stepHeight:.23}},ground:{step:.25}}
const tree={asset:'fir-3',x:1,z:2,scale:[1,1,1]}

test('fracture decisions survive a change of stand, disk storage and view direction',t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-bed-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const plan=planPlates(settings,world,slope,[])
  const alt=planPlates(settings,world,slope,[tree])
  assert.deepEqual(plan.bits,alt.bits)
  assert.deepEqual(plan.meta,alt.meta)
  assert(plan.meta.count>25)
  const file=join(dir,'plates.bits')
  const land={nx:17,nz:17,origin:[-8,-8],step:1,plates:plan.meta}
  writeFileSync(file,plan.bits)
  const restored=readPlates(dir,land)
  const read=landReader(land,Buffer.alloc(17*17*4,160),[],restored)
  const field=fracture(world.seed,settings.pitch,settings.strike*Math.PI/180)
  let hard=0,clear=0
  for(let i=-16;i<17;i++)for(let j=-16;j<17;j++){
    const uv=field.origin(i,j),p=field.toWorld(...uv)
    if(Math.max(Math.abs(p.x),Math.abs(p.z))>=7.8)continue
    const hit=plan.has(i,j)
    if(hit)hard++
    else clear++
    assert.equal(restored.id(p.x,p.z),hit?'plate/'+i+'/'+j:undefined)
    assert.equal(read(p.x,p.z).soilDepth,hit?0:1.6)
    for(const q of field.split(i,j,uv)){
      q.lerp(p,.17)
      assert.equal(restored.hard(q.x,q.z),hit)
    }
  }
  assert(hard>20&&clear>0)
  assert.equal(restored.hard(120,-25),false)
  const scene={scene:options,plates:restored,instances:[]}
  const out=outcrops(scene,slope)
  assert(out.stats.plates>0&&out.stats.plates<=plan.meta.count)
  assert.throws(()=>outcrops(scene,slope,{bed:{pitch:1}}),/same bed/)
  const zero=outcrops({...scene,plates:{meta:restored.meta,has:()=>false}},slope)
  assert.equal(zero.stats.plates,0)
  const damaged=Buffer.from(plan.bits)
  damaged[0]^=1
  writeFileSync(file,damaged)
  assert.throws(()=>readPlates(dir,land),/Changed mineral plates/)
})
test('no formation in open water or when the layer is absent',()=>{
  assert.equal(planPlates(undefined,world,slope,[]),undefined)
  const lake={...world,river:{enabled:true,fall:0,datum:80}}
  assert.equal(planPlates(settings,lake,slope,[]).meta.count,0)
  for(const options of [true,{strike:Infinity},{pitch:0},{density:.8}])
    assert.throws(()=>planPlates(options,world,slope,[]),/plate pitch/)
})


import {jointFace} from './joint-face.mjs'
test('a fracture on two material tiles belongs to the terrain rock, even when it is hidden',()=>{
  const plan=planPlates(settings,world,slope,[])
  const field=fracture(world.seed,settings.pitch,settings.strike*Math.PI/180)
  const a=jointFace(plan,[-8,-8,0,8]),b=jointFace(plan,[0,-8,8,8])
  for(let i=-16;i<17;i++)for(let j=-16;j<17;j++){
    const uv=field.origin(i,j),p=field.toWorld(...uv)
    if(Math.max(Math.abs(p.x),Math.abs(p.z))>=7.8)continue
    for(const q of field.split(i,j,uv)){
      q.lerp(p,.085)
      const sample=q.x>0?b:a
      const result=sample(q.x,q.z,4.2,1.52,.62)
      assert.equal(result.i,i)
      assert.equal(result.j,j)
      assert.equal(result.hard,plan.has(i,j))
      assert(result.weight===1&&result.distance>=0&&result.crack>=0&&result.crack<=1)
      assert.equal(sample(q.x,q.z,.35,1.52,.62).weight,0)
      assert.equal(sample(q.x,q.z,4.2,.11,.62).weight,0)
    }
  }
  for(let k=0;k<256;k++){
    const args=[.37*Math.sin(k),7.8*Math.cos(k),4.6,1.3,.57]
    assert.deepEqual(a(...args),b(...args))
  }
})

