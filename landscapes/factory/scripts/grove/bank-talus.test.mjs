import test from 'node:test'
import assert from 'node:assert/strict'
import {bankTalus} from './bank-talus.mjs'
import {foundationDistance,localXZ} from './foundation.mjs'
import {compileLayout} from './layout.mjs'

const grid={origin:[-22,-22],width:44,length:44}
const house={kind:'embed',id:'shelter',asset:'hut.glb',center:[1.5,-2],yaw:34,size:[6,12],feather:4,
  entry:{side:'-x',depth:3,width:2}}
const site=talus=>compileLayout({grid,features:[{...house,talus}]}).embeds[0]
const f=site()
// A three metre drop against the long wall. Rotate the downhill vector
// with the shelter. The middle of this slope is the player's way in.
function bank(x,z){
  const [u]=localXZ(f,x,z)
  const t=-u-4,slope=t>0&&t<3?1:0
  const y=6-Math.min(3,Math.max(0,t))
  return {y,dy:y,clearance:99,slope,dx:slope*f.cos,dz:slope*f.sin}
}
function run(options={},feature=f){
  const result=[]
  bankTalus(feature,{seed:77,registry:{'rock-7':{},'rock-2':{}},variants:[2,7],bank,
    free:(x,z,r)=>foundationDistance(feature,x,z)>r,density:()=>1,
    place:(id,asset,x,z,s,yaw,o)=>{
      const p={id,asset,x,z,scale:[s,o.sy,o.sz],yaw,...o}
      result.push(p)
      return p
    },...options})
  return result
}
test('bank deposits follow the fall line and keep the rotated entry open',()=>{
  const rows=run()
  assert.deepEqual(run(),rows)
  const blocks=new Map(rows.filter(p=>!p.id.includes('/toe/')).map(p=>[p.id,p]))
  assert(blocks.size>1&&rows.length>blocks.size)
  assert.equal(new Set(rows.map(p=>p.id)).size,rows.length)
  for(const p of rows){
    const h=bank(p.x,p.z)
    assert(p.y<h.y&&foundationDistance(f,p.x,p.z)>p.scale[0])
    if(blocks.has(p.id)){
      assert.equal(p.asset,'rock-7')
      assert.equal(h.slope,0)
      assert(localXZ(f,p.x,p.z)[0]<=-7)
    }else{
      assert.equal(p.asset,'rock-2')
      const parent=blocks.get(p.id.split('/toe/')[0])
      assert(parent&&h.y<=bank(parent.x,parent.z).y&&h.slope===0)
      assert(localXZ(f,p.x,p.z)[0]<localXZ(f,parent.x,parent.z)[0])
    }
  }
})
test('slope, palette, authored reservations and the game can each suppress talus',()=>{
  assert.deepEqual(run({bank:()=>({y:6,dx:0,dz:0,slope:0})}),[])
  for(const option of [{variants:[]},{density:()=>0},{free:()=>false},{place:()=>undefined},
    {bank:(x,z)=>({...bank(x,z),clearance:.01})},{bank:(x,z)=>({...bank(x,z),dy:-.1})}])
    assert.deepEqual(run(option),[])
  assert.deepEqual(run({},site(0)),[])
  assert.deepEqual(run({},site(1)),run())
  assert(run({},site(2)).length>=run().length)
  assert(run({variants:[2]}).every(p=>p.asset==='rock-2'))
  for(const value of [-1,2.1,'1',null,NaN])assert.throws(()=>site(value),/talus density/)
})

test('a trail immediately below a cliff leaves no room for an unsupported ledge',()=>{
  const cliff=(x,z)=>{
    const [u]=localXZ(f,x,z)
    return {...bank(x,z),dx:1.75*f.cos,dz:1.75*f.sin,slope:1.75,clearance:u+7}
  }
  assert.deepEqual(run({bank:cliff}),[])
})
