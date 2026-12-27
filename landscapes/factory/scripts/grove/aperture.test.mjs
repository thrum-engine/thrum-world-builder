import test from 'node:test'
import assert from 'node:assert/strict'
import {openings,openness} from './aperture.mjs'
import {splitBanks} from './light-banks.mjs'

const flat={instances:[],terrain:()=>0,registry:{},models:{}}
const area=[-8,-8,8,8]
test('sky access is world aligned, including the direction away from an obstruction',()=>{
  const field=openings(flat,area,{size:16,reach:12})
  assert.equal(openness(field,-7,-7),1)
  assert.equal(openness(field,0,3.8),1)
  const wall=openings({...flat,terrain:x=>x>2?30:0},area,{size:16,reach:12})
  assert(openness(wall,1,1)<.7)
  const k=4*(8*16+8)
  assert(wall.data[k]<100&&Math.abs(wall.data[k+1]-127.5)<9)
  assert.equal(wall.data[k+3],0)
  assert.equal(wall.data[k+4*3+3],255)
  const overlap=openings({...flat,terrain:x=>x>2?30:0},[-6,-8,10,8],{size:16,reach:12})
  for(let j=0;j<16;j++)for(let i=0;i<14;i++){
    const k=4*(i+j*16)
    assert.deepEqual(overlap.data.subarray(k,k+3),wall.data.subarray(k+8,k+11))
  }
  assert.equal(openness(overlap,1.25,-4.75),openness(wall,1.25,-4.75))
})
test('actual canopy geometry shelters a slope and a removed canopy restores access',()=>{
  const pos=[-4,2,-4,4,2,-4,4,2,4,-4,2,4]
  const models={m:{parts:[{attributes:{POSITION:pos},material:'pileus',indices:[0,1,2,2,3,0]}]}}
  const registry={roof:{canopy:true,levels:[{name:'m'}]}}
  const instances=[{asset:'roof',x:0,z:0,y:0,yaw:.52,scale:[1,1,1]}]
  const config={size:16,reach:11}
  const a=openings({terrain:x=>x*.015,instances,models,registry},area,config)
  assert(a.stats.samples>0)
  assert(openness(a,0,0)<openness(a,6.6,6.6)*.8)
  const b=openings({...flat,models,registry},area,config)
  assert.equal(openness(b,0,0),1)
  assert.throws(()=>openings(flat,[-900,-900,900,900]))
})
test('a change of tint preserves every material prefix, stable key, position and detail band',()=>{
  const field=openings({...flat,terrain:x=>x>1?30:0},[-16,-16,16,16],{size:32,reach:12})
  for(let i=0;i<field.size**2;i++)field.data[i*4+2]=i%field.size>=16?255:0
  const plants=Buffer.alloc(10*28)
  for(let i=0;i<10;i++){
    plants.writeBigUInt64LE(BigInt(i+1),28*i)
    plants.writeFloatLE(i%2?-1:2,28*i+8)
  }
  const base={mesh:'mesh-salal-0-0',tint:[.4,.4,.4,1],shadow:true}
  const input=[{...base,band:[2,1,0,4],bank:[1,3]},{...base,band:[2,1,4,39],bank:[1,9]}]
  const {draws,bytes}=splitBanks(input,plants,field,'pockets')
  assert.equal(draws.length,4)
  assert.equal(bytes.length,plants.length)
  const keys=(b,[j,n])=>Array.from({length:n},(_,i)=>Number(b.readBigUInt64LE(28*(i+j))))
  for(const entry of input){
    const same=draws.filter(d=>d.band===entry.band)
    assert.equal(same.length,2)
    assert.notDeepEqual(same[0].tint,same[1].tint)
    assert.deepEqual(same.flatMap(d=>keys(bytes,d.bank)).sort((a,b)=>a-b),keys(plants,entry.bank))
  }
})

import {cutout,foliage} from './aperture-mask.mjs'
function card(l=0,t=0,r=1,b=1,indices=[0,1,2,2,3,0]){
  const uv=[l,t,r,t,r,b,l,b]
  const pos=[]
  for(let i=0;i<8;i+=2)pos.push(8*uv[i]-4,3.8,8*uv[i+1]-4)
  return {material:'fir',indices,attributes:{POSITION:pos,TEXCOORD_0:uv}}
}
test('visible needles set the area and centroid of a chart, including a cutout on the diagonal',()=>{
  const data=Buffer.alloc(64)
  for(const i of [18,19,26,27,36])data[i]=128
  data[47]=127
  const chart=cutout(data,8,8)
  const expected=[[-.7,3.8,-.7,5]]
  const measure=part=>foliage(part,chart).map(v=>v.map(q=>+q.toFixed(7)))
  assert.deepEqual(measure(card()),expected)
  assert.deepEqual(measure(card(.25,.25,.625,.625,[3,2,1,1,0,3])),expected)
  assert.deepEqual(measure(card(1,1,0,0)),expected)
  assert.deepEqual(measure(card(0,0,.25,.25)),[])
  const invalid=card()
  invalid.attributes.TEXCOORD_0=Array(8).fill(.25)
  assert.throws(()=>measure(invalid),/Degenerate/)
  const doubled=card()
  for(const [name,b] of Object.entries(doubled.attributes))doubled.attributes[name]=b.concat(b)
  doubled.indices.push(4,5,6,6,7,4)
  assert.deepEqual(measure(doubled),expected.concat(expected))
})
test('sky access is invariant to cropping, retriangulation and winding but responds to blade removal',()=>{
  const data=Buffer.alloc(16*16)
  for(let j=2;j<14;j++)for(let i=3;i<15;i++)data[16*j+i]=i%4?255:0
  const masks={fir:cutout(data,16,16,4)}
  const registry={fir:{canopy:true,levels:[{name:'m'}]}}
  const instances=[{asset:'fir',x:0,z:0,y:0,yaw:.7,scale:[1,1,1]}]
  const shoot=(part,atlas=masks)=>openings({...flat,instances,registry,models:{m:{parts:[part]}},masks:atlas},area,{size:16,reach:12})
  const base=shoot(card())
  const trimmed=shoot(card(3/16,2/16,15/16,14/16,[1,0,3,3,2,1]))
  assert.deepEqual(base.data,trimmed.data)
  assert(openness(base,0,0)<.95)
  const empty=shoot(card(),{fir:cutout(Buffer.alloc(256),16,16)})
  assert.equal(openness(empty,0,0),1)
  assert.equal(empty.stats.samples,0)
})

