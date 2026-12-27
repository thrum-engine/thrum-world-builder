import test from 'node:test'
import assert from 'node:assert/strict'
import {inkBands,fitBlade} from './leaf-fit.mjs'

test('all cultivars fit inside a tapered blade including margins at a wrinkle',()=>{
  const data=Buffer.alloc(64*64)
  for(const [x,y] of [[16,2],[5,11],[29,14],[18,30],[35,14],[54,41],[15,52]])data[y*64+x]=255
  const bands=inkBands({data,info:{width:64,height:64,channels:1}},2,2,1)
  const rows=fitBlade(bands,[1,.72,.44,.28,0])
  let area=0
  for(let i=1;i<rows.length;i++){
    const [y,l,r]=rows[i-1],[v,a,b]=rows[i]
    area+=.5*(y-v)*(r-l+b-a)
    for(const [top,bottom,lo,hi] of bands){
      if(top>y||bottom<v)continue
      for(const z of [Math.min(bottom,y),Math.max(top,v)]){
        const t=(y-z)/(y-v)
        assert(l+(a-l)*t<=lo+1e-8)
        assert(r+(b-r)*t>=hi-1e-8)
      }
    }
  }
  assert(area<.72)
})
test('a full rectangle stays full and malformed growth rows are rejected',()=>{
  const knots=[1,.5,0]
  assert.deepEqual(fitBlade([[0,1,0,1]],knots),knots.map(v=>[v,0,1]))
  assert.throws(()=>fitBlade([],knots.reverse()))
  assert.throws(()=>inkBands({data:Buffer.alloc(4),info:{width:2,height:2,channels:1}}))
})
