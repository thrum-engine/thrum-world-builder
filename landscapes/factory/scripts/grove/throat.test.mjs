import assert from 'node:assert/strict'
import test from 'node:test'
import {palette,collar} from './throat.mjs'

test('two stem colours keep the same material join in all tiers, regardless of draw order',()=>{
  const draws=[]
  for(const i of [1,5])for(const j of [0,1,2])for(const name of ['stipe','lamella','pileus']){
    const rgb=name==='stipe'?[.28,.25,.19]:
      name==='lamella'?(i===1?[.82,.64,.41]:[.6,.64,.55]):[.9,.45,.5]
    draws.push({mesh:'mesh-parasol-'+i+'-'+j+'-'+name,tint:[...rgb.map(x=>x-j*.02),1]})
  }
  const reverse=structuredClone(draws).reverse()
  const {ratio,variants}=palette(draws)
  assert.equal(variants,2)
  assert.deepEqual(palette(reverse).ratio,ratio)
  assert.deepEqual(draws,reverse.reverse())
  for(let i=0;i<draws.length;i+=3){
    const [s,g,p]=draws.slice(i,i+3)
    for(let k=0;k<3;k++)assert(Math.abs(s.tint[k]-g.tint[k]*ratio[k])<1e-8)
    if(i%9)assert.deepEqual(s.tint,draws[i-3].tint)
    assert.equal(s.rough,g.rough)
    assert.deepEqual(p.tint,[.9,.45,.5,1])
  }
})

test('the colour match is in linear light and leaves the gills under the rim intact',()=>{
  const w=256,s=Buffer.alloc(w*w*3,181),g=Buffer.alloc(w*w*3,230)
  const ratio=[.35,.39,.45],rgb=collar(s,g,w,ratio)
  const linear=c=>((c/255+.055)/1.055)**2.4
  for(let i=0;i<3;i++){
    const c=rgb[3*w*Math.floor(.92*w)+i]
    assert(Math.abs(linear(c)-linear(181)*ratio[i])<.003)
    assert.equal(rgb[3*w*Math.floor(.52*w)+i],230)
  }
  assert(s.every(v=>v===181)&&g.every(v=>v===230))
})
