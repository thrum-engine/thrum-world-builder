import test from 'node:test'
import assert from 'node:assert/strict'
import {Fineness} from '../web/lab/showcase/fineness.js'

// Use the same steady clock and resize path as Chrome, without WebGL.
function sample({busy=false,scale=1,gpu=null,script=1}={}){
  const resizes=[]
  const cost=Object.assign(Object.create(Fineness.prototype),{
    scale,gpu,script,effort:1,quiet:500,mode:'still',kept:{busy:null,still:null},
    busy:()=>busy,most:2,log:[],gap:16.7,poor:0,good:0,rose:1e9,patience:5000,
    renderer:{setPixelRatio(x){resizes.push(x)},setSize(){}}
  })
  return {cost,resizes}
}

test('beginning speech cannot undo the measured frame budget',()=>{
  const {cost,resizes}=sample({scale:.6,busy:true})
  cost.begin(16.7)
  assert.equal(cost.mode,'busy')
  assert.equal(cost.scale,.6)
  assert.equal(resizes.length,0)
  cost.busy=()=>false
  for(let i=0;i<34;i++)cost.begin(16)
  assert.equal(cost.mode,'still')
  assert.equal(resizes.length,0)
})

test('after speech a high initial size cannot double the buffer in one frame',()=>{
  const {cost,resizes}=sample({scale:1,busy:true})
  cost.begin(16)
  cost.scale=.5
  cost.busy=()=>false
  for(let i=0;i<34;i++)cost.begin(16)
  assert.equal(cost.mode,'still')
  assert.equal(cost.scale,.5)
  assert.equal(resizes.length,0)
  // A 7 ms frame would cost about 28 ms at four times the area.
  cost.gpu=7
  for(let i=0;i<350;i++)cost.begin(16)
  assert.ok(cost.scale>.5)
  assert.ok(cost.scale<1)
})

test('a late viewer reduces the buffer in proportion to measured pixel cost',()=>{
  const {cost,resizes}=sample({busy:true})
  for(let i=0;i<14;i++)cost.begin(80)
  assert.equal(resizes.length,1)
  assert.ok(cost.scale<.8&&cost.scale>=.5)
  for(let i=0;i<40;i++)cost.begin(150)
  assert.equal(cost.scale,.5)
  assert.ok(resizes.length<=2)
  assert.equal(cost.gpu,null)
  for(let i=0;i<500;i++)cost.begin(15)
  assert.ok(cost.scale>.5)
})

test('CPU-bound frames preserve image resolution, as do isolated long gaps',()=>{
  const {cost,resizes}=sample({busy:true,gpu:4,script:42})
  for(let i=0;i<50;i++)cost.begin(60)
  assert.equal(cost.gpu,4)
  assert.equal(resizes.length,0)
  assert.ok(cost.effort<1)
  const other=sample({busy:true})
  other.cost.begin(230)
  for(let i=0;i<25;i++)other.cost.begin(16)
  assert.equal(other.resizes.length,0)
})
