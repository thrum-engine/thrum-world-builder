import test from 'node:test'
import assert from 'node:assert/strict'
import {footing} from './ramble.mjs'
import {floorAt} from './reach.mjs'

test('wading checks include the bed beneath the foot at diagonal crossings between grade probes',()=>{
  const grid={origin:[-1,-1],step:1}
  const a=[.1,.37],b=[.85,.37]
  const height=(x,z)=>Math.abs(x-z)*.2-.361
  const allowed=(x,z)=>height(x,z)>=-.36
  assert(footing(height,a,b,.24,1,grid))
  assert(footing(height,a,b,.24,1,undefined,allowed))
  assert(!footing(height,a,b,.24,1,grid,allowed))
  assert(!footing(height,b,a,.24,1,grid,allowed))
})

test('find a 3 cm strip beyond the grade limit even between samples',()=>{
  const height=x=>Math.min(.25,Math.max(0,x))*1.025
  const grid={origin:[-10,-20],step:.25}
  const a=[.05,.05],b=[.55,.05]
  assert(footing(height,a,b,.24))
  assert(!footing(height,a,b,.24,1,grid))
  assert(!footing(height,b,a,.24,1,grid))
  assert(footing(height,a,b,.24,1.04,grid))
})
test('diagonal transitions on a translated grid agree with dense inspection',()=>{
  const g={size:[7,7],origin:[-7.35,2.48],step:.25}
  const f=Float32Array.from({length:49},(_,i)=>.21*Math.sin(i*.8123))
  const height=(x,z)=>floorAt(g,f,x,z)
  for(let i=0;i<50;i++){
    const a=[-6.57+.56*Math.sin(7*i),3.22+.46*Math.cos(3.47*i)]
    const b=[-6.52+.49*Math.sin(i),3.13+.47*Math.cos(2.9*i)]
    let peak=0
    const radius=.24,e=radius*.46
    for(let k=0;k<=3000;k++){
      const x=a[0]+(b[0]-a[0])*k/3000,z=a[1]+(b[1]-a[1])*k/3000
      peak=Math.max(peak,Math.hypot(height(x+e,z)-height(x-e,z),height(x,z+e)-height(x,z-e))/(2*e))
    }
    assert(!footing(height,a,b,radius,peak-.001,g))
    assert(footing(height,b,a,radius,peak+.004,g))
  }
})
