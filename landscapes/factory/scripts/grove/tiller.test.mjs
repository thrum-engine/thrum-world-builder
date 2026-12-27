import test from 'node:test'
import assert from 'node:assert/strict'
import {rootGap} from './integration/tiller-contact.mjs'
import {floorAt} from './reach.mjs'

test('all blade margins and wind phases are covered by the rooted footprint on sloping terrain',()=>{
  const g={size:[3,3],step:.2,origin:[-.2,-.2]}
  const plane=Array.from({length:9},(_,i)=>(i%3-1)*.081+(Math.floor(i/3)-1)*.033)
  assert(Math.abs(rootGap(g,plane,0,-.013,0,.405,.165,.161)+.013)<1e-10)
  assert.equal(rootGap(g,plane,-.19,0,0,0,0,.012),null)
  plane[4]-=.1
  assert(rootGap(g,plane,0,-.013,0,.405,.165,.09)>.086)
})
test('a base crossing a diagonal can sit above ground only in the middle of an edge',()=>{
  const g={size:[2,2],step:.25,origin:[0,0]}
  const floor=[0,1,1,0]
  const gap=rootGap(g,floor,.113,.035,.134,.21,.093,.055)
  let highest=-Infinity
  for(let i=0;i<=151;i++)for(let j=0;j<=151;j++){
    const x=(i/151-.5)*.11,z=(j/151-.5)*.11
    const here=.035+.21*x+.093*z-floorAt(g,floor,x+.113,z+.134)
    assert(here<=gap+1e-12)
    highest=Math.max(highest,here)
    if(i%151===0&&j%151===0)assert(here<0)
  }
  assert(gap>0&&gap-highest<.003)
})

