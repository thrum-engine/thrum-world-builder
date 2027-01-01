import test from 'node:test'
import assert from 'node:assert/strict'
import {graph} from '../web/lab/mouth/pressure.js'

test('pressure follows tissue across the doubled seam but never through an air gap',()=>{
  const rest=new Float32Array(4*7),follow=new Float32Array(rest.length),shift=new Float32Array(rest.length)
  for(const [i,p] of [[0,[0,0,0]],[1,[.002,0,0]],[2,[0,.002,0]],[3,[0,0,0]],[4,[0,.0001,0]],[5,[.002,.0001,0]],[6,[0,.0001,.001]]]){
    rest.set(p,4*i)
    follow[4*i+3]=.001
    shift[4*i+3]=i===2?0:1
  }
  const twin=new Map([[3,0]])
  const g=graph([0,1,2,3,4,5,6],[0,1,2,3,2,1,4,5,6],rest,follow,shift,twin)
  assert.equal(g.slot[0],g.slot[3])
  assert.equal(g.slot[2],0)
  assert.equal(g.rows.length,4*6)
  const neighbours=v=>{
    const i=4*(g.slot[v]-1),a=g.rows[i+1],n=g.rows[i+2]
    return Array.from({length:n},(_,k)=>g.rows[4*g.edges[2*(a+k)]]).sort()
  }
  assert.deepEqual(neighbours(0),[1,2])
  assert.deepEqual(neighbours(4),[5,6])
  for(let i=1;i<g.edges.length;i+=2)assert.ok(g.edges[i]>0)
})
