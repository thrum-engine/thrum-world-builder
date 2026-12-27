import test from 'node:test'
import assert from 'node:assert/strict'
import {maskQuad,quadArea} from './mask-quad.mjs'
import {taper} from './shoot.mjs'
import {maskRows} from './atlas.mjs'

function check(rows,quad){
  assert(quad.flat().every(v=>Number.isFinite(v)&&v>=0&&v<=1))
  assert(quad.length===4)
  for(const [i,[x,y]] of quad.entries()){
    const [u,v]=quad[(i+1)%4]
    const cross=(a,b)=>(u-x)*(b-y)-(v-y)*(a-x)
    assert(cross(...quad[(i+2)%4])<0)
    for(const [z,l,r] of rows){
      assert(cross(l,z)<1e-6&&cross(r,z)<1e-6)
    }
  }
}

test('rotated chart edges cover the filter margin, including thin tips and partial rows',()=>{
  let state=93271
  const next=()=>((state=Math.imul(state,1664525)+1013904223>>>0)/4294967296)
  for(let n=0;n<40;n++){
    const width=67,height=39
    const pixels=new Float32Array(width*height).fill(-Infinity)
    for(let i=0;i<1+n*2;i++){
      const u=Math.floor(next()*width),v=Math.floor(next()*height)
      pixels[u+v*width]=0
    }
    const rows=maskRows(pixels,width,height,n%4)
    const quad=maskQuad(rows)
    check(rows,quad)
    const t=taper(rows,.54),q=maskQuad([...rows,[0,.515,.565]],t)
    check([...rows,[0,.515,.565]],q)
    assert(quadArea(q)<=(t[0][2]-t[0][1]+t[1][2]-t[1][1])*.5+1e-6)
  }
})
test('mask fitting is stable for an empty, dense or diagonal image',()=>{
  assert.equal(quadArea(maskQuad([])),1)
  assert.equal(quadArea(maskQuad([[0,0,1],[1,0,1]])),1)
  const rows=Array.from({length:39},(_,i)=>[i/38,.05+.78*i/38,.16+.78*i/38])
  const q=maskQuad(rows)
  check(rows,q)
  assert(quadArea(q)<.15)
  assert.deepEqual(q,maskQuad(rows.toReversed()))
  assert.throws(()=>maskQuad([[1,1,0]]))
})

