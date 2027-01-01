import test from 'node:test'
import assert from 'node:assert/strict'
import {Matrix3,Vector3} from 'three'
import {observation,readLips} from '../web/lab/mouth/capture.js'

test('the rays follow the camera when tracked corners move farther apart',()=>{
  const arc=y=>Array.from({length:33},(_,i)=>new Vector3((i-16)*.001,y,0))
  const now=[arc(.008),arc(-.008)],pre=now[0].map(()=>new Float64Array(8))
  const d=new Float64Array(104)
  d[0]=1;d[2]=-1;d[76]=1
  d[79]=-20;d[80]=18;d[81]=1
  d[102]=-14;d[103]=18
  // A linearly growing gap on fixed image rays, zero at the left endpoint.
  for(let i=0;i<33;i++)d[10+i]=i/2
  const edge=[0,0,0,0]
  readLips({now,pre,rest:now,axis:[0,0],jaw:{turn:new Matrix3(),move:new Vector3()},
    data:{edge_upper:edge,edge_lower:edge}},d,0,0,null,.001)
  for(const [i,p] of now[0].entries()){
    const x=(i-16)*(i<16?20:18)/16
    assert.ok(Math.abs(p.x*1000-x)<1e-8)
    assert.ok(Math.abs((p.y-now[1][i].y)*1000-Math.max(0,x+14)/2)<1e-8)
  }
})

test('a take with no ray interval cannot inherit one on the same actor',()=>{
  const a=Array(104).fill(0)
  a[102]=-21;a[103]=17
  const d=new Float32Array(104)
  observation([a],0,1,d)
  assert.deepEqual([...d.slice(102)],[-21,17])
  for(const n of [102,83,82]){
    observation([a.slice(0,n)],0,1,d)
    assert.deepEqual([...d.slice(102)],[0,0])
  }
})
