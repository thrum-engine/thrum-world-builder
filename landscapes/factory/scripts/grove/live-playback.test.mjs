import test from 'node:test'
import assert from 'node:assert/strict'
import {localChange,selectPeaks} from './live-playback.mjs'

const w=120,h=79
const blank=new Uint8Array(w*h)
function patch(x,y){
  const out=blank.slice()
  for(let j=0;j<20;j++)for(let i=0;i<20;i++)out[(j+y)*w+i+x]=120+((i*5+j*3)%77)
  return out
}
const first=patch(36,29),second=patch(44,33),third=patch(52,37)
test('a translated patch matches on both sides, a new patch changes direction across the cut',()=>{
  const moving=localChange(first,second,third,w,h)
  assert.equal(moving.signal,0)
  assert.equal(moving.peak,null)
  for(const [a,c,label] of [[blank,third,'arriving'],[first,blank,'leaving']]){
    const q=localChange(a,second,c,w,h)
    assert(q.signal>120)
    assert.equal(q.peak.direction,label)
    assert(q.peak.x>=44&&q.peak.x<64&&q.peak.y>=33&&q.peak.y<53)
  }
  assert.throws(()=>localChange(first,blank,blank,w,h-1))
})
test('review suggestions use recorded milliseconds, separate bursts and keep chronological order',()=>{
  const samples=[[10,1],[310,6],[460,9],[480,9],[1260,6],[1300,7],[2600,11],[3200,0]]
    .map(([ms,v],i)=>({ms,v,i}))
  assert.deepEqual(selectPeaks(samples,'v',800,2).map(s=>s.i),[2,6])
  assert.deepEqual(selectPeaks(samples,'v').map(s=>s.i),[2,5,6])
  assert.deepEqual(selectPeaks([{i:0,v:0,ms:100}],'v'),[])
  assert.throws(()=>selectPeaks(samples,'v',-1))
})

