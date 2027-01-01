import test from 'node:test'
import assert from 'node:assert/strict'
import {contact, observation, readBorder} from '../web/lab/mouth/capture.js'

test('a contact-only take clears a previous outer border',()=>{
  const make=(count,t)=>[t,...Array(count).fill(.7)]
  const out=new Float32Array(102)
  observation([make(101,0),make(101,.1)],.05,1,out)
  assert.ok(out[83]>.6)
  observation([make(82,0),make(82,.1)],.05,1,out)
  assert.equal(out[83],0)
  assert.ok(out[82]>.6)
})

test('filmed lip border moves independently of the inner surface',()=>{
  const N=33,row=y=>Array.from({length:N},(_,i)=>({x:.001*(i-16),y,z:0}))
  const d=new Float64Array(102)
  d[0]=1; d[2]=-1; d[76]=1;d[83]=1
  d.fill(-10,84,93);d.fill(13,93,102)
  const l={now:[row(.002),row(-.002)],brim:row(0).map(()=>({x:0,y:0})),
    borderRing:[0,1].map(k=>Array.from({length:N},(_,i)=>[[k*N+i,0]])),
    probe:{},face:{psi:new Float32Array(1)},motion:{row:0},
    lies:(v,s,p)=>{p.x=.001*(v%N-16);p.y=v<N?.009:-.015;p.z=0}}
  readBorder(l,d,null,new Float32Array(66),.004)
  assert.ok(Math.abs(l.brim[16].x-.001)<1.e-9)
  assert.ok(Math.abs(l.brim[16].y-.002)<1.e-9)
  // A column only a third of the way to the first ray never
  // receives the full shift. The last column before the tip mirrors it.
  assert.ok(l.brim[1].x>0&&l.brim[1].x<.0005)
  assert.ok(l.brim[N-2].y>0&&l.brim[N-2].y<.001)
  assert.equal(l.brim[0].x,0)
  assert.equal(l.brim[N-1].y,0)
  assert.equal(l.now[0][16].y,.002)
  assert.equal(l.now[1][16].y,-.002)
})

test('measured opening and visible incisors rule out phonetic contact',()=>{
  const d=new Float32Array(82), prediction={seal:1,press:.8,tuck:.5}
  d[0]=1; d[26]=12
  const out=contact(d,prediction)
  assert.equal(out.seal,0)
  assert.equal(out.press,0)
  d[26]=0; d[7]=1
  assert.deepEqual(contact(d,prediction,out),{seal:0,press:0,tuck:0})
  assert.deepEqual(contact(null,prediction,out),prediction)
  assert.deepEqual(prediction,{seal:1,press:.8,tuck:.5})
})

test('a late labiodental releases on the visible edge of the incisor',()=>{
  const d=new Float64Array(82), prediction={seal:0,press:0,tuck:.8}
  d[0]=1;d[4]=3.5;d[5]=1;d[26]=3.5
  const out=contact(d,prediction)
  assert.equal(out.tuck,.8)
  d[26]=3.85
  assert.ok(Math.abs(contact(d,prediction,out).tuck-.4)<1e-10)
  d[26]=10
  assert.equal(contact(d,prediction,out).tuck,0)
  d[0]=.5
  assert.equal(contact(d,prediction,out).tuck,.4)
  d[0]=1;d[26]=3.5;d[7]=1
  assert.equal(contact(d,prediction,out).tuck,0)
  d[7]=0;d[5]=0
  assert.equal(contact(d,prediction,out).tuck,0)
})

test('camera previews without segmented lips keep the captured motion',()=>{
  const prediction={seal:.9,press:.8,tuck:.1}
  const out={...prediction}
  assert.deepEqual(contact(null,prediction,out,{detail:false}),{seal:0,press:0,tuck:0})
  assert.deepEqual(contact(null,prediction,out),prediction)
})

test('the lip can hide the cutting edge when it touches, a reused buffer cannot claim contact',()=>{
  const early=new Float64Array(83),late=new Float64Array(83)
  early[26]=3;early[82]=1
  late[0]=1/24;late[26]=8;late[4]=3;late[5]=1
  const goal={seal:1,press:1,tuck:1},buf=new Float32Array(83)
  const at=(t,rows=[early,late])=>contact(observation(rows,t,1,buf),goal).tuck
  assert.equal(at(0),1)
  assert.ok(at(1/48)>0&&at(1/48)<1)
  assert.equal(at(1/24),0)
  assert.equal(at(0),1)
  assert.equal(at(0,[early.slice(0,82),late.slice(0,82)]),0)
  assert.equal(buf[82],-1)
})

test('filmed release opens on the capture clock even with a late sound estimate',()=>{
  const rows=[[-.05,0],[0,0],[1/24,15],[2/24,20]].map(([time,gap])=>{
    const row=new Float64Array(82);row[0]=time;row[26]=gap;return row
  })
  const at=t=>contact(observation(rows,t,1,new Float64Array(82)),{seal:1,press:.6,tuck:0})
  assert.equal(at(0).seal,1)
  assert.equal(at(1/24).seal,0)
  assert.ok(at(.002).seal>0 && at(.002).seal<1)
  assert.equal(at(-.02).seal,1)
})
