import test from 'node:test'
import assert from 'node:assert/strict'
import {Filmed} from '../web/lab/speech/filmed.js'
import {releaseIdleArms} from '../web/lab/presence/shoulders.js'
import {blade} from '../web/lab/mouth/tongue.js'

test('the expression from a calibrated slate takes over on the camera clock',()=>{
  const prep={rate:24,from:12,numbers:1,samples:3,scale:.1,turn:1}
  const create=capture=>new Filmed({...prep,capture},new Int16Array(12),x=>x,{seconds:2,sounds:[['T',.4,.51]]})
  const observed=create({clock:'camera'})
  assert.equal(observed.alone(-.5),0)
  assert.equal(observed.alone(-.25),.5)
  assert.equal(observed.alone(0),1)
  assert.equal(observed.alone(2.5),observed.level(2.5))
  assert.ok(create().alone(0)<1)
})

test('upper body ownership survives the first exposure, tail and an explicit choice',()=>{
  const ctx={},called=[]
  const arms={kind:'hip',go(kind,c){assert.equal(c,ctx);called.push(kind);this.kind=kind}}
  assert.equal(releaseIdleArms({take:{face:{}}},null,arms,ctx),false)
  const said={take:{face:{shoulders:[[0,0,0,0,0,0]]}},shoulder:[0]}
  assert.equal(releaseIdleArms(said,'hip',arms,ctx),false)
  assert.equal(releaseIdleArms(said,null,arms,ctx),true)
  assert.equal(releaseIdleArms({shoulder:[.2]},null,arms,ctx),true)
  const portrait={take:{face:{capture:{clock:'camera'}}}}
  assert.equal(releaseIdleArms(portrait,null,arms,ctx),true)
  assert.equal(releaseIdleArms(portrait,'hip',arms,ctx),false)
  assert.deepEqual(called,['hang'])
})

test('the leading edge of the tongue follows the fitted surface at any scale and origin',()=>{
  for(const s of [.8,1,1.4]){
    const p=[],mid=.002
    for(let i=-20;i<=20;i++){
      p.push(mid+i*.001*s,0,(.110-i*i*.00004)*s)
      p.push(mid+i*.001*s,-.005,.070*s)
    }
    const a=blade(p,mid,[.040*s,.110*s])
    assert.equal(a.front.length,17)
    assert.ok(Math.abs(a.width-.020*s)<1e-6)
    assert.ok(Math.abs(a.front[8]-.110*s)<1e-6)
    assert.ok(a.front[1]<a.front[4]&&a.front[15]<a.front[12])
    for(let j=0;j<8;j++)assert.ok(Math.abs(a.front[j]-a.front[16-j])<1e-6)
  }
  assert.throws(()=>blade([],0,[0,1]))
})
