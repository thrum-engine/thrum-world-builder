import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {family,json} from './files.mjs'
import {walkPath} from './math.mjs'
import {growFir} from './fir.mjs'

test('living firs taper to overlapping growth on the leader, even on an asymmetric upper fork',()=>{
  const profile=json(join(family,'recipes/fir.json'))
  for(const [id,form] of profile.forms.entries()){
    for(const offset of [0,1,7,9,21,34,63,131]){
      const graph=growFir({...profile,seed:profile.seed+offset},id)
      if(graph.broken){assert.equal(graph.shoots.length,0);continue}
      const height=s=>s.base.y+s.along.y
      const top=graph.shoots.filter(s=>s.parent==null).sort((a,b)=>b.base.y-a.base.y)
      const laterals=graph.shoots.filter(s=>s.parent!=null)
      const leader=top[0],H=form.height
      const tag=form.role+' seed '+(profile.seed+offset)
      assert(height(leader)>H&&height(leader)<H*1.05,tag)
      assert(top.every((sh,i)=>sh.rank===0&&(!i||height(sh)>top[i-1].base.y)),tag)
      assert(laterals.length&&laterals.every(s=>height(s)<height(leader)),tag)
      for(const sh of laterals.filter(s=>!s.rank)){
        const limb=graph.limbs.find(l=>l.id===sh.parent)
        assert(sh.base.distanceTo(walkPath(limb.path,sh.a))<1e-8,tag)
        assert(sh.a>=.33&&sh.along.length()<=2.26,tag)
        assert(Math.abs(sh.along.dot(sh.across))<1e-8,tag)
        assert(Math.abs(sh.normal.length()-1)<1e-8,tag)
      }
      if(H>8)assert(laterals.some(sh=>!sh.rank&&sh.a<.85),tag)
      assert(Math.hypot(leader.along.x,leader.along.z)<leader.along.y*.15,tag)
    }
  }
})
