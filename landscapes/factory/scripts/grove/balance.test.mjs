import test from 'node:test'
import assert from 'node:assert/strict'
import {balance,grounding,twigFoot,washedPiece} from './balance.mjs'
import {litter} from './wood.mjs'

test('shore wood keeps its bearing and rigid form while both halves find purchase',()=>{
  let original=0,after=0
  for(const v of [1,3,4]){
    const p=litter(v,0).parts().find(s=>s.material==='bark')
    const foot=twigFoot(p.p)
    for(const s of [.59,1.04,2.4])for(let i=0;i<8;i++){
      const ground=(x,z)=>.21*x+.09*z+.008*Math.cos(x*13+z*2)
      const place={asset:'litter-'+v,id:'strand/0/1/5/7',x:0,z:0,y:.008,yaw:i*.81,scale:[s,s,s],tilt:[0,0]}
      const fixed=balance(place,foot,ground)
      const {deepest,higherHalf}=grounding(fixed,foot,ground)
      assert(washedPiece(place))
      assert(!washedPiece({...place,asset:'windthrow-5'}))
      assert(!washedPiece({...place,id:'drift/1/2'}))
      assert.equal(fixed.yaw,place.yaw)
      assert.deepEqual(fixed.scale,place.scale)
      assert.deepEqual(place.tilt,[0,0])
      assert(deepest<-.001&&deepest>-.00401)
      original+=Math.abs(grounding(place,foot,ground).higherHalf)
      after+=Math.max(0,higherHalf)
    }
  }
  assert(after<original*.44)
})


test('slender shore pieces retain support when the number of oriented exceptions is limited',async()=>{
  const {bankTwigs}=await import('./twig-batches.mjs')
  const twig=twigFoot(litter(1,0).parts().find(p=>p.material==='bark').p)
  const registry={'litter-1':{twig}}
  const ground=(x,z)=>.294*x+.07*z
  const plants=[.01,1.52,2.77].map((yaw,k)=>{
    const x=k*.6,z=k*.8
    return {p:{key:String(k),asset:'litter-1',id:'strand/0/'+k,x,z,y:ground(x,z),
      yaw,tilt:[0,0],scale:[1,1,1]},scale:1}
  })
  const run=(order,n)=>bankTwigs(new Map([['litter-1',order]]),registry,ground,n)
  const x=run(plants,1),y=run(plants.slice().reverse(),1)
  assert.deepEqual(x,y)
  assert.equal(x.stats.rigid,1)
  assert(x.stats.limited>0)
  assert.equal(x.stats.loose,0)
  const full=run(plants,20)
  assert.equal(full.stats.limited,0)
  assert(full.stats.high<x.stats.high)
  assert.equal(full.stats.overLimit,0)
  assert(full.stats.deepest>-.005)
})
test('contact shading follows the cane as it leans out of the soil',async()=>{
  const {caneContact}=await import('./cane-contact.mjs')
  const part={attributes:{POSITION:[-.01,-1,0,.01,-1,0,1.01,1,0,.99,1,0]},indices:[0,1,2,0,2,3]}
  const place={x:3,z:-2,y:0,yaw:Math.PI*.5,scale:2}
  const points=caneContact(part,place,()=>0)
  assert.equal(points.length,1)
  assert(Math.abs(points[0][0]-3)<.001)
  assert(Math.abs(points[0][1]+3)<.02)
  assert.deepEqual(caneContact(part,place,()=>2.5),[])
})


test('deposits and held work keep their direction while loose sticks turn towards the contour',async()=>{
  const {bankTwigs}=await import('./twig-batches.mjs')
  const twig=twigFoot(litter(1,0).parts().find(p=>p.material==='bark').p)
  const registry={'litter-1':{twig}}
  const ground=(x,z)=>.48*x
  const plants=['litter/0/1','strand/0/1/5/7','named'].map((id,i)=>({
    p:{id,key:String(i),asset:'litter-1',x:0,z:i,y:0,yaw:0,tilt:[0,0],scale:[1,1,1]},scale:1
  }))
  const b=bankTwigs(new Map([['litter-1',plants]]),registry,ground)
  assert(b.fitted.get('0').pose.yaw!==0)
  assert.equal(b.fitted.get('1').pose.yaw,0)
  assert.equal(b.fitted.get('2').pose.yaw,0)
  assert.equal(b.stats.overLimit,0)
})


test('a reduced branch that lost its lowest spur rests with the high mesh on the same soil',async()=>{
  const {restBranch}=await import('./balance.mjs')
  const near=twigFoot([-.15,0,-.01,-.15,0,.01,0,-.009,0,.15,0,-.01,.15,0,.01])
  const far=twigFoot([-.15,0,-.01,0,0,.01,.15,0,-.01])
  const p={x:7,y:0,z:-2,asset:'litter-1',scale:[1,1,1],id:'marker',yaw:.58,tilt:[0,0]}
  const surface=()=>0
  const pose=restBranch(p,{...near,far},surface)
  assert.equal(pose.yaw,p.yaw)
  const check=foot=>grounding(pose,foot,surface).deepest
  assert(check(far)<0&&check(near)>-.014)
  assert.deepEqual(restBranch(p,{...near,far},surface),pose)
})

test('coarse and fine cone bodies use one shared orientation on a steep slope',async()=>{
  const {bankTwigs}=await import('./twig-batches.mjs')
  const v=[-.09,0,0,0,.04,.015,.09,0,0]
  const models={a:{parts:[{attributes:{POSITION:v}}]},b:{parts:[{attributes:{POSITION:v}}]}}
  const registry={'litter-0':{levels:[{name:'a'},{name:'b'}]}}
  const p={x:0,z:0,y:0,asset:'litter-0',id:'sweep/6',key:'6',scale:[1,1,1],yaw:0,tilt:[0,0]}
  const groups=new Map([[p.asset,[{p,scale:1}]]]),ground=x=>.51*x
  const {pose}=bankTwigs(groups,registry,ground,0,models).fitted.get('6')
  const q=grounding(pose,twigFoot(v),ground)
  assert(q.deepest<0&&q.higherHalf<.02)
})


test('basal contact ignores the crown and is independent of index order and repeated seams',async()=>{
  const {caneContact}=await import('./cane-contact.mjs')
  const positions=[-.01,-.02,0,.01,-.02,0,.16,.05,0,.13,.05,0,.3,.8,.2,.3,1,.4,.3,1.1,.2]
  const part={attributes:{POSITION:Float32Array.from(positions)},indices:[0,1,2,0,2,3,4,5,6]}
  const place={x:3,z:-2,y:0,yaw:.52,scale:1}
  let reads=0
  const ground=(x,z)=>{reads++;return (x-3)*.061}
  const a=caneContact(part,place,ground)
  assert.equal(reads,4)
  assert.equal(a.length,1)
  const b={attributes:{POSITION:Float32Array.from(positions.concat(positions.slice(0,3)))},indices:[7,2,3,2,0,1]}
  assert.deepEqual(caneContact(b,place,ground),a)
  assert.equal(reads,8)
  const c=caneContact(part,{...place,y:.5},ground)
  assert.equal(c.length,0)
})

