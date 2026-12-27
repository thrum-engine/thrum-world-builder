import test from 'node:test'
import assert from 'node:assert/strict'
import {nearestParent} from './neighbours.mjs'
import {arrange,explainPoint} from './placement.mjs'
import {siteStream} from './site-stream.mjs'
import {sha} from './files.mjs'
const env={world:{seed:681,grid:{origin:[-64,-64],width:128,length:128},
  river:{course:[[-64,-5],[64,7]],width:9,fall:0},trail:{side:1,width:1.9,offset:8}},
  solids:[],height:(x,z)=>2+.01*z,habitat:(x,z)=>[(x+64)/128,.73,.11,.08]}
const rest={id:'rest',asset:'tarp',spacing:10,radius:1,forms:[{asset:'tent',radius:1.6,filters:{moisture:[.51,1]}}]}
const sign={id:'sign',asset:'marker',spacing:4,radius:.18,near:{layer:'rest',range:[.6,4]},prefer:{distance:[4,1]},face:'parent'}
const bed={id:'bed',asset:'lichen',spacing:1.8,radius:.12,near:{layer:'sign',range:[.4,1]},
  patch:{clear:true,radius:.7},filters:{coverage:[.91,1]}}
const input={schema:1,id:'camps',layers:[rest,sign,bed]}
const distance=(a,b)=>Math.hypot(a.x-b.x,a.z-b.z)

test('a later layer can face the edge of a swept log owned by a different page',()=>{
  const log={id:'log-b',asset:'fall-2',x:-48,z:2,endX:29,endZ:2,radius:.28}
  const near={family:'fall',range:[.1,3]}
  const sibling={...log,id:'log-a'}
  for(const solids of [[log,sibling],[sibling,log]]){
    const lookup=nearestParent(solids,near)
    assert.deepEqual(lookup(24,3),{id:'log-a',x:24,z:2,distance:.72})
    assert.equal(lookup(18,6),undefined)
    const result=explainPoint({...env,solids},24,3,{...sign,schema:1,near}).layer.site
    assert.equal(result.parent,'log-a')
    assert.equal(result.yaw,0)
    assert.equal(result.distance,.72)
  }
})

test('children refer to a real eligible predecessor, reserve unequal forms and replay across seams',()=>{
  const whole=arrange(env,input).sites
  assert(whole.some(s=>s.asset==='tent')&&whole.some(s=>s.asset==='tarp')&&whole.some(s=>s.asset==='lichen'))
  const byID=new Map(whole.map(q=>[q.id,q]))
  assert.equal(whole.length,byID.size)
  for(const q of whole){
    if(q.parent){
      const p=byID.get(q.parent)
      assert(p)
      assert(Math.abs(distance(q,p)-p.radius-q.distance)<.00001)
      if(q.asset==='marker'){
        assert.equal(p.layer,'rest')
        assert(Math.abs(q.yaw-Math.atan2(p.x-q.x,q.z-p.z)*180/Math.PI)<.0006)
        const {site}=explainPoint(env,q.x,q.z,input,'sign').layers[0]
        assert.equal(site.parent,p.id)
        break
      }
    }
  }
  for(const q of whole){
    if(q.parent)assert(byID.has(q.parent))
    for(const p of whole)if(q!==p)assert(distance(q,p)>=p.radius+q.radius)
  }
  for(const rect of [[-64,-64,-5,64],[-5,-64,64,64],[-.2,0,44.6,23.5],[1,-10,11,1]]){
    const [l,t,r,b]=rect
    const expected=whole.filter(s=>s.x>=l&&s.x<r&&s.z>=t&&s.z<b)
    assert.deepEqual(arrange(env,input,rect).sites,expected)
  }
  assert.throws(()=>arrange(env,{...input,layers:[sign,rest]}),/parent layer/)
  assert.throws(()=>arrange(env,{...input,layers:[rest,rest]}),/Repeated/)
  assert.throws(()=>arrange(env,{...input,layers:[{...sign,near:undefined}]}),/requires a near/)
  assert.throws(()=>arrange(env,{...input,layers:[{...sign,near:{layer:'rest',family:'fir'}}]}),/one earlier/)
})
test('pins outside the crop still validate against parents and preserve the same interior',()=>{
  const whole=arrange(env,input).sites
  const fixed=whole.find(s=>s.layer==='sign'&&s.x<-24)
  const {id,x,z,yaw}=fixed
  const pinned={...input,layers:[rest,{...sign,pins:[{id,x,z,yaw}]},bed]}
  const edited=arrange(env,pinned).sites
  assert(edited.find(s=>s.id===id).pinned)
  assert.deepEqual(arrange(env,pinned,[20,-64,64,64]).sites,edited.filter(p=>p.x>=20))
})

test('single stream validates alternatives, preserves links and orders simultaneous page arrivals and exits',async()=>{
  const whole=arrange(env,input).sites
  const layers=[{...rest,alternatives:['tent']},sign,bed]
  const bytes=Buffer.from(JSON.stringify([...whole].reverse()))
  const cells=[{file:'cell-0-0.json',bounds:[-64,-64,64,64],sha256:sha(bytes),count:whole.length}]
  const index={id:'camps',world:'test',area:'test',schema:2,layers,cells}
  const stream=siteStream(index,async()=>bytes)
  const first=await stream.update([[0,0],[0,2]],150)
  assert.equal(first.arrive.length,whole.length)
  const end=await stream.update([],150)
  assert.equal(end.count,0)
  assert.equal(end.leave.length,whole.length)
  for(const items of [first.arrive,end.leave.reverse()]){
    const seen=new Set()
    for(const q of items){if(q.parent)assert(seen.has(q.parent));seen.add(q.id)}
  }
  const bad={...index,layers:[{...layers[0],alternatives:[]},sign,bed]}
  await assert.rejects(siteStream(bad,async()=>bytes).update([[0,0]],50),/Invalid form/)
})
