import test from 'node:test'
import assert from 'node:assert/strict'
import {rule,obstacles,distributeSites,fit,nearby} from './placement.mjs'

const world={seed:725,grid:{origin:[-45,-48],width:80,length:96},
  river:{course:[[-48,-4],[48,4]],width:9,fall:0},trail:{side:1,width:1.9,offset:8}}
const env={world,solids:[],height:(x,z)=>1.54+.012*x+.02*z,habitat:()=>[.63,.8,.2,.17]}
const layer={schema:1,id:'bank',asset:'game/wildlife',radius:.55,spacing:4,face:'water',filters:{rise:[0,.18],moisture:[.4,1]}}
const area=[-29,-22,27,42]
const distance=(a,b)=>Math.hypot(a.x-b.x,a.z-b.z)
const crop=q=>q.x>=area[0]&&q.x<area[2]&&q.z>=area[1]&&q.z<area[3]
test('neighbour competition and clipping agree across negative grid cells and reseeding',()=>{
  const all=distributeSites(env,layer),region=distributeSites(env,layer,area)
  assert(all.sites.length>130)
  assert.deepEqual(region.sites,all.sites.filter(crop))
  const ids=new Set()
  for(const s of all.sites){
    assert(!ids.has(s.id));ids.add(s.id)
    assert(Math.abs(env.height(s.x,s.z)-s.y)<.00001)
    assert(Math.abs(Math.hypot(...s.normal)-1)<.00001)
    assert(Math.abs(s.yaw)===90)
    for(const q of all.sites)if(s!==q)assert(distance(s,q)>=layer.spacing)
  }
  assert.notDeepEqual(distributeSites({...env,world:{...world,seed:1}},layer).sites,all.sites)
})
test('pins move across cells, omissions survive, and unaffected neighbours remain unchanged',()=>{
  const first=distributeSites(env,layer).sites
  const p={...first[5],x:20,z:19,yaw:27},omit=[first[19].id]
  const kept={...layer,pins:[p],omit}
  const second=distributeSites(env,kept).sites
  const survivor=second.find(s=>s.id===p.id)
  assert(survivor.pinned&&survivor.x===p.x&&survivor.yaw===27&&survivor.y!==p.y)
  assert.equal(second.filter(q=>q.id===p.id).length,1)
  assert(!second.some(s=>s.id===omit[0]))
  assert.deepEqual(second.filter(crop),distributeSites(env,kept,area).sites)
  const untouched=s=>[p,first[5],first[19]].every(q=>distance(s,q)>layer.spacing*2)
  assert.deepEqual(first.filter(untouched),second.filter(untouched))
  assert.throws(()=>distributeSites(env,{...kept,avoid:[{x:20,z:19,radius:1}]}),/occupied/)
  assert.throws(()=>distributeSites(env,{...kept,pins:[p,{...p,id:'bank/me'}]}),/overlap/)
  assert.throws(()=>rule({...kept,omit:[p.id]}),/one decision/)
})
test('an obstacle reaches into a different page and the full footprint stays above water',()=>{
  const solid=[{x:-25,z:2,endX:8,endZ:3,radius:.35},{x:0,z:-4,radius:.68}]
  const block=obstacles(solid,.2)
  assert(block(6,2.7)&&block(-24.6,2.1)&&block(.7,-4))
  assert(!block(6,1)&&!block(.98,-4))
  const sample=fit({...env,height:x=>x},rule({...layer,filters:{}}))
  assert.equal(sample({id:'s',x:.32,z:0}),'water')
  assert.equal(sample({id:'s',x:.62,z:0}).yaw,-90)
  assert.throws(()=>rule({...layer,filters:{wetnes:[0,1]}}),/channel/)
  assert.throws(()=>rule({...layer,spacing:.9}),/twice/)
  assert.throws(()=>distributeSites({...env,world:{...world,river:{...world.river,enabled:false}}},layer),/disabled/)
})

test('two observers share sites through a reversal. A failed or late load cannot replace live actors',async()=>{
  const {siteStream}=await import('./site-stream.mjs')
  const {sha}=await import('./files.mjs')
  const bank=new Map()
  const cells=[0,1,2].map(n=>{
    const file='cell-'+n+'-0.json'
    const bytes=Buffer.from(JSON.stringify([{id:'bank/'+n+'/0',x:n*10+1,y:0,z:1,yaw:30,normal:[0,1,0]}]))
    bank.set(file,bytes)
    return {file,bounds:[n*10,0,n*10+10,10],count:1,sha256:sha(bytes)}
  })
  let moved,changed=true,reads=0
  const stream=siteStream({...layer,world:'world',area:'area',cells},async name=>{
    reads++
    if(name===cells[2].file&&changed)return Buffer.from('[]')
    if(name===cells[1].file)await new Promise(r=>moved=r)
    return bank.get(name)
  })
  const check=async (players,add,drop)=>{
    const event=await stream.update(players,2,1)
    assert.equal(event.stale,false)
    const ids=rows=>rows.map(s=>s.id)
    assert.deepEqual(ids(event.arrive),add);assert.deepEqual(ids(event.leave),drop)
  }
  const a='bank/0/0',b='bank/2/0'
  await check([[1,1],[1.1,1]],[a],[])
  await check([[3.5,1]],[],[])
  await assert.rejects(check([[22.5,1]],[],[]),/Changed placement/)
  assert.equal(reads,2)
  const slow=stream.update([[11,1]],1)
  changed=false
  await check([[1,1],[22.5,1]],[b],[])
  moved()
  assert((await slow).stale)
  await check([],[],[a,b])
  await check([[1,1]],[a],[])
  assert.equal(reads,5)
})

const drinking={...layer,radius:.35,filters:{aboveWater:[.01,.39],grade:[0,.48]},
  waterAccess:{reach:1.13,approach:1.6,depth:[.015,.33],drop:[.02,.37]}}
const cut={...env,height:(x,z)=>.16*(x-.77*z)}
test('a water interaction needs dry footing, a clear approach and water within reach on the actual bank',()=>{
  const {sites}=distributeSites(cut,drinking)
  assert(sites.length>3)
  assert.deepEqual(distributeSites(cut,drinking,area).sites,sites.filter(crop))
  for(const s of sites){
    const {from:[u,v,w],target:[x,y,z],depth}=s.access
    assert(Math.abs(Math.hypot(x-s.x,z-s.z)-1.13)<.00001)
    assert(Math.abs(Math.hypot(u-s.x,w-s.z)-1.6)<.00001)
    assert(v>0&&Math.abs(v-cut.height(u,w))<.00001)
    assert(y===0&&Math.abs(y-cut.height(x,z)-depth)<.00001&&depth>=.015)
    assert(Math.abs(s.yaw+90)>2)
    assert(Math.abs(Math.sin(s.yaw*Math.PI/180)-(x-s.x)/1.13)<.00001)
  }
  const score=fit(cut,rule(drinking)),q={id:'bank/a',x:.65,z:0}
  const pin=score(q)
  assert(pin.access)
  assert.equal(score({...q,yaw:90}),'access')
  assert.deepEqual(score({...q,yaw:pin.yaw}),pin)
  const [x,,z]=pin.access.from
  const stuck=fit({...cut,solids:[{x,z,radius:.091}]},rule(drinking))
  assert.equal(stuck({...q,yaw:pin.yaw}),'access')
  assert.equal(fit({...cut,height:()=>.1},rule(drinking))(q),'access')
  assert.throws(()=>rule({...drinking,face:'random'}),/water-facing/)
  assert.throws(()=>rule({...drinking,waterAccess:{...drinking.waterAccess,depth:[1,.11]}}),/depth/)
  assert.throws(()=>rule({...drinking,waterAccess:{...drinking.waterAccess,reach:.1}}),/reach/)
})

test('a drink can reach over deep water but a wading route has to cross the bank and return',()=>{
  const site={id:'bank/a',x:.65,z:0,yaw:-90}
  const walk={...drinking,waterAccess:{...drinking.waterAccess,wadingDepth:.10}}
  const sample=(height,layer=walk)=>fit({...cut,height,footGrid:{origin:[-45,-48],step:.25}},rule(layer))(site)
  const plain=x=>x*.16
  assert.deepEqual(sample(plain),sample(plain,drinking))
  const hollow=x=>plain(x)-.075*Math.max(0,1-4*Math.abs(x+.25))
  assert.equal(sample(hollow,drinking).id,site.id)
  assert.equal(sample(hollow),'access')
  assert.equal(sample(hollow,{...walk,waterAccess:{...walk.waterAccess,wadingDepth:.12}}).id,site.id)
  const shelf=x=>plain(x)-.12*Math.max(0,1-4*Math.abs(x))
  assert.equal(sample(shelf,drinking).id,site.id)
  assert.equal(sample(shelf,{...walk,waterAccess:{...walk.waterAccess,wadingDepth:.2}}),'access')
  const {sites}=distributeSites(cut,walk)
  assert(sites.length>3)
  assert.deepEqual(distributeSites(cut,walk,area).sites,sites.filter(crop))
  for(const wadingDepth of [null,-1,0,.001,Infinity,'0.36'])
    assert.throws(()=>rule({...walk,waterAccess:{...walk.waterAccess,wadingDepth}}),/wadingDepth/)
})

test('a broad foundation checks between the centre and its rim for hidden relief or water',()=>{
  const shape=rule({...layer,radius:1.7,spacing:4,filters:{rise:[0,.25]}})
  const site={id:'bank/a',x:0,z:0}
  const ground=y=>fit({...env,height:(x,z)=>Math.hypot(x-.88,z-.09)<.33?y:1.1},shape)(site)
  assert.equal(ground(1.11).id,site.id)
  assert.equal(ground(2.1),'rise')
  assert.equal(ground(-.31),'water')
})


test('seek offers space for the actual tree without moving a boulder or a held object',()=>{
  const slab=(x,z)=>Math.abs(x)<.41
  const land=(x,z)=>({soilDepth:slab(x,z)?0:1.55,bedrock:slab(x,z)?1:.12,wetness:.65,fertility:.73})
  land.plates={id:(x,z)=>slab(x,z)?'plate/0/1':undefined}
  const tree={tree:'fir-2',form:{canopy:true,height:10,radius:.2},scale:1.32}
  const solids=[{id:'pinned',x:-1,z:0,radius:.46}]
  const scene={...env,land,coarse:env.height,canopy:'fir',solids}
  const keep=structuredClone(solids)
  const q=nearby(scene,0,0,4,tree)
  assert.deepEqual(q.requested,{rejected:'stone',blocker:'plate/0/1'})
  assert(q.refused.stone&&q.refused.occupied&&q.choices.length===4)
  for(const p of q.choices){
    assert(p.shift<=4.0001&&Math.abs(p.x)>.41)
    assert(p.height===13.2&&p.limit>=p.height&&p.asset===tree.tree)
    assert(distance(p,solids[0])>=solids[0].radius+tree.form.radius*tree.scale*1.16)
  }
  assert.deepEqual(nearby(scene,0,0,4,tree),q)
  assert.deepEqual(nearby(scene,0,0,.2,tree).choices,[])
  assert.deepEqual(solids,keep)
  assert.throws(()=>nearby(scene,0,0,4,{...tree,scale:-1}),/scale/)
  assert.throws(()=>nearby(scene,0,0,4,{...tree,tree:'parasol-1'}),/available/)
})

test('nearby alternatives respect earlier layers, same-layer pins, crop edges and the requested form',()=>{
  const anchor={...layer,id:'shelter',density:0,pins:[{id:'shelter/held',x:-36,z:1}]}
  const child={...layer,id:'sign',face:'parent',near:{layer:'shelter',range:[.76,3.8]},spacing:1.4,
    pins:[{id:'sign/held',x:-34,z:1}]}
  const plan={schema:1,id:'camp',layers:[anchor,child]}
  const target={layer:plan,which:'sign'}
  const result=nearby(env,-34,1,3,target)
  assert.equal(result.requested.blocker,'sign/held')
  assert(result.choices.length>0)
  for(const p of result.choices){
    assert(distance(p,child.pins[0])>=child.spacing)
    assert.equal(p.parent,'shelter/held')
    assert(p.distance>=.76&&p.distance<=3.8)
  }
  assert.equal(nearby(env,-34,1,.6,target).choices.length,0)
  assert.throws(()=>nearby(env,-34,1,3,{layer:plan}),/one layer/)
  assert.throws(()=>nearby(env,0,0,0,{layer}),/positive/)
  assert.throws(()=>nearby(env,37,0,1,{layer}),/map/)
  for(const p of nearby(env,34.9,0,1,{layer}).choices)assert(p.x+layer.radius<35)
})

