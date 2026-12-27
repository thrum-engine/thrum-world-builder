import test from 'node:test'
import assert from 'node:assert/strict'
import {webDetail,browserBudget,exitAreas} from './browser-detail.mjs'
import {response} from './detail-response.mjs'

test('quality keeps every plant with contiguous bands and an inexpensive final silhouette',()=>{
  const keys=Buffer.alloc(28*15)
  for(let i=0;i<15;i++)keys.writeBigUInt64LE(4294967295n-BigInt(i),i*28)
  const draws=[]
  for(const [name,base,height,cuts] of [['salal',0,1.35,[2,6,16,24,39]],['tuft',5,.45,[3,9,29]],['rock',10,.8,[10,20,45]]]){
    for(const [level,end] of cuts.entries()){
      const mesh='mesh-'+name+'-0-'+level
      const d={mesh,band:[height,.1,cuts[level-1]??0,end],bank:[base,level===cuts.length-1?5:3],shadow:true}
      draws.push(d)
      if(!level)draws.push({...d,mesh:mesh+'-b'})
    }
  }
  const input=structuredClone(draws)
  const p=webDetail(draws,keys,'quality')
  assert.deepEqual(input,draws)
  assert.deepEqual(p.bytes,keys)
  assert.equal(p.summary.retained,15)
  for(const [type,max] of [['tuft',5],['salal',10],['rock',8]]){
    const rows=p.draws.filter(d=>d.mesh.includes('-'+type+'-'))
    const [a,b,...rest]=rows
    assert.deepEqual(a.band,b.band)
    assert.deepEqual(a.bank,b.bank)
    let previous=a
    for(const d of rest){
      assert.equal(previous.band[3],d.band[2])
      assert(d.band[2]<d.band[3])
      previous=d
    }
    const [h,,,distance]=previous.band
    assert(h*360/Math.tan(29*Math.PI/180)/distance<=max+.00001)
    assert.equal(previous.bank[1],5)
    assert.equal(previous.shadow,type!=='tuft')
  }
})

test('detail probe counts peak change by pixel and handles partial edge blocks',()=>{
  const w=35,h=33
  const a=Buffer.alloc(3*w*h),b=Buffer.from(a)
  b.set([7,0,2,0,8,2,0,0,24])
  b.set([0,5,255,255,128,56,8,8,8],b.length-9)
  const {diff,stats}=response(a,b,w,h)
  assert.deepEqual([...diff.subarray(0,3)],[42,48,144])
  assert.deepEqual([...diff.subarray(-3)],[255,255,48])
  assert.equal(stats.count,5)
  assert.equal(stats.large,3)
  assert.equal(stats.peak,3)
  assert.deepEqual(stats.where,[32,32])
  assert.equal(response(a,a,w,h).stats.mean,0)
  assert.throws(()=>response(a,b,w+1,h))
})
test('a session can narrow the texture allowance without changing the base game',()=>{
  const device=Object.freeze({meshMiB:64,uploadMiBPerFrame:4,textureMiB:112})
  assert.equal(browserBudget(device,{}),device)
  assert.deepEqual(browserBudget(device,{textureMiB:72}),{...device,textureMiB:72})
  for(const textureMiB of [113,.5,0,-1,'72',null])assert.throws(()=>browserBudget(device,{textureMiB}))
})

test('raising the quality budget never takes pixels away from any texture',async()=>{
  const {webFit}=await import('./browser-fit.mjs')
  const {charge}=await import('./surface-audit.mjs')
  const textures=[['fir.cutout.png',2048,1024],['sword.cutout.png',1024,2048],
    ['stipe.jpg',1024],['lamella.jpg',1024],['fir-shape.linear.png',516,320],['fir-colour.cutout.png',516,320],
    ['blade-breeze.linear.png',256],['alluvium.jpg',2048],['floor-normal.linear.png',1024],
    ...[512,512,512,320,192,128].map((w,j)=>['bed-'+j+'.png',w])].map(([name,width,height=width])=>({name,width,height}))
  let last={}
  for(let k=16;k<=80;k++){
    const plan=webFit(textures,k*1048576,true)
    const costs=Object.fromEntries(textures.map(({name,width,height})=>[name,plan.between[name]??[width>>plan.levels[name],height>>plan.levels[name]]]))
    const total=Object.values(costs).reduce((s,[x,y])=>s+charge(x,y,'RGBA8'),0)
    assert.equal(plan.total,total)
    assert(total<=plan.limit&&plan.limit+16384*textures.length===k*1048576)
    for(const {name,width,height} of textures){
      const [x,y]=costs[name]
      assert(x>0&&y>0&&x<=width&&y<=height&&y*width===x*height)
      assert(!last[name]||x>=last[name][0],name+' fell at '+k)
      if(name.includes('.linear.'))assert(!plan.between[name])
      if(name.startsWith('fir-'))assert.equal(x,width)
    }
    const bed=i=>costs['bed-'+i+'.png'][0]
    assert.equal(bed(0),bed(1));assert.equal(bed(1),bed(2))
    for(let i=1;i<6;i++)assert(bed(i)<=bed(i-1))
    assert.deepEqual(costs['stipe.jpg'],costs['lamella.jpg'])
    assert(plan.levels['blade-breeze.linear.png']<=2)
    last=costs
  }
  assert.throws(()=>webFit(textures,1<<20,true))
})


test('quality accounts for a broad top view, the actual last tier and all its parts',()=>{
  const tier=i=>({bounds:[[-1,-.1,-.5],[1,.1,.5]],name:'ledge-3-'+i})
  const levels=[tier(0),tier(1),tier(2)]
  const registry={'ledge-3':{levels},'spruce-1':{levels:[tier(1)],canopy:true}}
  const evidence={connectivity:{'ledge-3':[
    {views:[{pixels:444}]},{views:[{pixels:345},{pixels:2900}]},{views:[{pixels:30}]}]}}
  const areas=exitAreas(registry,evidence)
  const expected=2900*(1.01*Math.hypot(2,.2,1)/96)**2
  assert(Math.abs(areas.get('ledge-3-1')-expected)<1e-8)
  const input=[{mesh:'mesh-ledge-3-0-sand',shadow:false,band:[.2,0,0,4],bank:[0,1]},
    {mesh:'mesh-ledge-3-1-sand',band:[.2,0,4,21],bank:[0,2]},
    {mesh:'mesh-ledge-3-1-moss',band:[.2,0,4,21],bank:[0,2]}]
  const bytes=Buffer.alloc(28*2)
  const quality=n=>webDetail(input,bytes,'quality',areas,n)
  const [close,a,b]=quality().draws
  assert.deepEqual(close,input[0])
  assert.deepEqual(a.band,b.band)
  assert.equal(a.band[2],4)
  assert(Math.abs(expected*(360/Math.tan(29*Math.PI/180)/a.band[3])**2-48)<1e-6)
  assert.equal(quality(12).draws[1].band[3],a.band[3]*2)
  assert.equal(quality(10000).draws[1].band[3],21)
  assert.deepEqual(webDetail(input,bytes,'balanced',areas).draws,webDetail(input,bytes,'balanced').draws)
  assert.throws(()=>quality(0),/pixel area/)
  assert.throws(()=>exitAreas(registry,{connectivity:{}}),/visibility evidence/)
})

