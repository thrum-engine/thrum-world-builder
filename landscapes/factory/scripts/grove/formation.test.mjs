import test from 'node:test'
import assert from 'node:assert/strict'
import {formation,mineral,onFormation,trapping} from './formation.mjs'
import {grow} from './plant.mjs'
import {embed} from './embed.mjs'
import {section} from './survey.mjs'
import {layoutFor,treadWear} from './layout.mjs'

const world={seed:94,grid:{origin:[-20,-20],step:1,width:40,length:40},
  river:{enabled:false,datum:0,course:[[-20,0],[20,0]],width:9,fall:0},
  trail:{side:1,width:1.9,offset:99,enabled:false}}
const data={nx:41,nz:41,h:new Float32Array(41**2).fill(1.3),
  rows:Array.from({length:41},(_,i)=>section(world,i-20))}
const registry={'rock-0':{hull:[[1,.32,0],[-.81,.42,0],[0,.58,.86],[0,.1,-.94]]}}
for(const [i,height] of [15,22,27,11,5,2,13,17].entries())registry['fir-'+i]={canopy:true,height,radius:.024*height,reach:.1*height}
const kit={registry}
const base={seed:183,canopy:'fir',understory:{rock:[0]},ground:{resolution:4,outcrops:2.9,relief:.15},floor:{density:{}}}
const plant=(density,extra={})=>grow({...base,forest:{spacing:3,density,maturity:.64},...extra},world,data,kit,[])

test('geology and available soil precede the forest, including across saved tree changes',()=>{
  const rich=plant(1),clear=plant(0)
  const old=rich.sites.filter(mineral),trunks=rich.sites.filter(p=>registry[p.asset].canopy)
  assert(trunks.length>4&&old.length>4)
  assert.deepEqual(old,clear.sites.filter(mineral))
  assert.deepEqual(rich.context.land.buffer,clear.context.land.buffer)
  assert.deepEqual(rich.context.land.rocks,clear.context.land.rocks)
  assert.notDeepEqual(rich.context.buffer,clear.context.buffer)
  const tree=trunks[0]
  const kept=plant(0,{decisions:[{...tree,action:'keep'}]})
  assert.deepEqual(kept.sites.filter(mineral),old)
  assert.deepEqual(kept.sites.find(p=>p.id===tree.id),tree)
  const boulder=old.find(p=>p.scale[0]>.4)
  assert(boulder)
  assert.throws(()=>plant(0,{decisions:[{...tree,action:'keep',x:boulder.x,z:boulder.z}]}),/Older stone/)
  const anchor=(x,z)=>['retained',tree.asset,x,z,tree.scale[0],tree.yaw]
  const anchored=plant(0,{anchors:[anchor(tree.x,tree.z)]})
  assert.deepEqual(anchored.sites.filter(mineral),old)
  assert.deepEqual(anchored.context.land.buffer,clear.context.land.buffer)
  assert.throws(()=>plant(0,{anchors:[anchor(boulder.x,boulder.z)]}),/Older stone .*retained/)
  const different=plant(0,{canopy:'parasol'})
  assert.deepEqual(different.sites.filter(mineral),old)
  for(const tree of trunks){
    const q=rich.context.land.at.nearest(tree.x,tree.z)
    assert(!q||q.distance>registry[tree.asset].radius*tree.scale[0])
  }
})

test('living soil can change without altering a boulder tilt, origin, size or height',()=>{
  const stone={asset:'rock-0',id:'scree/0/0/0',x:0,z:0,y:1.2,yaw:.7,scale:[.77,.68,1.04],tilt:[.14,-.27]}
  const tree={asset:'fir-1',id:'fir/0/0',x:1.12,z:.18,y:1.3,yaw:.3,scale:[1,1,1],tilt:[0,0]}
  const run=sites=>embed(base,world,kit,sites,()=>1.3,[-10,-10,10,10])
  const bare=run([stone]),after=run([stone,tree])
  assert(after.ground(tree.x,tree.z)>bare.ground(tree.x,tree.z)+.05)
  assert.deepEqual(after.seat(structuredClone(stone),true),bare.seat(structuredClone(stone),true))
  assert.notDeepEqual(after.seat(structuredClone(stone)),after.seat(structuredClone(stone),true))
})

test('an isolated boulder is a hard barrier between survey nodes and traps material at its edges',()=>{
  const rocks=formation([{id:'b',asset:'rock-0',x:.5,z:.5,scale:[.48,.5,.5]}],registry)
  const probe=onFormation(()=>({soilDepth:1,bedrock:0,wetness:.75,fertility:.8}),rocks)
  assert.equal(rocks.length,1)
  assert.equal(probe(.5,.5).soilDepth,0)
  assert.equal(probe(.5,.5).bedrock,1)
  assert.equal(probe(0,0).soilDepth,1)
  assert.equal(probe.nearest(0,0).id,'b')
  const s=trapping(rocks,world.grid,data)
  assert(s.some(v=>v>0))
  assert.deepEqual(s,trapping([...rocks,...rocks],world.grid,data))
})

import {seedbed} from './land.mjs'
import {rooting} from './rooting.mjs'
test('a seam can carry grass without accepting a tree or letting plants sprout inside stone',()=>{
  const seam={bedrock:.44,soilDepth:.118,fertility:.67,wetness:.77}
  assert(seedbed(seam,.1)>.9)
  assert(seedbed(seam,.3)<.4)
  assert.equal(seedbed({...seam,soilDepth:0,bedrock:1}),0)
  assert.equal(rooting(()=>seam,'fir')(0,0,.2).survival,0)
  assert.equal(rooting(()=>({...seam,soilDepth:1.2}),'fir')(0,0,1.3).survival,0)
})


import {recordBed,readBed,restoredBed,mineralFooting} from './mineral-footing.mjs'
import {mkdtempSync,writeFileSync,rmSync,existsSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {sha} from './files.mjs'
import {refined} from '../../viewers/grove/relief.js'
test('a later soil layer can cover a rock across a page seam without changing its game transform',()=>{
  const meta={nx:13,nz:13,step:.25,origin:[-1.5,-1.5]}
  const prior=Float32Array.from({length:169},(_,i)=>.76+.02*(i%13)+.03*Math.sin(i/3))
  const ground=prior.map((y,i)=>i%13>4?y+.11:y)
  const old=refined(()=>1,meta,prior),actual=refined(()=>1,meta,ground)
  const corrections=Array.from(prior,(y,i)=>[i,y]).filter(([i])=>i%13>4&&i%13<11&&i<13*11)
  const probe=restoredBed(meta,corrections,actual)
  for(const [x,z] of [[-.06,.191],[.25,.25],[.38,.05],[-.008,-.15],[.01,-.099],[-.53,.39]]){
    assert.equal(probe(x,z),old(x,z))
  }
  assert.notEqual(probe(0,0),actual(0,0))
  assert.equal(probe(1.33,1.22),actual(1.33,1.22))
  assert.throws(()=>restoredBed(meta,[...corrections,...corrections],actual),/Duplicate/)
})


test('unmapped ledges and fans find the same earlier relief on both sides of a page boundary',t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-bed-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const meta={nx:13,nz:13,step:.25,origin:[-1.5,-1.5]}
  const prior=Float32Array.from({length:169},(_,i)=>.76+.02*(i%13)+.03*Math.sin(i/3))
  prior[12]=-0;prior[28]=0
  const ground=prior.map((y,i)=>i%13>1?y+.11:y)
  const old=refined(()=>1,meta,prior),actual=refined(()=>1,meta,ground)
  const layout={size:1.5,columns:2,rows:2,origin:meta.origin},pages={},tiles={}
  for(let i=0;i<2;i++)for(let j=0;j<2;j++){
    const key=i+'-'+j,at=v=>Float32Array.from({length:49},(_,k)=>v[k%7+6*i+(6*j+Math.floor(k/7))*13])
    const heights=at(ground),base=at(prior)
    pages[key]=recordBed(dir,key,base,heights)
    tiles[key]={heights,meta:{nx:7,nz:7,origin:[i*1.5-1.5,j*1.5-1.5],step:.25}}
    assert.deepEqual(readBed(dir,key,pages[key],heights),base)
    assert.deepEqual(heights,at(ground))
  }
  const index=JSON.stringify({schema:1,pages}),empty=recordBed(dir,'empty',prior,prior)
  assert(!existsSync(join(dir,'bed-empty.gz')))
  assert.equal(prior,readBed(dir,'empty',empty,prior))
  assert.throws(()=>readBed(dir,'empty',empty,ground),/Missing mineral/)
  writeFileSync(join(dir,'mineral-bed.json'),index)
  writeFileSync(join(dir,'formation-ids.json'),'[]')
  const scene={layout,ground:{...meta,formation:{contact:sha(index),ids:sha('[]'),count:0}}}
  const {height}=mineralFooting({area:dir,scene,ground:actual,detail:{page:key=>tiles[key]}})
  for(const x of [-1.5,-.001,0,.001,1,1.5])for(const z of [-1.5,-.99,-.01,0,.021,1.31,1.5])
    assert(Math.abs(height(x,z)-old(x,z))<1e-14)
  writeFileSync(join(dir,'bed-1-0.gz'),'bad')
  assert.throws(()=>readBed(dir,'1-0',pages['1-0'],tiles['1-0'].heights),/Changed mineral/)
})


test('a different generation of trees respects held specimens and pre-existing geology',()=>{
  const rich=plant(1),old=rich.sites.filter(mineral)
  const tree=rich.sites.find(p=>registry[p.asset].canopy)
  const forest={...base.forest,density:1,spacing:3,maturity:.64}
  const reroll=seed=>plant(1,{forest:{...forest,seed},decisions:[{...tree,action:'keep'}]})
  const next=reroll(912)
  assert.deepEqual(next.sites.filter(mineral),old)
  assert.deepEqual(next.sites.find(p=>p.id===tree.id),tree)
  assert.notDeepEqual(next.sites.filter(p=>registry[p.asset].canopy),rich.sites.filter(p=>registry[p.asset].canopy))
  assert.deepEqual(next.context.land.buffer,rich.context.land.buffer)
  assert.deepEqual(next.sites,reroll(912).sites)
  assert.deepEqual(plant(1,{forest:{...forest,seed:base.seed}}).sites,rich.sites)
  assert.throws(()=>reroll(.5),/integers/)
})

test('the last generation of herbs can change on its own',()=>{
  const grass=n=>grow({...base,forest:{spacing:3,density:.85,maturity:.6},
    understory:{...base.understory,tuft:[0]},floor:{seed:n,density:{tuft:12}}},
    world,data,{registry:{...registry,'tuft-0':{}}},[])
  const a=grass(0),b=grass(181)
  assert.deepEqual(a.sites,b.sites)
  assert.deepEqual(a.context.buffer,b.context.buffer)
  const low=g=>g.detail([-18,-18,18,18]).filter(p=>p.asset==='tuft-0')
  const rows=low(a)
  assert(rows.length>50)
  assert.notDeepEqual(rows,low(b))
  assert.deepEqual(rows,low(grass(0)))
})

test('gravel gathers at open verges without repeating across junctions, reversed pages or split paths',()=>{
  const verge={id:'road',kind:'road',width:3.4,points:[[-19,0],[19,0]]}
  const branch={id:'walk',width:2,points:[[3,0],[3,15]]}
  const spec={...base,ground:{...base.ground,outcrops:0},forest:{spacing:3,density:0,maturity:.64},
    floor:{density:{rock:12}}}
  const s={...world,paths:[verge,branch]}
  const {nearest}=layoutFor(s)
  const make=(w,config=spec)=>grow(config,w,data,kit,[])
  const patch=(g,box=[-18,-18,18,18])=>g.detail(box).filter(p=>p.id.startsWith('verge/'))
  const sort=rows=>rows.sort((a,b)=>a.id.localeCompare(b.id))
  const g=make(s),all=sort(patch(g))
  assert(all.length>150)
  assert.equal(new Set(all.map(p=>p.id)).size,all.length)
  const margins=all.map(p=>nearest(p.x,p.z).edge)
  assert(margins.every(v=>v>=-.43&&v<1.89))
  assert(margins.some(v=>v<-.02)&&margins.some(v=>v>.42))
  assert.deepEqual(sort([...patch(g,[.137,-18,18,18]),...patch(g,[-18,-18,.137,18])]),all)
  const split={...verge,points:[[-19,0],[4,0],[19,0]]}
  assert.deepEqual(sort(patch(make({...world,paths:[branch,split]}))),all)
  assert.deepEqual(patch(make(s,{...spec,ground:{...spec.ground,sweep:0}})),[])
  assert.deepEqual(patch(make(s,{...spec,floor:{density:{rock:0}}})),[])
  const wear=(x,z)=>treadWear(nearest(x,z),0,0,0,0)
  assert(wear(0,.82).wear>wear(0,0).wear)
  assert.equal(wear(3,10).wear,1)
  assert.equal(wear(0,-8).verge,0)
})

test('a boulder group uses the game palette, honours held trunks and reserves the actual rock footprints',()=>{
  const stones={kind:'boulders',id:'narrows',center:[0,0],count:7,scale:1.55,radius:8,yaw:78}
  const parcel={kind:'parcel',id:'camp',center:[4,0],size:[3,8],yaw:18}
  const path={id:'ford',points:[[-4,-19],[-4,19]],width:1.5}
  const terrain={...world,paths:[path],features:[stones,parcel]}
  const forest={spacing:3,density:0,maturity:.64}
  const held={id:'fir/1/1',asset:'fir-0',action:'keep',x:0,z:0,scale:[1,1,1],yaw:1,range:1,tone:1}
  const spec={...base,ground:{...base.ground,outcrops:0},forest,decisions:[held]}
  const scatter=(w=terrain,config=spec)=>grow(config,w,data,kit,[])
  const a=scatter(),rocks=a.sites.filter(mineral)
  assert.equal(rocks.filter(p=>!p.id.includes('/talus/')).length,7)
  assert(rocks.length>7)
  assert(rocks.every(p=>p.asset==='rock-0'))
  assert.deepEqual(scatter({...terrain,features:[parcel,stones]}).sites,a.sites)
  const {blocker}=layoutFor(terrain)
  for(const p of formation(rocks,registry)){
    assert.equal(blocker(p),undefined)
    assert(Math.hypot(p.x,p.z)+p.radius<=stones.radius+.001)
    assert(Math.hypot(p.x,p.z)>p.radius+registry['fir-0'].radius)
  }
  assert(a.sites.some(p=>p.id===held.id&&p.x===0&&p.z===0))
  assert.throws(()=>scatter({...terrain,features:[{...stones,radius:1,scale:.91,count:55}]}),/fits .* of 55 boulders/)
  assert.throws(()=>scatter(terrain,{...spec,understory:{}}),/needs rock variants/)
})
