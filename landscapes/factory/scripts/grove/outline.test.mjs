import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {project,compare,fragmentation,inspectProfiles,revisions,intervals} from './outline.mjs'
import {makeFamily} from './family.mjs'

test('compare fixed silhouettes with the material alpha test, including repeated uv and edge-on planes',()=>{
  const geometry=[{attributes:{POSITION:[-1,-1,0,1,-1,0,1,1,0,-1,1,0],TEXCOORD_0:[1,0,2,0,2,1,1,1]},
    indices:[0,1,2,0,2,3],material:'leaf'}]
  const images=new Map([['leaf',{data:Uint8Array.of(127,128),info:{width:2,height:1}}]])
  const frame={center:[0,0,0],span:2}
  const a=project(geometry,new Map(),frame,[0,0]),b=project(geometry,images,frame,[0,0]),c=project(geometry,images,frame,[0,90])
  assert.deepEqual(compare(a,a),{iou:1,area:1})
  assert.deepEqual(compare(a,b),{iou:.5,area:.5})
  assert.deepEqual(compare(a,c),{iou:0,area:0})
  assert.deepEqual(compare(c,c),{iou:null,area:null})
})
test('fir crowns retain area above a slope and a leaning snag cannot fork in the last tier',async()=>{
  const folder=mkdtempSync(join(tmpdir(),'grove-outline-'))
  try{
    const {kit}=await makeFamily(folder,{kind:'fir',variants:['bank','sapling','snag']})
    const {assets}=await inspectProfiles(kit,Object.keys(kit.registry))
    assert.equal(Object.keys(assets).length,3)
    const check=await revisions(kit.dir,kit.dir,'fir-6')
    assert.deepEqual(Object.keys(check.assets),['fir-6'])
    assert(check.assets['fir-6'].every(r=>r.was.triangles===r.is.triangles&&r.iou.min===1&&r.area.max===1))
    const snag=kit.registry['fir-6'].levels.at(-1)
    assert.deepEqual(snag.parts.map(p=>p.material),['bark'])
    assert(snag.triangles<95)
    for(const entry of Object.values(assets)){
      assert(entry[0].iou.min>.69)
      assert(entry.at(-1).views.find(v=>v.angle[1]>=80).area>.65)
      assert(entry.at(-1).transition.min>.43)
    }
  }finally{rmSync(folder,{recursive:true,force:true})}
})

test('a fine stem can connect existing ink without inflating area or crossing a missing sample',()=>{
  const field=new Uint16Array(12*12)
  for(const x of [1,2,9,10])for(const y of [5,6])field[y*12+x]=16
  for(let x=3;x<9;x++)field[5*12+x]=1
  const a=fragmentation(field),b=fragmentation(field,4,{traceThin:true})
  assert.equal(a.detached,.5)
  assert.equal(b.detached,0)
  assert.equal(a.pixels,b.pixels)
  field[5*12+6]=0
  assert.deepEqual(fragmentation(field,4,{traceThin:true}),a)
})

test('backlit islands ignore speckle, count diagonal stems and never wrap across rows',()=>{
  const data=new Uint16Array(8*8)
  for(const i of [6,7,14,15,8,9,16,17,62])data[i]=16
  assert.deepEqual(fragmentation(data),{islands:1,detached:.44444,secondary:4,speckle:1,pixels:9})
  data[10]=3
  for(const i of [19,28,21])data[i]=4
  assert.equal(fragmentation(data).islands,1)
  data[10]=4
  assert.equal(fragmentation(data).islands,0)
  assert.equal(fragmentation(new Uint16Array(4)).detached,null)
})
test('salal keeps the branches under its leaf clusters at walking distance',async()=>{
  const folder=mkdtempSync(join(tmpdir(),'grove-salal-'))
  try{
    const {kit}=await makeFamily(folder,{kind:'salal'})
    const {assets,connectivity}=await inspectProfiles(kit,Object.keys(kit.registry))
    assert.equal(Object.keys(assets).length,3)
    for(const [id,levels] of Object.entries(connectivity)){
      assert.equal(levels.length,4)
      for(const [i,tier] of levels.entries()){
        assert(tier.worst.detached!==null&&tier.worst.detached<[.075,.04,.03,.03][i],
          [id,i,JSON.stringify(tier.worst)].join(' '))
        if(i)assert(assets[id][i-1].transition.mean>[.89,.8,.58][i-1])
      }
    }
  }finally{rmSync(folder,{recursive:true,force:true})}
})

test('salal daughter shoots emerge from a joint on an older stem and continue upward',async()=>{
  const {salalWood}=await import('./verge.mjs')
  const {walkPath}=await import('./math.mjs')
  for(const [variant,h,n] of [[0,.93,8],[1,.48,7],[2,1.36,10]]){
    const stems=salalWood(variant,h,n)
    const kids=stems.filter(s=>s.spur)
    assert(kids.length>=3&&kids.length<n)
    for(const shoot of stems){
      if(!shoot.spur)assert(shoot.path[0].y<0)
      else{
        const parent=stems[shoot.parent]
        assert(!parent.spur)
        assert(shoot.path[0].equals(walkPath(parent.path,shoot.birth)))
        assert.equal(shoot.phase,parent.phase)
      }
      assert(shoot.path.at(-1).y>shoot.path[0].y+.2*h)
    }
  }
})

test('revision checks the same reach if a new tier was inserted or the end changed',()=>{
  assert.deepEqual(intervals([5,12,23],[5,7,12,20]),[
    {from:0,to:5,before:0,after:0},{from:5,to:7,before:1,after:1},
    {from:7,to:12,before:1,after:2},{from:12,to:20,before:2,after:3},{from:20,to:23,before:2,after:-1}])
  assert.deepEqual(intervals([],[6]),[{from:0,to:6,before:-1,after:0}])
})

test('minimum two-triangle footprint encloses asymmetric tips including a sprig at the atlas edge',async()=>{
  const {taper,footprint}=await import('./shoot.mjs')
  const rows=[[.02,0,.7],[.3,.19,.85],[.67,.24,.71],[1,.38,.77]]
  const fit=taper(rows,.53)
  // A contact at t=.02 and x=0 constrains the entire left edge.
  // On the right, the supporting line goes through (.3,.85) and (1,.77).
  assert(Math.abs(footprint(fit)-(.85+(.77-.85)*.2/.7))<1e-6)
  for(const [t,l,r] of rows){
    const sample=j=>(1-t)*fit[0][j]+t*fit[1][j]
    assert(sample(1)<=l+1e-6&&sample(2)>=r-1e-6)
  }
  assert.deepEqual(taper([[0,0,1],[1,0,1]],.5),[[0,0,1],[1,0,1]])
})

test('adaptive rock tiers conserve the painted chart and support while holding their silhouette',async()=>{
  const {stone,stoneLayout,stoneSupport}=await import('./stone.mjs')
  const {stoneTiers}=await import('./stone-tier.mjs')
  const {supportVertices}=await import('./stone-hull.mjs')
  const {textureStretch,topology}=await import('./topology.mjs')
  const ids=Array.from({length:10},(_,i)=>i),{tiles}=stoneLayout(ids)
  const frame={center:[0,0,0],span:2.86}
  for(const id of ids){
    const high=stone(id,0,undefined,tiles[id])
    const levels=stoneTiers(high),parts=levels.map(model=>model.parts()[0])
    const directions=stoneSupport(id),positions=parts.map(p=>p.p)
    const master=[positions[0],...(directions.length?[directions]:[])]
    assert.deepEqual(supportVertices([...master,...positions.slice(1)]),supportVertices(master))
    const sample=(p,i)=>[...p.p.slice(3*i,3*i+3),...p.uv.slice(i*2,i*2+2)].join()
    const source=new Set(Array.from({length:parts[0].count},(_,i)=>sample(parts[0],i)))
    const [main,...tiers]=parts.map(p=>p.buffers())
    for(const [j,m] of tiers.entries()){
      const p=parts[j+1]
      for(let k=0;k<p.count;k++)assert(source.has(sample(p,k)))
      const info=topology({name:levels[j+1].name,tags:levels[j+1].tags,parts:[m]})
      assert.equal(info.shading.opposing,0)
      assert(textureStretch(m).peak<8)
      if(id>=6)assert(info.triangles<=(j?145:640))
      for(const angle of [[0,0],[90,0],[45,0],[135,0],[19,-27],[112,-34],[67,29],[156,48],[73,82]]){
        const shot=model=>project([model],new Map(),frame,angle,80,3)
        const {iou}=compare(shot(main),shot(m))
        const min=id>=6?(j?.93:.968):(j?.82:.95)
        assert(iou>=min,levels[j+1].name+' at '+angle+' overlap '+iou)
      }
    }
  }
})


import {normalField,inspectNormals,normalTotals} from './normal-field.mjs'

test('identical coverage can conceal an abrupt normal change, including through a mask',()=>{
  const square=(z,n,material='blade')=>({material,
    attributes:{POSITION:[-1,-1,z,1,-1,z,1,1,z,-1,1,z],NORMAL:Array(4).fill(n).flat(),
      TEXCOORD_0:[0,0,1,0,1,1,0,1]},indices:[0,1,2,0,2,3]})
  const front=square(0,[0,0,1]),bent=square(.2,[.8,0,.6]),inverted=square(.3,[0,0,-1],'thin')
  const images=new Map([['thin',{info:{width:2,height:1},data:[0,255]}]])
  const frame={center:[0,0,0],span:2}
  const a=normalField(),b=normalField()
  const draw=(m,field,angle=0)=>project(m,images,frame,[angle,0],16,2,undefined,field)
  const l=draw([front],a),r=draw([inverted,front],b)
  assert.deepEqual(l,r)
  assert.deepEqual(inspectNormals(b,a),{visible:256,reversed:128,common:256,rotated:128})
  assert.deepEqual(draw([front,bent],b),l)
  const normals=inspectNormals(b,a)
  assert.deepEqual(normals,{visible:256,reversed:0,common:256,rotated:256})
  assert.equal(normalTotals([{angle:[0,0],normals}]).jump,1)
  // Reusing a prior buffer cannot affect depth. A two-sided card
  // viewed from its reverse still shades on the visible side.
  draw([front],b,180)
  assert.deepEqual(inspectNormals(b),{visible:256,reversed:0,common:0,rotated:0})
  assert.equal(normalTotals([]),null)
})

