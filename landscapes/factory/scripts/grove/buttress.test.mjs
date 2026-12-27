import test from 'node:test'
import assert from 'node:assert/strict'
import {roots} from './wood.mjs'
import {walkable} from './buttress.mjs'
import {topology} from './topology.mjs'
import {refined} from '../../viewers/grove/relief.js'
import {auditor,ridgeLoss} from './integration/root-clearance.mjs'
const player={radius:.24,stepHeight:.23}
const fir={x:22,z:17,id:'fir/5/3',radius:.33,asset:'fir-1',stemRadius:.383,player}
const nearly=(a,b)=>assert(Math.abs(a-b)<1e-8,JSON.stringify([a,b]))
test('bank shapes both root tiers, preserving their common sweep and contact',()=>{
  const h=(x,z)=>21.7+.23*x-.26*z+.047*Math.sin(6*x-z)
  const curves=[]
  for(const level of [0,1]){
    const generate=h=>roots({...fir,y:h(fir.x,fir.z)},h,level)
    const flat=generate(()=>0),bank=generate(h)
    const t=topology({...bank.model,parts:bank.model.parts().map(p=>p.buffers())})
    assert.equal(t.shading.opposing+t.uvZero+t.degenerate+t.inconsistentWind,0)
    assert(t.triangles<(level?2000:7100))
    assert.deepEqual(bank.trails,generate(h).trails)
    curves.push(bank.trails.map(line=>line.filter((_,i)=>level||i%2===0)))
    for(const [j,part] of bank.model.parts().entries()){
      const a=part.p,b=flat.model.parts()[j].p
      let low=Infinity,high=-Infinity,k=0
      for(let i=0;i<a.length;i+=3){
        const x=a[i],z=a[i+2]
        const y=a[i+1]+h(fir.x,fir.z)-h(fir.x+x,fir.z+z)
        // Allow extra cross sections at a ridge. Every original row
        // still needs to appear in order at its original relief.
        if(x===b[k]&&z===b[k+2]){
          nearly(y,b[k+1]);k+=3
        }
        low=Math.min(low,y);high=Math.max(high,y)
        if(Math.hypot(x,z)>=fir.stemRadius+player.radius)assert(y<player.stepHeight)
      }
      assert.equal(k,b.length)
      assert(low<0&&high>0)
    }
  }
  assert.deepEqual(curves[0],curves[1])
})
test('adapt raised roots to a different character without flattening the trunk flare',()=>{
  const tiny={radius:.08,stepHeight:.061}
  for(const how of [player,tiny]){
    for(const h of [-.095,.015,.69]){
      nearly(walkable({x:.11,z:.13},h,how,.36),h)
      const y=walkable({x:1.04,z:.77},h,how,.36)
      assert(y<how.stepHeight)
      if(h<.02)nearly(y,h)
    }
  }
})
test('detect bridging a hollow even when all root vertices are on the floor',()=>{
  const nav={step:1,size:[3,3],origin:[0,0],bounds:[0,0,2,2],player,solids:[]}
  const {scan,tally}=auditor(nav,[0,0,0,0,-.5,0,0,0,0])
  scan([0,0,0, 0,0,2, 2,0,0],[0,1,2])
  nearly(tally.maxM,.5)
  assert.equal(tally.exceeded,1)
})
test('bound measured relief where an edge leaves the collision cylinder',()=>{
  const nav={step:1,size:[2,2],origin:[0,0],bounds:[0,0,1,1],player,solids:[[0,0,0,0,.26]]}
  const {scan,tally}=auditor(nav,[0,0,0,0])
  scan([0,.66,0, 1,0,0, 0,0,1],[0,1,2])
  nearly(tally.maxM,.33)
  assert.equal(tally.exceeded,1)
})

test('fungal roots stay joined to their stem and leave their ends under the bed on either slope',()=>{
  const stem={...fir,asset:'parasol-7',id:'parasol/7/0',radius:.51,stemRadius:.592}
  for(const tilt of [-.51,.51]){
    const h=(x,z)=>tilt*(x-stem.x)+.05*Math.sin(6*(z-stem.z))
    for(const level of [0,1]){
      const {model,trails}=roots({...stem,y:0},h,level)
      assert.equal(model.tags.growth,'collector holdfast')
      assert(trails.length>=6)
      const y=([x,u,z])=>u-h(x+stem.x,z+stem.z)
      for(const line of trails){
        assert(Math.hypot(line[0][0],line[0][2])<stem.stemRadius)
        assert(y(line[0])>0)
        assert(y(line.at(-1))<0)
      }
      const t=topology({...model,parts:model.parts().map(p=>p.buffers())})
      assert.equal(t.shading.opposing+t.uvZero+t.degenerate+t.inconsistentWind,0)
      const p=model.parts()[0].p
      for(let i=0;i<p.length;i+=3)if(Math.hypot(p[i],p[i+2])>=stem.stemRadius+player.radius)
        assert(y([p[i],p[i+1],p[i+2]])<player.stepHeight)
    }
  }
})

test('the light root mesh adapts to a broken bank without changing its branch anchors',()=>{
  const p={...fir,asset:'parasol-7',id:'parasol/3/2',radius:.57,stemRadius:.661,x:0,z:0,y:0}
  const grade=(x,z)=>.72*x-.16*z
  const channel=(x,z)=>grade(x,z)-.193*Math.exp(-((x+1.714)**2)/.009)
  const flat=roots(p,grade,1),bank=roots(p,channel,1)
  const axes=r=>r.trails.map(t=>t.map(([x,,z])=>[x,z]))
  assert.deepEqual(axes(flat),axes(bank))
  const count=r=>r.model.parts().reduce((s,p)=>s+p.i.length/3,0)
  assert(count(bank)>count(flat))
  assert(count(bank)<count(flat)*1.3)
})
test('a low crest crossing an off-centre ridge is still continuous in the delivered triangles',()=>{
  const step=.25,nx=25,nz=25,origin=[-3,-3]
  const nav={step,nx,nz,origin,size:[nx,nz],bounds:[-3,-3,3,3]}
  const shape=Float32Array.from({length:nx*nz},(_,k)=>{
    const x=k%nx-12,z=Math.floor(k/nx)-12
    return .081*x-.14*z+.118*Math.sin(1.7*x-.86*z)
  })
  const raw=refined(()=>0,nav,shape)
  const p={asset:'parasol-4',id:'parasol/5/-77',x:.093,y:0,z:-.013,radius:.22,player}
  const {model}=roots({...p,floor:nav},raw,1)
  const checker=ridgeLoss(nav,shape)
  let triangles=0
  for(const s of model.parts()){
    const offsets=[p.x,p.y,p.z]
    checker.check(Float32Array.from(s.p,(m,k)=>m+offsets[k%3]),s.i,'test')
    triangles+=s.i.length/3
  }
  assert(checker.report.edges>550)
  assert.equal(checker.report.under,0)
  assert(checker.report.buried>320)
  assert.equal(checker.report.over,0)
  assert(triangles<2050)
})
test('measure interior loss against all three grid directions, without double counting a shared edge',()=>{
  const nav={step:1,size:[2,2],origin:[-1,2],bounds:[-1,2,0,3]}
  const {check,report}=ridgeLoss(nav,[.05,0,0,.05])
  check([-1,.01,3, 0,.01,2, -1,-.1,2, 0,-.1,3],[0,1,2, 1,0,3],'branch')
  assert.equal(report.under,1)
  assert.equal(report.edges,1)
  nearly(report.deepest,.04)
  assert.deepEqual(report.at.point,[-.5,.01,2.5])
  const hollow=ridgeLoss(nav,[-.05,0,0,-.05])
  hollow.check([-1,-.01,3, 0,-.01,2, -1,.1,2],[0,1,2],'skirt')
  assert.equal(hollow.report.over,1)
  nearly(hollow.report.highest,.04)
})

test('transverse ridges preserve exposed and buried edges within the player step',()=>{
  const step=.25,nx=47,nz=47,origin=[-5.75,-5.75]
  const nav={step,nx,nz,origin,size:[nx,nz],bounds:[-5.75,-5.75,5.75,5.75],player}
  for(const height of [.39,1]){
    let faces=0
    for(let n=0;n<11;n++){
      const shape=Float32Array.from({length:nx*nz},(_,k)=>{
        const x=k%nx-23,z=Math.floor(k/nx)-23
        return .081*x-.14*z+height*Math.sin(1.7*x-.86*z+n)*Math.cos(.7*z+.3*x-n)
      })
      const grade=refined(()=>0,nav,shape)
      const p={...fir,id:'fir/5/'+n,x:.093,y:0,z:-.013,radius:.35,floor:nav}
      nav.solids=[[p.x,p.z,p.x,p.z,p.stemRadius]]
      const {model}=roots(p,grade,1)
      const rim=ridgeLoss(nav,shape),steps=auditor(nav,shape)
      for(const s of model.parts()){
        const offsets=[p.x,p.y,p.z]
        const vertices=Float32Array.from(s.p,(m,k)=>m+offsets[k%3])
        rim.check(vertices,s.i,p.id)
        steps.scan(vertices,s.i,p.id)
        faces+=s.i.length/3
      }
      assert.equal(rim.report.under+rim.report.over,0)
      assert(steps.tally.tested>0)
      assert.equal(steps.tally.exceeded,0)
    }
    assert(faces<(height===1?50000:22000))
  }
})


test('ribs, forks and moss dive before a thin ledge and stay buried in both meshes',()=>{
  for(const [asset,id] of [['fir-3','fir/1/-18'],['parasol-5','parasol/4/3']]){
    const h=(x,z)=>.16*(x-fir.x)-.24*(z-fir.z)
    const dist=(x,z)=>Math.hypot(x-fir.x,z-fir.z)
    const slab=(x,z)=>dist(x,z)>=.843&&dist(x,z)<.957
    const stem={...fir,asset,id,y:h(fir.x,fir.z)}
    const profiles=[]
    for(const level of [0,1]){
      const full=roots(stem,h,level)
      const cut=roots({...stem,hard:slab},h,level)
      const pass=roots({...stem,hard:()=>false},h,level)
      assert.equal(pass.stops,0)
      assert.deepEqual(full.trails,pass.trails)
      profiles.push(cut.trails.map(line=>line.filter((_,k)=>level||k%2===0)))
      assert(cut.stops>=cut.trails.length)
      for(const line of cut.trails){
        const y=([x,u,z])=>u-h(fir.x+x,fir.z+z)
        assert(y(line[0])>0)
        for(const v of line)if(Math.hypot(v[0],v[2])>.843)assert(y(v)<0)
      }
      let trunk=0,outside=0
      for(const part of cut.model.parts()){
        const p=part.p
        for(let k=0;k<p.length;k+=3){
          const x=p[k]+stem.x,z=p[k+2]+stem.z
          if(p[k+1]<=h(x,z))continue
          if(dist(x,z)>=.843)outside++
          else trunk++
        }
      }
      assert.equal(outside,0)
      assert(trunk>20)
      const t=topology({...cut.model,parts:cut.model.parts().map(p=>p.buffers())})
      assert.equal(t.shading.opposing+t.uvZero+t.degenerate+t.inconsistentWind,0)
      assert(t.triangles<full.model.parts().reduce((n,s)=>n+s.i.length/3,0))
    }
    assert.deepEqual(...profiles)
  }
})
test('rock against the shoulder is detected even if the spine never touches it',()=>{
  const stem={...fir,y:0,id:'fir/-3/2'}
  const full=roots(stem,()=>0,0)
  const line=full.trails[0]
  const [a,,b]=line[9],d=Math.hypot(a,b)
  const u=a-.111*b/d,v=b+.111*a/d
  assert(line.every(([x,,z])=>Math.hypot(x-u,z-v)>.045))
  const hard=(x,z)=>Math.hypot(x-fir.x-u,z-fir.z-v)<.043
  const result=roots({...stem,hard},()=>0,0)
  assert(result.trails[0][9][1]<0&&line[9][1]>0)
  assert.deepEqual(result.trails[2],full.trails[2])
})

