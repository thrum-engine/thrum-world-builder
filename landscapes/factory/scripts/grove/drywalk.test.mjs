import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {json,tools} from './files.mjs'
import {auditDryWalk} from './drywalk.mjs'
import {drawDryWalk} from './drywalk-chart.mjs'
import {box} from './machines/site.mjs'

const player={radius:.26,stepHeight:.23,wadingDepth:.43}
const request=json(join(tools,'../../examples/flood/ferry-walk.json'))

// A compact section through Copper Reach. Preserve the observed toe and
// spawn heights and board counts, without shipping the whole game here.
function approach(raised){
  const level=1.55,start=raised?1.74:.955,foot=raised?1.74:.787
  const toe=foot+(raised?.105:.045),top=1.93
  const height=(x,z)=>z>=11?foot+(start-foot)*(z-11)/4:foot*Math.max(.2,(z-5)/6)
  const site={id:'reach',tide:'surge',bounds:[-20,-20,20,20],heights:{cell:.5},inside:(x,z,r)=>Math.max(Math.abs(x),Math.abs(z))+r<=20,
    height,stage:()=>level,depth:(x,z)=>level-height(x,z),
    solids:[box('ferry',14,-10,7.4,7.7),box('cargo',16.34,-6.85,.64,.54)]}
  const run=(z,length,half,count,level,rise)=>({x:14,z,u:0,v:-1,length,half,enter:0,leave:0,count,level,rise})
  const stage={
    anchors:{start:{at:[13.85,start,15]},'ferry-door0':{at:[14,top,-7.2],yaw:0}},
    decks:[
      {id:'viaduct',thickness:.0865,guard:{side:'right',inset:.18,radius:.124},
        levels:[toe,top,top],runs:[run(11,7,1.28,22,toe,(top-toe)/21),run(4,9,1.28,29,top,0)]},
      {id:'porch',thickness:.0865,landing:'door',levels:[top,top],runs:[run(-5,2.19,2.85,7,top,0)]}
    ],
    joins:[{deck:'porch',to:'ferry-door0'}],
    actors:[{id:'landward',at:[14.68,top,-3.9],posts:[[14.68,top,-3.9],[14.68,top,2.8]]}]
  }
  return {site,stage}
}

test('the original surge blocks access, a compact landing with a rising deck protects the whole player',async()=>{
  const base=approach(false),safe=approach(true)
  const before=auditDryWalk(base.site,base.stage,player,request)
  assert.equal(before.ok,false)
  assert(before.wetMetres>8&&before.wetMetres<9)
  assert(before.minimum.value<-.7)
  assert(before.issues.some(f=>f.code==='WADE_LIMIT'&&f.id==='viaduct'))
  const after=auditDryWalk(safe.site,safe.stage,player,request)
  assert(after.ok,JSON.stringify(after.issues))
  assert.equal(after.wetMetres,0)
  assert.equal(after.minimum.value.toFixed(3),'0.190')
  assert.equal(after.maxStep.value.toFixed(3),'0.105')
  assert.equal(after.spans[0].flights[0].grade.toFixed(4),'0.0121')
  assert.equal(after.underside.value.toFixed(4),'0.0185')
  assert.equal(after.nearest.find(a=>a.code==='ACTOR').distance.toFixed(2),'1.16')
  assert(after.samples>=after.metres*300)
  for(const row of [before,after]){
    const image=await drawDryWalk(row)
    const {width,height}=await sharp(image).metadata()
    assert(width>1000&&height>600)
  }
})

test('the player width, chosen patrol, adjacent rails, obstacles and anchor height can each block a dry trip',()=>{
  const {site,stage}=approach(true)
  const audit=(points=request.points)=>auditDryWalk(site,stage,player,{...request,points})
  const side=audit([[12.81,10],[12.81,-3]])
  assert(side.issues.some(i=>i.code==='SIDE_STEP'&&i.id==='viaduct'))
  const hazard=audit([[14.85,10],[14.85,-3]])
  assert(hazard.issues.some(i=>i.code==='RAIL'))
  assert(hazard.issues.some(i=>i.code==='ACTOR'))
  site.solids.push({id:'tree',x:13.6,z:13,radius:.2})
  assert(audit().issues.some(i=>i.code==='SOLID'&&i.id==='tree'))
  stage.anchors.start.at[1]+=1
  assert(audit().issues.some(i=>i.code==='ANCHOR_STEP'&&i.id==='start'))
  stage.decks[0].runs[0].level+=.5
  assert(audit().issues.some(i=>i.code==='STEP'))
})

test('an isolated hollow stays dry and route controls are validated',()=>{
  const {site,stage}=approach(true)
  site.height=()=>1.3
  site.depth=()=>0
  const route={...request,points:[[3,3],[7,3]]}
  const result=auditDryWalk(site,stage,player,route)
  assert(result.ok)
  assert.equal(result.minimum,null)
  for(const change of [{stage:'low'},{points:['unknown','start']},{points:[[10,10],[10,10]]},
    {points:[[12,3],[34,0]]},{avoid:{nobody:.45}},{extra:true},{freeboard:-3}]){
    assert.throws(()=>auditDryWalk(site,stage,player,{...route,...change}),e=>e.diagnostic?.code==='WALK_ROUTE')
  }
})
