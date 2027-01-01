import test from 'node:test'
import assert from 'node:assert/strict'
import Ajv from 'ajv'
import {survey,sample} from './survey.mjs'
import {gradeLayout} from './layout.mjs'
import {planSettlement,inspectSettlement,verifySettlement} from './settlement.mjs'
import {blueprint} from './blueprint.mjs'
import {blueprintSchema} from './blueprint-schema.mjs'
import {checkIssues} from './problems.mjs'

const player={maxGrade:.85,radius:.24,wadingDepth:.34,stepHeight:.23}
const validate=new Ajv().compile(blueprintSchema)
const level=(x,z)=>12+x*.078+z*.035
function district(streets,height=level,options={}){
  const world={grid:{step:1,origin:[-64,-64],width:128,length:128},seed:334,
    river:{enabled:!!options.wet,course:[[-64,0],[64,0]],width:8,depth:.42,datum:options.wet?0:-100,fall:0},
    features:options.features,paths:options.paths,trail:{enabled:false,width:1,side:1,offset:200}}
  const h=Float32Array.from({length:129*129},(_,i)=>height(i%129-64,Math.floor(i/129)-64))
  const data=survey(world,{h}),spec={id:'town',settlement:{streets},decisions:options.decisions}
  const plan=planSettlement(world,data,spec,player)
  const source={h:gradeLayout(plan.world,data,plan.profiles)}
  const report=inspectSettlement(plan,survey(plan.world,source),player)
  const chart=blueprint({world:plan.world,spec:{...spec,settlementReport:report},source,views:[],study:{}},player)
  assert(validate(chart.summary),JSON.stringify(validate.errors))
  return {world:plan.world,source,report,chart:chart.summary}
}

const frontage={side:'right',frontage:11,depth:13,footprint:[6.4,5.6],setback:4.2,kit:['house','shop']}
const quay={id:'quay',width:6,points:[[-15,45],[-19,7],[-12,-37]],lots:frontage}
const lane={id:'lane',kind:'footpath',width:2.6,points:[[-34,10],[28,10]]}
test('curved frontages have stable entrances, no overlapping yards and one connected access graph',()=>{
  const back={id:'market',width:5,points:[[13,-37],[8,43]],lots:frontage}
  const a=district([quay,lane,back]),b=district([back,quay,lane])
  assert.deepEqual(a.report,b.report)
  const {lots,rejected,graph,issues}=a.report
  assert.deepEqual(issues,[])
  assert.equal(graph.components,1)
  assert.equal(Object.keys(graph.doors).length,lots.length)
  assert(lots.length>=7)
  assert(rejected.length>0)
  for(const p of lots){
    const yaw=p.yaw*Math.PI/180
    assert(Math.abs(p.entry[0]-p.center[0]+Math.sin(yaw)*2.8)<1e-8)
    assert(Math.abs(p.entry[1]-p.center[1]-Math.cos(yaw)*2.8)<1e-8)
    assert(p.access.maxError<.001&&!p.access.wet)
    assert(p.access.grade<player.maxGrade)
    assert.equal(p.access.width,1.2)
    const [x,y,z]=graph.nodes[graph.doors[p.address]]
    assert(Math.hypot(x-p.entry[0],y-p.elevation,z-p.entry[1])<.001)
    assert(graph.edges.some(e=>e.from===graph.doors[p.address]&&e.kind==='entry'))
    const separated=(u,v)=>u.some(([x,z],i)=>{
      const [a,b]=u[(i+1)%u.length]
      const side=([p,q])=>(p-x)*(b-z)-(q-z)*(a-x)
      const hi=Math.max(...u.map(side)),lo=Math.min(...u.map(side))
      return v.every(q=>side(q)>=hi-1e-6)||v.every(q=>side(q)<=lo+1e-6)
    })
    for(const q of lots)if(p!==q)assert(separated(p.polygon,q.polygon)||separated(q.polygon,p.polygon),p.id+' '+q.id)
  }
  assert(a.chart.pads.every(p=>p.maxError<.001))
  const held=lots[1]
  const c=district([quay,lane,back],level,{decisions:[{action:'keep',id:'tree',x:held.center[0],z:held.center[1]}]})
  assert(c.report.rejected.some(r=>r.reason==='reserved'&&r.address===held.address))
  assert(c.report.lots.every(q=>!lots.some(p=>p.id===q.id&&p.kit!==q.kit)))
})

test('a steep two-point road gains switchbacks and keeps all wheel traces legal',()=>{
  const climb={id:'climb',points:[[-30,0],[30,0]],speed:6.5}
  for(const pitch of [.15,.18,.21,.23,.26,.28]){
    const {report,chart}=district([climb],x=>x*pitch)
    const street=report.streets[0]
    assert(street.bends>0&&street.length>60)
    assert(street.maxGrade<=1/8,'measured '+street.maxGrade)
    assert(street.minCrest>=street.limits.crest)
    assert(street.minDip>=street.limits.dip)
    assert.deepEqual(report.issues,[])
    assert.deepEqual(chart.paths[0].issues,[])
    assert(Math.abs(street.centerline[0][1]+30*pitch)<1e-5)
    assert(Math.abs(street.centerline.at(-1)[1]-30*pitch)<1e-5)
  }
  assert.throws(()=>district([{...climb,switchbacks:false}],x=>x*.22),e=>e.diagnostic?.code==='STREET_GRADE')
})

test('a final wheel-track displacement is reported with a location and actionable grade diagnostic',()=>{
  const {world,source,report}=district([{id:'hill',points:[[-30,1],[30,1]]}])
  const data=survey(world,source)
  const ground=(x,z)=>sample(data,world,x,z)+(Math.abs(x-.5)<.2&&z>1.5?.24:0)
  const delivered=verifySettlement(report,world,ground,player,2)
  const [issue]=checkIssues({settlement:delivered})
  assert.equal(issue.code,'STREET_GRADE')
  assert(issue.at&&issue.limit===.125&&issue.actual>.4)
  assert(issue.suggestion)
})

const span={id:'span',kind:'footpath',points:[[-12,0],[12,0]],width:2,deck:{
  asset:'tread.glb',support:{asset:'pile.glb',inset:.2,spacing:2}}}
test('a bridge spans a wet channel without grading its bed, and a hill receives stair treads',()=>{
  const bed=x=>Math.abs(x)>8?.54:-1.3
  const a=district([span],bed,{wet:true})
  const [deck]=a.chart.walkways
  assert.equal(deck.flights,0)
  assert(deck.minClearance>.01&&deck.depth>1)
  assert(deck.entries.every(s=>s<=player.stepHeight))
  assert(Math.abs(a.source.h[64*129+64]-bed(0))<1e-5)
  assert(a.report.graph.edges.every(e=>e.kind==='deck'))
  const b=district([span],x=>x*.35)
  const [stairs]=b.chart.walkways
  assert.equal(stairs.flights,1)
  assert(stairs.maxStep>.08&&stairs.maxStep<=player.stepHeight)
  assert(stairs.grade<=.5&&stairs.minClearance>.01)
  assert.throws(()=>district([span],x=>x*.6),e=>e.diagnostic?.code==='STREET_LANDING')
})

test('invalid streets and lots reject malformed or ambiguous controls before publication',()=>{
  for(const street of [{...quay,maxGrade:.2},{...quay,width:1},{...quay,points:[[0,0],[0,0]]},
    {...quay,speed:-1},{...quay,unknown:3},{...span,kind:'road'},{...quay,lots:{depth:7,footprint:[2,6]}},
    {...quay,lots:[frontage,frontage]}]){
    assert.throws(()=>district([street]),e=>e.diagnostic?.code.startsWith('STREET_'))
  }
})
