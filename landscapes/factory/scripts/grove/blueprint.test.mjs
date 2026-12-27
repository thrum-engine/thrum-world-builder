import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {tmpdir} from 'node:os'
import {join,dirname} from 'node:path'
import {mkdtempSync,rmSync,readdirSync,readFileSync,writeFileSync,existsSync} from 'node:fs'
import Ajv from 'ajv'
import sharp from 'sharp'
import {init} from './project.mjs'
import {gamePlan} from './game.mjs'
import {landscape} from './build.mjs'
import {blueprint,publishBlueprint,detailBounds} from './blueprint.mjs'
import {json,save,tools,fileHash} from './files.mjs'
import {blueprintSchema} from './blueprint-schema.mjs'
import {relief,chartProfile,detailFrame} from './blueprint-draw.mjs'
import {addCrossing} from './integration/crossing.mjs'

const validate=new Ajv().compile(blueprintSchema)
test('zone labels can move along the planted strip while pads stay fixed and leaders do not cross',()=>{
  const point=[-3,1],axis=[[-8,8],point,[6,-9]]
  const marks=[{name:'pad',point},{name:'zone',point,axis},
    ...[[-30,2],[-38,3],[2,5],[4,2],[8,1],[9,0]].map((p,i)=>({point:p,name:'p'+i}))]
  const f=detailFrame([-50,-44,50,44],marks)
  const [pad,zone]=f.visible
  assert.equal(pad.x,f.X(point[0]))
  assert.equal(pad.y,f.Y(point[1]))
  assert(Math.hypot(pad.x-zone.x,pad.y-zone.y)>=24)
  assert.equal(f.margin.length,marks.length)
  for(const a of f.margin)for(const b of f.margin){
    if(a.right!==b.right||a.row>=b.row)continue
    const edge=f.left+(a.right?f.w:0)
    const cost=(p,q)=>Math.hypot(edge-p.x,p.y-q.row)
    assert(cost(a,a)+cost(b,b)<=cost(a,b)+cost(b,a)+1e-8)
  }
})

test('detail keys keep every in-frame name clear of a crowded route and respect panel edges',()=>{
  const bounds=[-58,-75,62,33]
  const marks=Array.from({length:22},(_,i)=>({name:'site-'+i,point:[i-11,i%2?32:33]}))
  const f=detailFrame(bounds,[...marks,{point:[-59,0],name:'outside'}])
  assert.equal(f.w,492)
  assert.equal(f.margin.length,22)
  assert.deepEqual(f.visible.map(p=>p.name),marks.map(p=>p.name))
  for(const side of [true,false]){
    let prev=-Infinity
    for(const p of f.margin.filter(m=>m.right===side)){
      assert(p.row>=f.top+15&&p.row<=f.top+f.h-19)
      assert(p.row-prev>=36)
      prev=p.row
    }
  }
  assert.equal(detailFrame([-100,-75,100,33],marks).w,740)
  assert.equal(detailFrame(bounds,[...marks,...marks]).margin.length,0)
  assert.deepEqual(detailFrame(bounds,[]).visible,[])
})

test('detail includes a distant camp and the whole basin, preserves manual bounds and ignores the sky camera',()=>{
  const frames=[{x:10,z:52,height:1.6},{x:140,z:0,height:81}]
  const layout={paths:[{points:[[11,48],[-4,-59],[42,-112]],width:3}],
    features:[{kind:'pond',center:[-38,-88],size:[88,39],yaw:33},
      {kind:'pad',center:[52,-116],size:[4,6]},{kind:'sightline',points:[[0,-3],[141,0]],width:6}]}
  const before=structuredClone([frames,layout]),ext=[-160,-256,160,64]
  const [x,z,r,b]=detailBounds(ext,frames,layout)
  assert(x<=-82&&z<=-132&&r>=56&&r<140&&b>=52&&b<=64)
  assert.deepEqual(detailBounds(ext,frames,layout,[2,0,6,6]),[2,0,6,6])
  assert.deepEqual([frames,layout],before)
  assert.throws(()=>detailBounds(ext,frames,layout,[1,0,8,66]),/bounds/)
})
test('a dangerous spur takes precedence over the longest open path and the through trail',()=>{
  const make=(length,kind='footpath',issues=[])=>({summary:{length,kind,issues}})
  const narrow=make(9),trail=make(420,'trail'),wash=make(89),warnings=make(16,'road',[{code:'grade'}])
  assert.equal(chartProfile([narrow,trail,wash]),wash)
  assert.equal(chartProfile([narrow,trail,wash,warnings]),warnings)
  assert.equal(chartProfile([trail]),trail)
  assert.equal(chartProfile([]),undefined)
})
function fresh(t){
  const root=mkdtempSync(join(tmpdir(),'blueprint-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  init(root,'preview','both')
  return root
}

test('a generated world reports channel volume separately from path and pad grading',t=>{
  const root=mkdtempSync(join(tmpdir(),'blueprint-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  init(root,'preview','canyon')
  const plan=gamePlan(root,'canyon')[0],spec=json(plan.file)
  spec.strata.incision={depth:7.3,span:21}
  save(plan.file,spec)
  const land=landscape(plan.file,plan)
  const {summary:s}=blueprint(land,plan.profile.player)
  assert(validate(s),JSON.stringify(validate.errors))
  assert.deepEqual(s.incision,land.spec.geology.incision)
  assert.equal(s.incision.depth,7.3)
  assert(s.incision.peak>3&&s.incision.peak<=7.3&&s.incision.removedM3>5000)
  assert(s.earthwork.areaM2>0&&s.earthwork.cutM3<s.incision.removedM3)
  assert(s.paths.every(p=>!p.issues.length)&&s.pads[0].maxError<=.001)
  assert(!validate({...s,incision:{...s.incision,removedM3:-1}}))
})

test('blueprint all works before a build, preserves choices and publishes schema-valid chart pairs',async t=>{
  const root=fresh(t),out=join(root,'build/grove')
  const choices=join(root,'world/grove/river-bend.choices.json'),prior=fileHash(choices)
  const rows=execFileSync(process.execPath,[join(tools,'cli.mjs'),'--game',root,'blueprint','all'],{encoding:'utf8'})
    .trim().split('\n').map(s=>JSON.parse(s))
  assert.deepEqual(rows.map(r=>r.id),['river-bend','cinder'])
  assert(!existsSync(join(out,'products')))
  assert.equal(fileHash(choices),prior)
  for(const [i,row] of rows.entries()){
    const s=json(row.summary)
    assert.deepEqual(json(row.schema),blueprintSchema)
    assert(validate(s),JSON.stringify(validate.errors))
    assert(!validate({...s,heights:undefined}))
    assert.equal(s.heights,[
      '069cd3d2192effe4a76fc7d0142a2981d949e110f8eea76266d80e7e72028910',
      '86d70be209bd38f8361f9ea9c4cacd34e80b42360267127823b6b30860bf2919'
    ][i])
    assert.equal(s.paths.length,1)
    assert.deepEqual(s.paths[0].issues,[])
    assert(s.sightlines.some(v=>v.hit==='ground'||v.hit==='water'))
    const {width,height}=await sharp(row.map).metadata()
    assert.deepEqual([width,height],[1560,1110])
  }
  assert.equal(json(rows[0].summary).choices[0].id,'fir/-6/-8')
})

test('dry imported survey renders on a negative grid, with stable relief and no invented river',async t=>{
  const root=fresh(t),plan=gamePlan(root,'cinder')[0]
  const spec=json(plan.file),dir=dirname(plan.file)
  delete spec.strata;delete spec.shoals
  spec.surface={file:'ground.f32',detail:true}
  spec.marks=[]
  save(plan.file,spec)
  const path=join(dir,spec.terrain)
  const recipe={seed:52,grid:{origin:[-8,-8],width:16,length:16,step:1},trail:false,
    paths:[{id:'fork',width:2,points:[[-6,-3],[0,-3],[3,3]]}],
    features:[{kind:'pad',id:'shelf',center:[3,3],size:[4,3],yaw:10}],
    views:[{name:'Up & <away>',x:0,z:0,height:1.6,yaw:90,pitch:0}]}
  save(path,recipe)
  const source=join(dir,spec.surface.file)
  writeFileSync(source,Buffer.from(Float32Array.from({length:17**2},(_,i)=>
    Math.abs(i%17-8)*.25+Math.floor(i/17)*.125).buffer))
  const original=fileHash(source)
  const land=landscape(plan.file,plan)
  const chart=blueprint(land,plan.profile.player)
  const decisions=[{action:'keep',id:'fir/1/1',x:-2,z:-3},{action:'omit',id:'fir/0/1'}]
  const draft={...land,spec:{...land.spec,decisions,anchors:[['post','rock-1',3,3]]},
    world:{...land.world,features:[...land.world.features,{id:'talus',kind:'boulders',center:[-5,4],radius:3,count:4,scale:.7}]},
    study:{logs:[{id:'timber',start:[-5,-7],end:[-5,0],radius:.25}]}}
  const held=blueprint(draft,plan.profile.player).summary
  assert(validate(held),JSON.stringify(validate.errors))
  assert.deepEqual(held.conflicts.map(c=>[c.id,c.feature]),[['fir/1/1','fork'],['post','shelf'],['timber','fork']])
  assert.equal(held.heights,chart.summary.heights)
  assert.deepEqual(held.choices.map(c=>c.action),['keep','omit'])
  assert.deepEqual(chart.summary.conflicts,[])
  assert.equal(fileHash(source),original)
  assert(validate(chart.summary),JSON.stringify(validate.errors))
  assert(!chart.summary.water.enabled)
  assert.equal(chart.summary.water.submergedSampleFraction,0)
  assert.equal(chart.summary.paths[0].id,'fork')
  assert.equal(chart.summary.pads[0].areaM2,12)
  assert(chart.summary.pads[0].samples>16&&chart.summary.pads[0].maxError<1e-6)
  assert.throws(()=>blueprint(land,plan.profile.player,[-10,-10,5,5]),/bounds/)
  // Compare decoded RGB, excluding system fonts and platform PNG encoding.
  const pixels=relief(chart,{w:96,h:96,bounds:chart.summary.bounds,scale:6},1)
  const golden=await sharp(join(tools,'fixtures/blueprint-relief.png')).raw().toBuffer()
  assert(pixels.equals(golden),'Graded terrain relief differs from the reference PNG')
  const publish=()=>publishBlueprint(join(root,'out'),land,plan.profile.player,[-7,-6,5,6])
  const first=await publish(),bytes=readFileSync(first.map)
  assert.deepEqual(await publish(),first)
  assert.equal(readdirSync(join(root,'out/blueprints')).length,1)
  assert(bytes.equals(readFileSync(first.map)))
  writeFileSync(first.map,'corrupt')
  await assert.rejects(publish,/Changed product/)
  spec.surface.detail=false;save(plan.file,spec)
  assert.throws(()=>landscape(plan.file,plan),/surface.detail/)
})

test('blueprints protect choices at rails, clear gates and remove attached lines with wild paths',t=>{
  const root=fresh(t),plan=gamePlan(root,'river-bend')[0],file=join(dirname(plan.file),'world.json')
  const world=json(file)
  world.trail=false
  world.paths=[{id:'east',points:[[28,-10],[40,-10]],width:2}]
  const post={kind:'line',asset:'../props/post.glb',spacing:2,radius:.2}
  const fence={...post,id:'fence',path:'east',offset:2,rail:{asset:'../props/rail.glb',heights:[.95]}}
  world.features=[fence,{...post,id:'signs',points:[[32,-2],[42,-2]],spacing:5}]
  const chart=(wild=false)=>{
    save(file,world)
    const land=landscape(plan.file,{...plan,wild})
    land.spec.decisions=[{action:'keep',id:'held',x:33,z:-8}]
    const {summary}=blueprint(land,plan.profile.player)
    assert(validate(summary),JSON.stringify(validate.errors))
    return summary
  }
  const first=chart()
  assert(first.conflicts.some(c=>c.id==='held'&&c.feature==='fence'))
  assert.equal(first.lines[0].spans.length,6)
  fence.gaps=[[4,6]]
  const revised=chart()
  assert.equal(revised.heights,first.heights)
  assert.deepEqual(revised.conflicts,[])
  delete fence.rail
  fence.wall={asset:['../props/panel.glb','../props/narrow.glb'],height:.3,step:.24,maxCourseChange:1}
  const wall=chart()
  assert.deepEqual(wall.lines,revised.lines)
  assert.equal(wall.features[0].wall.step,.24)
  assert.deepEqual(chart(true).lines.map(q=>q.id),['signs'])
  assert.equal(json(file).features.length,2)
})

test('the blueprint draws a stepped foundation and reports its measured area before a GLB exists',async t=>{
  const root=fresh(t),plan=gamePlan(root,'cinder')[0],file=join(dirname(plan.file),'cinder-terrain.json')
  const w=json(file)
  w.features=[{id:'refuge',kind:'embed',asset:'../props/shelter.glb',center:[27.28,-27.5],size:[5.4,4],
    yaw:-5,feather:4,entry:{side:'-z',width:1.6,depth:2.85},terraces:{side:'-x',width:1.5,rise:-1.27}}]
  save(file,w)
  const report=await publishBlueprint(join(root,'build'),landscape(plan.file,plan),plan.profile.player,[15,-35,35,-15])
  const s=json(report.summary)
  assert(validate(s),JSON.stringify(validate.errors))
  assert.equal(s.terraces[0].tiers[0].areaM2,3)
  assert.equal(s.terraces[0].id,'refuge')
  assert.equal((await sharp(report.map).metadata()).format,'png')
  s.features[0].terraces.rise=0
  assert(!validate(s))
})

test('a bank edit reports a submerged held tree and measured channel depths before planting',t=>{
  const root=fresh(t),plan=gamePlan(root,'river-bend')[0],file=join(dirname(plan.file),'world.json')
  const w=json(file)
  w.features=[
    {kind:'pond',id:'pool',center:[-25,-36],size:[8,5],yaw:28,depth:1},
    {kind:'stream',id:'braid',points:[[-2,-34],[-17,-28],[-20,-21],[-6,-12]],width:4.7,depth:.74}
  ]
  save(file,w)
  const {summary:s}=blueprint(landscape(plan.file,plan),plan.profile.player)
  assert(validate(s),JSON.stringify(validate.errors))
  assert.equal(s.water.profiles.length,2)
  assert(s.water.profiles.every(p=>p.wet&&p.minDepth>.5))
  assert.equal(s.choices[0].action,'keep')
  assert.deepEqual(s.conflicts.map(c=>[c.feature,c.id]),[['pool','fir/-6/-8']])
})

test('a deck survey measures the water under the route and shows the steps without reading the GLBs',async t=>{
  const root=fresh(t),plan=gamePlan(root,'cinder')[0]
  const file=join(dirname(plan.file),'cinder-terrain.json')
  const w=json(file)
  w.paths=[]
  w.features=[{kind:'stream',id:'braid',points:[[-2,-34],[-10,-31],[-17,-28],[-20,-21],[-16,-16],[-6,-12]],
    width:4.7,depth:.74,feather:3.5}]
  addCrossing(w,true,undefined,.008)
  save(file,w)
  const land=landscape(plan.file,plan)
  const {summary:s,profiles}=blueprint(land,plan.profile.player)
  assert(validate(s),JSON.stringify(validate.errors))
  const [q]=s.walkways
  assert.equal(q.boards,35)
  assert.equal(q.joints,18)
  assert.equal(q.boardGap,.008)
  assert.equal(q.guardPosts,14)
  assert.equal(q.rails,24)
  assert.equal(q.freeWidth,1.15)
  assert(q.depth>.7&&q.maxStep<.11&&q.minClearance>.09)
  const path=profiles.find(p=>p.summary.id==='braid-path')
  assert.equal(path.summary.maxDepth,0)
  assert.equal(path.summary.descent,.86)
  assert.equal(path.summary.ascent,.59)
  assert.equal(path.samples.length,2*q.boards)
  const dir=join(root,'build/grove')
  const view=await publishBlueprint(dir,land,plan.profile.player,[-30,-34,-9,-10])
  assert(existsSync(view.map)&&!existsSync(join(dir,'products')))
  assert.deepEqual(json(view.summary).walkways,s.walkways)
  delete q.depth
  assert(!validate(s))
})

test('Cinder catches an over-limit switchback before population and accepts a contour route',t=>{
  const root=fresh(t),plan=gamePlan(root,'cinder')[0],file=join(dirname(plan.file),'cinder-terrain.json')
  const w=json(file)
  const preview=points=>{
    w.paths=[{id:'lookout',width:2.4,points},{id:'spur',kind:'road',width:3.4,points:[[19,-22],[20,-13],[18,-5]]}]
    w.features=[{id:'shelf',kind:'pad',center:points.at(-1),size:[6,5],yaw:18,feather:5}]
    save(file,w)
    const land=landscape(plan.file,plan)
    return blueprint(land,plan.profile.player).summary.paths.find(p=>p.id==='lookout')
  }
  const rejected=preview([[14,-24],[19,-22],[23,-25],[25,-32],[29,-39],[32,-36],[29,-24]])
  assert.equal(rejected.issues[0].code,'grade')
  assert(rejected.maxGrade>1.5)
  const revised=preview([[14,-24],[19,-22],[20,-27],[21,-36],[23,-45],[26,-43],[27,-31]])
  assert.deepEqual(revised.issues,[])
  assert(revised.maxGrade<.8)
})
