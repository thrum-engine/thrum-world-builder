import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {mkdtempSync,writeFileSync,rmSync,readFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {assembly,familySpec,search} from './recipe.mjs'
import {makeFamily} from './family.mjs'
import {json,save,verify,sha,sourceIndex} from './files.mjs'
import {game,gamePlan} from './game.mjs'
import {ridgeGame} from './ridge.mjs'
import {landscape} from './build.mjs'
import {choices,applyChoice,lookup} from './choices.mjs'
import {drainage} from './ecology.mjs'
import {litter} from './wood.mjs'
import {growFir,treeMesh} from './fir.mjs'
import {family} from './files.mjs'
import {sorrel} from './sorrel.mjs'
import {windbreak} from './windbreak.mjs'
import {topology} from './topology.mjs'
import {reduceLevel} from './mips.mjs'
import {seatFoot,gaps} from './foot.mjs'
import {stitching} from './edges.mjs'
import {tier,encode,decode} from './stream.mjs'
import {pack,unpack} from './pages.mjs'
import {budget} from './check.mjs'
import {instanceKey} from './probe.mjs'
import {compare} from './diff.mjs'
import {read} from './read.mjs'

function temp(t){
  const dir=mkdtempSync(join(tmpdir(),'grove-test-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  return dir
}
const tree={id:'fir/2/-7',asset:'fir-1',x:3,z:-18.5,y:1.75,yaw:.75,range:.75,tone:.625,scale:[1,.875,1],tilt:[0,0]}
const key=instanceKey(tree.id)
const pointBytes=()=>encode([tree],[tree.asset],[key])
const mesh=m=>({name:m.name,parts:m.parts().map(p=>p.buffers())})

test('inventory checks the retained source including local service receipts',()=>{
  assert.equal(sourceIndex().windbreak.file,'windbreak.glb')
  assert(search('wood sorrel').some(d=>d.kind==='sorrel'))
  assert(search('alien').some(d=>d.kind==='parasol'))
  assert.deepEqual(assembly(familySpec({kind:'fir',variants:['snag']})).selected,[6])
  assert.throws(()=>assembly(familySpec({kind:'fir',variants:['missing']})))
  assert.throws(()=>assembly(familySpec({kind:'fir',growth:{forms:{bank:{height:-3}}}})))
})
test('an independent family reuses exact products and rejects a changed mesh',async t=>{
  const dir=temp(t)
  const brief={kind:'sorrel',variants:[2]}
  const a=await makeFamily(dir,brief),b=await makeFamily(dir,brief)
  assert.deepEqual(a.report,b.report)
  const levels=json(join(a.dir,'family.json')).registry['sorrel-2'].levels
  assert.equal(levels.length,4)
  const {choice}=json(join(a.kit.dir,'production.json')).assets['sorrel-2']
  assert.equal(choice.chosen,true)
  assert.deepEqual(choice.reasons,[])
  assert(choice.stats.least>=.79&&choice.stats.mean>.82&&choice.stats.saving>=.16)
  assert.equal(levels.at(-1).range,11.3)
  for(const l of levels)assert.equal(l.validation.errors+l.topology.uvZero+l.topology.degenerate,0)
  assert(levels[2].triangles<levels[0].triangles/8)
  writeFileSync(join(a.dir,levels[1].file),'damaged during transfer')
  await assert.rejects(makeFamily(dir,brief),/Changed product/)
})
test('the input belongs to the game and is checked before work starts',t=>{
  const root=temp(t)
  ridgeGame(root)
  assert.throws(()=>ridgeGame(root))
  const cfg=join(root,'grove.json'),g=json(cfg)
  assert.equal(game(root).profile.engine,'godot')
  writeFileSync(join(root,'project.godot'),'config_version=5')
  save(cfg,{...g,engine:'thrum'})
  assert.throws(()=>game(root),/does not match/)
  save(cfg,{...g,engine:undefined})
  assert.equal(game(root).profile.engine,'godot')
  assert.throws(()=>gamePlan(root,'ridge',{trial:true,wild:true}))
  assert.throws(()=>gamePlan(root,'other'))
  save(cfg,{...g,worlds:{ridge:'../habitat.json'}})
  assert.throws(()=>game(root),/in the game/)
  save(cfg,{...g,player:{radius:-1}})
  assert.throws(()=>game(root),/Invalid player/)
})
test('imported heights are exact, finite and verified against the game digest',t=>{
  const root=temp(t);ridgeGame(root)
  const [p]=gamePlan(root,'ridge'),l=landscape(p.file,p)
  const bytes=readFileSync(join(root,'windward/saddle.f32'))
  assert.equal(sha(bytes),sha(Buffer.from(l.source.h.buffer,l.source.h.byteOffset,l.source.h.byteLength)))
  assert(l.spec.ground.locked&&!l.world.river.enabled)
  bytes.writeFloatLE(NaN,8)
  writeFileSync(join(root,'windward/saddle.f32'),bytes)
  assert.throws(()=>landscape(p.file,p),/changed/)
  const brief=json(p.file)
  delete brief.surface.sha256
  save(p.file,brief)
  assert.throws(()=>landscape(p.file,p),/infinite/)
})
test('drainage conserves rainfall over slopes, flats and sinks',()=>{
  const bowl=drainage(Float32Array.from([9,7,9,7,1,7,9,7,9]),3,3)
  assert.equal(bowl.sinks,1);assert.equal(bowl.flow[4],9)
  assert.equal(drainage(new Float32Array(108),12,9).sinks,108)
})
test('all supported LOD edge combinations join matching triangles',()=>{
  const s=stitching()
  assert.equal(s.cases,432)
  assert(s.triangles>s.cases)
})
test('one metre is the same in a layer, page, stream and engine ID',()=>{
  const page=pack({nx:2,nz:2,ids:[tree.id]},pointBytes(),new Float32Array([1,2,3,4]),new Uint8Array(16))
  const p=unpack(page.buffer)
  assert.deepEqual(p.records([tree.asset]),[{...tree,key,previous:-1}])
  assert.equal(p.heights[3],4)
  assert.throws(()=>unpack(page.buffer.slice(0,-1)),/Truncated/)
  assert.throws(()=>p.records([tree.asset],0,2),/Invalid cell/)
  assert.throws(()=>decode(pointBytes().buffer,[]),/Unknown prototype/)
  assert.throws(()=>encode([{...tree,scale:[16,1,1]}],[tree.asset],[key]),/Scale/)
})
test('the same tree survives a deliberate decision, and release is reversible',t=>{
  const root=temp(t);ridgeGame(root)
  const [plan]=gamePlan(root,'ridge')
  const output=temp(t)
  save(join(output,'ridge.json'),{id:'ridge',site:'.',kit:'.',area:'.'})
  save(join(output,'scene.json'),{game:{name:plan.profile.name},region:'.',stream:{names:[tree.asset]}})
  save(join(output,'placement-ids.json'),[tree.id])
  save(join(output,'registry.json'),{[tree.asset]:{canopy:true}})
  writeFileSync(join(output,'placements.bin'),pointBytes())
  applyChoice(plan,output,'keep',[tree.id])
  const s=landscape(plan.file,plan)
  assert.equal(s.spec.decisions[0].key,key)
  assert.deepEqual(s.spec.protected,[tree.id])
  assert.throws(()=>applyChoice(plan,output,'omit',['unknown']))
  assert.equal(choices(plan.file,'ridge').trees[0].action,'keep')
  applyChoice(plan,output,'release',[tree.id])
  assert.equal(choices(plan.file,'ridge').trees.length,0)
})
test('lod thresholds use hysteresis so camera jitter leaves the tier stable',()=>{
  const e={ranges:[10,21,75]}
  assert.equal(tier(10.3,e,{previous:0,range:1}),0)
  assert.equal(tier(10.3,e,{previous:-1,range:1}),1)
  assert.equal(tier(9.4,e,{previous:1,range:1}),1)
  assert.equal(tier(9.1,e,{previous:1,range:1}),0)
})
test('overhanging supports sit on the sloped terrain in ZXY space',()=>{
  const p={...tree,asset:'column-0',tilt:[.14,.2],y:4}
  const ground=(x,z)=>3+.2*x+.07*z
  const base=[[.2,0,.2],[.2,0,-.2],[-.2,0,-.2],[-.2,0,.2]]
  p.y-=seatFoot(p,base,ground)
  assert(Math.max(...gaps(p,base,ground))<0)
  assert.equal(seatFoot(p,base,ground)<1e-8,true)
})
test('an isolated leaf with reversed face order fails shading review even when no edge is shared',()=>{
  const models=[litter(0,0),litter(0,1),sorrel(1,0),sorrel(2,1)]
  const profile=json(join(family,'recipes/fir.json'))
  for(const id of [1,6])models.push(treeMesh(growFir(profile,id),0,{fan:[0,0,1,1],bough:[0,0,1,1]}))
  for(const m of models)assert.equal(topology(mesh(m)).shading.opposing,0,m.name)
  const bad=mesh(models[0]),indices=bad.parts[0].indices
  const i=indices.length-3
  ;[indices[i],indices[i+1]]=[indices[i+1],indices[i]]
  assert.equal(topology(bad).shading.inverted,1)
})
test('the reduced stump stays closed, oriented and parameterised',async()=>{
  for(const model of await windbreak()){
    const s=topology(mesh(model))
    assert.equal(s.boundary+s.nonManifold+s.misoriented+s.degenerate+s.uvZero,0)
    assert.equal(s.components,1)
    assert.equal(s.shading.opposing,0)
    assert.equal(s.triangles,model.tags.budget)
  }
})
test('the Thrum wind export anchors the base, preserves motion and agrees at joins',()=>{
  for(let i=0;i<4;i++){
    const m=mesh(sorrel(1,i)),p=m.parts[0]
    assert.equal(topology(m).inconsistentWind,0)
    const {POSITION:positions,_WIND:wind}=p.attributes
    assert(wind instanceof Uint8Array)
    assert.equal(wind.length,4*positions.length/3)
    assert(wind.some((x,j)=>j%4!==3&&x>0))
    for(let k=0;k<positions.length/3;k++)if(positions[k*3+1]<=0)assert.equal(wind[k*4]+wind[k*4+1]+wind[k*4+2],0)
  }
})
test('colour ignores transparent padding, roughness averages energy, normals stay unit length',()=>{
  const v=Buffer.from([255,0,0,255,0,255,255,0])
  assert.deepEqual([...reduceLevel(v,2,1,'mask')],[255,0,0,128])
  assert.equal(reduceLevel(v,2,1,'orm')[1],180)
  assert.equal(reduceLevel(Buffer.from([0,0,0,255,255,255,255,255]),2,1,'color')[0],188)
  const [x,y,z]=reduceLevel(Buffer.from([255,127,127,255,127,127,255,255]),2,1,'normal')
  assert(Math.abs(Math.hypot(x-127.5,y-127.5,z-127.5)-127.5)<1)
})
test('device budgets fail closed on a fallback and a crowded cell',()=>{
  const delivery={maxInstances:8192,maxShapes:256,maxPlacementKiB:512,devices:{a:{meshMiB:64,textureMiB:24,uploadMiBPerFrame:4}}}
  const sample={peak:{instances:{instances:8192},shapes:{shapes:19},bytes:{bytes:300000}},shared:{blocks:20<<20,meshBytes:26<<20,rgba8:80<<20}}
  assert(budget(sample,delivery).ok)
  assert(!budget(sample,delivery,'rgba8').ok)
  sample.peak.instances.instances++
  assert(!budget(sample,delivery).ok)
})
if(process.env.GROVE_PRODUCTS)test('all complete products satisfy the game contract',async()=>{
  const {preflight}=await import('./check.mjs')
  const root=process.env.GROVE_PRODUCTS
  for(const id of (process.env.GROVE_WORLDS||'river-bend,cinder').split(',')){
    const check=preflight(root,id)
    assert(check.ok);assert(check.roamMetres>20)
    const s=read(root,id,[0,0,0,0])
    assert.equal(verify(s.area).instances,check.count)
    if(process.env.GROVE_COMPARE){
      const other=process.env.GROVE_COMPARE,b=read(other,id,[0,0,0,0])
      assert.deepEqual(verify(s.area).files,verify(b.area).files)
      assert.deepEqual(verify(s.kit).files,verify(b.kit).files)
      assert.equal(compare(s.area,b.area).totals.unchanged,check.count)
    }
  }
})

test('a folded sward has stationary anchors and a stable support hull',async()=>{
  const {sward}=await import('./verge.mjs')
  const {footprint}=await import('./foot.mjs')
  for(const id of [3,4,5,6,7,8]){
    const [near,mid]=[0,1].map(level=>mesh(sward(id,level)))
    const key='tuft-'+id
    const a=topology(near),b=topology(mid)
    assert.equal(a.degenerate+a.uvZero+a.shading.opposing+b.degenerate+b.uvZero+b.shading.opposing,0)
    assert(b.triangles<a.triangles*.28)
    const p=near.parts[0].attributes
    const hull=footprint(key,p.POSITION)
    assert(hull.length>=4&&hull.every(([x,y,z])=>y<0&&Math.hypot(x,z)<.158))
    assert(p._WIND.some((w,i)=>w&&i%4===0))
    let fixed=0
    for(let i=0;i<p.POSITION.length/3;i++)if(p.POSITION[3*i+1]<-.02){
      fixed++;assert(p._WIND[4*i]===0&&p._WIND[4*i+1]===0)
    }
    assert(fixed>20)
  }
})
test('Blender unions remain closed at all tiers, seated on slopes without stretching',async()=>{
  const {readUnion}=await import('./fuse.mjs')
  const {windthrow,settle,boles}=await import('./windthrow.mjs')
  const {Euler,Vector3}=await import('three')
  for(const i of [4,5]){
    const master=windthrow(i,0),bole=boles[i]
    const lods=readUnion(master,join(family,'sources','windthrow-'+i+'-union.json'))
    assert.equal(lods.length,3)
    let previous=Infinity
    for(const level of lods){
      const shape=topology({...mesh(level),tags:level.tags})
      assert.equal(shape.components,1)
      assert.equal(shape.shading.inverted+shape.shading.opposing,0)
      assert(shape.triangles<previous*.69)
      previous=shape.triangles
    }
    for(const yaw of [-2.7,.32,1.3,1.71]){
      const ground=(x,z)=>.346*x-.12*z+.03*Math.sin(x*2+z)
      const scale=[.93,.93,.93]
      const p=settle({x:1,z:2,scale,yaw},bole,ground)
      assert.deepEqual(p.scale,[.93,.93,.93])
      const r=new Euler(p.tilt[0],p.yaw,p.tilt[1],'ZXY')
      const e=new Vector3(1,0,0).applyEuler(r)
      assert(Math.abs(Math.atan2(e.z,e.x)+yaw)<.00001)
      const gaps=[]
      for(let j=0;j<=24;j++){
        const t=j/24
        const v=new Vector3((t-.5)*bole.length,-.1*bole.radius*t,bole.radius*.34*Math.sin(4*t)).multiplyScalar(.93).applyEuler(r)
        const w=.93*bole.radius*(1.12-.38*t+.048*Math.sin(t*24))
        gaps.push(v.y+p.y-ground(v.x+p.x,v.z+p.z)-.74*w)
      }
      assert(Math.abs(Math.min(...gaps))<.00015)
      assert(Math.min(...gaps.slice(0,13))<.001&&Math.min(...gaps.slice(12))<.001)
    }
  }
})
test('native comparisons reject a mismatched physical replay',async t=>{
  const {compare:compareRun}=await import('./compare.mjs')
  const a=temp(t),b=temp(t)
  for(const d of [a,b]){
    save(join(d,'scene.json'),{draws:[],sun:[1,6]})
    save(join(d,'measure.json'),{
      summary:{frames:1,depth:1,warmup:1,timed:0,omissions:0,fps:30},
      samples:[{tick:41,width:800,height:500,order:1,elapsedUs:33333,eye:[0,1,1],move:{grounded:true,foot:[0,0,d===a?0:1]}}]})
  }
  assert.equal(compareRun([a]).runs[0].cover.visibleMeshlets.p50,null)
  assert.throws(()=>compareRun([a,b]),/Unmatched path/)
})

test('jointed slabs keep a solid shell and a usable tangent frame through reduction',async()=>{
  const {fracture}=await import('./stone.mjs')
  for(let id=6;id<=9;id++){
    let count=Infinity
    for(const level of [0,1,2]){
      const asset=fracture(id,level),data={...mesh(asset),tags:asset.tags}
      const report=topology(data)
      assert.equal(report.degenerate+report.uvZero+report.shading.opposing+report.inconsistentWind,0)
      assert(report.triangles<count)
      count=report.triangles
      assert.equal(data.parts[0].material,'riverstone')
    }
    assert(count<=200)
  }
})
test('a visit detours around an obstruction without changing terrain, endpoints or controls',async()=>{
  const {through}=await import('./ramble.mjs')
  const s=Object.freeze([0,5]),stops=Object.freeze([[0,-5,.5]])
  const clearance=(x,z)=>Math.hypot(x,z)-1.4
  function free(a,b,margin){
    for(let i=0;i<=10;i++)if(clearance(...a.map((v,k)=>v+.1*i*(b[k]-v)))<margin)return false
    return true
  }
  const route=()=>through({clearance,free},()=>0,[-6,-6,6,6],.3,s,stops)
  const a=route()
  assert(a.gap>=.41&&a.metres>10&&a.metres<15)
  assert.deepEqual(a,route())
  assert.deepEqual(a.points[0],s)
  assert.throws(()=>through({clearance,free},()=>0,[-1,-6,1,6],.3,s,stops),/No traversable route/)
})
test('playback recognises a cut, an isolated flash and a yaw crossing without a false spin',async()=>{
  const {movement,transition,pixels}=await import('./playback.mjs')
  const poses=movement([[0,1,0,Math.PI-.004,0],[0,1,.05,-Math.PI,0],[5,1,.05,0,0]])
  assert(poses[1].turn<1)
  assert.equal(poses[2].metres,5)
  const rgb=n=>pixels(Buffer.alloc(16*16*3,n),16,16)
  assert.equal(transition(rgb(30),rgb(200),rgb(29)).flash,100)
  assert.equal(transition(rgb(200),rgb(200),rgb(29)).flash,0)
})
test('a single-take opening returns to the player eye before the first simulation step',async()=>{
  const {shooting}=await import('./thrum-scene.mjs')
  const start={name:'east',eye:[1,2,3],at:[1,2,2],fov:48}
  const a=shooting({shots:[start],sun:[340,10],extent:[640,360]},{world:{grid:{origin:[-10,-10],width:20,length:20}}},'film',
    {opening:{name:'east'},visit:[[2,-5]]},{duration:20})
  assert.deepEqual(a.shots[0],a.shots[119])
  assert(a.shots[120].follow)
  assert.notDeepEqual(a.shots[60],a.shots[0])
})


test('a submitted view can skip flow only when every wet cell is outside the frustum',async()=>{
  const {visibleFlow}=await import('./current.mjs')
  const bytes=Buffer.alloc(16*5*5)
  bytes.writeFloatLE(-1,16*12)
  const water={size:[5,5],step:.5,origin:[-1,-11]}
  const dry={eye:[0,1,0],at:[0,1,1],fov:48,water:{flow:false}}
  const wet={...dry,at:[0,1,-1]}
  const report=shots=>visibleFlow({extent:[1280,720],shots},water,bytes)
  assert.deepEqual(await report([dry,wet,{...wet,water:{flow:true}}]),{heldOffscreen:[0],possibleMisses:[1],wetSamples:1})
  await assert.rejects(report([{...dry,water:null}]),/Missing flow/)
})


test('a visit declines a steep sidehill even if its centre line is level',async()=>{
  const {footing,through}=await import('./ramble.mjs')
  const h=(x,z)=>1.4*x*Math.exp(-x*x-z*z)
  assert(!footing(h,[0,-.6],[0,.6],.27))
  assert(footing((x,z)=>x*.41+z*.2,[0,-.6],[0,.6],.27))
  const {points}=through({clearance:()=>3,free:()=>true},h,[-4,-4,4,4],.27,[0,-2],[[0,2,.53]])
  assert(points.some(([x])=>Math.abs(x)>.3))
  for(let i=1;i<points.length;i++)assert(footing(h,points[i-1],points[i],.27))
})

test('camera review preserves the original tick for elevation and angle comparisons',async t=>{
  const {poses,reviewViews}=await import('./views.mjs')
  const trip={world:'ridge',renderer:'Godot',pose:[[1,2,3,.3,-.04,7.5]]}
  const [a,b]=poses(trip,[0,{frame:0,turn:5,tilt:9,raise:-1}])
  assert.deepEqual(a.pose,trip.pose[0])
  assert.deepEqual([b.pose[1],b.pose[5]],[1,7.5])
  assert(b.pose[3]<a.pose[3]&&b.pose[4]>a.pose[4])
  assert.throws(()=>poses(trip,[1]))
  assert.throws(()=>poses(trip,[{tilt:120}]))
  const dir=temp(t),file=join(dir,'views.json')
  save(join(dir,'motion.json'),trip)
  save(file,{motion:'motion.json',mirror:true,frames:[0]})
  assert.deepEqual(reviewViews(file,'ridge').views[0],a)
  assert.throws(()=>reviewViews(file,'river-bend'))
  assert.deepEqual(poses({pose:[{eye:[0,1.31,0],at:[0,1.31,-2],simulationUs:350000}]},[0])[0].pose,[0,1.31,0,0,0,.35])
})

test('compact and mature succulent leaves rise from a slope-fitted crown',async()=>{
  const {glass}=await import('./rosette.mjs')
  const {footprint}=await import('./foot.mjs')
  for(let i=0;i<6;i++)for(let level=0;level<3;level++){
    const m=glass(i,level)
    const raw=mesh(m),q=topology({...raw,tags:m.tags})
    assert.equal(q.shading.opposing,0)
    assert.equal(q.boundary+q.inconsistentWind+q.uvZero,0)
    const support=footprint('glass-'+i,raw.parts[0].attributes.POSITION)
    assert(support.length>=6&&support.every(v=>v[1]<0))
    const p={...tree,x:0,y:0,z:0,tilt:[.11,-.19],asset:'glass-'+i}
    const h=(x,z)=>.4*x-1.23*z
    p.y-=seatFoot(p,support,h)
    assert(gaps(p,support,h).every(d=>d<0))
  }
})

test('endpoint terrain fields preserve linear light, coverage, wet rock and stable keys',async()=>{
  const {fields,surfaceKey,intervals}=await import('./appearance.mjs')
  const weights=[Buffer.from([255,0,255,0]),Buffer.from([0,255,0,255]),Buffer.alloc(4),Buffer.alloc(4)]
  const colour=Buffer.from([0,0,0,255,255,255,0,0,0,255,255,255])
  const result=fields({width:2,height:2,weights,colour,wetness:Buffer.from([0,255,0,255])},3,3)
  assert.deepEqual([result.colour[0],result.colour[3],result.colour[6]],[0,188,255])
  for(let i=0;i<9;i++)assert.equal(result.weights.reduce((v,p)=>v+p[i],0),255)
  assert(result.wetness[8]===255&&result.weights[1][8]===255)
  assert.equal(surfaceKey('ground/river-bend'),4840301)
  for(const [w,n] of [[11,10],[1024,256],[1536,1536]]){
    const q=intervals(w,n),a=Array(w).fill(0)
    for(let i=0;i<n;i++)for(const [j,z]of q[i])a[j]+=z*(i===0||i===n-1?.5:1)*w/(n-1)
    assert(a.every(x=>Math.abs(x-1)<1e-8))
  }
})

test('two full publications fit together, including aligned row batches and all mip tails',async()=>{
  const {planResidency}=await import('./residency.mjs')
  const {charge,fitProfile}=await import('./surface-audit.mjs')
  const items=['field','bark'].flatMap(group=>['a','b'].map(id=>({group,name:group+id,width:1024,height:512})))
  for(const mode of ['ASTC4x4','RGBA8']){
    const d={textureMiB:4,uploadMiBPerFrame:.2}
    const plan=planResidency(items,d,mode)
    assert(plan.overlap<=plan.limit&&plan.steady>=plan.payload&&plan.overlap===plan.steady*2)
    assert(plan.frames.length>1&&plan.frames.every(f=>f.bytes<=plan.upload&&f.copies.every(c=>c.pitch%256===0)))
    const rows=new Map()
    for(const frame of plan.frames)for(const copy of frame.copies){
      const k=copy.name+'-'+copy.mip
      assert.equal(rows.get(k)??0,copy.row)
      rows.set(k,copy.row+copy.count)
    }
    for(const item of items){
      const n=plan.level[item.group],k=item.name+'-'
      assert.equal(rows.get(k+0),(512>>n)/(mode==='RGBA8'?1:4))
      assert.equal(rows.get(k+(10-n)),1)
    }
    assert.throws(()=>planResidency(items,{...d,textureMiB:.01},mode))
    assert.equal(charge(1,1,mode),mode==='RGBA8'?4:16)
  }
  const f=fitProfile(['landscape.png','wetness.linear.png'].map(name=>({name,width:1024,height:512})),1<<20,'RGBA8')
  assert(f.total<=f.limit&&f.first>f.limit&&f.levels.ground>0)
})

test('a pebble smaller than a terrain texel keeps its own footprint',async()=>{
  const {occlusion}=await import('./pack.mjs')
  function sample(step,r){
    const nx=Math.round(4/step)+1
    const {ao,mark}=occlusion({meta:{nx,nz:nx,origin:[-2,-2],step}})
    mark({asset:'rock-1',x:0,z:0,yaw:0,scale:[r]}, {})
    return {area:ao.reduce((n,x)=>n+(255-x)/255*step**2,0),min:Math.min(...ao)}
  }
  for(const step of [.125,.25,.5]){
    const pebble=sample(step,.026)
    assert(pebble.min>246&&pebble.area<.0026)
    assert(sample(step,.66).min<104)
  }
  const a=sample(.25,.36),b=sample(.125,.36)
  assert(Math.abs(a.area/b.area-1)<.05)
})

test('the fern crown holds each age class and stays buried across tiers on a bank',async()=>{
  const {footprint}=await import('./foot.mjs')
  const {shield}=await import('./shield.mjs')
  const {includes,understory}=assembly(familySpec({kind:'fern'}))
  assert(includes.includes('swordpair'))
  for(const v of understory.fern)for(let l=0;l<3;l++){
    const m=shield(v,l),raw=mesh(m),q=topology({...raw,tags:m.tags})
    assert.equal(q.shading.opposing+q.degenerate+q.uvZero+q.inconsistentWind,0)
    const ring=footprint('fern-'+v,raw.parts[0].attributes.POSITION)
    assert.equal(ring.length,[13,8,6][l])
    const p={...tree,x:0,y:0,z:0,asset:'fern-'+v}
    const h=(x,z)=>.62*x+.85*z
    p.y-=seatFoot(p,ring,h)
    assert(gaps(p,ring,h).every(d=>d<0))
    const {POSITION:pos,_WIND:wind}=raw.parts.find(a=>a.material==='fern').attributes
    const row=[3,3,2][l],segments=[15,8,5][l]
    assert.equal(pos.length/3,m.tags.fronds*row*segments,'A whole frond disappeared at a distance')
    for(let i=0;i<pos.length/3;i+=row*segments){
      const o=i+(row-1)/2
      const x=Number.isInteger(o)?pos[o*3]:(pos[i*3]+pos[i*3+3])*.5
      const z=Number.isInteger(o)?pos[o*3+2]:(pos[i*3+2]+pos[i*3+5])*.5
      assert(Math.hypot(x,z)<.053)
      assert.equal(wind[i*4]+wind[i*4+1]+wind[i*4+2],0)
    }
  }
})

test('a gaze cue is relative to the walk and aims at a finite 3D position',async()=>{
  const {interests}=await import('./views.mjs')
  const cue={at:18,towards:[-.5,10,-10]}
  assert.equal(interests([cue],21)[0].radius,5)
  for(const edit of [{radius:0},{strength:1.04},{at:22},{towards:[1,3]}, {towards:[NaN,0,1]}]){
    assert.throws(()=>interests([{...cue,...edit}],21))
  }
})

test('capture preserves every channel and retains an incomplete readback for inspection',async t=>{
  const {developFrames}=await import('./native.mjs')
  const sharp=(await import('sharp')).default,dir=temp(t)
  const bytes=Buffer.from([2,10,71,255,177,89,13,44,77,3,6,0])
  writeFileSync(join(dir,'00000.pixels'),bytes)
  writeFileSync(join(dir,'00001.pixels'),bytes.subarray(0,7))
  await assert.rejects(developFrames(dir,2,2,2),/Incomplete/)
  assert.deepEqual(await sharp(join(dir,'00000.png')).raw().toBuffer(),bytes)
  assert.equal(readFileSync(join(dir,'00001.pixels')).length,7)
})


test('appearance endpoints follow the published height lattice at any map resolution',async()=>{
  const {registerEndpoints}=await import('./registration.mjs')
  const grid={origin:[-256,-672],width:512,length:768}
  const r={origin:grid.origin,extent:[512,768],width:1024,height:1536,units:'metres',samples:'endpoints',rows:'+Z',fast:'+X'}
  for(const [w,h] of [[1024,1536],[128,192],[513,769],[2049,3073]]){
    const a=registerEndpoints({...r,width:w,height:h},grid)
    assert.deepEqual(a.first,[-256,-672]);assert.deepEqual(a.last,[256,96])
    assert.equal(a.step[1],768/(h-1))
  }
  for(const change of [{origin:[-255.75,-672]},{extent:[768,512]},{rows:'-Z'},{samples:'centre'},{width:1}]){
    assert.throws(()=>registerEndpoints({...r,...change},grid))
  }
})

test('a shrub keeps every leaf, attachment and facing through the first reduction',async()=>{
  const {salal}=await import('./verge.mjs')
  const {broadleaf}=await import('./broadleaf.mjs')
  const d=mkdtempSync(join(tmpdir(),'grove-sprig-'))
  try{
    const shape=await broadleaf(d,'salal')
    const {stems}=await import('./integration/shoots.mjs')
    const {default:sharp}=await import('sharp')
    const {crossings}=await import('./crossings.mjs')
    const {relax}=await import('./posture.mjs')
    const alpha=await sharp(join(d,'salal.cutout.png')).extractChannel(3).raw().toBuffer({resolveWithObject:true})
    for(const id of [0,1,2]){
      const [a,b,c,e]=[0,1,2,3].map(lod=>salal(id,lod,shape))
      for(const m of [a,b,c,e]){
        const {attributes:{POSITION},indices}=m.surfaces.cane.buffers()
        const shoots=stems(POSITION,indices).map(q=>q.filter(v=>v[1]<-.025)).filter(q=>q.length)
        assert.equal(shoots.length,[4,4,5][id])
        assert(shoots.every(q=>q.length===3||q.length===6),'Expected a closed end ring for each shoot')
      }
      const {clearance}=a.tags
      assert.deepEqual(b.tags.clearance,clearance)
      assert(clearance.turns>0&&clearance.woodAfter<clearance.woodBefore*.2&&clearance.contactAfter<clearance.contactBefore*.5)
      const roots=a.surfaces.salal.p.filter((_,k)=>Math.floor(k/3)%21===1)
      const stats=relax([a,b],'salal',alpha)
      assert(stats.turns>0)
      const audit=crossings(a.parts().map(p=>p.buffers()),new Map([['salal',alpha]]))
      assert.equal(audit.total,clearance.leaves)
      assert.equal(audit.pierced,0,'A twig pierces a visible blade in salal-'+id)
      assert.deepEqual(a.surfaces.salal.p.filter((_,k)=>Math.floor(k/3)%21===1),roots)
      const [high,mid,far,last]=[a,b,c,e].map(m=>topology(mesh(m)))
      for(const report of [high,mid,far,last]){
        assert.equal(report.degenerate+report.uvZero+report.shading.opposing+report.shading.inverted+report.inconsistentWind,0)
      }
      assert(mid.triangles<.24*high.triangles&&far.triangles<.18*mid.triangles&&last.triangles<.5*far.triangles)
      const u=a.parts().find(m=>m.material==='salal'),v=b.parts().find(m=>m.material==='salal')
      const count=u.count/21
      assert(count>700&&v.count===6*count)
      for(let j=0;j<count;j++){
        const point=j*21+1,index=j*6
        const base=[],axis=[]
        for(let l=0;l<3;l++){
          base.push(u.p[3*point+l]-(v.p[3*index+l]+v.p[3*index+3+l])*.5)
          axis.push(u.n[3*point+l]*(v.n[3*index+l]+v.n[3*index+3+l])*.5)
        }
        // The intermediate model absorbs the short petiole into a blade.
        assert(Math.hypot(...base)<.027)
        assert(axis.reduce((x,y)=>x+y)>.93)
      }
    }
  }finally{rmSync(d,{recursive:true,force:true})}
})


test('crest power for the Thrum chart follows the approach flow and sleeps over calm pools',async()=>{
  const {obstructions}=await import('./wake.mjs')
  const nx=41,nz=51
  const body={id:'a',asset:'rock-6',x:0,z:0,radius:.49}
  function apply(speed,solids=[body]){
    const water=new Float32Array(nx*nz*4),power=new Float32Array(nx*nz)
    for(let i=0;i<water.length;i+=4)water.set([-.43,0,0,speed],i)
    water[4*(18+nx*18)]=.37
    obstructions(water,nx,nz,.2,[-4,-4],solids,null,power)
    return power
  }
  const main=apply(.84),slower=apply(.42),bow=20+17*nx
  assert(main[bow]>40)
  assert(Math.abs(main[bow]-8*slower[bow])<1e-4)
  assert.equal(main[18+18*nx],0)
  assert.equal(main[20+3*nx],0)
  assert.deepEqual(main,apply(.84,[body,body]))
  for(const rows of [apply(0),apply(.84,[])])assert(!rows.some(Boolean))
})

test('a boulder splits flow, shelters its lee and leaves dry banks and distant cells alone',async()=>{
  const {obstructions,surfaceField}=await import('./wake.mjs')
  const nx=41,nz=51
  const chart=new Float32Array(nx*nz*4)
  for(let i=0;i<chart.length;i+=4)chart.set([-.43,0,0,.68],i)
  const index=(x,z)=>4*(20+x+nx*(20+z))
  chart[index(2,3)]=.046
  const wet=chart.slice(),marks=new Uint8Array(nx*nz*2)
  const rock={id:'a',asset:'rock-6',x:0,z:0,radius:.49}
  const tree={...rock,asset:'fir-1'}
  assert.equal(obstructions(wet,nx,nz,.2,[-4,-4],[tree,rock],marks).stones,1)
  assert(wet[index(-2,-2)+2]<-.09&&wet[index(2,-2)+2]>.09)
  assert(wet[index(0,5)+3]<.35&&wet[index(3,0)+3]>.85)
  for(const [x,z] of [[2,3],[0,-15],[18,1]]){
    const i=index(x,z)
    assert.deepEqual(chart.subarray(i,i+4),wet.subarray(i,i+4))
    assert.equal(marks[i/2]+marks[i/2+1],0)
  }
  assert(marks[index(0,-3)/2+1]>105)
  const data={h:new Float32Array(nx*nz).fill(.8),nx,nz}
  const world={grid:{step:1,origin:[-20,-20]},river:{width:10,depth:1,fall:0}}
  assert.equal(surfaceField(data,world,[]),null)
  for(let z=0;z<nz;z++)for(let x=14;x<26;x++)data.h[z*nx+x]=-.44
  const other={...rock,x:1,z:1}
  const a=surfaceField(data,world,[rock,other])
  assert.deepEqual(a,surfaceField(data,world,[other,rock]))
  assert(a.info.moving>0&&a.info.wake.stones===2&&a.info.peak>0)
  assert(surfaceField(data,world,[rock],{maxCells:147}).bytes.length<=147*4)
  world.river.enabled=false
  assert.equal(surfaceField(data,world,[]),null)
})


test('a pole on a cobble cannot pinch the grain of a broad face into a streak',async()=>{
  const {stone,stoneLayout}=await import('./stone.mjs')
  const {textureStretch}=await import('./topology.mjs')
  const {footprint}=await import('./foot.mjs')
  const {tiles}=stoneLayout([0,1,2,3,4,5,6,7,8,9])
  const legacy=textureStretch(stone(5,0,'silt').parts()[0].buffers())
  assert(legacy.peak>30&&legacy.fractionAbove8>0)
  for(let id=0;id<10;id++){
    const [x,y,w]=tiles[id]
    for(const level of [0,1,2]){
      const asset=stone(id,level,undefined,tiles[id])
      const data={...mesh(asset),tags:asset.tags}
      const report=topology(data),part=data.parts[0],metrics=textureStretch(part)
      assert.equal(report.boundary+report.misoriented+report.shading.inverted+report.shading.opposing+report.uvZero,0)
      assert(metrics.peak<8&&metrics.p95Bound<=3.55)
      const foot=footprint('rock-'+id,part.attributes.POSITION)
      assert.deepEqual(foot,JSON.parse(JSON.stringify(foot)))
      const uv=part.attributes.TEXCOORD_0
      for(let j=0;j<uv.length;j+=2){
        assert(uv[j]>x+.02*w&&uv[j]<x+.98*w&&uv[j+1]>y+.02*w&&uv[j+1]<y+.98*w)
      }
    }
  }
})


test('pick and move a lower-storey tree without replacing its identity or writing a rejected transform',t=>{
  const root=temp(t);ridgeGame(root)
  const [plan]=gamePlan(root,'ridge')
  const output=temp(t),name='maple/-2/3',key=instanceKey(name),asset='maple-2'
  save(join(output,'ridge.json'),{id:'ridge',site:'.',kit:'.',area:'.'})
  save(join(output,'scene.json'),{game:{name:plan.profile.name},region:'.',stream:{names:[asset]}})
  save(join(output,'placement-ids.json'),[name])
  save(join(output,'registry.json'),{[asset]:{radius:.12}})
  writeFileSync(join(output,'placements.bin'),encode([{...tree,id:name,asset}],[asset],[key]))
  assert.equal(lookup(output,plan.id).trees.get(name).key,key)
  const move={x:22.72005,z:-2.2,degrees:-45,validate(decisions,registry){
    assert.equal(registry[asset].radius,.12)
    assert.equal(decisions.length,1)
  }}
  const {moved:a}=applyChoice(plan,output,'keep',[name],move)
  assert.equal(a.key,key)
  assert.equal(a.z,Math.fround(-2.2))
  assert.equal(a.yaw,Math.fround(-.7854))
  const {moved:b}=applyChoice(plan,output,'keep',[name],{...move,x:8,degrees:undefined})
  assert.equal(b.yaw,a.yaw)
  assert.throws(()=>applyChoice(plan,output,'keep',[name],{...move,x:NaN}),/metres/)
  assert.throws(()=>applyChoice(plan,output,'keep',[name],{...move,validate(){throw Error('tree crosses river')}}),/crosses river/)
  assert.deepEqual(choices(plan.file,plan.id).trees,[b])
  applyChoice(plan,output,'omit',[name])
  assert.deepEqual(choices(plan.file,plan.id).trees,[{id:name,key,action:'omit'}])
  applyChoice(plan,output,'release',[name])
  assert.deepEqual(choices(plan.file,plan.id).trees,[])
})
