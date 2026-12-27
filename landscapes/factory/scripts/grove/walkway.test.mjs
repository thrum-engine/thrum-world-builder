import test from 'node:test'
import assert from 'node:assert/strict'
import {compileLayout} from './layout.mjs'
import {deckCorners,deckPoint,station,topOf,deckSurface} from '../world/deck.mjs'
import {checkWalkway,checkPiles} from './walkway-check.mjs'
import {mkdtempSync,rmSync,readFileSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {BoxGeometry} from 'three'
import {asModel} from './read.mjs'
import {Document} from './gltf.mjs'
import {planEmbeds,seatEmbeds} from './embed-plan.mjs'
import {decodeProp} from './prop.mjs'
import {attachPoints} from './prop-light.mjs'
import {makeWalkway} from './walkway-mesh.mjs'
import {pathProfiles} from './path-profile.mjs'
import {nav} from './walk.mjs'
import {footing,through} from './ramble.mjs'

const grid={origin:[-20,-20],width:40,length:40,step:1}
const world={grid,river:{enabled:true,fall:0,datum:0},trail:{enabled:false}}
const path={id:'rise',width:1.75,points:[[-9,-1],[-6,-1],[3,-1],[6,2]]}
const timber={kind:'walkway',id:'crossing',points:path.points,width:1.7,tread:.32,levels:[.6,1.05,1.05,.48],
  asset:['plank.glb','wide.glb'],support:{asset:'pile.glb',spacing:2,inset:.2}}
const layout=opt=>compileLayout({...world,paths:[path],features:[{...timber,...opt}]})
const plan=opt=>layout(opt).walkways[0]
const ground=(x,z)=>x< -6?.45:x>3?.35:-.78
const near=(x,z)=>assert(Math.abs(x-z)<1e-7,x+' != '+z)
const guard={side:'both',inset:.19,radius:.106,asset:'pole.glb',rail:{asset:'rail.glb',heights:[.45,.96]}}

test('a change in elevation makes stairs and the two edges meet on a skew cut at the bend',()=>{
  const f=plan(),g=plan({path:'rise',points:undefined})
  assert.deepEqual(g.runs,f.runs)
  const [up,flat,down]=f.runs
  for(const s of [-flat.half,-.1,0,.24,flat.half]){
    const [x,z]=deckPoint(flat,1,s),[a,b]=deckPoint(down,0,s)
    near(x,a);near(z,b)
    near(station(flat,x,z),1);near(station(down,x,z),0)
    for(let i=0;i<down.count;i++){
      const t=(i+.5)/down.count
      near(station(down,...deckPoint(down,t,s)),t)
      near(topOf(down,t),down.level+down.rise*i)
    }
  }
  near(topOf(up,1),flat.level)
  near(topOf(down,0),flat.level)
  near(topOf(down,1),.48)
  assert.equal(station(down,...deckPoint(down,.5,.9)),undefined)
  const corners=deckCorners(flat)
  assert(corners[1][0]>corners[2][0])
  const h=deckSurface(f.runs,ground)
  near(h(-4,-1),1.05)
  near(h(-4,-2),-.78)
  assert.equal(deckSurface([],ground),ground)
  const {reserved,cover,blocker,lines}=layout()
  assert.equal(lines.length,0)
  assert.equal(reserved(-3,-.4),'crossing')
  assert.equal(blocker({x:-2,z:-3,endX:-2,endZ:3,radius:.1}),'crossing')
  assert.equal(cover(-3,-1).floor,0)
})

test('only level joints drain and every guard station retains a full bearing',()=>{
  const f=plan({guard,boardGap:.008,path:path.id,points:undefined})
  const s=checkWalkway(f,world,ground),r=f.runs[1]
  assert.equal(s.boardGap,.008)
  assert.equal(s.joints,r.count-1)
  assert.deepEqual(f.runs,plan().runs)
  const height=deckSurface(f.runs,ground)
  for(let i=1;i<r.count;i++)near(height(...deckPoint(r,i/r.count,0)),r.level)
  let interior=0
  for(const p of f.guards.posts){
    const t=station(r,p.x,p.z)
    if(t>1e-6&&t<1-1e-6){
      near(t*r.count%1,.5)
      interior++
    }
  }
  assert(interior>=4)
  assert(f.guards.bodies.every(b=>Math.hypot(b.x-b.endX,b.z-b.endZ)<=f.support.spacing+1e-6))
  assert.deepEqual(checkWalkway(plan({boardGap:0}),world,ground),checkWalkway(plan(),world,ground))
})

test('the 150 mm tread minimum applies to the actual wood remaining at the inside edge',()=>{
  for(const boardGap of [-.01,.0001,.013,null,NaN,'0.008']){
    assert.throws(()=>plan({boardGap}),e=>e.diagnostic?.code==='WALKWAY_GAP'&&
      e.diagnostic.path==='features/crossing/boardGap'&&e.diagnostic.unit==='m')
  }
  const deck=(length,boardGap)=>plan({points:[[0,0],[length,0]],tread:.2,levels:[.6,.6],boardGap})
  assert.equal(deck(.15,.012).boards,1)
  assert.equal(deck(.312,.012).boards,2)
  assert.equal(deck(.486,.012).boards,3)
  for(const n of [.31,.483])assert.throws(()=>deck(n,.012),e=>e.diagnostic?.code==='WALKWAY_TREAD'&&
    e.diagnostic.actual<.15&&e.diagnostic.limit===.15&&e.diagnostic.run===0)
  const turn={points:[[0,0],[1,0],[2,.5]],levels:[.6,.6,.6],tread:.2}
  assert.equal(plan(turn).runs[0].count,5)
  assert.throws(()=>plan({...turn,boardGap:.011}),/tread below/)
})

test('the crossing checks the interior and both edges of every tread and each support',()=>{
  const f=plan(),g=checkWalkway(f,world,ground,{},4)
  assert.equal(g.flights,2)
  near(g.depth,.78)
  near(g.entries[0],.15)
  near(g.entries[1],.13)
  near(g.minClearance,.13)
  assert(g.maxStep<=.23&&g.grade<1&&g.samples>f.boards*4)
  assert.throws(()=>checkWalkway(f,world,(x,z)=>x===0&&z===-.25?1.06:ground(x,z),{},4),/clearance/)
  assert.throws(()=>checkWalkway(f,world,()=>-.8),/landing/)
  assert.throws(()=>checkWalkway(f,world,(x,z)=>x===-9&&Math.abs(z+1.125)<1e-6?.2:ground(x,z),{},8),/first landing/)
  assert.throws(()=>checkWalkway(f,world,ground,{stepHeight:.04}),/step height/)
  assert.throws(()=>checkWalkway(f,world,ground,{maxGrade:.08}),/too steep/)
  assert.throws(()=>checkWalkway(f,world,ground,{radius:.86}),/room for the player/)
  assert.throws(()=>checkWalkway(f,{...world,river:{datum:1,fall:0}},ground),/below the water/)
  const p={foot:{x:0,z:-1,u:1,v:0,half:.2,width:.15},base:-1.6,top:.75}
  near(checkPiles(f.id,[p],grid,ground,4).minSeat,.82)
  assert.throws(()=>checkPiles(f.id,[p],grid,(x,z)=>ground(x,z)-1,4),/reach the ground/)
})

test('route search can follow a narrow bend between grid points without bypassing a locked gate',()=>{
  const {runs}=plan({points:[[-4,.21],[0,.21],[4,.54]],levels:[.6,.6,.6]})
  const height=deckSurface(runs,()=>.6)
  const clearance=(x,z)=>Math.abs(x)>4?3:.405-Math.abs(z-(.21+Math.max(0,x)*.33/4))
  const free=(a,b,m)=>clearance(...a)>=m&&clearance(...b)>=m
  const travel=(x,sign,check=free)=>through({clearance,free:check},height,[-6,-2,6,2],.24,[x,0],
    [[0,.21,.38],[sign*5,0,.4]])
  for(const sign of [1,-1]){
    const {points,gap}=travel(-5*sign,sign)
    assert(gap>=.35)
    assert(points.some(([x,z])=>Math.abs(x)<.31&&Math.abs(z-.21)<.055))
  }
  assert.throws(()=>travel(-5,1,(a,b,m)=>free(a,b,m)&&b[0]<2),/No traversable route/)
})

test('a walkway cannot fold, cross itself, vanish into a tight turn or evade the survey',()=>{
  const flat={levels:undefined,elevation:1}
  assert(plan(flat).runs.every(r=>!r.rise))
  for(const option of [{width:0},{tread:0},{path:'rise'},{points:undefined},{asset:[]},{levels:[1,2]},
    {levels:[.5,NaN,1,1]},{elevation:.82},{support:null},{support:{...timber.support,inset:1}}])
    assert.throws(()=>plan(option))
  for(const points of [[[0,0],[1,0],[0,0]],[[1,1],[9,9],[9,1],[1,9]],[[0,0],[.5,0],[.5,5]],
    [[0,0],[0,0]],[[-4,19.5],[4,19.5]]])assert.throws(()=>plan({...flat,points}))
  assert.throws(()=>compileLayout({...world,features:[timber,{...timber,id:'other'}]}),/overlaps/)
})

test('fitted rails can share their own landings while other paths, lots and the player retain clearance',()=>{
  const crossing={...timber,path:path.id,points:undefined,guard}
  const pad={id:'bank',kind:'pad',center:[-9,-1],size:[3,3]}
  const map={...world,paths:[path],features:[crossing,pad]}
  const d=compileLayout(map),f=d.walkways[0],{posts,bodies}=f.guards
  assert.equal(posts.length,bodies.length+2)
  assert(bodies.every(s=>!d.blocker(s)))
  assert(bodies.every(s=>Math.hypot(s.endX-s.x,s.endZ-s.z)<=timber.support.spacing+.000001))
  assert.equal(d.blocker({...bodies[0],deck:false}),pad.id)
  assert.throws(()=>compileLayout({...map,features:[crossing,{...pad,kind:'parcel'}]}),/crosses bank/)
  assert.throws(()=>compileLayout({...map,paths:[path,{id:'branch',width:1,points:[[0,-5],[0,2]]}]}),/crosses branch/)
  assert.throws(()=>checkWalkway(f,world,ground,{radius:.48}),/room for the player/)
  assert.throws(()=>plan({guard:{...guard,radius:.26}}),/inset/)
  assert.throws(()=>plan({guard:{...guard,rail:{asset:'rail.glb',heights:[1,.5]}}}),/increasing/)
  assert.throws(()=>plan({guard:{...guard,radius:.18}}),/overhangs/)
  const oneSide=side=>plan({path:path.id,points:undefined,guard:{...guard,side}}).guards.posts
  assert.equal(oneSide('left').length,posts.length/2)
  assert(oneSide('left').length>oneSide('right').length)
  for(let i=0;i<posts.length/2;i++)near(posts[i].level,posts[i+posts.length/2].level)
})

test('a named route rides the boards, leaves the channel wild and exports the same surface to the player',t=>{
  const dir=mkdtempSync(join(tmpdir(),'walk-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const p={...path,points:[[-8,0],[-5,0],[5,0],[8,0]]}
  const map={...world,paths:[p],features:[{...timber,path:p.id,points:undefined,guard}]}
  const layout=compileLayout(map),f=layout.walkways[0]
  assert(!layout.grades&&!layout.nearest(-2,.1))
  const [{summary,samples}]=pathProfiles(map,{},{},{height:()=>-2})
  assert.equal(summary.maxDepth,0)
  near(summary.ascent,.45);near(summary.descent,.57)
  assert.equal(samples.length,f.boards*2)
  const height=deckSurface(f.runs,()=>-2)
  assert(footing(height,[-8,0],[8,0],.25))
  const player={radius:.25,stepHeight:.23,eyeHeight:1.6}
  const scene={world:map,game:{player},ground:{step:.5},solids:[]}
  const data=nav({scene,data:{h:new Float32Array(41**2).fill(-2),nx:41,nz:41},ground:()=>-2},dir,[-16,-12,16,12])
  const surface=deckSurface(data.decks,()=>-2)
  assert.equal(data.solids.length,f.guards.bodies.length)
  assert.equal(data.abutments.length,3)
  for(let i=0;i<320;i++)near(surface(-8+i*.05,.2),height(-8+i*.05,.2))
  near(surface(0,-1),-2)
  near(surface(0,0),1.05)
  assert.equal(readFileSync(join(dir,'floor.f32')).readFloatLE(),-2)
})

test('one assembled GLB fits both bends and treads, sharing paint and leaving no loose source meshes',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'walkway-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  async function box(name,w,h,d,angle=0){
    const doc=new Document({wind:false})
    doc.g.materials.push({pbrMetallicRoughness:{baseColorFactor:[.6,.4,.2,1],metallicFactor:.2}})
    doc.materials.set('timber',0)
    const g=new BoxGeometry(w,h,d).rotateZ(angle).translate(3,5,-2)
    const {position,normal,uv}=g.attributes
    doc.add(asModel({name,parts:[{material:'timber',indices:g.index.array,attributes:{
      POSITION:position.array,NORMAL:normal.array,TEXCOORD_0:uv.array}}]}))
    doc.place(name)
    if(name==='plank')attachPoints(doc,[{position:[3,5,-2],range:2,intensity:6,color:[1,.4,.1]}])
    const file=join(dir,name+'.glb')
    doc.glb(file)
    return decodeProp(readFileSync(file))
  }
  const a=await box('plank',.27,.09,1.7),b=await box('wide',.34,.09,1.7),post=await box('pile',.14,3.4,.14)
  const f=plan(),scene={...world,features:[timber]}
  const importPlan=()=>planEmbeds(join(dir,'map.json'),dir,scene,{radius:.26})
  const p=await importPlan(),m=seatEmbeds(p,scene,ground,4)
  assert.equal(p.models.size,1)
  assert.equal(Object.keys(m.images).length,1)
  assert.equal(m.placements.length,1)
  const q=m.placements[0],model=p.models.get(q.asset)
  assert.equal(q.kind,'walkway')
  assert.deepEqual(q.inputs,{boards:[a.hash,b.hash],timber:post.hash})
  assert.equal(q.support.posts,q.piles.length)
  assert(q.support.exposed>0&&q.support.minSeat>1&&q.support.maxError<.00001)
  assert.equal(q.support.boards,f.boards)
  assert.equal(q.lights.length,Math.ceil(f.boards/2))
  let k=0
  for(const run of f.runs)for(let i=0;i<run.count;i++,k++){
    if(k%2)continue
    const {position:[x,y,z],range}=q.lights[k/2]
    const [u,v]=deckPoint(run,(i+.5)/run.count,0)
    near(x,u);near(z,v)
    assert(Math.abs(y-(run.level+i*run.rise-.045))<1e-6)
    assert.equal(range,2)
  }
  assert.equal(model.triangles,(f.boards+q.piles.length+2*f.runs.length)*12)
  assert.equal(model.paints.get(0).metal,.2)
  assert.equal(model.warnings,0)
  assert.deepEqual(q.matrix[3],[-9,0,-1,1])
  assert.equal(p.key,(await importPlan()).key)
  const shut=await makeWalkway(plan({boardGap:0}),[a,b],post)
  assert.equal(shut.model.hash,model.hash)
  const gap=.008,open=await makeWalkway(plan({boardGap:gap}),[a,b],post)
  assert.notEqual(open.model.hash,model.hash)
  assert.equal(open.model.triangles,model.triangles)
  assert.equal(open.model.meshBytes,model.meshBytes)
  assert.deepEqual(open.piles,shut.piles)
  // Measure the exported edges independently in the frame of the
  // middle run. The two sides of the skew joint must open equally.
  const flat=f.runs[1],[ox,oy,oz]=open.at
  for(let i=0;i<=flat.count;i++)for(const sign of [-1,1]){
    const [x,z]=deckPoint(flat,i/flat.count,sign*flat.half)
    const cuts=new Set()
    for(const {attributes:{POSITION:p}} of open.model.geometry)for(let k=0;k<p.length;k+=3){
      const dx=p[k]+ox-x,dz=p[k+2]+oz-z
      if(Math.hypot(dx,dz)<.05&&Math.abs(p[k+1]+oy-flat.level)<1e-5)
        cuts.add(Math.round((flat.u*dx+flat.v*dz)*1e5))
    }
    assert.deepEqual(cuts,new Set(i&&i<flat.count?[-400,400]:[0]))
  }
  const lights=await makeWalkway(plan({boardGap:gap}),[a],post)
  let j=0
  for(const r of f.runs)for(let i=0;i<r.count;i++){
    const [x,,z]=lights.model.lights[j++].position
    const [px,pz]=deckPoint(r,(i+.5)/r.count,0)
    const shift=r.rise?0:(Number(i>0)-Number(i+1<r.count))*gap/4
    near(x+lights.at[0],px+r.u*shift)
    near(z+lights.at[2],pz+r.v*shift)
  }
  await assert.rejects(makeWalkway(f,[a],post,1000),/mesh bytes/)
  const warped=await box('warped',.3,.09,1.7,.1)
  await assert.rejects(makeWalkway(f,[warped],post),/flat board/)
  await assert.rejects(makeWalkway(f,[a,post],post),/equal thickness/)
  const pole=await box('pole',.14,1.15,.14),rail=await box('rail',2,.12,.08)
  const fitted=plan({path:path.id,points:undefined,guard,support:{...timber.support,braces:true}})
  const extra=await makeWalkway(fitted,[a,b],post,Infinity,{post:pole,rail})
  const {posts,bodies}=fitted.guards
  assert.equal(extra.braces,2*(extra.piles.length-2))
  assert.equal(extra.ties,extra.piles.length/2)
  assert.equal(extra.model.triangles-model.triangles,(extra.ties+extra.braces+posts.length+bodies.length*2)*12)
  assert(extra.maxError<.00001)
  await assert.rejects(makeWalkway(fitted,[a,b],post,Infinity,{post:a,rail}),/guard posts/)
})
