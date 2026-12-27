import test from 'node:test'
import assert from 'node:assert/strict'
import {BoxGeometry,Matrix4,Vector3} from 'three'
import {dresser} from './dresser.mjs'
import {seatLine,clearance,verifyLine} from './line-seat.mjs'
import {fitAttributes,rigidProp} from './prop-fit.mjs'
import {obstacleIndex,lineConflict,touches} from './line-clearance.mjs'
import {compileLayout} from './layout.mjs'
import {wallCollar} from './collar.mjs'

const grid={origin:[-20,-20],width:40,length:40}
const inside=p=>Array.isArray(p)&&p.length===2&&p.every(q=>Number.isFinite(q)&&Math.abs(q)<=20)
const routes=[{id:'bend',points:[[-8,-4],[4,-4],[4,6]]}]
const fence={kind:'line',id:'edge',asset:'post.glb',rail:{asset:'rail.glb',heights:[.54,.95]},
  path:'bend',spacing:2,radius:.16,offset:2,gaps:[[3,5]]}
const line=p=>dresser({...fence,...p},routes,inside)
const approx=(a,b)=>assert(Math.abs(a-b)<1e-6,a+' differs from '+b)

test('a mitred fence follows its road, stays connected at bends and preserves a gate in metres',()=>{
  const {posts,spans,bodies,length}=line()
  approx(length,18)
  assert.deepEqual(posts[0].center,[-8,-2])
  assert.deepEqual(posts.at(-1).center,[2,6])
  const corner=posts.findIndex(p=>Math.abs(p.station-10)<1e-6)
  assert.deepEqual(posts[corner].center,[2,-2])
  assert(spans.some(([a])=>a===corner)&&spans.some(([,b])=>b===corner))
  assert.equal(spans.length,posts.length-2)
  assert.equal(bodies.length,spans.length)
  const before=posts.findLast(p=>p.station<3),after=posts.find(p=>p.station>5)
  approx(before.station+fence.radius,3)
  approx(after.station-fence.radius,5)
  for(const [a,b] of spans){
    assert(posts[b].station-posts[a].station<=2+1e-6)
    assert(posts[a].station>=5||posts[b].station<=3)
  }
})

test('unconnected signs respect trimming, relative facing and explicit points',()=>{
  const a=line({rail:undefined,points:routes[0].points,path:undefined,start:1,end:17,yaw:25,gaps:[]})
  assert.equal(a.spans.length,0)
  assert.equal(a.posts.length,9)
  assert.equal(a.posts[0].yaw,25)
  assert.equal(a.posts.at(-1).yaw,115)
  assert(a.bodies.every(b=>b.asset==='post'&&b.endX===undefined))
  for(const option of [{path:'absent'},{points:[]},{spacing:0},{radius:1.2},{scale:0},{offset:18},
    {gaps:[[3,5],[4,6]]},{gaps:[[3,22]]},{gaps:[[.2,3]]},{rail:{asset:'bad',heights:[]}},
    {rail:{asset:'foo.glb',heights:[1,.8]}},{points:[[1,2],[4,2],[2,2]],path:undefined}])
    assert.throws(()=>line(option))
})

test('a crossing through the middle of a span is blocked and a gate is open across cell seams',()=>{
  const index=obstacleIndex([line()])
  const crossing=x=>({x,z:-11,endX:x,endZ:7,radius:.26})
  assert.equal(index(crossing(-4)),undefined)
  assert.equal(index(crossing(-6)),'edge')
  assert.equal(index({x:-6,z:-1.9,radius:.01}),'edge')
  assert.equal(index({x:-6,z:-1.9,radius:.01,owner:'edge'}),undefined)
  const trail={grid,seed:55,trail:{side:1,width:1.8,offset:1},river:{width:4,fall:0,course:[[-20,0],[20,0]]}}
  const p={x:-1,z:-15,endX:9,endZ:-12,radius:.16}
  assert.equal(lineConflict(trail,{blocker:()=>{}},p),'trail')
  assert.equal(lineConflict(trail,{blocker:()=>'spur'},p),'spur')
  assert(touches(p,{x:4,z:-13.5,radius:.02}))
  assert(!touches(p,{x:4,z:-12,radius:.02}))
})

test('a folded line cannot cross its own span, even with no nearby posts',()=>{
  const points=[[-6,-4],[6,4],[6,-4],[-6,4]]
  const f={points,path:undefined,offset:0,spacing:16,gaps:[]}
  assert.throws(()=>line(f),/crosses itself/)
  const open=line({...f,gaps:[[5,9]]})
  assert.equal(open.spans.length,4)
  const layout=compileLayout({grid,features:[{...fence,...f,gaps:[[5,9]]}]})
  assert.equal(layout.grades,false)
  assert.equal(layout.blocker({x:0,z:0}),'edge')
  assert.equal(layout.cover(0,0).canopy,0)
  assert.equal(layout.cover(0,3).floor,1)
  assert.equal(layout.blocker({x:0,z:0,owner:'edge'}),undefined)
})

function box(w,h,d){
  const g=new BoxGeometry(w,h,d).translate(0,h/2,0)
  return {pivot:[0,0,0],geometry:[{attributes:{POSITION:g.attributes.position.array},indices:g.index.array}]}
}
const assets={post:'p',rail:'r'},models=new Map([['p',box(.18,1.42,.18)],['r',box(2,.1,.09)]])
const floor=(x,z)=>1.2+.22*x-.12*z
const seat=(f=line(),ground=floor)=>seatLine(f,assets,models,ground,grid,4)
test('pitched rail ends meet upright supports exactly on sloped, rotated runs',()=>{
  const f=line({path:undefined,points:[[-4,3],[2,-3],[6,1]],offset:0,gaps:[]})
  const rows=seat(f)
  const report=verifyLine(f,rows,floor,grid,4)
  assert(report.maxError<=.001&&report.minClearance>0&&report.samples>0)
  assert.equal(rows.length,f.posts.length+2*f.spans.length)
  const markers=rows.filter(q=>q.kind==='post')
  for(const p of markers){
    const [x,y,z]=p.at
    assert(y<floor(x,z)-.01)
    assert(p.support.burial>0&&p.support.maxError===0)
  }
  for(const q of rows.filter(p=>p.kind==='rail')){
    const mat=new Matrix4().fromArray(q.cooked.flat())
    const level=f.rail.heights[Number(q.id.split('-').at(-1))]
    assert(q.support.gap>0)
    for(let i=0;i<2;i++){
      const p=markers.find(m=>m.id===q.ends[i])
      const v=new Vector3(i?1:-1,.05,0).applyMatrix4(mat)
      approx(v.x,p.at[0]);approx(v.y,p.level+level);approx(v.z,p.at[2])
    }
  }
})

test('a delivered rail cannot slide off its post and a post cannot hover above the final page',()=>{
  const f=line()
  const floating=seat(f)
  floating[0].cooked[3][1]+=.008
  assert.throws(()=>verifyLine(f,floating,floor,grid,4),/floating post/)
  const skew=seat(f)
  skew.at(-1).cooked[3][2]-=.045
  assert.throws(()=>verifyLine(f,skew,floor,grid,4),/Unseated rail/)
  assert.throws(()=>verifyLine(f,seat(f).slice(1),floor,grid,4),/Missing post/)
})

test('Thrum draws stay rigid and reuse a cooked section for each matching span',()=>{
  const f=line(),rows=seat(f).filter(p=>p.kind==='rail')
  const {POSITION:p}=models.get('r').geometry[0].attributes
  const n=Float32Array.from(p,(_,i)=>i%3===2?0:Math.SQRT1_2)
  const normals=n.slice(),points=p.slice(),keys=new Set()
  for(const row of rows){
    const {ratio,matrix,key}=rigidProp(row)
    keys.add(key)
    const {POSITION,NORMAL}=fitAttributes({POSITION:p,NORMAL:n},ratio)
    const original=new Matrix4().fromArray(row.cooked.flat()),cooked=new Matrix4().fromArray(matrix.flat())
    const axis=new Vector3().setFromMatrixScale(cooked)
    approx(axis.x,axis.y);approx(axis.y,axis.z)
    for(let i=0;i<p.length;i+=3){
      const a=new Vector3().fromArray(p,i).applyMatrix4(original)
      const b=new Vector3().fromArray(POSITION,i).applyMatrix4(cooked)
      assert(a.distanceTo(b)<1e-6)
      const v=new Vector3().fromArray(NORMAL,i)
      approx(v.length(),1)
      approx(v.dot(new Vector3(ratio,-1,0)),0)
    }
  }
  assert(keys.size>1&&keys.size<=f.spans.length)
  assert.deepEqual(p,points);assert.deepEqual(n,normals)
})

test('rail clearance includes interior grid vertices, split diagonals, pitch and top clearance',()=>{
  const footprint={x:1.06,z:1.02,u:.8,v:.6,half:.78,width:.23}
  const surface=(x,z)=>Math.max(0,1.5-8*Math.hypot(x-1,z-1))
  approx(clearance(grid,4,surface,footprint).max,1.5)
  const f=line({gaps:[]})
  assert.throws(()=>seat(f,(x,z)=>Math.max(0,1.1-9*Math.hypot(x+7,z+2))),/cuts the ground/)
  assert.throws(()=>seat(line({radius:.1})),/outside its radius/)
  assert.throws(()=>seat(line({rail:{...fence.rail,heights:[1.5]}})),/above its support/)
  assert.throws(()=>seat(line({rail:{...fence.rail,heights:[.55,.59]}})),/overlaps the rail/)
})

const wall={asset:'panel.glb',height:.32,step:.27,datum:-.15,cap:.085}
const masonry=opt=>line({asset:'pier.glb',rail:undefined,wall,radius:.35,spacing:2.5,gaps:[[3,5]],...opt})
const stone=new Map([['pier',box(.46,2.7,.46)],['face',box(2,2.6,.34)]])
const panels=(f,ground=floor)=>seatLine(f,{post:'pier',panel:'face'},stone,ground,grid,4)

test('a wall steps in whole courses and buries every corner while admitting a gate',()=>{
  const f=masonry(),rows=panels(f),seen=new Set()
  const result=verifyLine(f,rows,floor,grid,4)
  assert.equal(result.panels,f.spans.length)
  assert.equal(result.rails,0)
  assert(result.minSeat>=.01&&result.minExposure>=wall.height&&result.maxError<.00001)
  assert(f.bodies.every(p=>p.asset==='panel'))
  assert.equal(obstacleIndex([f])({x:-4,z:-2,radius:.7}),undefined)
  assert.equal(obstacleIndex([f])({x:-6,z:-2,radius:.7}),'edge')
  for(const p of rows.filter(p=>p.kind==='panel')){
    const level=(p.support.top-wall.datum)/wall.step
    approx(level,Math.round(level))
    seen.add(Math.round(level))
    const {ratio,matrix}=rigidProp(p)
    const scale=new Vector3().setFromMatrixScale(new Matrix4().fromArray(matrix.flat()))
    approx(scale.x,scale.z)
    approx(ratio,p.support.footprint.half)
    for(const id of p.ends){
      assert(rows.find(q=>q.id===id).support.top>=p.support.top+wall.cap-1e-6)
    }
  }
  assert(seen.size>2)
})

test('a coping limit propagates up and down a run but stops at a gate',()=>{
  const shape={points:[[-10,0],[12,0]],path:undefined,offset:0,gaps:[[10,12]],spacing:2,
    wall:{...wall,height:.25,step:.15}}
  const bed=x=>x<0?Math.max(0,1.05-.38*Math.abs(x+5)):.11
  const raw=panels(masonry(shape),bed).filter(p=>p.kind==='panel')
  const required=raw.map(p=>p.support.top)
  for(const maxCourseChange of [0,1,2]){
    const f=masonry({...shape,wall:{...shape.wall,maxCourseChange}})
    const rows=panels(f,bed),spans=rows.filter(p=>p.kind==='panel')
    const result=verifyLine(f,rows,bed,grid,4)
    assert(result.minSeat>.01&&result.maxError<.00001)
    for(const [i,p] of spans.entries()){
      const top=Math.max(...required.map((h,j)=>Math.sign(raw[j].at[0])===Math.sign(p.at[0])?
        h-Math.abs(i-j)*maxCourseChange*shape.wall.step:-Infinity))
      approx(p.support.top,top)
    }
    assert(spans[0].support.top>=required[0])
    assert(spans.at(-1).support.top<spans[2].support.top)
  }
  for(const maxCourseChange of [-1,.5,'1',null])assert.throws(()=>masonry({wall:{...wall,maxCourseChange}}))
})

test('a hump between piers sets the coping and a hollow under a panel rejects the run',()=>{
  const f=masonry({points:[[-1,0],[1,0]],path:undefined,offset:0,gaps:[]})
  const high=(x,z)=>Math.max(0,1.02-5*Math.hypot(x,z))
  const rows=panels(f,high)
  const report=verifyLine(f,rows,high,grid,4)
  assert(report.minExposure>=wall.height)
  const panel=rows.at(-1)
  assert(panel.support.top>=1.02+wall.height)
  panel.cooked[3][1]+=.008
  assert.throws(()=>verifyLine(f,rows,high,grid,4),/Misplaced wall/)
  assert.throws(()=>panels(f,(x,z)=>-4*high(x,z)),/exposed base/)
  assert.throws(()=>panels(masonry({wall:{...wall,scale:1.75}})),/width of each pier/)
  assert.throws(()=>panels(masonry({wall:{...wall,height:3}})),/exposed base/)
  for(const option of [{rail:fence.rail},{wall:null},{wall:{...wall,step:0}},{wall:{...wall,cap:-1}},
    {wall:{...wall,datum:Infinity}},{wall:{...wall,asset:'panel.obj'}},{wall:{...wall,heights:[2]}}])
    assert.throws(()=>masonry(option))
})

test('ordered game modules alternate across turns and keep their own scale, pivot and bearing',()=>{
  const f=masonry({asset:['b.glb','c.glb'],wall:{...wall,asset:['wall-a.glb','wall-b.glb']}})
  const stock=new Map([...stone,['b',box(.39,2.52,.38)],['c',box(2.4,3.21,.32)]])
  const rows=seatLine(f,{post:['pier','b'],panel:['face','c']},stock,floor,grid,4)
  const result=verifyLine(f,rows,floor,grid,4)
  assert(result.minSeat>.01&&result.maxError<.00001)
  assert.deepEqual(rows.slice(0,4).map(q=>q.asset),['pier','b','pier','b'])
  assert.deepEqual(rows.slice(result.posts,result.posts+4).map(q=>q.asset),['face','c','face','c'])
  assert.throws(()=>line({asset:[]}))
  assert.throws(()=>line({rail:{...fence.rail,asset:['beam.glb','beam.obj']}}))
  assert.throws(()=>masonry({wall:{...wall,asset:[null]}}))
})

test('wall gravel crosses a page seam without duplication and live cover needs soil',()=>{
  const f=masonry()
  function grow(bounds,depth=1,density=1){
    const placed=[]
    wallCollar(f,bounds,{stock:{rock:[1,3],fern:[1],tuft:[0],sorrel:[2],litter:[1]},margin:()=>.1,seed:8593,
      bank:()=>({dy:1,y:1,slope:.18,dx:.18,dz:0,clearance:2}),soil:()=>({soilDepth:depth,bedrock:0,wetness:.5,fertility:.61}),
      density:()=>density,put:(...p)=>placed.push(p)})
    return placed
  }
  const full=[-20,-20,20,20],all=grow(full)
  assert(all.length>50&&all.some(([,asset])=>asset.startsWith('tuft')))
  const byId=([a],[b])=>a<b?-1:a>b?1:0
  assert.deepEqual([...grow([0,-20,20,20]),...grow([-20,-20,0,20])].sort(byId),all.sort(byId))
  assert.equal(new Set(all.map(p=>p[0])).size,all.length)
  assert(grow(full,0).every(([,asset])=>/^(rock|litter)-/.test(asset)))
  assert.deepEqual(grow(full,1,0),[])
})
