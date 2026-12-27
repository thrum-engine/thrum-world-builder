import test from 'node:test'
import assert from 'node:assert/strict'
import {compileLayout,gradeLayout,layoutFor,trailEdge} from './layout.mjs'
import {pathProfiles,traverse,sightline} from './path-profile.mjs'
import {survey,sample} from './survey.mjs'
import {measurePads} from './support.mjs'
import {embed} from './embed.mjs'
import {checkIssues} from './problems.mjs'
import {regionInputs} from './regions.mjs'
import {earthwork} from './landforms.mjs'

const grid={origin:[-16,-16],width:32,length:32,step:1}
const trail={enabled:false,offset:99,width:1,side:1}
const river={enabled:false,datum:-80,course:[[-16,0],[16,0]],width:0,depth:0,fall:0}
const track={id:'high',width:2,points:[[-12,0],[0,0],[12,0]],shoulder:2}
const branch={id:'fork',width:3,kind:'road',points:[[0,0],[0,-9],[7,-9],[3,-5]]}
const world={seed:42,grid,trail,river,paths:[track,branch]}
const terrain=(f,w=world)=>survey(w,{h:Float32Array.from({length:33*33},(_,i)=>f(i%33-16,Math.floor(i/33)-16))})
const index=(x,z)=>x+16+33*(z+16)

test('open paths have round ends, signed tread distance and order-independent grading',()=>{
  const data=terrain((x,z)=>x*.25+z),before=data.h.slice()
  const graded=gradeLayout(world,data)
  assert.deepEqual(data.h,before)
  assert.deepEqual(gradeLayout({...world,paths:[branch,track]},data),graded)
  assert.equal(graded[index(-8,1)],-2)
  assert.equal(graded[index(-8,2)],-1)
  assert.equal(graded[index(-8,3)],1)
  assert.equal(graded[index(-8,5)],before[index(-8,5)])
  assert.equal(graded[index(0,0)],0)
  assert.equal(trailEdge(world,{},-13,0),0)
  assert.equal(trailEdge(world,{},-14,0),1)
  assert.equal(trailEdge(world,{},0,-6),-1.5)
  assert(Math.abs(trailEdge(world,{},5,-7)+1.5)<1e-10)
  assert.equal(data.surface[index(-4,0)]&255,0)
  const legacy={...world,trail:{enabled:true,width:3}}
  assert.equal(trailEdge(legacy,{path:10},10,12),-1.5)
})

test('crossing cylinders, parallel logs and trunks use the full swept footprint',()=>{
  const {blocker}=layoutFor(world)
  assert.equal(blocker({x:-6,z:-5,endX:-6,endZ:5,radius:.1}),'high')
  assert.equal(blocker({x:-8,z:1.3,endX:-3,endZ:1.3,radius:.4}),'high')
  assert.equal(blocker({x:-9,z:1.2,radius:.31}),'high')
  assert.equal(blocker({x:-9,z:1.32,radius:.31}),undefined)
  assert.equal(blocker({x:-15,z:1.1,endX:-14,endZ:1.1,radius:.4}),undefined)
})

test('a rotated pad has a level interior, smooth skirt and priority over a visiting path',()=>{
  const pad={id:'camp',kind:'pad',center:[-7,1],size:[8,4],yaw:90,elevation:5,feather:2}
  const w={...world,features:[pad,{id:'opening',kind:'meadow',center:[8,9],radius:3},
    {id:'look',kind:'sightline',width:3,points:[[3,3],[8,4]]}]}
  const before=terrain((x,z)=>x+z,w)
  const h=gradeLayout(w,before)
  assert.equal(h[index(-7,0)],5)
  assert.equal(h[index(-7,4)],5)
  assert.equal(h[index(-7,6)],2)
  assert.equal(h[index(-7,7)],0)
  const {cover}=layoutFor(w)
  assert.equal(cover(-6,4).level,1)
  assert.equal(cover(-7,6).level,.5)
  assert.equal(cover(5,3).canopy,0)
  assert.equal(cover(8,9).meadow,1)
  assert.equal(cover(8,9).floor,1)
  assert.throws(()=>gradeLayout({...w,features:[pad,{...pad,id:'again'}]},before),/Overlapping/)
})

test('a rotated pad stays level through every boundary triangle at survey and delivery densities',()=>{
  const parcel={kind:'parcel',id:'lot',center:[11,10],size:[2,2]}
  for(const [kind,yaw,resolution] of [['pad',-23,4],['plaza',19,2],['terrace',46,8],['pad',137,4]]){
    const pad={kind,id:'table',center:[.21,-.37],size:[6,5],yaw,feather:2}
    const w={...world,features:[pad,parcel]}
    const data=terrain((x,z)=>3+.3*x-.2*z,w)
    const graded={...data,h:gradeLayout(w,data)},coarse=(x,z)=>sample(graded,w,x,z)
    const {footprints}=layoutFor(w)
    const survey=measurePads(footprints,grid,coarse)
    assert.equal(survey.length,1)
    assert(survey[0].maxError<1e-6)
    const spec={seed:183,understory:{},ground:{resolution,relief:.55,weathering:.91},floor:{density:{}}}
    const {ground}=embed(spec,w,{registry:{}},[],coarse,[-6,-6,6,6])
    assert.notEqual(ground(5.5,4.5),coarse(5.5,4.5))
    const [row]=measurePads(footprints,grid,coarse,ground,resolution)
    assert.equal(row.areaM2,30)
    assert(row.samples>survey[0].samples)
    assert(row.maxError<1e-6)
    // A later bump inside the footprint must be caught even if the
    // centre and all four corners still agree with the graded height.
    const altered=(x,z)=>ground(x,z)+(x===1&&z===1?.01:0)
    const pads=measurePads(footprints,grid,coarse,altered,resolution)
    const [problem]=checkIssues({pads})
    assert.equal(problem.code,'PAD_LEVEL')
    assert.equal(problem.path,'features/table')
    assert(Math.abs(problem.actual-.01)<1e-6)
  }
})

test('small pads between nodes lock just the needed triangles, even with a narrow feather',()=>{
  const pad={id:'plinth',kind:'pad',center:[.7,.3],size:[.2,.2],feather:.1,yaw:25,elevation:4}
  const w={...world,paths:[],features:[pad]},data=terrain(()=>1,w)
  const h=gradeLayout(w,data)
  const flat=[]
  h.forEach((v,k)=>{if(v===4)flat.push(k)})
  assert.deepEqual(flat,[index(0,0),index(1,0),index(1,1)])
  assert.throws(()=>compileLayout({...w,features:[{...pad,center:[15.99,0]}]}),/outside the survey/)
  const neighbour={...pad,id:'other',center:[.3,.7]}
  assert.throws(()=>gradeLayout({...w,features:[pad,neighbour]},data),/Overlapping/)
})

test('water requires a declared ford, preserves submerged heights and reports wading limits',()=>{
  const w={...world,paths:[track],river:{...river,enabled:true,datum:0,width:6}}
  const data=terrain(x=>Math.abs(x)-1,w)
  assert.throws(()=>gradeLayout(w,data),/enters water/)
  const ford={...w,paths:[{...track,crossing:'ford'}]}
  const h=gradeLayout(ford,data)
  assert.equal(h[index(0,0)],-1)
  const pad={id:'jetty',kind:'pad',center:[4,0],size:[3,3],feather:5,elevation:2}
  const byBank={...ford,features:[pad]}
  assert.equal(gradeLayout(byBank,data)[index(0,0)],-1)
  assert.throws(()=>gradeLayout({...byBank,features:[{...pad,center:[1,0]}]},data),/pad enters water/)
  const [{summary}]=pathProfiles(ford,{...data,h},{maxGrade:3,wadingDepth:.4})
  assert.equal(summary.maxDepth,1)
  assert.equal(summary.issues.find(i=>i.code==='depth').actual,1)
  assert.equal(sightline(ford,data,{name:'ford',x:0,z:0,height:2,yaw:0,pitch:-45}).hit,'water')
})

test('grade probes split at diagonals, respect the stricter limit and test the player edges',()=>{
  const cuts=[]
  traverse(grid,[.2,.7],[.9,.7],(x,z)=>cuts.push([x,z]))
  assert.equal(cuts.length,3)
  assert(Math.abs(cuts[1][0]-.7)<1e-8)
  const w={...world,paths:[{...track,maxGrade:.32}]}
  const data=terrain((x,z)=>z===1&&x===3?1:0,w)
  const [{summary,samples}]=pathProfiles(w,data,{radius:.25,maxGrade:.5})
  assert.equal(summary.maxGrade,1)
  assert.equal(summary.issues[0].limit,.32)
  assert.equal(summary.ascent,0)
  assert(samples.some(p=>p.blocked))
  const [{summary:fine}]=pathProfiles(w,data,{maxGrade:.2,radius:.25},{
    resolution:4,height:(x,z)=>Math.max(0,.1-Math.abs(x-3.25)*.4)})
  assert.equal(fine.maxGrade,.4)
  assert.equal(fine.issues[0].limit,.2)
})

test('a level traverse across an unwalkable cross slope fails the same foot test as navigation',()=>{
  const w={...world,paths:[track]},data=terrain((x,z)=>1.4*z,w)
  const [{summary}]=pathProfiles(w,data,{radius:.24,maxGrade:1})
  assert.equal(summary.maxGrade,0)
  assert.deepEqual(summary.issues,[{code:'footing',path:'high',at:[-12,0],actual:1.4,limit:1}])
})

test('reject malformed layouts before sampling a field',()=>{
  for(const path of [{...track,id:'trail'},{...track,width:0},{...track,points:[[0,0],[0,0]]},
    {...track,points:[[0,0],[17,0]]},{...track,shoulder:-1},{...track,widht:2},{...track,maxGrade:NaN}])
    assert.throws(()=>compileLayout({...world,paths:[path]}))
  assert.throws(()=>compileLayout({...world,features:[{id:'fork',kind:'clearing',center:[0,0],radius:2}]}),/Duplicate/)
  const cluster={kind:'boulders',id:'bank',center:[5,5],radius:4}
  for(const entry of [{count:2.5},{count:65},{scale:4},{radius:0},{yaw:Infinity},{feather:4}])
    assert.throws(()=>compileLayout({...world,features:[{...cluster,...entry}]}))
})

test('local edits invalidate only regions inside the layout influence',()=>{
  const buffer=new Uint8Array(4*11*11)
  const stand={solids:[],context:{buffer,land:{buffer},meta:{origin:[0,0],step:10,nx:11,nz:11}}}
  const hashes=survey=>{
    const blocks=[[0,0,10,10],[80,80,90,90]].map(rect=>({rect,major:[]}))
    regionInputs({recipe:{},survey},stand,blocks,[])
    return blocks.map(b=>b.hash)
  }
  const old=hashes({})
  for(const survey of [{paths:[track]},{features:[{id:'level',kind:'pad',center:[5,5],size:[5,3]}]}]){
    const next=hashes(survey)
    assert.notEqual(old[0],next[0])
    assert.equal(old[1],next[1])
  }
  const h=new Float32Array(101**2)
  stand.terrain={h,nx:101,nz:101}
  const survey={grid:{origin:[0,0]},paths:[track]}
  const before=hashes(survey)
  h[25*101+25]=.25
  const after=hashes(survey)
  assert.notEqual(after[0],before[0])
  assert.equal(after[1],before[1])
})

test('rotated reserves test full cylinders and logs while allowing open ground at the corners',()=>{
  const f={id:'court',kind:'parcel',center:[1,0],size:[6,2],yaw:45}
  const {blocker}=compileLayout({...world,paths:[],features:[f]})
  assert.equal(blocker({x:1,z:0,radius:.1}),'court')
  assert.equal(blocker({x:-6,z:7,endX:8,endZ:-7,radius:.02}),'court')
  assert.equal(blocker({x:-1,z:2,radius:.2}),undefined)
  assert.equal(blocker({x:1,z:1.6,radius:.2}),'court')
  assert.equal(blocker({x:1,z:1.6,radius:.1}),undefined)
})

test('a ledge has a steep face, a tapering back and a dry shelf that can carry a level pad',()=>{
  const f={id:'rim',kind:'ledge',points:[[-9,0],[0,0],[9,0]],width:4,rise:3,face:'right',feather:5}
  const land={...world,paths:[],features:[f]}
  const data=terrain(()=>2,land),h=gradeLayout(land,data)
  assert.equal(h[index(0,0)],5)
  assert(h[index(-2,-3)]>h[index(-2,3)]+1.6)
  assert.equal(h[index(0,7)],2)
  assert.equal(h[index(16,0)],2)
  const reversed={...f,points:[...f.points].reverse(),face:'left'}
  assert.deepEqual(gradeLayout({...land,features:[reversed]},data),h)
  const pad={id:'table',kind:'pad',center:[-2,0],size:[3,2]}
  const field=gradeLayout({...land,features:[pad,f]},data)
  assert.equal(field[index(-3,1)],5)
  assert.deepEqual(gradeLayout({...land,features:[f,pad]},data),field)
  const wet={...land,river:{...river,enabled:true,datum:0,width:3}}
  const cross=terrain(x=>Math.abs(x)-1,wet)
  assert.equal(gradeLayout(wet,cross)[index(0,0)],-1)
  assert.throws(()=>gradeLayout(wet,terrain(()=>-1,wet)),/needs dry ground/)
  assert.throws(()=>compileLayout({...land,features:[{...f,face:'north'}]}),/left or right/)
  assert.throws(()=>compileLayout({...land,features:[{...f,width:.5}]}),/width/)
  assert.throws(()=>compileLayout({...land,features:[{...f,rise:0}]}),/rise/)
})

test('earthwork splits opposing cut and fill inside each 00–11 survey triangle',()=>{
  const ground={h:new Float32Array(4),nx:2,nz:2}
  assert.deepEqual(earthwork(ground,[1,-1,-1,-1]),{areaM2:1,cutM3:.417,fillM3:.083,maxCutM:1,maxFillM:1})
  assert.deepEqual(earthwork(ground,[-1,1,1,1]),{areaM2:1,cutM3:.083,fillM3:.417,maxCutM:1,maxFillM:1})
  assert.deepEqual(earthwork(ground,[0,3,0,0],2),{areaM2:2,cutM3:0,fillM3:2,maxCutM:0,maxFillM:3})
  assert.throws(()=>earthwork(ground,[0,Infinity,0,0]),/finite/)
})
