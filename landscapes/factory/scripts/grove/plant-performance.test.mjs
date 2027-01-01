import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {growLevels,growSpecies,SHARED_HELPERS} from './archetypes.mjs'
import {ringSides} from './branch-family.mjs'
import {fineShoot} from './fine-shoot.mjs'
import {LeafSpace} from './leaf-space.mjs'
import {Surface} from './mesh.mjs'
import {ATLAS_GROUPS,SPECIES} from './species-registry.mjs'
import {compilePnwAtlases} from './botanical-atlas.mjs'
import {fitMargins,traceBlades} from './blade-fit.mjs'
import {Document} from './gltf.mjs'
import {library} from './read.mjs'
import {maskCoverage,plantPerformance} from './plant-performance.mjs'
import {woodDistances} from './sdk/wood-budget.mjs'
import {fragmentation,masks,project} from './outline.mjs'
import {checkContinuity} from './macro-inspect.mjs'
import {thinSprays} from './thin-sprays.mjs'
import {windAllowance,windSample,windFrame} from './sdk/bend.mjs'
import {growInSituHeroTree,growInSituNurseFlora} from './in-situ.mjs'
import {mix,point} from './math.mjs'
import sharp from 'sharp'

test('one sheet can feed concurrent builds without making either folder part of the cache',async t=>{
  const dirs=['a','b'].map(id=>mkdtempSync(join(tmpdir(),'grove-sheet-'+id+'-')))
  t.after(()=>dirs.forEach(dir=>rmSync(dir,{recursive:true,force:true})))
  const paint=dir=>compilePnwAtlases(dir,['pnw-bark'])
  const [a,b]=await Promise.all(dirs.map(paint))
  assert.deepEqual(a,b)
  const [first,second]=dirs.map(dir=>join(dir,a['pnw-bark'].file))
  const original=readFileSync(first)
  assert.deepEqual(original,readFileSync(second))
  writeFileSync(first,'edited')
  assert.deepEqual(original,readFileSync(second))
  await paint(dirs[0])
  assert.deepEqual(original,readFileSync(first))
})

test('fitting a subrectangle reuses its folded outline without including a neighbour in the same tile',async()=>{
  const data=Buffer.alloc(64*64*4)
  for(let y=2;y<30;y++)for(const x of [6,7,8,17,29])data[(y*64+x)*4+3]=255
  const buf=await sharp(data,{raw:{width:64,height:64,channels:4}}).png().toBuffer()
  const {margins}=await traceBlades(buf)
  const left=[0,0,.25,.5],right=[.25,0,.5,.5]
  const a=margins(0,left,2),b=margins(0,right,2)
  margins(2,[0,.5,.25,1],2) // another tile in this column
  margins(0,[0,0,.5,.5],2) // another chart in this tile
  assert.strictEqual(a,margins(0,[...left],2))
  assert.strictEqual(b,margins(0,[...right],2))
  assert(a.every(([l,r])=>l>.2&&r<.75))
  assert(b.every(([l,r])=>l===0&&r===1))
  assert.notStrictEqual(a,margins(0,left,1))
})

test('folded cutouts enclose opaque texels and the midrib, including an asymmetric tip across a fold',()=>{
  const cloud=[[0,.48,.53],[.08,.48,.53],[.16,.19,.74],[.36,.19,.74],
    [.49,.14,.81],[.52,.14,.81],[.68,.37,.71],[.79,.37,.71],[.94,.48,.6],[1,.48,.6]]
  for(const rows of [1,2,3,4]){
    const margins=fitMargins(cloud,rows)
    assert.equal(margins.length,rows+1)
    for(const [a,b] of margins)assert(a>=0&&a<.5&&b>.5&&b<=1)
    for(let i=0;i<cloud.length;i+=2){
      const [y,a,b]=cloud[i],end=cloud[i+1][0]
      for(let j=0;j<=32;j++){
        const f=rows*mix(y,end,j/32),k=Math.min(rows-1,Math.floor(f))
        assert(mix(margins[k][0],margins[k+1][0],f-k)<=a+1e-6)
        assert(mix(margins[k][1],margins[k+1][1],f-k)>=b-1e-6)
      }
    }
  }
})

test('only overlapping sprays retire and every terminal retains its minimum on both cheaper meshes',()=>{
  const place=(origin,lock=false)=>({origin,along:point(0,1,0),across:point(1,0,0),normal:point(0,0,1),
    options:{arc:0,turn:0,cup:.02},lock})
  const pins=[point(-1,0,0),point(1,0,0),point(0,0,1)]
  const cards=pins.flatMap(p=>Array.from({length:6},(_,i)=>place(p,i===0)))
  const exposed=place(point(4,4,4))
  cards.push(exposed)
  thinSprays(cards,{perTip:2,protect:cards[1],mid:.18,far:.8})
  assert(cards.some(c=>c.dropAt===1)&&cards.some(c=>c.dropAt===2))
  assert(!exposed.dropAt&&!cards[1].dropAt)
  assert(cards.every(c=>!c.lock||!c.dropAt))
  for(const pin of pins)for(const level of [1,2])
    assert(cards.filter(c=>c.origin===pin&&level<(c.dropAt??3)).length>=2)
})

test('a spray exposed from only one oblique view still fills its gap',()=>{
  const place=(origin,lock)=>({origin,along:point(0,1,0),across:point(0,0,1.3),normal:point(1,0,0),
    options:{arc:0,turn:0,cup:0},lock})
  // Translating along each of the first six sight lines hides the
  // centre spray in all but the last (z,x+y) projection.
  const shields=[[0,0,3],[3,0,0],[0,3,0],[3,0,-3],[3,0,3],[0,3,3]]
  for(const closed of [true,false]){
    const centre=place(point(0,0,0),false)
    const cards=Array.from({length:18},(_,i)=>place(point(...shields[i%6]),true))
    if(closed)cards.push(place(point(3,-3,0),true))
    thinSprays([centre,...cards],{mid:.4,far:.8})
    assert.equal(centre.dropAt,closed?1:undefined)
  }
})

test('a thinner shaft can lose sides only within the radial allowance',()=>{
  for(const [sides,trunk] of [[13,true],[7,true],[7,false],[5,false],[3,false]]){
    let previous=sides
    for(const radius of [.4,.09,.04,.019,.005]){
      const allowance=.003
      const n=ringSides(sides,radius,allowance,trunk)
      assert(n>=Math.max(trunk?5:3,sides-(trunk?3:2))&&n<=previous)
      assert((Math.cos(Math.PI/sides)-Math.cos(Math.PI/n))*radius<=allowance)
      previous=n
    }
    if(sides>3)assert(previous<sides)
  }
})

// Reduced alder sprays use one row, except for a height-setting bend.
// Compare the two outer tips in rest space as well as their motion,
// texture coordinates and the wind weights on the supporting twig.
function sprayTips(model,material){
  const {p,wind,i,uv}=model.part(material),tips=new Map()
  for(let ix=0,base=0;ix<i.length;){
    const faces=i[ix+2]===base+2?2:i[ix+4]===base+4?7:3
    const end=base+(faces===7?8:2+faces)
    assert(i.slice(ix,ix+3*faces).every(k=>k>=base&&k<end))
    const key=p.slice(3*(end-2),3*end).map(v=>Math.round(v*1e5)).join()
    const pin=wind.slice(4*base,4*(base+1))
    tips.set(key,{faces,pin,wind:wind.slice(4*(end-2),4*end),uv:uv.slice(2*(end-2),2*end)})
    ix+=3*faces
    base=end
  }
  assert.equal(tips.size,model.tags.growth.sprays)
  return tips
}

test('fresh alder crowns only shed sprays and folds, keeping each surviving shoot in phase',()=>{
  const env={supportFloor:(x,z)=>x*.09-z*.16,boughScale:(x,y,z,dx)=>dx>0?.77:1.04}
  const stock=SPECIES.alder
  for(const [seed,h,w] of [['sunbank',.9,1.08],['floodway',1.08,.9]]){
    const sp={...stock,family:{seed},forms:stock.forms.map(f=>({...f,height:f.height*h,reach:f.reach*w}))}
    for(const v of sp.variants){
      const batch={...SHARED_HELPERS,growth:{}}
      const [middle,far]=[1,2].map(lod=>sp.grow(sp,v,lod,env,batch))
      assert.deepEqual(far,sp.grow(sp,v,2,env,SHARED_HELPERS))
      assert.deepEqual(middle.tags.supports,far.tags.supports)
      for(const m of [middle,far])assert.equal(m.tags.junctions.unverified,0)
      const before=sprayTips(middle,sp.foliageMat),after=sprayTips(far,sp.foliageMat)
      assert(after.size<before.size)
      for(const [key,{faces,...motion}] of after){
        const kept=before.get(key)
        assert(kept&&kept.faces>=faces,seed+' v'+v+' grew a new spray or fold')
        assert.deepEqual({...motion,faces:kept.faces},kept)
      }
    }
  }
})

test('a flowering lateral cannot change the wind period when the bloom retires',()=>{
  const stock=SPECIES.salmonberry
  const sp={...stock,family:{seed:'marsh-521'},forms:stock.forms.map(f=>({...f,height:f.height*.94,reach:f.reach*.95}))}
  const levels=[0,1,2].map(lod=>sp.grow(sp,1,lod,null,SHARED_HELPERS))
  const heights=levels.map(m=>Math.max(...m.parts().map(({p})=>Math.max(...p.filter((_,i)=>i%3===1)))))
  assert(levels[0].tags.inspect.some(i=>i.name==='3d-blossom'))
  assert(levels[0].tags.inspect.some(i=>i.name==='3d-berry'))
  assert.equal(heights[0],heights[1])
  assert.equal(heights[0],heights[2])
})

test('a bent alder spray on a crowded bank keeps the high point between its base and tip',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-crest-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const stock=SPECIES.alder,atlas=ATLAS_GROUPS[stock.atlas[0]]
  await compilePnwAtlases(dir,[stock.atlas[0]])
  const env={...await traceBlades(join(dir,atlas.file),atlas.traceGrid),
    supportFloor:(x,z)=>x*.12-z*.23,boughScale:(x,y,z,dx)=>dx>0?.77:1.04}
  const sp={...stock,family:{seed:'growth-93'},forms:stock.forms.map(f=>({...f,height:f.height*.94,reach:f.reach*.95}))}
  const levels=[0,1,2].map(lod=>sp.grow(sp,1,lod,env,SHARED_HELPERS))
  const crests=levels.map(m=>{
    const {p,wind}=m.part(sp.foliageMat)
    let best=0
    for(let i=1;i<p.length/3;i++)if(p[i*3+1]>p[best*3+1])best=i
    return {point:p.slice(3*best,3*best+3),wind:wind.slice(4*best,4*best+4)}
  })
  assert.deepEqual(crests[0],crests[1])
  assert.deepEqual(crests[0],crests[2])
})

test('one reusable pair of wind uniforms drives a whole model through a turn and a full cycle',()=>{
  const frame=new Float32Array(8),next=new Float32Array(8)
  const stem=[255,0,0,0],p=[0,2,0],rest=[0,0,0,0],v=[]
  for(const speed of [0,.025,.05,12,30])for(const time of [0,.25,17,63.75]){
    const phase=.31
    assert.equal(windFrame(2,speed,time,phase,0,frame),frame)
    windSample(2,speed,time,phase)(p,stem,0,v)
    assert(v.every((x,i)=>frame[i]===Math.fround(x)))
    windFrame(2,speed,time+64,phase,0,next)
    assert.deepEqual(frame,next)
    windFrame(2,speed,time,phase,Math.PI/2,next)
    assert(Math.abs(next[0]+frame[2])+Math.abs(next[2]-frame[0])<1e-6)
    assert.equal(next[1],frame[1])
    assert.equal(next[3],frame[3])
    windSample(2,speed,time,phase,Math.PI/2)(p,rest,0,v)
    assert(v.every(x=>x===0))
  }
  assert.throws(()=>windFrame(0,10,0),RangeError)
  assert.throws(()=>windFrame(1,10,0,.1,Infinity),RangeError)
  assert.throws(()=>windFrame(1,10,0,.1,0,new Float32Array(4)),RangeError)
})

test('the horizontal wind reservation covers every phase, with no displacement of a painted foot',()=>{
  assert.equal(windAllowance(0,2,.1,1,true),1.24)
  assert.equal(windAllowance(0,2,0,1,true),0)
  assert(windAllowance(18,2,1,1,true)>1.24)
  const p=[.1,-.04,.2,.3,1,.5],paint=[0,0,0,255,170,213,218,58],o=[]
  for(const speed of [0,.03,.05,12,18,40,150])for(const phase of [0,.15,.8])for(let t=0;t<64;t+=.31){
    const sample=windSample(1,speed,t,phase)
    sample(p,paint,0,o)
    assert(o.every(x=>x===0))
    sample(p,paint,1,o)
    assert(Math.hypot(o[0],o[2])<=windAllowance(speed,1,170/255,218/255))
    if(speed<.05)assert(o.every(x=>x===0))
  }
})

test('a rotated and scaled riverside alder finds the same opening, supports and neighbours',()=>{
  const site={speciesId:'alder',variant:1,x:-3,z:2,scale:1.3}
  function plant(yaw){
    const queries=[],floors=[],parts={}
    const c=Math.cos(yaw),s=Math.sin(yaw)
    const local=(x,z)=>[(x+3)*c+(z-2)*s,(z-2)*c-(x+3)*s]
    const env={
      ground(x,z){const [u,v]=local(x,z);floors.push([u,v]);return 2+.18*u-.21*v},
      lightAt:()=>({x:.5*c,z:.5*s,sky:.77}),
      trunkRepel(x,z){const [u,v]=local(x,z);queries.push([u,v]);return u>.3}
    }
    const result=growInSituHeroTree({...site,yaw},env,parts)
    return {result,queries,floors}
  }
  const a=plant(0),b=plant(.97)
  assert(a.result.pruned>0)
  assert.deepEqual(a.result,b.result)
  for(const key of ['queries','floors']){
    assert(a[key].length>=5)
    assert.equal(a[key].length,b[key].length)
    for(let i=0;i<a[key].length;i++)for(let j=0;j<2;j++)assert(Math.abs(a[key][i][j]-b[key][i][j])<1e-5)
  }
})

test('conifer ground contacts match the union of fixed root rims on a steep bank',()=>{
  const supportFloor=(x,z)=>.15-.76*x+.37*z
  for(const id of ['cedar','hemlock'])for(const v of SPECIES[id].variants){
    const levels=growLevels(id,v,{supportFloor})
    const supports=levels[0].tags.supports
    // The first point is the axis. The other points must be real vertices
    // on at least one of the three differently tessellated trunk bases.
    const rim=new Set(supports.slice(1).map(p=>p.join(','))),seen=new Set()
    for(const model of levels){
      assert.deepEqual(model.tags.supports,supports)
      const {p,wind}=model.part(SPECIES[id].woodMat)
      const found=new Set()
      for(let i=0;i<p.length;i+=3){
        if(p[i+1]>0)continue
        const key=p.slice(i,i+3).join(',')
        if(!rim.has(key))continue
        assert(p[i+1]<=supportFloor(p[i],p[i+2])-.03999)
        assert.deepEqual(wind.slice(i/3*4,i/3*4+3),[0,0,0])
        seen.add(key)
        found.add(key)
      }
      assert(found.size>=4)
    }
    assert.deepEqual(seen,rim)
  }
})

test('moss follows rock relief and normals, reuses both prototypes and avoids a drop at the edge',()=>{
  const prototypes=new Map()
  function place(key,bed,host='mineral',kind='cushionmoss',remaining){
    const parts={}
    const env={surface:(x,z,hit)=>{if(hit)hit.kind=host;return bed(x,z)},surfaceNormal:()=>point(1,0,0)}
    const report=growInSituNurseFlora({x:0,z:0,key,kind},env,parts,prototypes,remaining)
    return {report,part:parts[kind]}
  }
  const flat=place('a',()=>0),slope=place('a',(x,z)=>1+.31*x+.14*z)
  assert.equal(prototypes.size,1)
  assert(flat.report.verts>0&&flat.report.verts===slope.report.verts)
  let matched=0
  for(let i=0;i<slope.part.p.length;i+=3){
    const [x,y,z]=slope.part.p.slice(i,i+3)
    assert(Math.abs(y-flat.part.p[i+1]-1-.31*x-.14*z)<1e-6)
    const n=point().fromArray(flat.part.n,i),m=point().fromArray(slope.part.n,i)
    n.x-=.31*n.y;n.z-=.14*n.y
    if(n.normalize().distanceTo(m)<1e-6)matched++
  }
  assert(matched>.99*slope.report.verts)
  let calls=0
  assert(place('a',()=>{calls++;return 0},'wood','cushionmoss',1).report.budget)
  assert.equal(calls,1)
  assert.equal(place('a',x=>x<0?1:0).report.verts,0)
  assert.equal(place('a',()=>0,'ground').report.verts,0)
  for(let k=0;k<8;k++)place(k,()=>0,'wood')
  assert.equal(prototypes.size,2)
  const fungus=place('b',()=>0,'wood','polypore')
  const x=fungus.part.p.filter((_,i)=>i%3===0)
  assert(Math.max(...x)>-Math.min(...x))
})

test('batching a shrub preserves individual tiers, including uneven soil, gaps and branch competition',()=>{
  const options={lightAzimuth:1.8,boughScale:(x,y,z,dx)=>dx>0?.77:1.02,supportFloor:(x,z)=>x*.07-z*.14}
  for(const id of ['dogwood','huckleberry','salmonberry']){
    const levels=growLevels(id,1,options)
    for(const [lod,model] of levels.entries()){
      const single=growSpecies(id,1,lod,options)
      assert.deepEqual(model,single)
      assert.deepEqual(model.tags.supports,levels[0].tags.supports)
      for(const [x,y,z] of model.tags.supports)assert(y<options.supportFloor(x,z))
      assert.equal(model.tags.junctions.unverified,0)
    }
  }
})

test('a twig is visible from the side and above with the same three faces, pins and socket',()=>{
  const path=[0,.1,.2].map(x=>point(x,.6,0))
  const stem=path.map((_,i)=>[i*.2,i*.1,0,.7])
  const leaf=new Surface('leaf'),joints={shoots:0,unverified:0,oldOverhangs:0}
  const trace={v:.2,samples:[null,{u:.1},{u:.3}]}
  const socket=()=>({room:.003,inside:true})
  fineShoot(leaf,trace,path,[.003,.002,.001],stem,undefined,socket,joints,{twig:true})
  assert.equal(leaf.i.length,9)
  assert(joints.smallestInset>0)
  assert.equal(joints.unverified,0)
  for(const [i,p] of path.entries()){
    assert.deepEqual(leaf.p.slice(6*i,6*i+3),p.toArray())
    assert.deepEqual(leaf.wind.slice(8*i,8*i+4),stem[i].map(v=>Math.round(v*255)))
  }
  const edge=point().fromArray(leaf.p,9).sub(path[1])
  assert(edge.y<-.002&&Math.abs(edge.z)>=.004)
  assert.deepEqual(leaf.wind.slice(8,12),leaf.wind.slice(12,16))
})

test('a shoot straddling a grid corner sees the same crossing branch on either side',()=>{
  function grow(offset){
    const space=new LeafSpace(),origin=point(offset,offset,offset)
    const at=(x,y)=>point(x,y,0).add(origin)
    space.path([at(.056,-.12),at(.056,.12)],.003)
    const bud={dir:point(1,0,0),across:point(0,0,1),face:point(0,1,0),size:.1,curl:0,width:.28}
    const leaf=space.sprout(origin,bud)
    assert(space.stats.woodBefore>.95)
    assert(space.stats.woodAfter<space.stats.woodBefore)
    return leaf
  }
  const a=grow(-.0001)
  for(const offset of [.0001,.13499,-.13501])assert.deepEqual(grow(offset),a)
})

// At the chosen screen size, count isolated areas that
// survive quarter coverage even if a fainter thread joins them.
async function checkSprigs(dir,id,variant,env,angles,dim,limit,lod=0){
  const parts=growSpecies(id,variant,lod,env).parts().map(p=>p.buffers())
  const images=new Map()
  await masks(dir,[parts],images)
  let low=Infinity,top=-Infinity
  for(const {attributes:{POSITION:p}} of parts)for(let i=1;i<p.length;i+=3){
    low=Math.min(low,p[i])
    top=Math.max(top,p[i])
  }
  const frame={center:[0,(top+low)*.5,0],span:(top-low)*1.58}
  for(const angle of angles){
    const cover=project(parts,images,frame,angle,dim,4)
    const {detached}=fragmentation(cover,4)
    assert(detached!==null&&detached<limit,id+' v'+variant+' at '+angle+' loose fraction '+detached)
  }
}

test('paired dogwood leaves read as attached at close range and on the far twigs',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-petioles-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const sp=SPECIES.dogwood,atlas=ATLAS_GROUPS[sp.atlas[0]]
  await compilePnwAtlases(dir,sp.atlas)
  const env=await traceBlades(join(dir,atlas.file),atlas.traceGrid)
  await checkSprigs(dir,'dogwood',0,env,[[0,0],[60,0],[90,0],[45,28]],570,.01)
  for(const v of sp.variants)
    await checkSprigs(dir,'dogwood',v,env,[[0,0],[60,0],[90,0],[120,0],[210,45]],236,.05,2)
})

test('backlit alder sprays stay connected to their supporting twigs at a grazing angle',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-branchlets-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const sp=SPECIES.alder,atlas=ATLAS_GROUPS[sp.atlas[0]]
  await compilePnwAtlases(dir,sp.atlas)
  const env=await traceBlades(join(dir,atlas.file),atlas.traceGrid)
  for(const v of sp.variants)
    await checkSprigs(dir,'alder',v,env,[[30,0],[90,0],[135,-24]],574,.005)
})

test('deer fern stalks join their fronds even when seen edge-on below a pixel',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-stalks-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  await compilePnwAtlases(dir,SPECIES.deerfern.atlas)
  for(const v of SPECIES.deerfern.variants)for(const model of growLevels('deerfern',v)){
    const c=await checkContinuity(model,dir)
    assert.equal(c.worstIslands,0,model.name)
  }
})

test('one covered mask sample can cost several layers, even over opaque wood',()=>{
  const leaf={attributes:{POSITION:[-.83,-.88,0,.92,-.88,0,.01,.77,0],TEXCOORD_0:[0,0,1,0,.5,1]},
    indices:[0,1,2],material:'leaf'}
  const bark={...leaf,material:'bark'}
  const images=new Map([['leaf',{data:Uint8Array.of(127,128),info:{width:2,height:1}}]])
  const frame={center:[0,0,0],span:2}
  const hits=maskCoverage(images)
  function measure(parts){
    const work={tested:0,empty:0,covered:0}
    const cover=project(parts,images,frame,[0,0],32,4,work,hits)
    work.covered=hits.covered
    assert.deepEqual(cover,project(parts,images,frame,[0,0],32,4))
    return work
  }
  const {tested,empty,covered}=measure([leaf])
  assert(covered>0&&empty>0)
  assert.equal(covered,tested-empty)
  for(const parts of [[leaf,leaf],[bark,leaf,leaf],[leaf,bark,leaf],[leaf,leaf,bark]]){
    assert.deepEqual(measure(parts),{tested:2*tested,empty:2*empty,covered})
  }
  assert.deepEqual(measure([bark]),{tested:0,empty:0,covered:0})
  images.get('leaf').data.fill(0)
  assert.deepEqual(measure([bark,leaf]),{tested,empty:tested,covered:0})
})

test('a cheaper mesh can stay visible further away without changing where the wind fades',()=>{
  const plant={low:-1,top:1,verticalFov:90}
  const light=woodDistances(200,plant),heavy=woodDistances(30000,plant)
  // Two metres project to 720 reference pixels at one metre. Include the
  // height below the root for projection, only the height above it for lean.
  assert.deepEqual(light.meshToViewsM,[36,50])
  assert.deepEqual(heavy.meshToViewsM,[4.8,6.66667])
  assert.deepEqual(heavy.leanFadeM,[21,30])
  assert.deepEqual(light.leanFadeM,heavy.leanFadeM)
  const twice=woodDistances(200,{...plant,scale:2})
  assert.deepEqual(twice.meshToViewsM,[72,100])
  assert.deepEqual(twice.leanFadeM,[42,60])
  const narrow=woodDistances(200,{...plant,verticalFov:50})
  assert(narrow.meshToViewsM[0]>light.meshToViewsM[0])
  assert.deepEqual(narrow.leanFadeM,light.leanFadeM)
  assert.equal(woodDistances(200,{...plant,moves:false}).leanFadeM,null)
  assert.deepEqual(woodDistances(200,{...plant,scale:.001}).meshToViewsM,[0,0])
  for(const bad of [{low:2},{top:NaN},{scale:0},{verticalFov:180},{verticalFov:-1}]){
    assert.throws(()=>woodDistances(200,{...plant,...bad}),/Expected/)
  }
})

// Short regression run. The reviewer can sample every angle and both wind
// poses with verify-species --performance, without extending every test run.
test('stock species fit source budgets and keep their silhouette and sway through both transitions',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-cost-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const ids=Object.keys(SPECIES)
  await compilePnwAtlases(dir,[...new Set(ids.flatMap(id=>SPECIES[id].atlas))])
  for(const id of ids){
    const sp=SPECIES[id],atlas=ATLAS_GROUPS[sp.atlas[0]]
    const env=atlas.traceGrid?await traceBlades(join(dir,atlas.file),atlas.traceGrid):null
    const doc=new Document(),stats={}
    for(const v of sp.variants){
      stats[v]=growLevels(id,v,env).map((model,lod)=>{
        if(sp.layer==='tree')assert.equal(model.tags.growth.radius,sp.forms[v].radius)
        if(id==='dogwood'||id==='salmonberry')assert(model.tags.growth.shortShoots>20)
        const stats=doc.add(model)
        doc.place(model.name)
        return {lod,...stats}
      })
    }
    doc.write(dir,id)
    const report=await plantPerformance(dir,sp,library(dir,id),stats,{times:[.83],angles:[[0,0],[90,0],[135,0],[19,-27],[67,29]]})
    assert(report.totals[0].bytes<=sp.estMeshKiB*1024,id+' near')
    assert(doc.size<=sp.libraryMeshKiB*1024,id+' library')
    if(id==='alder'){
      assert(report.totals[1].triangles<=8800)
      assert(report.totals[2].triangles<=3900)
    }
    for(const {lod,alpha} of report.totals){
      const views=report.variants.map(v=>v.levels[lod].alpha)
      for(const field of ['tested','covered','empty']){
        assert.equal(alpha[field],views.reduce((sum,v)=>sum+v[field],0),id)
      }
      const {tested,covered,empty,worst}=alpha
      assert.equal(alpha.discard,tested?+(empty/tested).toFixed(5):0,id)
      assert.equal(alpha.testsPerCovered,covered?+(tested/covered).toFixed(5):null,id)
      assert.equal(alpha.layers,covered?+((tested-empty)/covered).toFixed(5):null,id)
      if(tested){
        const busiest=Math.max(...views.map(v=>v.worst?.tested??0))
        const index=views.findIndex(v=>v.worst?.tested===busiest)
        assert.deepEqual(worst,{variant:report.variants[index].variant,...views[index].worst},id)
      }else assert.equal(worst,null,id)
    }
    for(const {variant,levels,overlap,automatic} of report.variants){
      const key=id+'-'+variant,mid=levels[1],far=levels[2]
      if(id==='polypore'){
        assert(automatic&&automatic.overlap.worst.iou>.87,key+' lowest shelf')
        assert(mid.triangles<=[654,848][variant]&&far.triangles<=[180,252][variant],key)
      }
      if(automatic){
        const {drawTriangles,viewBytes,blendPixels720,meshToMeshM,keepMiddleLeaves,leafCutoff}=automatic
        assert.equal(viewBytes,mid.viewBytes,key+' one set of distant views')
        assert(drawTriangles<mid.triangles&&drawTriangles>=far.triangles,key)
        assert(blendPixels720[0]>mid.blendPixels720[1],key)
        assert(meshToMeshM[0]<meshToMeshM[1]&&meshToMeshM[1]<mid.distances.meshToViewsM[0],key)
        assert.equal(automatic.overlap.samples,overlap[1].samples,key)
        assert(automatic.overlap.worst.iou>=.7,key+' automatic silhouette')
        if(keepMiddleLeaves){
          assert(9*drawTriangles<=5*mid.triangles&&3*drawTriangles<=4*far.triangles,key)
          assert.equal(leafCutoff,undefined,key)
        }else if(leafCutoff!==undefined){
          assert(leafCutoff>=.38&&leafCutoff<=.5,key)
        }else assert.equal(automatic.overlap.mean,overlap[1].mean,key)
      }
      if(id==='alder'&&variant===0){
        assert(automatic?.keepMiddleLeaves,key)
        assert(automatic.overlap.mean>overlap[1].mean,key)
      }
      for(const level of levels){
        const name=id+'-'+variant+'-'+level.lod
        const {scale,verticalFov,meshToViewsM:[start,end],leanFadeM}=level.distances
        assert.equal(scale,1,name)
        assert.equal(verticalFov,50,name)
        assert(start>0&&Math.abs(start-.72*end)<1e-5,name)
        assert.deepEqual(leanFadeM,levels[0].distances.leanFadeM,name)
        if(leanFadeM){
          assert(Math.abs(leanFadeM[0]-21*level.height)<.0002,name)
          assert(Math.abs(leanFadeM[1]-30*level.height)<.0002,name)
        }
        const {tested,empty,covered,testsPerCovered,layers,worst}=level.alpha
        assert(covered<=tested-empty&&empty>=0,name)
        if(covered){
          assert(testsPerCovered>=layers&&layers>=1,name)
          assert.equal(layers,+((tested-empty)/covered).toFixed(5),name)
          assert.equal(testsPerCovered,+(tested/covered).toFixed(5),name)
        }else{
          assert.equal(layers,null,name)
          assert.equal(testsPerCovered,null,name)
        }
        if(tested){
          assert(worst.tested<=tested&&worst.tested>=tested/(report.angles.length*(1+report.times.length)),name)
          assert(report.angles.includes(worst.angle)&&[null,...report.times].includes(worst.seconds),name)
        }else assert.equal(worst,null,name)
        assert(level.lampShadows,name)
        assert.equal(level.height,levels[0].height,name+' crest')
        if(level.lod>0)assert(level.side<=(level.lod===1?128:64),name)
        assert.deepEqual(level.cycles,levels[0].cycles,name+' period')
        if(level.lod){
          assert(level.triangles<levels[level.lod-1].triangles&&level.bytes<levels[level.lod-1].bytes,name)
          assert(overlap[level.lod-1].worst.iou>=.7,name+' '+JSON.stringify(overlap[level.lod-1]))
        }
      }
    }
  }
})
