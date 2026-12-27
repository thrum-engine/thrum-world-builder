import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {mkdtempSync,readFileSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {grade,geometryCheck,bearing,growthEvidence} from './production.mjs'
import {makeFamily} from './family.mjs'
import {json} from './files.mjs'
import {project} from './outline.mjs'

test('a project can enforce cost and coverage on a warm cache without replacing a good family',async t=>{
  const out=mkdtempSync(join(tmpdir(),'grove-production-'))
  t.after(()=>rmSync(out,{force:true,recursive:true}))
  const brief={kind:'sorrel',variants:[0,1]}
  const {kit}=await makeFamily(out,brief)
  const report=json(join(kit.dir,'production.json'))
  const profile=json(join(kit.dir,'profiles.json'))
  const receipt=join(out,'families','sorrel.json')
  const good=readFileSync(receipt,'utf8')
  const s=report.families.sorrel
  assert.equal(report.total.variants,2)
  assert(s.maxFacingAway>=0&&s.maxFacingAway<1&&s.maxNormalJump>0&&s.maxNormalJump<=1)
  await assert.rejects(makeFamily(out,{...brief,limits:{maxNormalJump:0}}),/maxNormalJump/)
  assert.equal(s.levels,8)
  for(const a of Object.values(report.assets)){
    assert.equal(a.choice.chosen,true)
    assert.equal(a.levels.length,4)
    assert.equal(a.levels.at(-1).to,11.3)
    assert.equal(a.choice.views.length,profile.angles.length)
    assert.equal(a.choice.alternative.bytes,a.levels.at(-1).bytes)
  }
  assert.equal(report.total.bytes,kit.report.bytes)
  assert.equal(s.sharedMaps.length,1)
  assert.equal(s.rgba8Mips,report.total.rgba8Mips)
  assert(s.visits.every((v,i)=>v<=s.initialVisits[i]))
  assert(profile.angles.some(([,e])=>e===90)&&profile.angles.some(([,e])=>e< -70))
  assert(report.review[0].change.lossPixels>0)
  assert.deepEqual(grade(report.families,{sorrel:{minMeanOverlap:s.minMeanOverlap,maxTriangles:s.maxTriangles}}),[])
  await assert.rejects(makeFamily(out,brief,{sorrel:{maxTriangles:s.maxTriangles-1}}),/maxTriangles/)
  await assert.rejects(makeFamily(out,{...brief,limits:{minMeanOverlap:1}}),/minMeanOverlap/)
  const last=Object.values(report.assets).map(a=>a.levels.at(-1))
  const maxTriangles=Math.max(...last.map(l=>l.triangles))
  const minViewOverlap=Math.min(...last.map(l=>l.change.minimum))
  assert(maxTriangles<s.maxTriangles)
  assert.deepEqual(grade(report.families,{sorrel:{levels:{0:{maxParts:1},last:{maxTriangles,minViewOverlap}}}},report.assets),[])
  const over=grade(report.families,{'*':{levels:{last:{maxTriangles:maxTriangles-1}}}},report.assets)
  assert(over.length&&over.every(f=>f.level===3&&f.id.startsWith('sorrel-')&&f.name==='maxTriangles'))
  await assert.rejects(makeFamily(out,{...brief,limits:{levels:{last:{maxTriangles:maxTriangles-1}}}}),/maxTriangles/)
  await assert.rejects(makeFamily(out,brief,{sorrel:{levels:{2:{minViewOverlap:1}}}}),/minViewOverlap/)
  await assert.rejects(makeFamily(out,brief,{sorrel:{levels:{4:{maxVertices:100}}}}),/missingLevel/)
  for(const [tier,tests] of [['-1',{maxTriangles:10}],['01',{maxTriangles:1}],['last',{maxTextureBytes:1}],
    ['last',{maxTriangles:NaN}],['last',{}],['last',null],['0',{minMeanOverlap:1}]]){
    assert.throws(()=>grade(report.families,{sorrel:{levels:{[tier]:tests}}},report.assets))
  }
  assert.equal(readFileSync(receipt,'utf8'),good)
  assert.deepEqual(grade(report.families,{'*':{maxTextureBytes:1}}).map(f=>f.kind),['sorrel'])
  assert.throws(()=>grade({},{tree:{maxVertices:1}}),/Unknown family/)
  assert.throws(()=>grade({},{sorrel:{maxVerticesNaN:1}}),/Invalid family limit/)
})

const tile={material:'blade',attributes:{
  POSITION:Float32Array.of(0,0,0,1,0,0,0,1,0),NORMAL:Float32Array.of(0,0,1,0,0,1,0,0,1),
  TEXCOORD_0:Float32Array.of(0,0,1,0,0,1)},indices:Uint16Array.of(0,1,2)}
test('a defective or unreduced distance tier fails before placement',()=>{
  const tier={triangles:1,bytes:90}
  const run=(part,prev)=>geometryCheck('example',{parts:[part]},1,tier,prev,10,5)
  assert.equal(run(tile,{triangles:2,bytes:100}).triangles,1)
  assert.throws(()=>run(tile,tier),/saves no/)
  assert.throws(()=>run({...tile,attributes:{...tile.attributes,TEXCOORD_0:new Float32Array(6)}}),/invalid geometry/)
  assert.throws(()=>run({...tile,indices:[0,2,1]}),/invalid geometry/)
})

test('cutout work includes the card behind an opaque layer',()=>{
  const frame={center:[.5,.5,0],span:1},work={tested:0,empty:0}
  const parts=[tile,{...tile,material:'masked'}]
  const images=new Map([['masked',{info:{width:1,height:1},data:[0]}]])
  const image=project(parts,images,frame,[0,0],16,2,work)
  assert(work.tested>0&&work.tested===work.empty)
  assert.deepEqual(image,project(parts,images,frame,[0,0],16,2))
})

test('a seam and an embedded branch still carry a load, a hovering piece fails',()=>{
  const face=(material,...v)=>({material,attributes:{POSITION:Float32Array.from(v)},indices:Uint16Array.of(0,1,2)})
  const trunk=face('cane',-1,-1,0,1,-1,0,0,1,0)
  const branch=face('cane',.1,.2,-.25,.1,.2,.25,1.5,.4,.32)
  const seam=face('blade',1.5,.4,.32,1.6,.6,.51,1.7,.3,.22)
  const card=face('maple',3,2,4,4,2,5,3,2,5)
  const joined=bearing('maple-1',[trunk,branch,seam,card])
  assert.deepEqual(joined,{parts:3,pieces:2,assemblies:1,mode:'rooted'})
  assert.equal(bearing('maple-1',[card]),null)
  assert.throws(()=>bearing('maple-1',[trunk,seam,card]),/unsupported solid.*blade/)
  assert.throws(()=>bearing('litter-4',[trunk,seam]),/unsupported solid/)
  const q=face('blade',4,-1,0,4,.5,1,4,0,0)
  assert.equal(bearing('tuft-3',[trunk,q]).assemblies,2)
  assert.throws(()=>bearing('fir-1',[trunk,q]),/unsupported solid/)
  assert.equal(bearing('litter-4',[seam]).mode,'joined')
})


test('only the measured mesh can claim a fork or a blade reduction',()=>{
  const junctions={shoots:2,collars:1,unverified:0,smallestInset:.00023}
  const bladeFit={triangles:1,original:2,max:{p:.00071,n:.06,c:3,wind:1},threshold:{p:.00085,n:.073,c:12,wind:2}}
  const model={name:'salal-0-0',tags:{junctions,bladeFit},parts:[{material:'cane'},{material:'salal',indices:[0,1,2]}]}
  assert.equal(growthEvidence(model).junctions.shoots,2)
  assert.throws(()=>growthEvidence({...model,parts:[{material:'underleaf'}]}),/without the wood/)
  junctions.unverified=1
  assert.throws(()=>growthEvidence(model),/branch start/)
  junctions.unverified=0
  bladeFit.max.wind=3
  assert.throws(()=>growthEvidence(model),/blade error wind/)
  assert.equal(grade({salal:{minForkInsetMm:.23,maxBladeShiftMm:.71}},
    {salal:{minForkInsetMm:.25,maxBladeShiftMm:.7}}).length,2)
})

