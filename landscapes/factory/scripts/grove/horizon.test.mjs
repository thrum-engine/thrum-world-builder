import test from 'node:test'
import assert from 'node:assert/strict'
import validator from 'gltf-validator'
import sharp from 'sharp'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {datum,horizon,horizonMesh} from './sdk/horizon.mjs'
import {validateProduction} from './sdk/validate.mjs'

const grid={x:304,z:61,width:193,cell:.75}
const level=(x,z)=>Math.round(1e4*(x*.14+Math.cos(z*.2)))/1e4
function heights(grid,terrain){
  const n=grid.width,h=Buffer.alloc(n*n*4)
  for(let i=0;i<n;i++)for(let j=0;j<n;j++){
    const x=(i-(n-1)/2)*grid.cell,z=(j-(n-1)/2)*grid.cell
    h.writeInt32LE(Math.round(1e4*terrain(x,z)),4*(i+n*j))
  }
  return h
}

test('every edge station is shared by the rendered landscape and the delivered bed',()=>{
  const data=heights(grid,level),original=Buffer.from(data)
  const {rings,surface:{attributes,indices},span}=horizonMesh(grid,data,{distance:190})
  assert.deepEqual(original,data)
  const p=attributes.POSITION
  assert.equal(rings[0].steps,4*(grid.width-1))
  const boundary=new Set()
  for(let j=0;j<=rings[0].steps;j++){
    const [x,y,z]=p.subarray(3*j,3*j+3)
    assert.equal(Math.max(Math.abs(x),Math.abs(z)),span/2)
    assert.equal(y,Math.fround(level(x,z)))
    boundary.add(x+','+z)
  }
  assert.equal(boundary.size,rings[0].steps)
  // Consistent winding, no degenerate triangles, no uncovered corners.
  let area=0
  for(let i=0;i<indices.length;i+=3){
    const a=3*indices[i],b=3*indices[i+1],c=3*indices[i+2]
    const up=(p[b+2]-p[a+2])*(p[c]-p[a])-(p[b]-p[a])*(p[c+2]-p[a+2])
    assert(up>0)
    area+=up/2
  }
  assert(Math.abs(area-((span+2*190)**2-span*span))<.02)
  for(const {first,steps} of rings)for(const axis of ['NORMAL','POSITION']){
    const v=attributes[axis]
    assert.deepEqual(v.slice(3*first,3*first+3),v.slice(3*(first+steps),3*(first+steps)+3))
  }
})

test('coastal shelves stay below low tide while dry mountains continue beyond all corners',()=>{
  const water={coast:true,low:-.5,offset:0,fall:0}
  const {rings,surface:{attributes:{POSITION:p}}}=horizonMesh(grid,heights(grid,level),{},water,11)
  const {first,steps}=rings.at(-1)
  let ridge=-Infinity
  for(let i=first;i<first+steps;i++){
    const [x,y]=p.subarray(3*i,3*i+2)
    if(x<-50)assert(y<water.low)
    if(x>50)ridge=Math.max(ridge,y)
  }
  assert(ridge>18)
  assert.deepEqual(datum({},{water:[{kind:'sea',height:2}]}),{coast:true,low:2,offset:2,fall:0})
  assert.deepEqual(datum({physical:{spec:{hydrology:{kind:'river',low:-.3,mean:.1}},world:{river:{datum:2,fall:.07}}}},{}),
    {coast:false,low:-.3,offset:2.1,fall:.07})
  assert.equal(datum({},{}),null)
})

test('the innermost edge stays exact at the maximum terrain size, with a bounded far mesh',()=>{
  const largest={...grid,width:2049,cell:1}
  const mesh=horizonMesh(largest,Buffer.alloc(2049**2*4),{distance:480})
  assert.equal(mesh.rings[0].steps,8192)
  assert(mesh.surface.indices.length/3<30000)
  assert(mesh.surface.attributes.POSITION.length/3<65535)
})

test('a bare shelf needs no plants, always exports the same GLB, and the settings reject bad budgets',async()=>{
  const design={horizon:{forest:0,distance:126,relief:28,colour:[.38,.15,.062]}}
  const settings={schema:1,worlds:{dry:design}}
  validateProduction(settings)
  const source={scene:{world:{seed:702,grid:{width:144,length:96}}}}
  const data=heights(grid,level)
  const a=await horizon(source,grid,data,design),b=await horizon(source,grid,data,design)
  assert.deepEqual(a.bytes,b.bytes)
  assert.equal(a.report.primitives,1)
  assert.equal(a.report.trees,0)
  const {issues}=await validator.validateBytes(a.bytes)
  assert.equal(issues.numErrors+issues.numWarnings,0)
  for(const option of [{distance:1e6},{relief:-1},{forest:8},{colour:[0,1]}]){
    design.horizon=option
    assert.throws(()=>validateProduction(settings),/horizon/)
  }
})

test('a populated skyline preserves local stock and keeps its draws and canopy budget bounded',async t=>{
  const kit=mkdtempSync(join(tmpdir(),'grove-horizon-'))
  t.after(()=>rmSync(kit,{recursive:true,force:true}))
  await sharp({create:{width:8,height:8,channels:4,background:'#497e44'}})
    .png().toFile(join(kit,'vista.cutout.png'))
  const attributes={
    POSITION:new Float32Array([-1,0,0,1,0,0,0,5,0]),
    NORMAL:new Float32Array([0,0,1,0,0,1,0,0,1]),
    TEXCOORD_0:new Float32Array([0,1,1,1,.5,0])
  }
  const part={material:'vista',attributes,indices:new Uint16Array([0,1,2])}
  const type={canopy:true,levels:[{name:'tree',bounds:[[-1,0,-1],[1,5,1]]}]}
  const source={kit,scene:{world:{seed:702,grid:{width:144,length:96}}},
    registry:{tree:type},models:{tree:{parts:[part]}},
    instances:Array.from({length:600},()=>({asset:'tree',scale:[1,1,1]}))}
  const data=heights(grid,level),design={horizon:{forest:1,distance:126,relief:28}}
  const a=await horizon(source,grid,data,design)
  assert.deepEqual(a.report.species,['tree'])
  assert.equal(a.report.primitives,2)
  assert(a.report.trees>50&&a.report.trees<=1600)
  assert.equal(a.report.crowns,a.report.trees)
  assert(a.report.bytes<3*1024*1024)
  const {issues}=await validator.validateBytes(a.bytes)
  assert.equal(issues.numErrors+issues.numWarnings,0)
  const b=await horizon(source,grid,data,design)
  assert.deepEqual(a.bytes,b.bytes)
})
