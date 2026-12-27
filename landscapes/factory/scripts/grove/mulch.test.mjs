import test from 'node:test'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {soilBand,exposedBed,mineralSurvey} from './portable.mjs'
import {surfaceDetail,exposedFace} from './plates.mjs'
import {vergeAtlas} from './leaves.mjs'
import {fallenSalal} from './broadleaf.mjs'
import {basis} from './basis.mjs'
import {topology} from './topology.mjs'
import {contactGraph} from './crossings.mjs'
import {litter} from './wood.mjs'
import {coneTile} from './materials.mjs'
import {leafSurface,fallenBlade,needleSurface} from './drape.mjs'
import {assembly} from './recipe.mjs'
function scratch(t){
  const dir=mkdtempSync(join(tmpdir(),'grove-cover-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  return dir
}
test('surface code separates organic habitat, dry trail and stream bed',()=>{
  const trail=soilBand(1,0,0,.7,.5,1,206,.23)
  const needles=soilBand(0,.3,.95,.1,.6,.66,135,0)
  const moss=soilBand(0,1,.41,.98,.69,.83,130,.05)
  const rock=soilBand(0,.4,.7,.7,.65,.41,221,1)
  assert(moss<.12&&needles>.22&&needles<.32&&trail>.49&&trail<.62&&rock>.91)
})
test('paired half textures have independent wrap margins on both sides',async t=>{
  const dir=scratch(t),side=128
  const files=['duff','gravel','needles','moss','duff.normal','gravel.normal']
  for(const [index,name] of files.entries()){
    const raw=Buffer.from(Array.from({length:side*side*3},(_,k)=>30+index*11+((k>>4)%85)))
    await sharp(raw,{raw:{width:side,height:side,channels:3}}).jpeg().toFile(join(dir,name+'.jpg'))
  }
  for(const needles of [true,false]){
    const {edge,span,means}=await surfaceDetail(dir,dir,needles,side)
    assert.equal(span+edge*2,side/2)
    assert.equal(means.soil===means.fall,!needles)
    const b=await sharp(join(dir,'fine-soil.linear.png')).raw().toBuffer()
    assert.equal(b.length,4*side*side)
    for(const half of [0,side/2])for(let row=0;row<edge*2;row++)for(let i=0;i<side;i++){
      const k=(i+(row+half)*side)*4,d=4*side*span
      for(const c of [2,3])assert.equal(b[k+c],b[k+d+c])
    }
  }
})
test('the fallen shrub leaf shares a real midrib contact in each tier and conforms on a bank',async t=>{
  const key='litter-2',rows=await vergeAtlas(scratch(t),true)
  assert(assembly({scope:'family',understory:{litter:[2]}}).includes.includes('patina'))
  assert(!assembly({scope:'family',understory:{litter:[5]}}).includes.includes('patina'))
  assert.equal(fallenBlade(key),'verge')
  assert.equal(fallenBlade('litter-5'),null)
  const family=[0,1].map(level=>fallenSalal(rows,level))
  assert.deepEqual(family[0].tags.joints,family[1].tags.joints)
  const faces=[]
  for(const model of family){
    const parts=model.parts().map(part=>basis(part.buffers()))
    const data={name:model.name,tags:model.tags,parts}
    const report=topology(data)
    faces.push(report.triangles)
    assert.equal(report.uvZero+report.shading.inverted+report.degenerate,0)
    const leaf=model.parts()[0]
    assert(!leaf.wind.some(Boolean))
    assert(leaf.uv.every(c=>c>=.5&&c<=1))
    const y=data.tags.joints[0][1]
    const elevations=leaf.p.filter((_,k)=>k%3===1)
    assert(Math.min(...elevations)>=y-1e-8&&Math.max(...elevations)>y+.009)
    const p={asset:key,x:12.48,z:-3.1,yaw:3.37,scale:[1,.8,1]}
    const out=leafSurface([{p,name:data.name}],{[data.name]:data},(x,z)=>3.7+.31*x-.2*z,
      '.',(id,out,v,i)=>i.length/3,(mesh,color)=>({mesh,color}))
    assert.equal(out.draws.find(d=>d.cutout).color,'verge')
    assert(out.stats.maxContactError<1e-6)
  }
  assert(faces[0]>faces[1])
})

test('closed fir scales, teeth and axis are one attached assembly in both tiers',async t=>{
  const dir=scratch(t)
  await coneTile(dir)
  const {width,height}=await sharp(join(dir,'cone.png')).metadata()
  assert.equal(width*height,128*128)
  const tiers=[]
  for(const level of [0,1]){
    const model=litter(0,level),parts=model.parts().map(part=>basis(part.buffers()))
    const report=topology({parts,tags:model.tags,name:model.name})
    assert.equal(report.uvZero+report.shading.inverted+report.degenerate,0)
    const result=contactGraph(parts)
    assert.equal(result.pieces,model.tags.scales*(level?1:4)+1)
    assert.equal(result.assemblies,1)
    assert.equal(parts[0].material,'cone')
    const {POSITION:x,TEXCOORD_0:uv}=parts[0].attributes
    const ends=x.filter((_,k)=>k%3===0),y=x.filter((_,k)=>k%3===1)
    const length=Math.max(...ends)-Math.min(...ends)
    assert(Math.min(...y)===0&&length>.095&&length<.115)
    assert(uv.every(c=>c>=0&&c<=1))
    tiers.push(report.triangles)
    // Moving a single intact scale still passes a manifold audit.
    // The contact test has to notice its loss of support.
    if(level){
      for(let j=x.length-14*3;j<x.length;j+=3)x[j]+=.3
      assert.equal(contactGraph(parts).assemblies,2)
    }
  }
  assert(tiers[1]<tiers[0]/5)
})

test('individual loose needles sit on the same rough floor after yaw and scale',()=>{
  let model
  for(const level of [0,1]){
    const src=litter(5,level)
    const parts=src.parts().map(part=>basis(part.buffers()))
    model={name:src.name,tags:src.tags,parts}
    const report=topology(model)
    assert.equal(report.shading.inverted+report.uvZero,0)
    assert(parts.length===1&&parts[0].material==='straw')
    const v=parts[0].attributes.POSITION
    const stride=level?12:24
    for(let i=0;i<v.length;i+=stride){
      const heights=v.slice(i,i+stride).filter((_,k)=>k%3===1)
      assert.equal(Math.min(...heights),0)
      assert(Math.max(...heights)>0)
    }
  }
  const floor=(x,z)=>1.4+.22*x-.17*z+.013*Math.sin(46*x-11*z)
  const p={asset:'litter-5',key:'test',x:-2.34,z:3.71,yaw:4.08,scale:[.87,1.3,1.2]}
  const out=needleSurface([{p,name:model.name}],{[model.name]:model},floor,'.',
    (id,dir,v,i,uv,n)=>{
      assert(n.every(Number.isFinite))
      assert.equal(n.length,v.length)
      return i.length/3
    },(mesh,albedo)=>({mesh,albedo}))
  assert.equal(out.draws[0].albedo,'cone')
  assert.equal(out.stats.needles,4)
  assert.equal(out.stats.triangles,8)
  assert(out.stats.maxContactError<1e-6)
})


test('stone shares the detail page while both halves wrap into one another',async t=>{
  const dir=scratch(t),side=128
  const files=['duff','gravel','needles','moss','duff.normal','gravel.normal','gneiss']
  for(const [index,name] of files.entries()){
    const raw=Buffer.from(Array.from({length:side*side*3},(_,k)=>30+index*11+((k>>4)%85)))
    await sharp(raw,{raw:{width:side,height:side,channels:3}}).jpeg().toFile(join(dir,name+'.jpg'))
  }
  const bytes=()=>sharp(join(dir,'fine-soil.linear.png')).raw().toBuffer()
  await surfaceDetail(dir,dir,true,side)
  const plain=await bytes()
  const {edge,span,stone}=await surfaceDetail(dir,dir,true,side,{stone:true})
  const data=await bytes()
  assert.equal(plain.length,data.length)
  assert.equal(stone.width,28*edge)
  assert.equal(stone.height,30*edge)
  assert.deepEqual(plain.subarray(0,side*side*2),data.subarray(0,side*side*2))
  const get=(x,y,c)=>data[(y*side+x)*4+c]
  const origin=48*edge
  let different=0
  for(let y=side/2;y<side;y++){
    for(let x=0;x<side;x++){
      const i=(y*side+x)*4
      for(const c of [0,1])assert.equal(plain[i+c],data[i+c])
      if(x>=origin&&get(x,y,2)!==get(x,y,3))different++
      if(y<side/2+2*edge)for(const c of [2,3])assert.equal(get(x,y,c),get(x,y+span,c))
    }
    for(let x=0;x<2*edge;x++)for(const c of [2,3]){
      assert.equal(get(x,y,c),get(x+46*edge,y,c))
      assert.equal(get(origin+x,y,c),get(origin+x+14*edge,y,5-c))
    }
  }
  assert(different>span*edge)
})


test('the stone tile is only needed when the supplied landscape contains a steep highland',()=>{
  const bounds=[-5,0,9,10],stage=z=>.02*z+3
  const p={above:20,fracture:1}
  assert.equal(exposedFace(bounds,(x,z)=>stage(z)+1+2*x,stage,p),false)
  assert.equal(exposedFace(bounds,x=>x*.7+37,stage,p),false)
  assert.equal(exposedFace(bounds,x=>x*2+37,stage,p),true)
  assert.equal(exposedFace(bounds,x=>x*2+37,stage),false)
})

test('thin soil on a steep lower bank reveals the local mineral, sparing the trail, sediment and deep humus',()=>{
  const poor={soilDepth:.02,bedrock:.96,wetness:.28}
  const deep={soilDepth:.58,bedrock:.46,wetness:.71}
  assert(exposedBed(poor,.87,4,0)>.9)
  for(const [s,g,h,w] of [[poor,.87,.2,0],[deep,.87,4,0],[poor,.2,4,0],[poor,.87,4,1]]){
    assert.equal(exposedBed(s,g,h,w),0)
  }
  assert(exposedBed(poor,.8,4,0,-.45)<exposedBed(poor,.8,4,0,.45))
  const bounds=[0,0,9,9],surface=(x,z)=>5+.81*x,stage=()=>0,profile={fracture:1,above:26}
  assert(!exposedFace(bounds,surface,stage,profile))
  assert(!exposedFace(bounds,surface,stage,profile,()=>deep))
  assert(!exposedFace(bounds,surface,stage,profile,(x,z)=>x<1&&z<1?poor:deep))
  assert(exposedFace(bounds,surface,stage,profile,()=>poor))
})
test('rock exposure comes from the same world coordinates in an adjacent patch',t=>{
  const dir=scratch(t),land={file:'land.rgba',step:1,origin:[-2,4],nx:2,nz:2}
  const scene={ground:{land},strata:{fracture:1.04},canopy:'fir'}
  const source={scene,area:dir}
  const bytes=Buffer.from([5,233,163,1,14,237,42,1,6,225,172,3,7,212,1,2])
  writeFileSync(join(dir,land.file),bytes)
  const left=mineralSurvey({...source,scene:{...scene,patch:[-2,4,-1.5,5]}})
  const right=mineralSurvey({...source,scene:{...scene,patch:[-1.5,4,-1,5]}})
  assert.equal(left(-1.5,4.5).soilDepth,.08)
  assert.deepEqual(left(-1.5,4.5),right(-1.5,4.5))
  assert.equal(mineralSurvey({...source,scene:{...scene,canopy:'parasol'}}),undefined)
  assert.equal(mineralSurvey({...source,scene:{...scene,strata:{}}}),undefined)
})
