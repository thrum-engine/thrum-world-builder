import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {scatter,makeScatter,patchContacts,encodeScatter} from './scatter.mjs'
import {localContact} from './occlusion.mjs'
import {save,sha} from './files.mjs'
import {floorAt} from './reach.mjs'
const spec={bounds:[-12,-6,12,6],origin:[-15,-9],step:.25,size:[121,73],water:[0,.002]}
const floor=Float32Array.from({length:121*73},(_,k)=>{
  const x=k%121*.25-15,z=Math.floor(k/121)*.25-9
  return .016*x+.013*Math.sin(z+.2*x)-.002*z
})
const options={seed:909,gravel:1.13}
const patches=(g=spec,h=floor)=>scatter(g,h,options)

test('neighbours beyond the crop participate, with identical records on either side of a seam',()=>{
  const all=patches()
  assert.equal(all.length,8)
  const half=(a,b)=>patches({...spec,bounds:[a,-6,b,6]})
  assert.deepEqual([...half(-12,0),...half(0,12)],all)
  const change=floor.slice()
  change[121*18+18]+=.14
  const next=patches(spec,change)
  assert.equal(next.filter(({description:p},i)=>p.hash!==all[i].description.hash).length,1)
  assert.deepEqual(scatter(spec,floor,{...options,gravel:0}),[])
  assert.deepEqual(patches({...spec,water:null}),[])
  assert.throws(()=>scatter(spec,floor,{gravel:4}),/density/)
})

test('the 28-byte page format keeps stones embedded in the triangulated bed',()=>{
  for(const {description:p,bytes} of patches()){
    assert.equal(sha(bytes),p.hash)
    assert.equal(bytes.length,p.counts[0]*28)
    for(let i=0;i<bytes.length;i+=28){
      const x=bytes.readFloatLE(i),y=bytes.readFloatLE(i+4),z=bytes.readFloatLE(i+8)
      const r=bytes.readFloatLE(i+12),h=bytes[i+24]/255,ground=floorAt(spec,floor,x,z)
      assert(y>=p.low&&y<=p.high&&Math.floor(x/6)===p.i&&Math.floor(z/6)===p.j)
      assert(y<ground&&y+r*h*.51>=ground-1e-4)
      assert(Math.abs(Math.hypot(bytes.readInt16LE(i+16),bytes.readInt16LE(i+18))-32767)<1)
      assert(bytes[i+26]<12&&r>.009&&r<.125)
    }
  }
})

test('a solid wall keeps out fine cover through the middle of a span and across page seams',()=>{
  const panels=[{id:'bank',x:-7,z:0,endX:8,endZ:0,radius:.4}]
  const all=patches({...spec,panels})
  const half=(a,b)=>patches({...spec,panels,bounds:[a,-6,b,6]})
  assert.deepEqual([...half(-12,0),...half(0,12)],all)
  let clear=0,beyond=0
  for(const {bytes} of all)for(let i=0;i<bytes.length;i+=28){
    const x=bytes.readFloatLE(i),z=bytes.readFloatLE(i+8),r=bytes.readFloatLE(i+12)
    if(x<-7||x>8){if(Math.abs(z)<r+.4)beyond++;continue}
    assert(Math.abs(z)>=r+.4-1e-6)
    clear++
  }
  assert(clear>0&&beyond>0)
  assert(all.reduce((sum,q)=>sum+q.bytes.length,0)<patches().reduce((sum,q)=>sum+q.bytes.length,0))
})

test('contact plates and the runtime reject a changed scatter file and come from the same sites',async()=>{
  const root=mkdtempSync(join(tmpdir(),'ground-cover-'))
  try{
    const rows=Buffer.from(floor.buffer)
    writeFileSync(join(root,'floor.f32'),rows)
    save(join(root,'walk.json'),{...spec,sha256:sha(rows)})
    const build=()=>makeScatter(root,root,options)
    const a=await build()
    assert.deepEqual(a,await build())
    const patch=patchContacts(a)
    const first=patch[0].points[0]
    const [x,z]=first
    const test=localContact({scene:{patch:[x-1,z-1,x+1,z+1]},instances:[],patchContacts:patch},129)
    assert(test[64*129+64]<.4)
    writeFileSync(join(a.root,Object.keys(a.product.files)[0]),'changed')
    await assert.rejects(build,/Changed product/)
    assert.throws(()=>patchContacts(a))
  }finally{rmSync(root,{recursive:true,force:true})}
})

import {inspectSamples} from './stream-audit.mjs'
import {deviceSettings} from './thrum-scene.mjs'
import {localHabitat} from './meadow.mjs'

test('understory follows soil, reserved space and local developer edits across a page boundary',()=>{
  const world={...spec,solids:[[-3.4,1.3,1.5,1.3,.32]]}
  const land=floor.map(n=>n+.91)
  const data=Buffer.alloc(land.length*4,205)
  for(let i=0;i<land.length;i++)data[4*i+2]=i%121<26?255:0
  const meta={plants:[[-1.8,2.4,.21]],reserve:[[4,3,.44]],sha256:sha(data)}
  const make=(q,zones=[],density=1)=>scatter(q,land,{seed:909,grass:density,gravel:0},localHabitat(q,{...meta,zones},data))
  const all=make(world)
  const half=(a,b)=>make({...world,bounds:[a,-6,b,6]})
  assert.deepEqual([...half(-12,0),...half(0,12)],all)
  const reduced=make(world,[{id:'landing',center:[3,3],radius:2,feather:0,density:{tuft:0}}])
  const coords=rows=>{
    const out=new Map()
    for(const {bytes,description:p} of rows){
      assert.equal(bytes.length,p.counts[1]*28)
      assert.equal(p.counts[0],0)
      for(let i=0;i<bytes.length;i+=28){
        const x=bytes.readFloatLE(i),y=bytes.readFloatLE(i+4),z=bytes.readFloatLE(i+8)
        const r=bytes.readFloatLE(i+12),h=floorAt(world,land,x,z)
        assert(x>-9&&Math.hypot(x-4,z-3)>.44&&Math.hypot(x+1.8,z-2.4)>.21)
        if(x>=-3.4&&x<=1.5)assert(Math.abs(z-1.3)>.32)
        assert(h>y&&h-y<r*.21)
        assert(bytes[i+26]>=12&&bytes[i+26]<18)
        out.set(bytes.subarray(i,i+28).toString('hex'),Math.hypot(x-3,z-3))
      }
    }
    return out
  }
  const original=coords(all),edit=coords(reduced)
  assert(original.size>800&&original.size>edit.size)
  assert.deepEqual(new Map([...original].filter(([,d])=>d>2)),edit)
  for(const key of coords(make(world,[],.51)).keys())assert(original.has(key))
  assert.throws(()=>localHabitat(world,meta,Buffer.alloc(land.length*4)))
})

test('camera teleports expose absent pages, evictions, return visits and incorrect transfer counts',()=>{
  const layer={side:6,pages:[0,8].map(i=>({i,j:0,counts:[1,3]}))}
  const sample=(frame,index,cell,loaded,current)=>({frame,metres:frame*20,grounded:true,ms:17,
    cover:{ready:true,eye:[3+6*index,1,3],cells:[[cell,0]],active:1,loaded,evicted:loaded-1,error:null,
      current,bytes:112,peak:1,peakBytes:112,returns:loaded===3?1:0,maxUpload:112}})
  const run=[sample(0,0,0,1,112),sample(1,8,0,1,0),sample(2,8,8,2,112),sample(3,0,0,3,112)]
  const {report:r}=inspectSamples(run,layer)
  assert.equal(r.missing,1)
  assert.deepEqual(r.gaps,[{frame:1,metres:20,cell:'8,0'}])
  assert.equal(r.returnLoads,1)
  assert.equal(r.repeatPages,1)
  run[2].cover.current=0
  assert.throws(()=>inspectSamples(run,layer),/upload/)
})
test('device economy is independent and preserves game weather and the river current',()=>{
  const settings={browser:{economy:true},metal:{economy:false},weather:{clouds:2},river:{flow:1.9}}
  const one=deviceSettings(settings,'browser'),two=deviceSettings(settings,'metal')
  assert.deepEqual(one.river,{economy:true,flow:1.9})
  assert.equal(one.weather.economy,true)
  assert.deepEqual(two.weather,{economy:false,clouds:2})
  assert.equal(deviceSettings({...settings,weather:false},'browser').weather,false)
  assert.equal(settings.river.economy,undefined)
  assert.throws(()=>deviceSettings({browser:{economy:'off'}},'browser'))
})

test('woodland ground cover follows the bank, avoids clearings and keeps established grass stable',()=>{
  const world={...spec,solids:[[-3.4,1.3,1.5,1.3,.32]]}
  const land=slope=>floor.map((_,k)=>12+(k%121*.25-15)*slope)
  const habitat={close:(x,z)=>[x>0?.81:.02,x>0?.16:.93,z>5?1:0,x>0?.88:.2],
    art:{density:(_,x,z)=>Math.hypot(x-4,z-3)<1.9?0:1},reserve:[[7,0,.81]]}
  const make=(slope,woodland=1,grass=0,g=world)=>scatter(g,land(slope),{seed:34,grass,gravel:0,woodland},habitat)
  assert.throws(()=>make(.85,-1),/woodland/)
  for(const s of [.1,1.42])assert.deepEqual(make(s),[])
  const steep=make(.85)
  const half=(a,b)=>make(.85,1,0,{...world,bounds:[a,-6,b,6]})
  assert.deepEqual([...half(-12,0),...half(0,12)],steep)
  const bytesOf=pages=>pages.flatMap(({bytes})=>Array.from({length:bytes.length/28},(_,i)=>bytes.subarray(i*28,i*28+28)))
  const sites=bytesOf(steep),shade=sites.filter(b=>b.readFloatLE(0)>0)
  assert(shade.length>5*(sites.length-shade.length)&&sites.length>200)
  const grade=land(.85)
  for(const b of sites){
    const x=b.readFloatLE(0),y=b.readFloatLE(4),z=b.readFloatLE(8),r=b.readFloatLE(12)
    assert(Math.hypot(x-4,z-3)>=1.9&&Math.hypot(x-7,z)>.81&&z<=5)
    if(x>=-3.4&&x<=1.5)assert(Math.abs(z-1.3)>.32)
    assert(Math.abs(floorAt(world,grade,x,z)-y-.0024-.056*r)<1e-5)
    assert(b[26]>=12&&b[26]<18)
  }
  const both=new Set(bytesOf(make(.62,1,.9)).map(b=>b.toString('hex')))
  const established=bytesOf(make(.62,0,.9))
  assert(established.length>60&&both.size>established.length)
  for(const b of established)assert(both.has(b.toString('hex')))
})


test('ground pages enforce the same limits as the Thrum reader before publication',()=>{
  const shoot={x:3,y:0,z:-1,radius:.46,material:15,angle:.5,dx:.1,dz:0,height:.3,width:.4,phase:.6}
  assert.equal(encodeScatter([shoot]).length,28)
  assert.throws(()=>encodeScatter([{...shoot,radius:.474}]),/460 mm/)
  assert.throws(()=>encodeScatter([{...shoot,material:24}]),/material/)
})

test('shallow ground and deep stone stop runners and the colonies agree across a streaming edge',()=>{
  const grade=floor.map((_,k)=>12+.76*(k%121*.25-15))
  const sample=(a,b)=>scatter({...spec,bounds:[a,-6,b,6]},grade,
    {seed:34,grass:.67,woodland:1.75,gravel:0},
    {seedbed:true,art:{density:()=>1},close:(x,z)=>[.82,.21,0,z>1?0:.84],plants:[[0,-3,.92]]})
  const whole=sample(-12,12)
  assert.deepEqual(whole,[...sample(-12,0),...sample(0,12)])
  let count=0
  for(const {bytes} of whole)for(let k=0;k<bytes.length;k+=28){
    const x=bytes.readFloatLE(k),z=bytes.readFloatLE(k+8)
    assert(z<=1&&Math.hypot(x,z+3)>.92)
    count++
  }
  assert(count>700)
})


test('slender exposed rock excludes herbs along its length while a sheltered lip can fill',()=>{
  const grade=floor.map((_,k)=>12+.67*(k%121*.25-15))
  const stone={id:'wall',x:-10,z:0,endX:10,endZ:0,radius:.28}
  const land={seedbed:true,art:{density:()=>1},close:()=>[.83,.2,0,.8]}
  const place=stones=>scatter(spec,grade,{seed:909,grass:.75,woodland:1.55,gravel:0},{...land,stones})
    .flatMap(({bytes})=>Array.from({length:bytes.length/28},(_,i)=>[bytes.readFloatLE(i*28),bytes.readFloatLE(i*28+8)]))
    .filter(([x])=>Math.abs(x)<10)
  const garden=place([stone])
  assert(garden.every(([,z])=>Math.abs(z)>.301))
  const near=points=>points.filter(([,z])=>Math.abs(z)>.302&&Math.abs(z)<.55).length
  assert(near(garden)>near(place([])))
  const far=points=>points.filter(([,z])=>Math.abs(z)>1)
  assert.deepEqual(far(garden),far(place([])))
})


test('streamed litter follows the rendered slope with every curled needle and no extra ground stains',async t=>{
  const {readFileSync}=await import('node:fs')
  const {fallenNeedles,needlePoints}=await import('./shed.mjs')
  const {duff}=await import('./wood.mjs')
  const dir=mkdtempSync(join(tmpdir(),'grove-shed-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const model=duff(5,0),name=model.name,models={[name]:{parts:model.parts().map(p=>p.buffers())}}
  const groups=[-.12,.66,1.08].map((yaw,k)=>({name,p:{
    x:-3+k*4,z:.25,yaw,key:String(k),scale:[1.28,.97,.85]}}))
  const ground=(x,z)=>floorAt(spec,floor,x,z)
  const {stats}=fallenNeedles(groups,models,ground,dir)
  assert.equal(stats.needles,36)
  assert(stats.maxContactError<1e-5&&stats.maxDeviation<.003)
  const bytes=readFileSync(join(dir,'needles.bin'))
  assert.equal(bytes.length,36*28)
  assert.deepEqual(fallenNeedles(groups.reverse(),models,ground,dir).stats,stats)
  const pages=scatter(spec,floor,{gravel:0,needles:true},null,bytes)
  assert.deepEqual(pages.reduce((s,p)=>s+p.description.counts[2],0),36)
  for(const {bytes:b,description:p} of pages){
    assert.equal(b.length,p.counts[2]*28)
    assert.equal(p.hash,sha(b))
    writeFileSync(join(dir,p.hash+'.bin'),b)
    for(let i=0;i<b.length;i+=28){
      const samples=needlePoints(b,i)
      assert(samples.every(([,y])=>y>=p.low&&y<=p.high))
      assert(Math.abs(Math.min(...samples.map(([x,y,z])=>y-ground(x,z))))<1e-5)
      const faded=needlePoints(b,i,0)
      for(let j=0;j<faded.length;j+=2)assert.deepEqual(faded[j],faded[j+1])
    }
  }
  assert.deepEqual(patchContacts({root:dir,product:{layer:{side:6,pages:pages.map(p=>p.description)}}}),[])
  assert.throws(()=>scatter(spec,floor,{needles:true,gravel:0},null,bytes.subarray(1)),/needle records/)
})
