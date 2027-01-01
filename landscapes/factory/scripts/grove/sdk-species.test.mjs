import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {isDeepStrictEqual} from 'node:util'
import {mkdtempSync,readFileSync,rmSync} from 'node:fs'
import sharp from 'sharp'
import {publishSpeciesAsset} from './thrum-assets.mjs'
import {stock} from './sdk/stock.mjs'
import {growPatches} from './sdk/patches.mjs'
import {crownDraw} from './sdk/plant-maps.mjs'
import {locateInPage} from './sdk/inspect.mjs'
import {burial,seat} from './sdk/seat.mjs'
import {pack} from './sdk/compile.mjs'
import {readLibrary,library as readKit} from './read.mjs'
import {makeFamily} from './family.mjs'
import {motionReview} from './motion-review.mjs'
import {loopFamily} from './wind-loop.mjs'
import {fileHash} from './files.mjs'
import {surveyQuery} from './survey-query.mjs'
import {publishedPlants} from './sdk/published-plants.mjs'
import {propLevel} from './prop-level.mjs'
import {woodBudget,woodCost} from './sdk/wood-budget.mjs'
import {validateProduction} from './sdk/validate.mjs'

const grid={x:1.75,z:2.63}
const world={seed:47,grid:{origin:[-16,-16],width:32,length:32,step:1},
  river:{enabled:false,datum:0,course:[[-16,0],[16,0]],width:6,fall:0},trail:{enabled:false,side:1,offset:1}}
const source={physical:{world,spec:{seed:11}},registry:{}}
const patch={id:'hummocks',kit:'cushionmoss',bounds:[-6,-6,6,6],spacing:1.3,scale:[1,1],gust:18}
const ground=(x,z)=>1.4+.023*x+.014*z
const context={source,kept:[],clear:[],ground,grid,study:{why:(x,z)=>({height:ground(x,z),highDepth:0})}}

async function shelf(t,id){
  const root=mkdtempSync(join(tmpdir(),'grove-published-plants-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  await publishSpeciesAsset(id,root,{panelSize:256})
  const outputs=new Map(),library=stock(outputs,{},root)
  return {outputs,library,root}
}

function decode(bytes){
  const end=20+bytes.readUInt32LE(12)
  const src=JSON.parse(bytes.subarray(20,end)),bin=bytes.subarray(end+8)
  assert.equal(src.meshes.length,1)
  assert.equal(src.extensionsRequired,undefined)
  return Object.values(readLibrary(src,bin))[0]
}

function charts(bytes){
  const end=20+bytes.readUInt32LE(12)
  const g=JSON.parse(bytes.subarray(20,end)),bin=bytes.subarray(end+8)
  return g.images.map(({bufferView})=>{
    const {byteOffset=0,byteLength}=g.bufferViews[bufferView]
    return bin.subarray(byteOffset,byteOffset+byteLength)
  }).sort(Buffer.compare)
}

test('published moss keeps a real, non-solid footprint across all six meshes and quantised poses',async t=>{
  const {outputs,library}=await shelf(t,'cushionmoss')
  const kit=library.kit('cushionmoss'),src=JSON.parse(kit.file(kit.manifest.entry))
  const original=readLibrary(src,kit.file('cushionmoss.bin'))
  const ctx={...context,stock:library}
  const sizes=new Map()
  for(const lod of [0,1,2])for(const member of ['v0','v1']){
    const layer=growPatches([{...patch,lod,members:[member]}],ctx)
    const [plant]=layer.models.values()
    assert.equal(layer.models.size,1)
    assert.equal(plant.radius,0)
    assert(plant.root>0&&plant.crown>=plant.root)
    if(!lod)sizes.set(member,plant.root)
    assert.equal(sizes.get(member),plant.root)
    assert(layer.instances.length>25)
    const page=pack(layer.instances,grid)
    for(const instance of layer.instances){
      const {at:[x,y,z],yaw,scale}=locateInPage(page,instance.id,grid)
      const c=Math.cos(yaw*Math.PI/180)*scale,s=Math.sin(yaw*Math.PI/180)*scale
      for(const [u,w] of plant.mat.rim){
        const bed=ground(x+c*u+s*w,z+c*w-s*u)
        assert(y-plant.mat.skirt*scale<=bed)
        assert(bed-y<plant.height*scale*.22)
      }
    }
    assert.equal(outputs.size,1+2*lod+(member==='v1'?1:0))
    await plant.model()
    const bytes=outputs.get('assets/world/stock/cushionmoss/'+plant.file)
    assert.equal(await plant.bytes(),bytes.length)
    const model=decode(bytes)
    assert.deepEqual(model,original[model.name])
  }
  assert(sizes.get('v1')>sizes.get('v0'))
  assert.throws(()=>growPatches([{...patch,bendAway:true}],ctx),/brush reach/)
  assert.throws(()=>growPatches([{...patch,solid:true}],ctx),/no solid trunk/)
  assert.throws(()=>growPatches([{...patch,members:['v3']}],ctx),/Missing published/)
  for(const [reason,change] of [['relief',{ground:(x,z)=>x+z}],['paving',{paved:{at:()=>255}}],
    ['inundation',{study:{why:()=>({highDepth:.1})}}],['reserved',{clear:[{x:0,z:0,w:8,d:8,cos:1,sin:0}]}]]){
    const row=growPatches([patch],{...ctx,...change}).report[0]
    assert.equal(row.rejected[reason],row.sampled)
  }
  // An isolated candidate with just the rim on a flooded or paved bank.
  const trial={...patch,spacing:4,bounds:[0,0,4,4]}
  const [p]=growPatches([trial],ctx).instances
  const rim=(x,z)=>Math.hypot(x-p.x,z-p.z)>.1
  for(const rejected of [{study:{why:(x,z)=>({highDepth:rim(x,z)?.04:0})}},{paved:{at:(x,z)=>rim(x,z)?255:0}}])
    assert.equal(growPatches([trial],{...ctx,...rejected}).instances.length,0)
  const alter=manifest=>publishedPlants({...kit,manifest:{...kit.manifest,...manifest}})
  assert.throws(()=>alter({layer:'epiphyte'}),/requires a host/)
  assert.throws(()=>alter({layer:'tree'})({}),/Invalid mat/)
  const bad={...kit,file:name=>{
    if(name!==kit.manifest.entry)return kit.file(name)
    const doc=structuredClone(src)
    for(const m of doc.meshes)delete m.extras.footprint
    return Buffer.from(JSON.stringify(doc))
  }}
  assert.throws(()=>publishedPlants(bad)({}),/positive stem/)
})

test('gust allowance protects structures, shares the model and preserves an explicit source tier',async t=>{
  const {outputs,library}=await shelf(t,'alder')
  const ctx={...context,stock:library}
  const tree={...patch,kit:'alder',members:['v2'],bounds:[0,0,4,4],spacing:4,gust:0}
  const a=growPatches([tree],ctx),[p]=a.instances,[plant]=a.models.values()
  assert.equal(plant.level,1)
  assert(plant.radius>0&&plant.radius<plant.crown)
  const box={x:p.x+plant.crown+plant.sway(18)*.5+.08,z:p.z,w:.01,d:.01,cos:1,sin:0}
  for(const gust of [0,18]){
    validateProduction({schema:1,worlds:{valley:{patches:[{...tree,gust}]}}})
    const row=growPatches([{...tree,gust}],{...ctx,clear:[box]}).report[0]
    assert.equal(row.placed,gust?0:1)
    if(gust)assert.equal(row.rejected.reserved,1)
  }
  const both=growPatches([tree,{...tree,id:'other',solid:false,bounds:[-8,-8,-4,-4]}],ctx)
  assert.equal(both.models.size,2)
  const names=new Set(await Promise.all([...both.models.values()].map(specimen=>specimen.model())))
  assert.equal(names.size,1)
  assert.equal(outputs.size,2)
  const model=decode(outputs.get('assets/world/stock/alder/alder-2-1.glb'))
  assert.equal(model.tags.lod,1)
  assert(model.parts.some(p=>p.attributes._WIND.some(b=>b)))
  const kit=library.kit('alder')
  const [next]=plant.distant
  const mixed=crownDraw(await plant.glb(),await next.glb())
  assert(mixed>next.triangles&&mixed<plant.triangles*.56)
  assert.equal(crownDraw(await plant.glb(),await plant.glb()),undefined)
  const alternate=Buffer.from(await next.glb())
  const g=JSON.parse(alternate.subarray(20,20+alternate.readUInt32LE(12)))
  const mat=g.materials.find(m=>m.alphaMode==='MASK')
  const texture=g.textures[mat.pbrMetallicRoughness.baseColorTexture.index]
  const v=g.bufferViews[g.images[texture.source].bufferView]
  alternate[28+alternate.readUInt32LE(12)+(v.byteOffset??0)]^=1
  assert.equal(crownDraw(await plant.glb(),alternate),undefined)
  assert.throws(()=>publishedPlants({...kit,manifest:{...kit.manifest,stemRadius:0}})(tree),/positive stem/)
})

test('a standalone shrub carries just its used strips with the same paint, cutout pixels and texel scale',async t=>{
  const {outputs,library,root}=await shelf(t,'dogwood')
  const {dir,kit:family}=await makeFamily(join(root,'exports'),{kind:'dogwood',variants:[0]},undefined,{assetsRoot:root})
  const sources=readKit(family.dir,'library')
  const {levels}=JSON.parse(readFileSync(join(dir,'family.json'))).registry['dogwood-0']
  const files=levels.map(l=>join(dir,l.file))
  const hashes=files.map(file=>fileHash(file))
  const view=join(root,'review'),page=motionReview(view,files)
  const html=readFileSync(page,'utf8')
  const rows=JSON.parse(html.match(/id="catalogue">([^<]+)<\/script>/)[1])
  assert.deepEqual(rows.map(r=>r.lod),[0,1,2])
  assert.match(html,/value="auto"><span>Auto/)
  assert(rows[1].auto.pixels[0]>rows[1].blendPixels720[1])
  assert.equal(rows[1].auto.drawTriangles,rows[2].triangles)
  assert(!rows[0].auto&&!rows[2].auto)
  const single=readFileSync(motionReview(join(root,'single'),[files[1]]),'utf8')
  assert.doesNotMatch(single,/value="auto"><span>Auto/)
  for(const [i,row] of rows.entries()){
    const js=readFileSync(join(view,'models',row.file),'utf8')
    const base64=js.match(/^document\.currentScript\.glb="([a-zA-Z0-9+/=]+)"\n$/)[1]
    assert(Buffer.from(base64,'base64').equals(readFileSync(files[i])))
    assert.equal(row.file,hashes[i]+'.js')
    assert.equal(row.bytes,levels[i].glbBytes)
    assert.equal(row.viewBytes,levels[i].cost.viewBytes)
    assert(row.moving&&row.id==='dogwood')
  }
  const loop=loopFamily(join(root,'loops'),files,12)
  assert.equal(loop.animated,3)
  const receipt=JSON.parse(readFileSync(join(loop.dir,'loops.json')))
  assert.deepEqual(receipt.models.map(m=>m.source),hashes)
  for(const [i,entry] of receipt.models.entries()){
    const path=join(loop.dir,entry.name),clip=readFileSync(path)
    assert.equal(fileHash(path),entry.sha256)
    assert.equal(entry.bytes,clip.length)
    assert(isDeepStrictEqual(charts(clip),charts(readFileSync(files[i]))))
  }
  assert.deepEqual(files.map(file=>fileHash(file)),hashes)
  const kit=library.kit('dogwood'),src=JSON.parse(kit.file(kit.manifest.entry))
  const bin=kit.file('dogwood.bin'),original=readLibrary(src,bin),maps=new Map()
  const choose=publishedPlants(kit)
  for(const lod of [0,1,2]){
    const [plant]=choose({lod,members:['v0']})
    await plant.model(maps)
    const bytes=outputs.get('assets/world/stock/dogwood/'+plant.file)
    const model=decode(bytes),name=model.name,scene=src.scenes.findIndex(s=>s.name===name)
    const level=levels[lod],portable=readFileSync(join(dir,level.file))
    assert.equal(level.glbBytes,portable.length)
    assert.deepEqual(level.cost,woodCost(level.triangles))
    assert(isDeepStrictEqual(charts(portable),charts(bytes)))
    // The family library welds vertices. Compare the export to its own
    // source mesh so a lost wind weight or changed index cannot hide.
    const standalone=decode(portable),source=sources[standalone.name]
    assert.equal(standalone.parts.length,source.parts.length)
    for(const [i,p] of standalone.parts.entries()){
      const before=source.parts[i]
      assert.equal(p.material,before.material)
      assert(isDeepStrictEqual(p.indices,before.indices))
      for(const field of Object.keys(before.attributes))if(field!=='TEXCOORD_0')
        assert(isDeepStrictEqual(p.attributes[field],before.attributes[field]),field)
    }
    const full=propLevel(src,bin,{name,scene,bytes:kit.manifest.stats[0][lod].bytes},kit.file)
    assert(bytes.length<full.length*.65)
    assert(portable.length<full.length*.65)
    const jsonEnd=20+bytes.readUInt32LE(12)
    const g=JSON.parse(bytes.subarray(20,jsonEnd)),data=bytes.subarray(jsonEnd+8)
    for(const [i,p] of model.parts.entries()){
      const {attributes:a,indices}=original[name].parts[i],b=p.attributes
      assert.deepEqual(p.indices,indices)
      for(const field of Object.keys(a))if(field!=='TEXCOORD_0')assert.deepEqual(a[field],b[field])
      if(p.material==='dogwood'){assert.deepEqual(a.TEXCOORD_0,b.TEXCOORD_0);continue}
      const bark=p.material==='pnwbark',first=bark?3:1
      for(let j=0;j<a.TEXCOORD_0.length;j+=2){
        assert.equal(a.TEXCOORD_0[j],(b.TEXCOORD_0[j]+first)/4)
        assert.equal(a.TEXCOORD_0[j+1],b.TEXCOORD_0[j+1])
      }
      if(lod)continue
      const m=g.materials[g.meshes[0].primitives[i].material]
      const refs=[[m.pbrMetallicRoughness.baseColorTexture,bark?'pnw-bark.jpg':'pnw-forbs.cutout.png']]
      if(bark)refs.push([m.normalTexture,'pnw-bark.normal.jpg'],[m.occlusionTexture,'pnw-bark.orm.jpg'])
      for(const [ref,file] of refs){
        const view=g.bufferViews[g.images[g.textures[ref.index].source].bufferView]
        const result=await sharp(data.subarray(view.byteOffset,view.byteOffset+view.byteLength)).raw().toBuffer()
        const source=sharp(kit.file('textures/'+file))
        const {width,height}=await source.metadata()
        const crop=await source.extract({left:first*width/4,top:0,width:width/4,height}).raw().toBuffer()
        assert.equal(result.length,crop.length)
        if(!bark)assert(result.equals(crop))
        else{
          let sum=0
          for(let k=0;k<crop.length;k++)sum+=(result[k]-crop[k])**2
          assert(Math.sqrt(sum/crop.length)<2,file)
        }
      }
    }
    assert.equal(maps.size,4)
  }
  assert(bin.equals(kit.file('dogwood.bin')))
})

test('a streamside stool fits its individual supports before occupying a site',async t=>{
  const {library}=await shelf(t,'dogwood')
  const ctx={...context,stock:library}
  const bank={...patch,kit:'dogwood',members:['v2'],bounds:[0,0,4,4],spacing:4}
  const flat=growPatches([bank],ctx)
  const [pose]=flat.instances,[model]=flat.models.values(),{feet}=model
  assert(feet.length>2)
  const distance=(x,z)=>Math.hypot(x-pose.x,z-pose.z)
  const boundary=(x,z)=>distance(x,z)>.01
  for(const rejected of [{ground:(x,z)=>boundary(x,z)?-1:0},
    {study:{why:(x,z)=>({highDepth:boundary(x,z)?.1:0})}},
    {paved:{at:(x,z)=>boundary(x,z)?255:0}}]){
    const row=growPatches([bank],{...ctx,...rejected}).report[0]
    assert.equal(row.rejected.supports,1)
    assert.equal(row.placed,0)
  }
  // With the ground just below the outer roots, a rounded seat must
  // still be stable on both the preliminary fit and the delivery pass.
  const bed=(x,z)=>boundary(x,z)?1.01938:1.10137
  const fitted=growPatches([bank],{...ctx,ground:bed})
  assert.equal(fitted.report[0].adjusted,1)
  const rows=fitted.instances
  assert.equal(rows.length,1)
  const delivered=pack(rows,grid)
  assert(burial(rows[0],feet,bed,grid)>=.012)
  assert.deepEqual(seat(rows,feet,bed,grid,new Set()).changed,[])
  assert.deepEqual(pack(rows,grid),delivered)
})

test('projected survey queries agree with full interpolation and preserve patch prefixes',()=>{
  const h=Float32Array.from({length:33**2},(_,i)=>i/1089)
  const fields={slope:h,storm_damage:h,wind_exposure:h,moisture:h}
  const physical={...source.physical,source:{h,fields}}
  const study=surveyQuery(physical)
  const stock={kit:()=>({manifest:{kind:'family',budgets:{models:{'v.glb':{triangles:60}}}},
    scene:{members:{v:{model:'v.glb',growth:'shrub',pivot:'ground',root_radius_m:.08,radius_m:.35}}}})}
  const ctx={source:{...source,physical},ground,kept:[],clear:[],stock}
  const rule={...patch,kit:'fern',gust:0,ranges:{wind_exposure:[.35,.67],height:[.33,.68]}}
  const fast=growPatches([rule],ctx)
  const slow=growPatches([rule],{...ctx,study:{why:study.why}})
  assert.deepEqual(fast.instances,slow.instances)
  assert.deepEqual(fast.report,slow.report)
  assert(fast.instances.length>10)
})

test('view budgets respect both takeover thresholds, lamp eligibility and resident reuse',()=>{
  assert.deepEqual([1440,1441,7111,7112].map(n=>woodCost(n).side),[64,128,128,256])
  assert(woodCost(24000).lampShadows&&!woodCost(24001).lampShadows)
  const group={model:'alder',triangles:1440,count:20000,glb:1100,bytes:200}
  const bill=woodBudget([group,{...group,count:7}])
  assert.equal(bill.models,1)
  assert.equal(bill.viewBytes,36*2*4*(4096+1024+256+64+16+4))
  assert.equal(bill.glbBytes,1100)
  assert.equal(bill.placementBytes,400)
  assert.equal(bill.allMeshTriangles,1440*20007)
  assert.equal(bill.largestModelTriangles,1440)
  const middle={model:'lighter',level:1,triangles:720,glb:600}
  const far={model:'last',level:2,triangles:260,glb:350}
  const both={...group,distant:[middle,far]}
  const paired=woodBudget([both,{...both,count:1},group])
  assert.equal(paired.instances,40001)
  assert.equal(paired.models,1)
  assert.equal(paired.meshFiles,3)
  assert.equal(paired.glbBytes,2050)
  assert.equal(paired.triangles,2420)
  assert.equal(paired.allMeshTriangles,2160*20001+1440*20000)
  assert.equal(paired.viewBytes,bill.viewBytes)
  const shared=woodBudget([{...group,distant:[{...middle,drawTriangles:790}]}])
  assert.equal(shared.triangles,1440+720)
  assert.equal(shared.allMeshTriangles,(1440+790)*group.count)
  const pinned=woodBudget([both,{...middle,bytes:200,count:2}])
  assert.equal(pinned.glbBytes,2050)
  assert.equal(pinned.meshFiles,3)
  assert.equal(pinned.models,2)
  assert.equal(pinned.viewBytes,2*bill.viewBytes)
  const caps={viewMiB:bill.viewBytes/1024**2,glbMiB:bill.glbBytes/1024**2,instances:20007,
    allMeshTriangles:bill.allMeshTriangles,largestModelTriangles:1440}
  const recipe=plantBudget=>({schema:1,worlds:{valley:{plantBudget}}})
  validateProduction(recipe(caps))
  assert.throws(()=>validateProduction(recipe({instances:-1})))
  assert.throws(()=>validateProduction(recipe({viewMB:128})))
  const split=[group,{...group,count:7}]
  assert.deepEqual(woodBudget(split,caps,'valley'),bill)
  for(const name of Object.keys(caps))
    assert.throws(()=>woodBudget(split,{[name]:caps[name]*.9999},'valley'),
      error=>error.message.startsWith('valley plantBudget.'+name+' exceeded'))
  assert.throws(()=>woodBudget([group,{...group,model:'other'}],{viewMiB:1.5}),/viewMiB/)
})

test('opt-in recruitment reads the published niche and keeps an accepted prefix on moist, level soil',async t=>{
  const {library}=await shelf(t,'dogwood')
  const h=new Float32Array(33**2).fill(1.13),fill=v=>new Float32Array(h.length).fill(v)
  const fields={wetness:fill(.89),bedrock_exposure:fill(0),insolation:fill(.66),flow:fill(24),
    slope:Float32Array.from(h,(_,i)=>i%33>=16?1.1:0)}
  const physical={...source.physical,source:{h,fields},spec:{seed:11,climate:{moisture:.23}}}
  const ctx={source:{...source,physical},stock:library,kept:[],ground:()=>1.13,clear:[],grid}
  const rule={...patch,id:'bank',kit:'dogwood',bounds:[-12,-12,12,12],spacing:2.5,habitat:true}
  validateProduction({schema:1,worlds:{valley:{patches:[rule]}}})
  const dense=growPatches([rule],ctx)
  const brush={...rule,bendAway:true}
  validateProduction({schema:1,worlds:{valley:{patches:[brush]}}})
  const soft=growPatches([brush],ctx)
  const [leaves]=soft.models.values(),[firm]=dense.models.values()
  assert.equal(soft.report[0].bendAway.radius,.55)
  assert(soft.report[0].bendAway.maximumSway>soft.report[0].gust.maximumSway)
  assert.deepEqual(soft.report[0].gust,dense.report[0].gust)
  assert(leaves.sway(0,true)>leaves.sway(18))
  assert.equal(await leaves.model(),await firm.model())
  assert.notEqual(leaves.asset,firm.asset)
  const withoutAsset=p=>p.instances.map(({asset,...pose})=>pose)
  assert.deepEqual(withoutAsset(soft),withoutAsset(dense))
  assert(dense.report[0].rejected.habitat>5)
  assert(dense.instances.length>10)
  assert(dense.instances.every(p=>p.x<0))
  const sparse=growPatches([{...rule,density:.4}],ctx)
  assert(sparse.instances.length>1&&sparse.instances.length<dense.instances.length)
  assert.deepEqual(dense.instances.slice(0,sparse.instances.length),sparse.instances)
  const directed=growPatches([{...rule,habitat:false}],ctx)
  assert(directed.instances.some(p=>p.x>0))
  assert(directed.instances.length>dense.instances.length)
  const dry={...physical,spec:{seed:11,climate:{moisture:-1}}}
  assert.equal(growPatches([rule],{...ctx,source:{...source,physical:dry}}).instances.length,0)
})
