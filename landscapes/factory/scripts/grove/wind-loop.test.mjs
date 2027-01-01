import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import validator from 'gltf-validator'
import {AnimationMixer,LoopOnce,Vector3} from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {Document} from './gltf.mjs'
import {windSample} from './sdk/bend.mjs'
import {windLoop} from './wind-loop.mjs'
import {motionFiles,motionPlant,supportsMotion} from './motion-source.mjs'
import {motionReview} from './motion-review.mjs'
import {optionsFor} from './cli.mjs'

// Include rooted, moving, sparse and fully occupied parts. A phase byte
// alone must not count as a moving vertex.
function plant(kind='all',tier){
  const doc=new Document(),g=doc.g
  g.scenes[0].nodes.push(0)
  g.nodes.push({mesh:0})
  g.materials.push({name:'blade'})
  const data=[3,72].map(limit=>{
    const position=new Float32Array(72*3),paint=new Uint8Array(72*4)
    for(let i=0;i<72;i++){
      const tip=i%3===2,x=Math.floor(i/3)*.035-.4
      position.set([x+.02*(i%3),tip?1+(tier??0)*.25:0,tip ? .2 : 0],3*i)
      const w=kind!=='still'&&tip&&i<limit
      paint.set([w?195:0,w&&kind==='all'?113:0,w&&kind==='all'?250:0,(i*39)%256],4*i)
    }
    return {position,paint}
  })
  const primitives=data.map(({position,paint})=>({
    attributes:{POSITION:doc.attribute('POSITION',position),_WIND:doc.attribute('_WIND',paint)},
    indices:doc.attribute('indices',Uint16Array.from({length:72},(_,i)=>i)),material:0
  }))
  const identity=tier==null?{name:'alder-0-0',extras:{species:'alder',variant:0,lod:0}}:
    {name:'fir-6-'+tier,extras:{level:tier}}
  g.meshes.push({...identity,primitives})
  return {data,source:doc.binary()}
}

test('a standard animation mixer follows painted branches and leaves through a wind loop',async()=>{
  const {data,source}=plant(),original=Buffer.from(source)
  for(const speed of [.05,12,22,150]){
    const {bytes,targets}=windLoop(source,speed)
    assert.equal(targets,8)
    const {issues}=await validator.validateBytes(new Uint8Array(bytes))
    assert.equal(issues.numErrors+issues.numWarnings,0,JSON.stringify(issues.messages))
    const {scene,animations}=await new GLTFLoader().parseAsync(new Uint8Array(bytes).buffer,'')
    assert.equal(animations.length,1)
    assert.equal(animations[0].duration,64)
    const meshes=[]
    scene.traverse(m=>{if(m.isMesh)meshes.push(m)})
    assert.equal(meshes.length,2)
    const mixer=new AnimationMixer(scene),action=mixer.clipAction(animations[0])
    action.setLoop(LoopOnce,1)
    action.clampWhenFinished=true
    action.play()
    const v=new Vector3(),d=[],start=[]
    for(const seconds of [0,.015625,.83,1.37,2.1,5.06,17.4,32.008,63.9,64]){
      mixer.setTime(seconds)
      const expected=windSample(1,speed,seconds),sample=[]
      for(const [index,m] of meshes.entries()){
        assert(!m.geometry.attributes._wind)
        const {position:p,paint:w}=data[index]
        for(let i=0;i<72;i++){
          expected(p,w,i,d)
          m.getVertexPosition(i,v)
          sample.push(v.x,v.y,v.z)
          const error=Math.hypot(v.x-p[3*i]-d[0],v.y-p[3*i+1]-d[1],v.z-p[3*i+2]-d[2])
          if(!w[4*i])assert.equal(error,0)
          else assert(error<(speed<=12 ? .0002 : .0012),String(error))
        }
      }
      if(seconds===0)start.push(...sample)
      if(seconds===64)assert.deepEqual(sample,start)
    }
  }
  assert.deepEqual(source,original)
})

test('rigid plants pass through and stem-only paint omits the six oscillation targets',()=>{
  const {source}=plant('still')
  assert.equal(windLoop(source,12).bytes,source)
  const stem=plant('stem').source
  assert.equal(windLoop(stem,12).targets,2)
  assert.deepEqual(windLoop(stem,12).bytes,windLoop(stem,12).bytes)
  assert.throws(()=>windLoop(windLoop(stem,12).bytes,12),/unanimated/)
})

test('wind-loop takes a positive speed and stays outside world exports',()=>{
  const args=['asset','alder','--motion','--wind-loop']
  assert.equal(optionsFor([...args,'12']).f['wind-loop'],'12')
  for(const speed of ['0','150.1','-3','fast','Infinity'])
    assert.throws(()=>optionsFor([...args,speed]),/wind-loop/)
  assert.throws(()=>optionsFor(['review','alder','--wind-loop','12']),/wind-loop/)
  assert.throws(()=>optionsFor(['asset','alder','--world','creek','--wind-loop','12']),/wind-loop/)
})

test('a fourth level without a variant tag inherits its form and clock from the family',async t=>{
  assert(supportsMotion('fir')&&supportsMotion('fern')&&!supportsMotion('rock'))
  const dir=mkdtempSync(join(tmpdir(),'grove-loop-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const levels=[0,1,2,3].map(lod=>{
    const file='fir-6-lod'+lod+'.glb'
    writeFileSync(join(dir,file),plant('all',lod).source)
    return {file,bounds:[[0,0,0],[1,1+.25*lod,1]]}
  })
  writeFileSync(join(dir,'family.json'),JSON.stringify({request:{kind:'fir'},registry:{'fir-6':{levels}}}))
  const files=motionFiles(dir)
  let first
  for(const entry of files){
    const source=readFileSync(entry.path)
    assert.throws(()=>motionPlant(source,{...entry,variant:7}),/match/)
    const {bytes}=windLoop(source,12,entry)
    const glb=await new GLTFLoader().parseAsync(new Uint8Array(bytes).buffer,'')
    const {values}=glb.animations[0].tracks[0]
    first??=values
    assert.deepEqual(values,first)
  }
  const html=readFileSync(motionReview(join(dir,'review'),files),'utf8')
  const rows=JSON.parse(html.match(/id="catalogue">([^<]+)<\/script>/)[1])
  assert.deepEqual(rows.map(r=>r.lod),[0,1,2,3])
  assert(rows.every(r=>r.height===1&&r.variant===6&&r.label==='Douglas fir'))
  assert.equal(rows[3].max[1],1.75)
  assert.match(html,/value="3"><span>Distant/)
})
