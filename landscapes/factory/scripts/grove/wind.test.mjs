import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {family,json} from './files.mjs'
import {field} from './wind.mjs'
import {parasol} from './cinder.mjs'
import {glass} from './rosette.mjs'

// The engine addresses a mask in UV0 at the vertex. Distinct material
// islands of the same living tissue must displace together at the seam.
const address=x=>Math.min(255,Math.max(0,Math.floor(x*256)))
function sample(bytes,uv,i){
  const k=3*(address(uv[2*i])+256*address(uv[2*i+1]))
  return [bytes[k],bytes[k+1]]
}
function models(count,make){
  const all=[]
  for(let i=0;i<count;i++)for(let level=0;level<3;level++){
    const m=make(i,level)
    all.push(m.parts().map(p=>({a:p.buffers().attributes,name:p.material})))
  }
  return all
}
test('Cinder collector throats stay rooted and every shared lip vertex rides the cap',()=>{
  const profile=json(join(family,'recipes/parasol.json'))
  const assets=models(profile.forms.length,(i,l)=>parasol(profile,i,l))
  const gill=field(assets.flat().filter(p=>p.name==='lamella'))
  const cap=field(assets.flat().filter(p=>p.name==='pileus'))
  assert(gill.report.moving>0&&gill.report.anchors>0)
  assert.equal(cap.report.vertices,cap.report.moving)
  for(const parts of assets){
    const map=new Map()
    for(const {a,name} of parts){
      const {TEXCOORD_0:uv,POSITION:p}=a
      for(let i=0;i<p.length/3;i++){
        const key=p.subarray(3*i,3*i+3).join('/')
        const row=map.get(key)??{}
        const w=name==='stipe'?[0,0]:sample(name==='lamella'?gill.bytes:cap.bytes,uv,i)
        if(row[name])assert.deepEqual(row[name],w,'UV seam')
        row[name]=w
        map.set(key,row)
      }
    }
    let lip=0,base=0
    for(const {lamella,stipe,pileus} of map.values()){
      if(lamella&&stipe){assert.deepEqual(lamella,stipe,'stem joint');base++}
      if(lamella&&pileus){
        assert.deepEqual(lamella,pileus,'outer lip')
        assert.deepEqual(pileus,[114,73])
        lip++
      }
    }
    assert(lip>=6&&base>=3)
  }
})
test('rosettes move in a breeze at every detail level with each rhizome anchored',()=>{
  const all=models(6,glass).flat()
  const {bytes}=field(all)
  for(const {a} of all){
    let anchored=0,moving=0
    for(let i=0;i<a._WIND.length/4;i++){
      const w=sample(bytes,a.TEXCOORD_0,i)
      if(!a._WIND[i*4]&&!a._WIND[i*4+1]){
        assert.deepEqual(w,[0,0]);anchored++
      }else if(w[0]||w[1])moving++
    }
    assert(moving>0&&anchored>0)
  }
})

import {basis} from './basis.mjs'
import {strips} from './cuticle.mjs'
import {groups,evidence} from './sway.mjs'

test('one pigment strip per living leaf survives tangent splits and the exact wind lookup',()=>{
  let count=0
  const list=[]
  for(let i=0;i<6;i++)for(let level=0;level<3;level++){
    const plant=glass(i,level)
    count+=plant.tags.shells-1
    const part=basis(plant.parts()[0].buffers())
    list.push({part,a:part.attributes,name:'wax'})
  }
  const {report}=strips(list)
  assert.equal(report.leaves,count)
  assert.equal(report.sources,127)
  const apices=new Map()
  assert(report.swatches<=15&&report.worstColourRms<.09)
  for(const g of list){
    assert(g.coat.every(t=>t>0&&t<1))
    g.a={...g.a,TEXCOORD_0:g.coat}
  }
  const {bytes}=field(list)
  for(const [index,{a}] of list.entries()){
    const seam=new Map()
    let tips=0
    for(let i=0;i<a._WIND.length/4;i++){
      const w=sample(bytes,a.TEXCOORD_0,i)
      if(!a._WIND[4*i]&&!a._WIND[4*i+1])assert.deepEqual(w,[0,0])
      if(a._WIND[4*i+1]===37){
        assert(w[0]&&w[1]);tips++
        const key=a.POSITION.subarray(3*i,3*i+3).join('/')
        const uv=[...a.TEXCOORD_0.subarray(2*i,2*i+2)]
        if(!apices.has(key))apices.set(key,{uv,levels:new Set()})
        assert.deepEqual(uv,apices.get(key).uv,'Tip changed pigment strip')
        apices.get(key).levels.add(index%3)
      }
      const key=a.POSITION.subarray(3*i,3*i+3).join('/')
      if(seam.has(key))assert.deepEqual(w,seam.get(key))
      seam.set(key,w)
    }
    assert(tips>0)
  }
  assert.equal(apices.size,report.sources)
  for(const tip of apices.values())assert.deepEqual([...tip.levels],[0,1,2])
})
test('paired foliage evidence discounts common motion and a static image offset',()=>{
  const {stats,pixels}=evidence([[[20,40,20,1],[10,40,0,9]],[[110,60,10,120],[100,60,14,9]]])
  assert.equal(stats.response,2)
  assert.equal(stats.still,3)
  assert.equal(stats.breeze,3)
  assert.equal(pixels[0]+pixels[1],0)
  assert(pixels[2]>0&&pixels[3]>0)
})
test('reject mismatched time, pose, content and wind controls',()=>{
  const air={identity:{id:'river'},settings:'a',breeze:[1,0],
    frames:[0,1,2].map(time=>({eye:[0,0,0],at:[0,0,1],fov:67,time}))}
  const still={...structuredClone(air),breeze:[0,0]}
  assert.equal(groups(air,still)[0].indices.length,3)
  assert.throws(()=>groups(air,air))
  assert.throws(()=>groups(air,{...still,settings:'b'}))
  assert.throws(()=>groups(air,{...still,identity:{id:'other'}}))
  still.frames[1].time+=1
  assert.throws(()=>groups(air,still))
  still.frames[1].time--
  still.frames[2].eye[2]=1
  assert.throws(()=>groups(air,still))
})
import {rosetteIntersections,contactGraph} from './crossings.mjs'

test('all succulent blades meet the crown and intersections stay in the basal quarter',()=>{
  let sheaths=0
  for(let i=0;i<6;i++)for(let level=0;level<3;level++){
    const model=glass(i,level)
    const parts=model.parts().map(p=>basis(p.buffers()))
    const {leaves,crossings}=rosetteIntersections(parts)
    assert.equal(leaves,model.tags.shells-1)
    assert.equal(contactGraph(parts).assemblies,1)
    sheaths+=crossings.length
    for(const {reach} of crossings)assert(reach<.25,model.name+' radial fraction '+reach)
  }
  assert(sheaths>0,'Expected to detect the overlapping sheaths')
})

test('river control removes just the two gains and rejects a different sky or wind',async()=>{
  const {shooting}=await import('./thrum-scene.mjs')
  const start={name:'east',eye:[1,2,3],at:[1,2,2],fov:48}
  const camera={shots:[start],sun:[340,10],extent:[640,360]}
  const basin={...camera,water:{file:'water.bin'}}
  const scene={world:{grid:{origin:[-10,-10],width:20,length:20},river:{fall:.02}}}
  const settings={river:{bands:[.19,.33],wind:1.04,foam:1.75}}
  const change={'no-flow-bands':true}
  const base=shooting(basin,scene,'stills',settings)
  const control=shooting(basin,scene,'stills',settings,change)
  assert.deepEqual(control,{...base,water:{...base.water,bands:[0,0]}})
  assert.deepEqual(base.water.bands,[.19,.33])
  assert.throws(()=>shooting(camera,scene,'stills',settings,change),/needs a river/)
  const run={identity:{id:'river'},settings:'a',breeze:[1,0],gust:.13,bands:base.water.bands,
    frames:[0,1,2].map(time=>({...start,time}))}
  const quiet={...run,bands:control.water.bands}
  assert.equal(groups(run,quiet,'ripples')[0].indices.length,3)
  for(const other of [run,{...quiet,bands:[.01,0]},{...quiet,settings:'no-sky'},{...quiet,gust:.12},{...quiet,breeze:[0,0]}])
    assert.throws(()=>groups(run,other,'ripples'))
  assert.throws(()=>groups(quiet,run,'ripples'))
})


test('motion mask protects seams, clipped edges and all four cells of a UV corner',()=>{
  const uv=[0,0, 1,1, .5,.5, .496,.496, .496,.504, .504,.496, .504,.504, 1,1, .1,.9]
  const weights=[[0,0],[205,19],[0,0],[99,128],[52,27],[0,15],[42,0],[23,239],[255,255]]
  const run=uv=>field([{name:'tuft',type:'tuft',a:{
    TEXCOORD_0:uv,_WIND:Uint8Array.from(weights.flatMap(([b,t])=>[b,t,0,0]))
  }}])
  const {bytes,report}=run(uv)
  assert.deepEqual(report,{vertices:9,anchors:2,moving:3,suppressed:4,peak:[255,255]})
  for(const i of [0,2,3,4,5,6])assert.deepEqual(sample(bytes,uv,i),[0,0])
  for(const i of [1,7])assert.deepEqual(sample(bytes,uv,i),[23,19])
  assert.deepEqual(sample(bytes,uv,8),[255,255])
  assert.throws(()=>run([NaN,.5]),/tuft/)
})
