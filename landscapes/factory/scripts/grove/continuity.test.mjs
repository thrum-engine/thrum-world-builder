import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,writeFileSync,rmSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {cameraPath,inspectBands,frameWindow} from './continuity.mjs'
import {radial,referenceFocal} from './foliage-detail.mjs'
import {reviewThrum} from './views.mjs'
import {trackSite} from './switches.mjs'
import {optionsFor} from './cli.mjs'

const extent=[1280,720]
const tuft={mesh:'mesh-tuft-2-2-blade',bank:[0,1],band:[.5,.1,2,10]}
const cutout={...tuft,mesh:'mesh-tuft-2-2-culm'}
const near={...tuft,band:[.5,.1,0,2]}
const record=Buffer.alloc(28)
record.writeBigUInt64LE(12345678901234567n)
record.writeFloatLE(1.55,12)
record.writeFloatLE(-8,16)
record.writeFloatLE(1,20)
const pose=(z=0,x=0)=>({eye:[x,1.65,z],at:[x,1.65,z-1],fov:58})
function web(scales){
  return {rows:scales.map(([scale,presented],i)=>({...pose(),clock:100+i*20,delta:20,quality:{scale},presented}))}
}

test('focus on original frame IDs, retaining the preceding submission and original clock',()=>{
  const path=cameraPath(web([10,10,11,11,11,12,13].map(i=>['Native',i])),{extent})
  assert.deepEqual(frameWindow(path),{path})
  assert.deepEqual(frameWindow(path,'5'),{path:path.slice(1,3),
    selection:{from:5,to:5,previous:2,first:5,last:5,pairs:1}})
  assert.deepEqual(frameWindow(path,'3-6').path,path.slice(1))
  assert.deepEqual(frameWindow(path,'0-6').path,path)
  assert.deepEqual(frameWindow(path,'2-4').path.map(s=>s.frame),[0,2])
  for(const arg of ['0','1','3-4'])assert.throws(()=>frameWindow(path,arg),e=>e.diagnostic?.code==='NO_FRAME_PAIR')
  for(const arg of ['','-1','1-3-4','6-4','1.4','3s','0-7','1e9'])
    assert.throws(()=>frameWindow(path,arg),e=>e.diagnostic?.code==='INVALID_ARGUMENT'&&e.diagnostic.limit[1]===6)
  assert.throws(()=>optionsFor(['native','river-bend','stills','--frames','24']),/with continuity/)
  assert.throws(()=>optionsFor(['continuity','take','--site','2']),/--pixels/)
})

test('site queries preserve all 64 bits and distinguish a stable tree from an absent or unbound one',()=>{
  const first='18446744073709551614',second='18446744073709551615'
  const data=Buffer.alloc(56)
  data.writeBigUInt64LE(BigInt(first))
  data.writeBigUInt64LE(BigInt(second),28)
  const scene={draws:[tuft],impostors:[{bank:[1,1]}]}
  assert.deepEqual(trackSite(scene,data,second),{site:second,events:0,pixels:0,peak:null})
  assert.equal(trackSite(scene,data,first).site,first)
  for(const key of [0,'-1','0.5','18446744073709551616','draw-0','01'])assert.throws(()=>trackSite(scene,data,key),/decimal/)
  assert.throws(()=>trackSite({draws:[tuft]},data,second),e=>e.diagnostic?.code==='SITE_UNAVAILABLE')
  assert.throws(()=>trackSite(scene,data,'0'),/active placement/)
  data.writeBigUInt64LE(BigInt(second))
  assert.throws(()=>trackSite(scene,data,second),/active placement/)
})

test('an atlas-only tree keeps its own admission limit and has no imaginary mesh blend',()=>{
  const table={pivot_m:[0,.1,0],views:[{extent_m:[1,2]}]}
  const threshold=referenceFocal(58)*2/8
  const crown={species:'fir-1',table,threshold,transition:[.8*threshold,threshold],bank:[0,1]}
  const scene={extent,draws:[],impostors:[crown],foliageReplay:radial}
  const path=cameraPath({fps:30,pose:[pose(.2),pose(-.1),pose(.1)]},scene)
  const result=inspectBands([],record,path,extent,{scene})
  assert.equal(result.byFamily.fir.records,1)
  assert.equal(result.byFamily.fir.switches,0)
  assert.deepEqual(result.events.toSorted((a,b)=>a.frame-b.frame).map(q=>q.kind),['leave','enter'])
})

test('count a multicomponent plant once and distinguish a band swap from a whole-plant change',()=>{
  const path=cameraPath({fps:30,pose:[pose(),pose(-7),pose(),pose(3),pose()]},{extent})
  const p=inspectBands([tuft,cutout,near],record,path,extent)
  assert.equal(p.byFamily.tuft.records,1)
  assert.equal(p.byFamily.tuft.switches,2)
  assert.deepEqual(p.events.map(e=>e.kind),['leave','enter'])
  assert.deepEqual(p.timeline.map(t=>t.visible),[1,1,1,0,1])
  assert.equal(p.events[1].key,'12345678901234567')
  assert.equal(p.over24,2)
  assert.equal(p.rescale,0)
})
test('never count the field edge or a camera turn behind the eye as a ground pop',()=>{
  const path=cameraPath({fps:30,pose:[pose(0,20),pose(),pose(-20),pose()]},{extent})
  assert.equal(inspectBands([tuft],record,path,extent).changes,0)
  assert.throws(()=>inspectBands([tuft],record.subarray(0,27),path,extent))
  assert.throws(()=>inspectBands([{...tuft,bank:[1,1]}],record,path,extent))
})
test('a change of internal extent can remove a plant while the player stands still',()=>{
  const trip=web([['Native',10],['Half',10],['Native',11],['Half',12],['Percent85',13]])
  const path=cameraPath(trip,{extent})
  assert.deepEqual(path.map(q=>q.height),[720,720,360,612])
  const p=inspectBands([tuft],record,path,extent)
  assert.equal(p.rescale,2)
  assert.deepEqual(p.events.map(q=>q.frame),[3,4])
  assert.deepEqual(p.events.map(q=>q.second),[.08,.1])
  assert.equal(p.events[0].u,.5)
  assert.equal(p.events[0].v,.5)
  assert.throws(()=>cameraPath(web([['Native',10],['Bad',11]]),{extent}))
})
test('a matched diagnostic varies detail admission only on the chosen ground families',t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-hold-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const world='study',motion='take.json',file=join(dir,'views.json')
  const fir={...tuft,mesh:'mesh-fir-1-2-bark'}
  writeFileSync(join(dir,motion),JSON.stringify({world,fps:30,pose:[pose()]}))
  const run=(families,ratio)=>{
    writeFileSync(file,JSON.stringify({world,motion,frames:[0],detailProbe:{ratio,families}}))
    return reviewThrum({extent,shots:[pose()],draws:[tuft,near,fir]},file,world)
  }
  const p=run(['tuft'],.5)
  assert.deepEqual(p.draws.map(d=>d.band),[[.5,.1,1,5],[.5,.1,0,1],fir.band])
  assert.deepEqual(p.shots,run(['tuft'],1).shots)
  assert.equal(tuft.band[3],10)
  assert.throws(()=>run(['fir'],1))
  assert.throws(()=>run(['flower'],1))
  assert.throws(()=>run(['tuft'],0))
})


import {holdDetail} from './views.mjs'
test('a held plant has one complete level with every neighbour still following its original bands',()=>{
  const keys=Buffer.concat([record,record,record])
  keys.writeBigUInt64LE(123n,0)
  keys.writeBigUInt64LE(124n,56)
  const draws=[tuft,cutout,{...near,mesh:'fine'}].map((q,i)=>({...q,bank:[0,i===2?2:3]}))
  const site='12345678901234567'
  const held=holdDetail(draws,keys,{site,meshes:[tuft.mesh,cutout.mesh]})
  assert.deepEqual(held.filter(d=>!d.band).map(d=>d.mesh),[tuft.mesh,cutout.mesh])
  assert.deepEqual(held.filter(d=>d.band).map(d=>d.bank),[[0,1],[2,1],[0,1],[2,1],[0,1]])
  assert.equal(holdDetail(draws,keys,{site,meshes:[]}).length,5)
  assert.deepEqual(draws.map(d=>d.bank),[[0,3],[0,3],[0,2]])
  assert.throws(()=>holdDetail(draws,keys,{site,meshes:[tuft.mesh]}))
  assert.throws(()=>holdDetail(draws,keys,{site,meshes:['fine',tuft.mesh]}))
  assert.throws(()=>holdDetail(draws,keys,{site:'125',meshes:[]}))
  const d={mesh:'near-rock',alternatives:{levels:[['far-rock',1]]},matrix:[[1]]}
  assert.deepEqual(holdDetail([d],null,{site:'draw-0',meshes:['far-rock']}),[{mesh:'far-rock',matrix:d.matrix}])
  assert.throws(()=>holdDetail([d],null,{site:'draw-0',meshes:['other']}))
})


test('holding a crown splits both banks and leaves no overlap with the mesh',async()=>{
  const {isolate}=await import('./views.mjs')
  const draws=[{mesh:'bark',bank:[0,4],band:[1,0,2,4]},{mesh:'leaves',bank:[0,4],band:[1,0,2,4]}]
  const impostors=[{species:'fir-1',bank:[0,6],threshold:80,transition:[70,80]}]
  const bank=Buffer.alloc(28*6)
  bank.writeBigUInt64LE(1234n,56)
  const pin=meshes=>isolate({draws,impostors},bank,{site:'1234',meshes})
  const near=pin(['bark','leaves']),far=pin(['crown-fir-1'])
  assert.deepEqual(near.impostors.map(i=>i.bank),[[0,2],[3,3]])
  assert.equal(near.draws.filter(d=>!d.band).length,2)
  assert.deepEqual(far.impostors.map(d=>[d.bank,d.threshold]),[[[0,2],80],[[2,1],1e6],[[3,3],80]])
  assert.deepEqual(far.impostors.map(d=>d.transition),[[70,80],undefined,[70,80]])
  assert.deepEqual(far.draws.map(d=>d.bank),[[0,2],[3,1],[0,2],[3,1]])
  assert.throws(()=>pin(['crown-fir-1','bark']))
  assert.throws(()=>pin(['crown-fir-2']))
  assert.equal(pin([]).impostors.length,2)
  assert.deepEqual(impostors,[{species:'fir-1',bank:[0,6],threshold:80,transition:[70,80]}])
})
