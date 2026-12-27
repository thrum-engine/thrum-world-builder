import test from 'node:test'
import assert from 'node:assert/strict'
import {Ray,Vector3} from 'three'
import {triangles,cameraSamples,passages} from './lens.mjs'
import {through,brushCost} from './ramble.mjs'
import {shooting} from './thrum-scene.mjs'
import {optionsFor} from './cli.mjs'

test('a still can change the output size while retaining the camera, game settings and material options',()=>{
  const probe={shots:[{name:'Opening',eye:[0,1.6,0],at:[0,1.5,-1],fov:61}],extent:[640,360],sun:[24,12]}
  const scene={world:{grid:{origin:[-4,-4],width:8,length:8}}},settings={extent:[1280,720]}
  const request=['native','alpine','stills','--extent']
  const {f}=optionsFor([...request,'3840x2160'])
  const normal=shooting(probe,scene,'stills',settings)
  const large=shooting(probe,scene,'stills',settings,f)
  assert.deepEqual(normal.extent,[1280,720])
  assert.deepEqual(large,{...normal,extent:[3840,2160]})
  assert.deepEqual(probe.extent,[640,360])
  assert.deepEqual(settings.extent,[1280,720])
  for(const s of ['239x540','3840x2160.0','1280','4096x4097','320 x 320','640x480x2','+640x480'])
    assert.throws(()=>optionsFor([...request,s]),e=>e.diagnostic?.path==='--extent')
  for(const argv of [['browser','alpine','inspect'],['native','alpine','film'],
    ['native','alpine','stills','--against','recording']])
    assert.throws(()=>optionsFor([...argv,'--extent=1024x768']),/Invalid still size/)
})

test('close rays see the opaque centre, pass through a cutout and ignore the far surface',()=>{
  const front=[-1,-1,-.38,1,-1,-.38,0,1,-.38],back=[-1,-1,-.8,1,-1,-.8,0,1,-.8]
  const vertices=[...front,...back],indices=[0,1,2,3,4,5]
  const uv=[.05,.5,.95,.5,.5,.5,.81,.4,.81,.6,.81,.5]
  const mask={data:Buffer.from([0,255]),width:2,height:1}
  const tree=triangles(vertices,indices,uv,mask)
  const ray=new Ray(new Vector3(-.25,0,0),new Vector3(0,0,-1))
  assert.equal(tree.cast(ray,.01,1),.8)
  assert.equal(tree.cast(ray,.01,.58),.58)
  ray.origin.x=.21
  assert(Math.abs(tree.cast(ray,.01,1)-.38)<1e-6)
  assert.equal(tree.cast(ray,.5,1),.8)
  const rows=Array.from({length:50},(_,k)=>[...front].map((x,i)=>i%3===0?x+2*k:x))
  const wide=triangles(rows.flat(),Array.from({length:150},(_,i)=>i))
  const face={}
  wide.cast(ray,.01,1,face)
  assert.equal(face.back,false)
  wide.cast(new Ray(new Vector3(0,0,-1),new Vector3(0,0,1)),.01,1,face)
  assert.equal(face.back,true)
  ray.origin.x=72
  assert(Math.abs(wide.cast(ray,.01,1)-.38)<1e-6)
})
test('browser samples use the submitted eye and the recording clock, not callback order',()=>{
  const rows=Array.from({length:301},(_,i)=>({clock:150+i*50,delta:50,presented:1+Math.floor(i/2),
    eye:[0,1.66,6-i*.04],at:[0,1.66,5-i*.04],fov:48}))
  const samples=cameraSamples({rows})
  assert.equal(samples.length,151)
  assert.equal(samples[100].sourceFrame,200)
  assert.equal(samples[100].second,10.05)
  const frames=cameraSamples({pose:rows,fps:20})
  assert.equal(frames[100].second,10)
  const hit={coverage:.52,central:.39,withinHalfMetre:.05}
  const moments=passages([{...hit,second:.12},{...hit,coverage:.78,second:.33},
    {...hit,coverage:0,second:.48},{...hit,second:1}])
  assert.equal(moments.length,2)
  assert.equal(moments[0].peak.second,.33)
})
test('scouting favours open space but brush never becomes a new wall',()=>{
  const height=()=>0,opening=[0,-5],goal=[[0,5,.43]]
  const clear={free:()=>true,clearance:()=>3}
  const bounds=[-5,-6,5,6]
  const brush=brushCost((x,y,z,r,soft)=>soft&&Math.hypot(x,z)<.71&&y>.85,height,1.65)
  const plain=through(clear,height,bounds,.24,opening,goal)
  const bent=through({...clear,brush},height,bounds,.24,opening,goal)
  assert(plain.points.some(([x,z])=>Math.hypot(x,z)<.4))
  assert(bent.points.every(([x,z])=>Math.hypot(x,z)>.8))
  const inside=through({...clear,brush},height,[-.5,-6,.5,6],.24,opening,goal)
  assert(inside.points.some(([x,z])=>Math.hypot(x,z)<.4))
  assert.deepEqual(opening,[0,-5])
})
test('invalid water settings fail before submitting a native or browser frame',()=>{
  const probe={water:{},shots:[{eye:[0,1.6,0]}],extent:[640,360],sun:[24,12]}
  const scene={world:{grid:{origin:[-4,-4],width:8,length:8},river:{fall:0}}}
  for(const [river,reason] of [[{reach:0},/reflection reach/],[{mirror:.203},/mirror limit/]]){
    assert.throws(()=>shooting(probe,scene,'stills',{river}),reason)
  }
  assert.equal(shooting(probe,scene,'stills',{river:{mirror:.2}}).water.mirror,.2)
})


test('native timing traces use simulation steps, not elapsed frame times',async()=>{
  const {studyShots}=await import('./views.mjs')
  const {metalCapture}=await import('./thrum-run.mjs')
  const metal={metal:{percent:75}}
  assert.deepEqual(metalCapture(metal,'taau','cinder',true),{world:'cinder',percent:75,walk:true})
  assert.throws(()=>metalCapture(metal,'recipe','cinder'),/reconstruction/)
  assert.throws(()=>metalCapture({metal:{percent:60}},'taau','cinder'),/supported/)
  const samples=Array.from({length:161},(_,i)=>({eye:[1,2,-i],at:[1,2,-i-1],
    order:i+18,fov:47,elapsedUs:i===8?456000:3000}))
  const tape={samples,fps:30}
  assert.equal(cameraSamples(tape)[20].submitted,78)
  assert.deepEqual(studyShots(tape,[{second:2}],61)[0],{
    name:'review-0-f60',eye:[1,2,-60],at:[1,2,-61],fov:47,sourceFrame:60,submitted:78
  })
  assert.throws(()=>cameraSamples({samples}),/recording with camera/)
})

test('solar rays span the disk and project into the correct image quadrant',async()=>{
  const {sunProbe}=await import('./lens.mjs')
  const view=[new Vector3(0,0,-1),new Vector3(1,0,0),new Vector3(0,1,0),1,16/9]
  const probe=sunProbe([28,9])
  assert.equal(probe.rays.length,9)
  for(const ray of probe.rays.slice(1))assert(Math.abs(ray.angleTo(probe.rays[0])*180/Math.PI-.2667)<1e-8)
  const [u,v]=probe.project(...view)
  assert(u>.5&&v<.5)
  assert.deepEqual(sunProbe([0,0]).project(...view),[.5,.5])
  assert.equal(sunProbe([180,7]).project(...view),null)
  assert.equal(sunProbe([90,34]).project(...view),null)
  assert.equal(sunProbe([25,-5]),null)
})
