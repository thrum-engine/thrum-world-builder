// What can be wrong on /showcase.html without anybody seeing it. How it looks: tests/showcase_pictures.py.
import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {chapters} from '../web/lab/showcase/chapters.js'
import {Fineness} from '../web/lab/showcase/fineness.js'
import {Photograph} from '../web/lab/showcase/photograph.js'
import {STEPS} from '../web/lab/showcase/tour.js'
import {View} from '../web/lab/showcase/view.js'
import {bright,contrast,inks,placeAt,toned} from '../web/lab/showcase/paper.js'

globalThis.innerWidth=1440;globalThis.innerHeight=900
const node=()=>({style:{setProperty(){}},classList:{toggle(){}},addEventListener(){},setAttribute(){},querySelector:()=>({})})
const eyeRest=[0,1.6,.08],turned=new T.Matrix4().compose(new T.Vector3(.01,.02,-.015),new T.Quaternion().setFromEuler(new T.Euler(.03,-.05,.02)),new T.Vector3(1,1,1))
const follow=(n,p)=>new T.Vector3(...p).applyMatrix4(turned),stage={follow,eyeRest,face:()=>follow('Head',[0,1.57,.08])}
// A camera that stood a little to one side, held a little askew.
const camera=()=>{
  const m=new T.Matrix4().makeRotationFromEuler(new T.Euler(.02,.7,-.032,'YXZ')),[x,y,z]=[0,1,2].map(i=>new T.Vector3().setFromMatrixColumn(m,i)),o=new T.Vector3(...eyeRest).addScaledVector(z,1.82).addScaledVector(x,.03)
  return {position:o.toArray(),right:x.toArray(),up:y.toArray(),back:z.toArray(),fov_y_deg:13,aspect:.8}
}

test('the photograph and the live picture show the same place at the same pixel, on a wide window and on a phone, near and far',()=>{
  const shot={camera:camera()}
  for(const [w,h,page] of [[1440,900,{left:300,right:340,top:0,bottom:0}],[390,844,{left:0,right:0,top:66,bottom:304}]])for(const open of [true,false])for(const k of [1,3.3]){
    const ph=new Photograph({root:node(),line:node(),home:'',book:{a:shot}})
    Object.assign(ph,{stage,shot,open,near:{k,x:40*(k-1),y:-30*(k-1)}});ph.size(w,h,page)
    const view=new View(T,new T.PerspectiveCamera(28,1,.02,40));view.size(w,h,page);view.fit(ph.framing,{seconds:0});view.step(1/60)
    const q=shot.camera,at=v=>follow('Head',v),o=at(q.position),way=v=>at(q.position.map((a,i)=>a+v[i])).sub(o).normalize(),own=new T.PerspectiveCamera(q.fov_y_deg,q.aspect,.05,40)
    own.position.copy(o);own.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(way(q.right),way(q.up),way(q.back)));own.updateProjectionMatrix();own.updateMatrixWorld()
    for(const d of [[0,0,0],[.07,.03,.02],[-.08,-.1,-.05],[0,.13,0]]){
      const p=at(eyeRest.map((v,i)=>v+d[i])),a=p.clone().project(own),b=p.clone().project(view.camera),r=ph.rect
      assert.ok(Math.hypot(r.x+(a.x+1)/2*r.w-(b.x+1)/2*w,r.y+(1-a.y)/2*r.h-(1-b.y)/2*h)<.05,`${w} ${open} ${k} ${d}`)
    }
  }
})

test('a glide ends exactly at the framing, and what is under the pointer stays there when one comes closer',()=>{
  const view=new View(T,new T.PerspectiveCamera(28,1,.02,40)),shot={at:()=>new T.Vector3(0,1.5,.05),width:.3,height:.36,lens:15,from:[.2,.03,1]}
  view.size(1440,900,{left:300,right:340,top:20,bottom:70});view.fit({...shot,at:()=>new T.Vector3(0,.9,0),height:1.8,lens:24},{seconds:0});view.step(1/60)
  view.fit(shot,{seconds:1});for(let i=0;i<70;i++)view.step(1/60)
  const [x,y]=view.spot(new T.Vector3(0,1.5,.05))
  assert.ok(Math.abs(x-(300+(1440-340))/2)<.5&&Math.abs(y-(20+830)/2)<.5,`${x} ${y}`)
  assert.ok(!view.flying)
  const p=new T.Vector3(.05,1.55,.05),[u,v]=view.spot(p),from=[u,v]
  // a point in the plane of the framing
  const plane=new T.Vector3().setFromMatrixColumn(view.camera.matrixWorld,2),q=p.clone().addScaledVector(plane,-plane.dot(p.clone().sub(view.now.at)));const [a,b]=view.spot(q)
  view.zoom(.5,2*a/1440-1,1-2*b/900);for(let i=0;i<200;i++)view.step(1/60)
  const [c,d]=view.spot(q)
  assert.ok(Math.hypot(a-c,b-d)<1,`${a} ${b} went to ${c} ${d}, from ${from}`)
})

test('it draws two points for each of the screen, never fewer than one, and all of them again once she stands still',()=>{
  let ratio=1,busy=true
  const gl={getExtension:()=>null},renderer={getContext:()=>gl,getPixelRatio:()=>ratio,setPixelRatio:r=>{ratio=r},setSize(){}}
  globalThis.document??={createElement:()=>({}),addEventListener(){}}
  const f=new Fineness(renderer,{list:new Map()},()=>busy)
  f.fitSize(1440,900)
  assert.equal(ratio,2)
  for(let i=0;i<4000;i++)f.begin(40)
  assert.equal(ratio,1)
  busy=false
  for(let i=0;i<60;i++)f.begin(16)
  assert.equal(ratio,2)
  busy=true;f.begin(16)
  assert.equal(ratio,1)
})

test('words stay readable whatever place lies behind them, and white stays white',()=>{
  for(const places of [[[1,1,1],[1,1,1]],[[.62,.58,.5],[.4,.38,.33]],[[.02,.03,.01],[.10,.09,.02]],[[.3,.25,.1],[.05,.05,.1]],[[.95,.8,.5],[.02,.02,.02]],[[.2,.2,.2],[.2,.2,.2]]]){
    const n=inks(places),to=n.ink==='dark'?1:0
    assert.ok(n.least>4.4,`${places} ${n.least}`)
    for(const g of n.papers)assert.ok(contrast(bright(g),n.soft[0])>=4.4,`${places} on paper ${contrast(bright(g),n.soft[0])}`)
    places.forEach((c,i)=>{assert.ok(n.shades[i]<=.22);if(!n.short[i])assert.ok(contrast(bright(toned(c,to,n.shades[i])),n.soft[0])>=4,`${places} on the place ${contrast(bright(toned(c,to,n.shades[i])),n.soft[0])}`)})
  }
  const white=inks([[1,1,1],[1,1,1]]);assert.deepEqual(white.papers,[[1,1,1],[1,1,1]]);assert.deepEqual(white.shades,[0,0])
  // a wall that is red in one direction and green in the other, turned by a quarter
  const w=8,h=4,data=new Float32Array(4*w*h);for(let j=0;j<h;j++)for(let i=0;i<w;i++)data.set(i<w/2?[9,0,0,1]:[0,9,0,1],4*(j*w+i))
  const at=(y,d)=>placeAt(T,{scene:{background:{image:{data,width:w,height:h}},backgroundIntensity:1,backgroundRotation:{y}},renderer:{toneMappingExposure:1}},new T.Vector3(...d))
  assert.ok(at(0,[0,0,1])[1]>.9&&at(0,[0,0,-1])[0]>.9);assert.ok(at(Math.PI,[0,0,1])[0]>.9)
})

test('the tour only presses what is there, lasts about a minute, and the words are for visitors',()=>{
  const p={stage:{light:{places:Object.fromEntries(['Window','Shade','Sun','Evening','Studio','Daylight','Flame'].map(k=>[k,{}]))},wind:{}},facts:{hair:'Hair.'},portraits:[{id:'hair_front',name:'From the front'}],pictureOf:()=>'',layers:{list:[{id:'clay',name:'The sculpt',say:''},{id:'guides',name:'Guide hairs',say:''}]},part:()=>null,shoot(){},wear(){},light(){}}
  const list=chapters(p),options=c=>typeof c.options==='function'?c.options(p):c.options,pressed=[]
  p.open=(c,o)=>{pressed.push([c,o])}
  for(const [,go] of STEPS)go(p)
  for(const [c,o] of pressed){const chapter=list.find(l=>l.id===c);assert.ok(chapter,c);assert.ok(options(chapter).some(x=>x.id===o),`${c} ${o}`)}
  const seconds=STEPS.reduce((s,[t])=>s+t,0)
  assert.ok(seconds>50&&seconds<75,String(seconds))
  const words=JSON.stringify(list.map(c=>[c.name,typeof c.say==='function'?c.say(p):c.say,options(c).map(o=>[o.name,o.title,typeof o.say==='function'?'':o.say])]))
  assert.doesNotMatch(words,/\bv\d|softbody|clip\b|shader|undefined|study|studies|cost|tier/i)
})
