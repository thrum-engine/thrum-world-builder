// The page for judging hair on its own: the shared stage with this one feature on it, and the movements that show its faults.

import * as T from 'three'
import {cast,guessTier,makeRenderer,openStage} from '../stage.js'
import {Rig} from '../camera.js'
import {build} from '../panel.js'
import {attach} from '../hair.js'
import {check} from './check.js'
import {cost as price} from './cost.js'

// With &hold the page stays put while other people save files that it also uses.
if(new URLSearchParams(location.search).has('hold'))import.meta.hot?.on('vite:beforeFullReload',()=>{throw new Error('Held: not reloading')})

const el=id=>document.getElementById(id),params=new URLSearchParams(location.search),canvas=document.querySelector('canvas')
const people=await cast(),who=people.find(p=>p.id===params.get('c'))??people[0],tier=guessTier()
const renderer=makeRenderer(canvas,tier)
const stage=await openStage({renderer,id:who.id,name:who.name,tier})
el('name').textContent=who.name
// Nobody is ever drawn unclothed: on this page the plain suit is on in every frame, and nothing can take it off.
Object.defineProperty(stage.uniforms.suit,'value',{get:()=>1,set(){}})
stage.play(params.get('clip')??'Idle')
stage.before(0,0)
stage.settle()

let hair=null
try{hair=stage.others.hair=await attach(stage)}catch(e){console.error(e);el('note').textContent=e.message}
const rig=new Rig(T,stage.camera)

// Movements of the head that a clip does not have: degrees of turn, nod and tilt over time.
const TURNS={
  Still:()=>[0,0,0],
  Turn:t=>[62*Math.sin(t*1.5),0,0],
  Snap:t=>[60*Math.tanh(6*Math.sin(t*1.3)),0,0],
  Nod:t=>[0,24*Math.sin(t*1.7),0],
  Tilt:t=>[0,0,28*Math.sin(t*1.4)],
  Shake:t=>[38*Math.sin(t*8)*Math.max(0,Math.sin(t*.8)),0,0],
  Around:t=>[46*Math.sin(t*1.1),20*Math.sin(t*1.7+1),16*Math.sin(t*.9+2)]
}
let turning=params.get('turn')??'Still',turnTime=0
const own={yaw:0,nod:0,tilt:0},Q=new T.Quaternion(),E=new T.Euler(0,0,0,'YXZ'),rad=Math.PI/180
const lookAhead=params.has('ahead')

// Head and shoulders. The whole figure, in its suit, is only for measuring what hair costs from afar.
const shots={Face:stage.shots.Face,Bust:stage.shots.Bust,Full:stage.shots.Full,
  Brows:()=>({at:stage.follow('Head',eye(0,.012,0)),width:.14,height:.085,from:[0,.02,1]}),
  Eye:()=>({at:stage.follow('Head',eye(.031,0,0)),width:.06,height:.045,from:[.1,.02,1]}),
  'Eye side':()=>({at:stage.follow('Head',eye(.031,0,0)),width:.06,height:.045,from:[1,.08,.45]}),
  Side:()=>({at:stage.follow('Head',eye(0,-.05,-.08)),width:.42,height:.46,from:[1,.05,.02]}),
  'Other side':()=>({at:stage.follow('Head',eye(0,-.05,-.08)),width:.42,height:.46,from:[-1,.05,.02]}),
  Back:()=>({at:stage.follow('Head',eye(0,-.08,-.1)),width:.46,height:.54,from:[.12,.06,-1]}),
  Above:()=>({at:stage.follow('Head',eye(0,.03,-.08)),width:.36,height:.36,from:[.05,1.7,.5]})}
const pivot=n=>{const m=new T.Matrix4().copy(stage.skeleton.boneInverses[stage.skeleton.bones.findIndex(b=>b.name===n)]).invert(),p=new T.Vector3().setFromMatrixPosition(m);return [p.x,p.y,p.z]}
const L=pivot('EyeLeft'),R=pivot('EyeRight'),eye=(x,y,z)=>[x,(L[1]+R[1])/2+y,(L[2]+R[2])/2+z]
let shot=params.get('shot')??'Face'
const shoot=(n,ease=true)=>{shot=n;rig.fit((shots[n]??shots.Face)(),ease);draw()}

const goal={}
function draw(){
  const pick=(options,value,set)=>build({kind:'pick',options,value,set}),section=(title,...kids)=>{const s=document.createElement('section'),h=document.createElement('h2');h.textContent=title;s.append(h,...kids);return s}
  const range=(name,min,max,value,set)=>build({name,kind:'range',min,max,step:(max-min)/200,value,set})
  el('panel').replaceChildren(
    section('Person',pick(people.map(p=>({id:p.id,label:p.name})),who.id,id=>{const u=new URL(location);u.searchParams.set('c',id);location.href=u})),
    section('View',pick(Object.keys(shots).filter(n=>n!=='Full'),shot,shoot)),
    section('Head',pick(Object.keys(TURNS),turning,n=>{turning=n;turnTime=0;eased=0;draw()}),range('Turn',-75,75,own.yaw,v=>own.yaw=v),range('Nod',-40,40,own.nod,v=>own.nod=v),range('Tilt',-35,35,own.tilt,v=>own.tilt=v)),
    section('Body',pick([...stage.clips,'Still'],stage.clip,n=>{stage.play(n);draw()})),
    section('Air',range('Wind',0,1,stage.wind.level,v=>stage.wind.level=v),range('From',-180,180,stage.wind.heading,v=>stage.wind.heading=v)),
    section('Hair',...(hair?.controls??[]).map(build)),
    section('Face',build({kind:'chips',options:stage.expressions.map(n=>({id:n,label:n,on:goal[n]>0})),toggle:n=>{goal[n]=goal[n]?0:1;draw()}})),
    section('Light',range('Round',-180,180,stage.light.angle,v=>{stage.light.angle=v;stage.light.place()}),range('Height',-15,80,stage.light.height,v=>{stage.light.height=v;stage.light.place()}))
  )
}

let held=null
canvas.addEventListener('pointerdown',e=>{held=e.pointerId;canvas.setPointerCapture(e.pointerId);rig.still()})
canvas.addEventListener('pointermove',e=>{if(held===e.pointerId)rig.turn(e.movementX,e.movementY)})
for(const k of ['pointerup','pointercancel'])canvas.addEventListener(k,()=>{held=null})
canvas.addEventListener('wheel',e=>{e.preventDefault();rig.zoom(Math.exp(Math.max(-.5,Math.min(.5,e.deltaY*.0018))),2*e.clientX/innerWidth-1,1-2*e.clientY/innerHeight)},{passive:false})
addEventListener('keydown',e=>{if(e.key==='h'&&!e.metaKey&&!e.ctrlKey)document.body.classList.toggle('bare')})
function resize(){const bare=params.has('bare');renderer.setSize(innerWidth,innerHeight,false);rig.size(innerWidth,innerHeight,{left:0,right:bare||innerWidth<=640?0:272,top:0,bottom:0})}
addEventListener('resize',resize)
if(params.has('bare'))document.body.classList.add('bare')
resize()
draw()
shoot(shot,false)
rig.step(0)

const neck=stage.bone('Neck'),head=stage.bone('Head')
let clock=0,last=performance.now(),frames=0,since=0,cost=0,eased=0,posed=[0,0,0]
// One frame of the whole page. The checks call it by hand with a fixed step.
function advance(dt,draws=true){
  clock+=dt
  turnTime+=dt
  for(const n in goal){const v=stage.set[n]??0,g=goal[n];stage.set[n]=Math.abs(g-v)<.004?g:v+(g-v)*(1-Math.exp(-dt/.11))}
  if(lookAhead){stage.look.on=true;stage.look.target.set(0,1.6,8)}
  stage.before(dt,clock)
  // From one movement to the next in a third of a second, as the stage eases from clip to clip; `jump` skips that.
  const aim=(TURNS[turning]??TURNS.Still)(turnTime),ease=eased<.35?dt/Math.max(dt,.35-eased):1
  eased+=dt
  posed=posed.map((v,i)=>v+(aim[i]-v)*ease)
  const [yaw,nod,tilt]=posed
  for(const [b,w] of [[neck,.4],[head,.6]])b.quaternion.multiply(Q.setFromEuler(E.set((nod+own.nod)*w*rad,(yaw+own.yaw)*w*rad,(tilt+own.tilt)*w*rad)))
  stage.pose()
  stage.air(dt,clock)
  const s=performance.now()
  hair?.step(dt,clock)
  cost+=performance.now()-s
  stage.after(dt,clock)
  rig.step(dt)
  if(draws)stage.render()
}
let paused=false
function frame(now){
  requestAnimationFrame(frame)
  const dt=Math.min(.05,Math.max(0,(now-last)/1000))
  last=now
  if(paused||dt<.0005)return // two frames with one time stamp: the stage's flesh divides by the step
  advance(dt)
  frames++
  since+=dt
  if(since>.6){el('stats').textContent=`${Math.round(frames/since)} frames a second, hair ${(cost/frames).toFixed(2)} ms on the processor${hair?.note?'\n'+hair.note():''}`;frames=since=cost=0}
}
requestAnimationFrame(frame)
window.study={T,stage,rig,hair,shots,shoot,advance,own,goal,draw,turn:(n,jump=false)=>{turning=n;turnTime=0;eased=jump?1:0;draw()},pause:v=>{paused=v},check:o=>check(window.study,o),cost:o=>price(window.study,o),
  // Take hair off and put it, or another version of it, back on.
  use:async (how=attach)=>{hair?.dispose();hair=null;hair=stage.others.hair=window.study.hair=await how(stage);draw()},get clock(){return clock},ready:true}
