// The page for judging eyes: one person at a time, from the front, the side and below, open, half shut, shut and looking around,
// beside a photograph of the same pose, and with a check that counts what shows through the lids.
// Address: ?c=henrik picks the person, ?view=Side the view, ?state=Shut the pose, ?with=skin,expressions adds other studies' work.

import {requireActor} from '../cast.js'
import * as T from 'three'
import {cast,guessTier,makeRenderer,openStage} from '../stage.js'
import {Features} from '../features.js'
import {Rig} from '../camera.js'
import {build} from '../panel.js'
import {leaks} from './check.js'

const el=id=>document.getElementById(id),params=new URLSearchParams(location.search),canvas=document.querySelector('canvas')
// While pictures are being taken (?hold), someone saving a shared file must not reload the page. Vite gives up a reload when this throws.
if(params.has('hold'))import.meta.hot?.on('vite:beforeFullReload',()=>{throw new Error('Reload held back')})
const people=await cast(),who=requireActor(people,params.get('c')),tier=guessTier()
const renderer=makeRenderer(canvas,tier)
renderer.debug.onShaderError=(gl,program,vs,fs)=>{
  for(const s of [vs,fs]){const e=(gl.getShaderInfoLog(s)??'').split('\n').filter(l=>/ERROR/.test(l));for(const l of e.slice(0,6)){const n=+(l.match(/ERROR: \d+:(\d+)/)?.[1]??0);console.error('shader',l,'|',gl.getShaderSource(s).split('\n').slice(Math.max(0,n-2),n+1).join(' // '))}}
  console.error('program',gl.getProgramInfoLog(program))
}
const stage=await openStage({renderer,id:who.id,name:who.name,tier})
stage.camera.fov=params.has('fov')?+params.get('fov'):3 // about a metre away, where a portrait is taken from. Nearer, the eyes would squint at the lens and look smaller than in the photographs
stage.camera.near=.03
stage.play(params.get('clip')??'Still')
stage.before(0,0)
stage.settle()
el('name').textContent=who.name

const topics=['eyes',...(params.get('with')?.split(',').filter(Boolean)??[])]
const features=new Features(()=>{})
await features.open(stage,topics)
let eyes=stage.others.eyes??null
if(!eyes)el('note').textContent=features.list.get('eyes')?.note??'The eyes did not load'

const rig=new Rig(T,stage.camera),bone=n=>{const m=new T.Matrix4().copy(stage.skeleton.boneInverses[stage.skeleton.bones.findIndex(b=>b.name===n)]).invert(),p=new T.Vector3().setFromMatrixPosition(m);return [p.x,p.y,p.z]}
const c=eyes?eyes.forms.map(e=>e.centre):[bone('EyeLeft'),bone('EyeRight')],both=[0,1,2].map(i=>(c[0][i]+c[1][i])/2),at=(p,x,y,z)=>stage.follow('Head',[p[0]+x,p[1]+y,p[2]+z])
const VIEWS={
  Eyes:()=>({at:at(both,0,.002,.01),width:.112,height:.058,from:[0,0,1]}),
  'Left eye':()=>({at:at(c[0],.0006,.001,.012),width:.042,height:.042,from:[0,0,1]}),
  'Right eye':()=>({at:at(c[1],-.0006,.001,.012),width:.042,height:.042,from:[0,0,1]}),
  Side:()=>({at:at(c[0],.002,.0015,.006),width:.05,height:.05,from:[1,.02,.18]}),
  'Three quarter':()=>({at:at(c[0],.001,.001,.011),width:.046,height:.046,from:[.62,.05,1]}),
  'From the nose':()=>({at:at(c[0],-.002,.001,.012),width:.046,height:.046,from:[-.55,.05,1]}),
  Below:()=>({at:at(c[0],0,.001,.010),width:.046,height:.046,from:[.12,-.62,1]}),
  Above:()=>({at:at(c[0],0,.002,.010),width:.046,height:.046,from:[.05,.62,1]}),
  Face:()=>stage.shots.Face()
}
const STATES={
  Open:{},Half:{close:.5},Shut:{close:1},Blinking:{run:t=>({close:Math.max(0,Math.min(1,.5-.62*Math.cos(t*1.7)))})},
  Left:{yaw:30},Right:{yaw:-30},Up:{pitch:20},Down:{pitch:-20},Around:{run:t=>({yaw:26*Math.sin(t*.7),pitch:17*Math.sin(t*1.13+.6)})},Alive:{free:true}
}
const PHOTOS={Open:{'Left eye':'open',Side:'side',Eyes:'both'},Shut:{Eyes:'shut'},Left:{Eyes:'left'},Up:{Eyes:'up'},Down:{Eyes:'down'}}
let view=params.get('view')??'Eyes',state=params.get('state')??'Open',beside=params.get('photo')!=='0',lashes=params.has('lashes')?params.get('lashes')!=='0':!/hair/.test(params.get('with')??''),before=false
const look=n=>{view=n;rig.fit((VIEWS[n]??VIEWS.Eyes)());draw()}

function pose(p={}){
  if(!eyes)return
  eyes.close.left=eyes.close.right=p.close??0
  eyes.gaze.on=!p.free;eyes.gaze.yaw=p.yaw??0;eyes.gaze.pitch=p.pitch??0
  eyes.idle=!!p.free;eyes.still=!p.free
  eyes.wide=p.wide??0
}
function photo(){
  const f=document.querySelector('figure'),n=PHOTOS[state]?.[view]
  f.hidden=!(beside&&n)
  if(n){f.firstElementChild.src=`/lab/eyes/${who.id}/photo-${n}.jpg`;f.firstElementChild.alt=`${who.name}, photograph, ${n}`;f.lastElementChild.textContent='Photograph in the same pose';f.firstElementChild.onerror=()=>{f.hidden=true}}
}
async function swap(on){before=on;if(on)features.detach('eyes');else{await features.attach('eyes');if(lashes)stage.others.eyes?.lashes(true)}eyes=stage.others.eyes??null;draw()}
let report=null
function draw(){
  const pick=(options,value,set)=>build({kind:'pick',options,value,set}),section=(title,...kids)=>{const s=document.createElement('section'),h=document.createElement('h2');h.textContent=title;s.append(h,...kids);return s}
  const range=(name,min,max,value,set)=>build({name,kind:'range',min,max,step:(max-min)/200,value,set}),kids=[
    section('Person',pick(people.map(p=>({id:p.id,label:p.name})),who.id,id=>{const u=new URL(location);u.searchParams.set('c',id);u.searchParams.set('view',view);u.searchParams.set('state',state);location.href=u})),
    section('View',pick(Object.keys(VIEWS),view,look)),
    section('Pose',pick(Object.keys(STATES),state,n=>{state=n;pose(STATES[n]);draw()})),
    section('Compare',build({name:'Photograph beside',kind:'switch',value:beside,set:v=>{beside=v;photo()}}),build({name:'Test lashes',kind:'switch',value:lashes,set:v=>{lashes=v;eyes?.lashes(v)}}),build({name:'As it was before',kind:'switch',value:before,set:swap}))
  ]
  if(eyes)kids.push(section('Eyes',...eyes.controls.map(build)))
  kids.push(section('Light',range('Round',-180,180,stage.light.angle,v=>{stage.light.angle=v;stage.light.place()}),range('Height',-15,80,stage.light.height,v=>{stage.light.height=v;stage.light.place()}),range('Lamp',0,6,stage.light.key.intensity,v=>{stage.light.key.intensity=v}),range('Room',0,1.2,stage.scene.environmentIntensity,v=>{stage.scene.environmentIntensity=v})))
  const check=section('What shows through the lids',build({name:'Count it',kind:'button',press:async()=>{const b=document.createElement('p');check.append(b);report=await measure({tell:n=>{b.textContent=`${n} pictures`}});draw()}}))
  if(report){const t=document.createElement('table');t.innerHTML=`<tr><th>Pictures</th><td>${report.pictures}</td></tr><tr><th>Eye beyond the lid edge</th><td>${report.beyond} px</td></tr><tr><th>Eye with lids shut</th><td>${report.shut} px</td></tr><tr><th>Inside of a lid seen</th><td>${report.inside} px</td></tr><tr><th>Inside of the head seen</th><td>${report.through} px</td></tr><tr><th>Worst place</th><td>${report.worst??'none'}</td></tr>`;check.append(t)}
  kids.push(check)
  el('panel').replaceChildren(...kids)
  photo()
}
// One of the check's pictures in colours: grey what is as it should be, red the finds.
function paint({size,pixels,bare,front,near,close}){
  const c=document.createElement('canvas');c.width=c.height=size;const g=c.getContext('2d'),im=g.createImageData(size,size)
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const i=4*(y*size+x),o=4*((size-1-y)*size+x),w=pixels[i],eye=w===1||w===2,wrong=(eye&&(close===1||(bare[i]===3&&bare[i+1]>=front&&bare[i+2]-pixels[i+2]<near)))||w===4||w===6
    const q=wrong?(w===6?[255,0,255]:w===4?[255,160,0]:[255,0,0]):eye?(w===1?[225,225,235]:[235,170,170]):w===3?[120+4*(pixels[i+1]%12),130,140]:w===5?[90,95,100]:[0,0,0]
    im.data.set([...q,255],o)
  }
  g.putImageData(im,0,0);return c
}
const measure=async o=>{const was=paused;paused=true;try{return await leaks(stage,eyes,{...o,after:()=>pose(STATES[state])})}finally{paused=was}}

let held=null
canvas.addEventListener('pointerdown',e=>{held=e.pointerId;canvas.setPointerCapture(e.pointerId);rig.still()})
canvas.addEventListener('pointermove',e=>{if(held===e.pointerId)rig.turn(e.movementX,e.movementY)})
for(const k of ['pointerup','pointercancel'])canvas.addEventListener(k,()=>{held=null})
canvas.addEventListener('wheel',e=>{e.preventDefault();rig.zoom(Math.exp(Math.max(-.5,Math.min(.5,e.deltaY*.0018))),2*e.clientX/innerWidth-1,1-2*e.clientY/innerHeight)},{passive:false})
addEventListener('keydown',e=>{if(e.key==='h'&&!e.metaKey&&!e.ctrlKey)document.body.classList.toggle('bare')})
let fixed=null // a size asked for by a capture
function resize(){
  const bare=document.body.classList.contains('bare')||!!fixed,[w,h]=fixed??[innerWidth,innerHeight]
  renderer.setPixelRatio(fixed?1:Math.min(devicePixelRatio,2))
  renderer.setSize(w,h,false)
  rig.size(w,h,{left:0,right:bare||w<=640?0:288,top:0,bottom:0})
}
addEventListener('resize',resize)
if(params.has('bare'))document.body.classList.add('bare')
resize()
if(lashes)eyes?.lashes(true)
pose(STATES[state])
draw()
rig.fit((VIEWS[view]??VIEWS.Eyes)(),false)
rig.step(0)

let clock=0,last=performance.now(),frames=0,since=0,cost=0
function advance(dt,draws=true){
  clock+=dt
  const s=STATES[state];if(s?.run&&!manual)pose(s.run(clock))
  stage.look.on=true;stage.look.target.copy(stage.camera.position)
  stage.before(dt,clock)
  features.early(dt,clock)
  stage.pose()
  stage.air(dt,clock)
  const a=performance.now()
  features.late(dt,clock)
  cost+=performance.now()-a
  stage.after(dt,clock)
  rig.step(dt)
  const d=eyes?.drawn();if(d)d.material.uniforms.pixels.value=renderer.getDrawingBufferSize(new T.Vector2()).y
  if(draws)stage.render()
  features.check()
}
let paused=false,manual=false
function frame(now){
  requestAnimationFrame(frame)
  const dt=Math.min(.05,Math.max(0,(now-last)/1000))
  last=now
  if(paused)return
  advance(dt)
  frames++
  since+=dt
  if(since>.6){el('stats').textContent=`${Math.round(frames/since)} frames a second, eyes ${(cost/frames).toFixed(2)} ms on the processor`;frames=since=cost=0}
}
requestAnimationFrame(frame)

// One picture at a fixed size, for sheets: study.still({view, pose, width, height}) gives a canvas.
function still({view:v='Eyes',shot=null,pose:p={},width=900,height=900,steps=2}={}){
  if(stage.uniforms.suit.value<1&&!stage.others.clothing)throw new Error('Nothing covers the figure, so no picture is taken')
  paused=manual=true
  fixed=[width,height];resize()
  pose(p)
  const frame=()=>rig.fit(typeof shot==='function'?shot():shot??(VIEWS[v]??VIEWS.Eyes)(),false)
  frame()
  for(let i=0;i<steps;i++)advance(i?.05:0,false)
  frame() // the head may have moved meanwhile
  rig.step(0)
  advance(0,true)
  const out=document.createElement('canvas');out.width=width;out.height=height
  out.getContext('2d').drawImage(canvas,0,0,width,height)
  return out
}
// A close view of one eye: millimetres from its centre, how wide, and from where.
function near(side,{x=0,y=2,z=11,w=30,from=[0,0,1]}={}){const m=side?-1:1;return {at:at(c[side],m*x*.001,y*.001,z*.001),width:w*.001,height:w*.001,from:[m*from[0],from[1],from[2]]}}
// Sends a picture to whoever collects them: ?to=http://127.0.0.1:port/
async function save(name,o){const b=await new Promise(r=>still(o).toBlob(r,'image/jpeg',.93));return (await fetch(params.get('to')+name+'.jpg',{method:'POST',body:b})).ok}
function resume(){paused=manual=false;fixed=null;resize();pose(STATES[state]);rig.fit((VIEWS[view]??VIEWS.Eyes)(),false)}
window.study={T,stage,rig,features,VIEWS,STATES,look,pose,advance,still,near,save,resume,measure,paint,get eyes(){return eyes},swap,pause:v=>{paused=v},manual:v=>{manual=v},set state(n){state=n;pose(STATES[n]);draw()},ready:true}
