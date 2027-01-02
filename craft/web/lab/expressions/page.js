import {animationRoot} from '../animation.js'
// Feelings as they come and go, and faces held still side by side with the picture they were read from.
// Address: ?c=henrik picks the character, ?with=mouth,skin adds other studies' work (the fitted teeth unless you say otherwise; ?with= for none),
// ?bare hides everything but the face,
// ?keep ignores files that change while the page is open.

import {requireActor} from '../cast.js'
import * as T from 'three'
import {Rig} from '../camera.js'
import {Features} from '../features.js'
import {build} from '../panel.js'
import {cast,guessTier,makeRenderer,openStage} from '../stage.js'
import {FEELINGS,MOODS} from '../expressions.js'

const el=id=>document.getElementById(id),params=new URLSearchParams(location.search),canvas=document.querySelector('canvas'),figure=document.querySelector('figure')
const make=(tag,props={},...kids)=>{const e=Object.assign(document.createElement(tag),props);e.append(...kids);return e}
const NAMES={SmileTeeth:'Big smile',Smile:'Smile',Kiss:'Pucker',Frown:'Pout',Scrunch:'Scrunch'},say=n=>NAMES[n]??n
// The ten shapes of the first build, by the mood that comes nearest.
const FIRST={Smile:{Smile:1},SmileTeeth:{SmileWide:1},Laugh:{SmileWide:1,Squint:.5},Surprise:{Surprise:1},Sad:{Frown:1},Frown:{Frown:1},Anger:{Snarl:.6,Squint:.4},Disgust:{Snarl:1},Kiss:{Pucker:1},Scrunch:{Squint:1,SmileWide:.6}}
const SINGLE=['BrowInnerUp','BrowOuterUp','BrowDown','LidWide','LidTight','CheekUp','NoseWrinkle','CornerUp','CornerDown','CornerIn','UpperLipUp','LowerLipDown','ChinUp','LipsRound','LipsForward','LipsWide','LipsIn','CheeksPuff','JawOpen','BlinkLeft','BlinkRight']
const SHOW=[['Calm',4],['Interest',5],['Warmth',4],['Holding back a laugh',5],['Laughter',5],['Calm',3],['Surprise',2.5],['Doubt',4.5],['Worry',5],['Fear',4],['Calm',3],['Sadness',9],['Calm',4],['Embarrassment',7],['Contempt',5],['Anger',5.5],['Disgust',3],['Tiredness',9],['Joy',5],['Calm',4]]

const people=await cast(),renderer=makeRenderer(canvas,guessTier()),features=new Features(()=>draw())
renderer.debug.onShaderError=(gl,p,vs,fs)=>{const log=[vs,fs].map(s=>gl.getShaderInfoLog(s)??'').join(' ').trim().split('\n').find(l=>/ERROR/.test(l))??'unknown fault';features.shaderFault=log;console.error('shader fault',log)}
const WITH=(params.get('with')??'mouth').split(',').filter(Boolean)
let stage=null,rig=null,clock=0,mood='Calm',other='None',blend=.5,strength=1,shapes='Own',view='Front',feeling='Calm',playing=null,singles={},alive=true

const part=()=>stage?.others.expressions
function show(){
  const p=part(),mix={},pair=other!=='None'&&other!==mood
  // In the middle both are felt in full, as in a happy surprise. Towards either end the other one fades.
  if(mood!=='Calm')mix[mood]=strength*(pair?Math.min(1,2-2*blend):1)
  if(pair)mix[other]=strength*Math.min(1,2*blend)
  if(p){p.hold(mix);p.feel(feeling==='Calm'?null:feeling,strength);p.life.level=+alive;p.choose(shapes!=='Shared')}
  else if(stage){for(const n of stage.expressions)goal[n]=0;for(const [m,w] of Object.entries(mix))for(const [n,k] of Object.entries(FIRST[m]??{}))goal[n]=(goal[n]??0)+k*w}
  picture()
}
const goal={}
function picture(){
  const own=part()?.own??figure.own??[],has=mood==='Calm'||own.includes(mood)
  figure.own=own
  figure.hidden=!has||!own.length
  if(!has||!own.length)return
  const src=`${animationRoot(stage.id)}/lab/expressions/${stage.id}/pictures/${mood}.jpg`,img=figure.querySelector('img')
  if(!img.src.endsWith(src))img.src=src
  img.alt=`${stage.name}, ${say(mood)}`
  figure.querySelector('figcaption').textContent=mood==='Calm'?`${stage.name} at rest, generated picture`:shapes==='Own'?`${say(mood)} was read from this generated picture`:`${say(mood)} in a generated picture, to compare`
}
async function choose(what){
  shapes=what
  if(what==='First build'){if(part())for(const n of [...WITH,'expressions'])features.detach(n)}
  else{for(const n in goal){goal[n]=0;stage.set[n]=0}if(!part())for(const n of ['expressions',...WITH])await features.attach(n)}
  for(const [n,v] of Object.entries(singles))stage.set[n]=v
  show();draw()
}
const look=v=>{view=v;const f=stage.shots.Face();f.from=({Front:[0,.02,1],'Three-quarter':[.62,.03,1],Side:[1,.02,.05]})[v];f.height=.29;rig.fit(f);draw()}

// ---- panel
let drawn=0
function draw(){if(!drawn)drawn=requestAnimationFrame(()=>{drawn=0;paint()})}
const open=new Set()
function paint(){
  if(!stage)return
  if(document.activeElement?.matches('#panel input[type=range]:active')){setTimeout(draw,250);return}
  const root=el('panel'),y=root.scrollTop,own=part()?.own??figure.own??[],id=document.activeElement?.dataset?.key
  const button=(label,on,press,key=label)=>{const b=make('button',{type:'button',textContent:label});b.dataset.key=key;b.setAttribute('aria-pressed',on);b.addEventListener('click',press);return b}
  const pick=(options,value,set)=>make('div',{className:'row'},...options.map(o=>button(o,o===value,()=>set(o))))
  const range=(name,value,set,hint)=>build({name,kind:'range',min:0,max:1,step:.01,value,set,hint}),note=t=>make('p',{className:'note',textContent:t}),part_=(title,...kids)=>make('section',{},make('h2',{textContent:title}),...kids)
  const fold=make('details',{open:open.has('single')},make('summary',{textContent:'Single movements'}),...SINGLE.map(n=>range(n.replace(/(?!^)([A-Z])/g,' $1').toLowerCase().replace(/^./,c=>c.toUpperCase()),singles[n]??0,v=>{singles[n]=v;stage.set[n]=v})))
  fold.addEventListener('toggle',()=>fold.open?open.add('single'):open.delete('single'))
  const missing=shapes==='First build'&&mood!=='Calm'&&!FIRST[mood]
  root.replaceChildren(
    part_('Feeling',make('div',{className:'moods'},...['Calm',...FEELINGS].map(m=>button(m,m===feeling,()=>{stop();feeling=m;mood='Calm';other='None';show();draw()},'feel '+m))),range('How strongly',strength,v=>{strength=v;show()}),make('div',{className:'row',style:'margin-top:5px'},button(playing?'Stop':'Play them all',!!playing,()=>playing?stop():start()))),
    part_('A face held still',make('div',{className:'moods'},...['Calm',...MOODS].map(m=>button(say(m),m===mood&&feeling==='Calm',()=>{stop();mood=m;feeling='Calm';show();draw()},m)))),
    part_('Blend with',build({name:'Second face',kind:'choice',options:['None',...MOODS.map(m=>({value:m,label:say(m)}))],value:other,set:v=>{stop();other=v;show();draw()}}),...(other==='None'?[]:[range('How much of it',blend,v=>{blend=v;show()})])),
    part_('Where the shapes come from',pick(own.length||shapes==='First build'?['Own','Shared','First build']:['Shared','First build'],shapes,choose),
      note(missing?`The first build has nothing for “${say(mood)}”.`:{Own:own.includes(mood)||mood==='Calm'?`Read from pictures of ${stage.name}.`:`There is no picture of ${stage.name} doing this, so the shared shape is used.`,Shared:'The same for every character: read from four sample clips and the head model itself.','First build':'Averages of samples from Google\'s own expression generator.'}[shapes])),
    part_('Life',build({name:'Alive at rest',kind:'switch',value:alive,hint:'Blinks, glances, breathing and small movements',set:v=>{alive=v;show()}}),make('div',{className:'row'},button('Blink',false,()=>part()?.life.blink(stage.time,1)))),
    part_('View',pick(['Front','Three-quarter','Side'],view,look),make('div',{className:'row',style:'margin-top:5px'},...['Skin','Clay'].map(n=>button(n,!!stage.uniforms.clay.value===(n==='Clay'),()=>{stage.uniforms.clay.value=+(n==='Clay');draw()})))),
    part_('More',fold)
  )
  for(const e of root.querySelectorAll('input,select'))e.dataset.key=e.closest('label').querySelector('span').textContent
  root.scrollTop=y
  if(id)root.querySelector(`[data-key="${CSS.escape(id)}"]`)?.focus({preventScroll:true})
}

// ---- play through
function start(){playing={i:-1,until:0};other='None';draw()}
function stop(){if(playing){playing=null;draw()}}
function script(){
  if(!playing||clock<playing.until)return
  if(++playing.i>=SHOW.length){stop();return}
  const [m,s]=SHOW[playing.i];mood='Calm';feeling=m;playing.until=clock+s;show();draw()
}

// ---- who
async function meet(id){
  const person=requireActor(people,id)
  if(!person){el('say').textContent='There is no character here yet.';return}
  if(stage?.id===person.id)return
  el('say').hidden=false;el('say').textContent=`Loading ${person.name}`
  if(stage){features.close();const old=stage;stage=null;old.dispose()}
  figure.own=null
  try{
    const next=await openStage({renderer,id:person.id,name:person.name,tier:guessTier()})
    stage=next
  }catch(e){console.error(e);el('say').textContent=`${person.name} could not be loaded. ${e.message}`;return}
  rig=new Rig(T,stage.camera)
  stage.play('Still')
  stage.before(0,clock);stage.settle();size()
  el('who').replaceChildren(...people.map(p=>{const b=make('button',{type:'button',textContent:p.name});b.setAttribute('aria-pressed',p.id===stage.id);b.addEventListener('click',()=>meet(p.id));return b}))
  document.title=`${person.name}, expressions`
  const url=new URL(location);url.searchParams.set('c',person.id);history.replaceState(null,'',url)
  look(view);rig.fit(rig.shot,false)
  await features.open(stage,['expressions',...WITH])
  for(const [n,v] of Object.entries(singles))stage.set[n]=v
  const f=features.list.get('expressions')
  el('say').hidden=f.state==='on'
  if(f.state!=='on')el('say').textContent=f.note
  if(!part()?.own.length&&shapes==='Own')shapes='Shared'
  show();draw()
}

// ---- pointer and size
const narrow=matchMedia('(max-width: 760px)')
function size(){
  const tier=guessTier(),bare=document.body.classList.contains('bare')
  renderer.setPixelRatio(Math.min(devicePixelRatio,tier==='phone'?1.5:2));renderer.setSize(innerWidth,innerHeight,false)
  rig?.size(innerWidth,innerHeight,{left:0,right:bare||narrow.matches?0:340,top:20,bottom:!bare&&narrow.matches?innerHeight*.46:20})
}
document.body.classList.toggle('bare',params.has('bare'))
addEventListener('resize',size);narrow.addEventListener('change',size)
const fingers=new Map()
canvas.addEventListener('pointerdown',e=>{canvas.setPointerCapture(e.pointerId);fingers.set(e.pointerId,[e.clientX,e.clientY]);rig?.still()})
canvas.addEventListener('pointermove',e=>{
  const f=fingers.get(e.pointerId)
  if(!f||!rig)return
  if(fingers.size===1)rig.turn(e.clientX-f[0],e.clientY-f[1])
  else{const q=[...fingers].find(([k])=>k!==e.pointerId)[1],d=(x,y)=>Math.hypot(x-q[0],y-q[1]);rig.zoom(d(...f)/Math.max(1,d(e.clientX,e.clientY)))}
  f[0]=e.clientX;f[1]=e.clientY
})
for(const k of ['pointerup','pointercancel'])canvas.addEventListener(k,e=>fingers.delete(e.pointerId))
canvas.addEventListener('wheel',e=>{e.preventDefault();rig?.zoom(Math.exp(Math.min(.5,Math.max(-.5,e.deltaY*(e.ctrlKey?.011:.0018)))),2*e.clientX/innerWidth-1,1-2*e.clientY/innerHeight)},{passive:false})
addEventListener('keydown',e=>{
  if(e.ctrlKey||e.metaKey||e.altKey||e.target.closest?.('input,select'))return
  if(e.key==='h'){document.body.classList.toggle('bare');size()}
  else if(e.target===canvas||e.target===document.body){const d={ArrowLeft:[-30,0],ArrowRight:[30,0],ArrowUp:[0,-30],ArrowDown:[0,30]}[e.key];if(d&&rig){rig.turn(...d);e.preventDefault()}}
})

// ---- the loop
let last=0,paused=false
function tick(dt,paintIt=true){
  clock+=dt
  const s=stage
  script()
  if(!part())for(const n in goal){const v=s.set[n]??0;s.set[n]=v+(goal[n]-v)*(1-Math.exp(-dt/.12))}
  s.before(dt,clock);features.early(dt,clock);s.pose();s.air(dt,clock);features.late(dt,clock)
  rig.step(dt);s.after(dt,clock)
  if(paintIt){s.render();features.check()}
}
function frame(now){requestAnimationFrame(frame);const dt=Math.min(.05,Math.max(0,(now-last)/1000));last=now;if(stage&&rig&&!paused)tick(dt)}
requestAnimationFrame(frame)
if(params.has('keep'))import.meta.hot?.on('vite:beforeFullReload',()=>new Promise(()=>{})) // other studies save files all the time
// For tests: hold the clock and step by hand.
window.faces={get stage(){return stage},get part(){return part()},get rig(){return rig},features,T,meet,look,choose,hold:on=>{paused=on},advance:(s,rate=60)=>{for(let i=0,n=Math.max(1,Math.round(s*rate));i<n;i++)tick(1/rate,i===n-1)},
  set:o=>{({mood=mood,other=other,blend=blend,strength=strength,alive=alive}=o);show();draw()}}
await meet(params.get('c'))
