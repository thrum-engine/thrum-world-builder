import {animationRoot} from '../animation.js'
// The page for judging speech: a character says its lines, and under it the recording is drawn with the moments the lips must be shut.
// The white line is measured on the face that is drawn. Where it touches the floor inside a red band, the lips really met.
// Address: ?c=henrik picks the character, ?with=eyes,skin adds other features, ?bare hides the controls, ?keep ignores changed files.

import {requireActor} from '../cast.js'
import * as T from 'three'
import {cast,guessTier,makeRenderer,openStage} from '../stage.js'
import {Rig} from '../camera.js'
import {Features} from '../features.js'
import {Gauge,audit} from './measure.js'

const el=id=>document.getElementById(id),params=new URLSearchParams(location.search),canvas=el('view'),strip=el('strip')
const make=(tag,props={},...kids)=>{const e=Object.assign(document.createElement(tag),props);e.append(...kids);return e}
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x))
if(params.has('keep'))import.meta.hot?.on('vite:beforeFullReload',()=>new Promise(()=>{}))
const people=await cast(),who=requireActor(people,params.get('c')),tier=guessTier()
const renderer=makeRenderer(canvas,tier),stage=await openStage({renderer,id:who.id,name:who.name,tier})
el('name').textContent=who.name
let wordsEnd=0
stage.caption=(text,seconds)=>{clearTimeout(wordsEnd);el('words').textContent=text??'';if(text)wordsEnd=setTimeout(()=>{el('words').textContent=''},1000*(seconds??4))}
stage.play('Idle')
stage.before(0,0)
stage.settle()
const features=new Features(()=>{}),rig=new Rig(T,stage.camera)
renderer.debug.onShaderError=(gl,program,vs,fs)=>{features.shaderFault=[vs,fs].map(s=>gl.getShaderInfoLog(s)??'').join(' ').trim().split('\n')[0];console.error('shader fault',features.shaderFault)}

const mouth=()=>stage.follow('Head',lips),P=stage.body.geometry.attributes.position
let lips=[0,0,0]
const shots={Face:stage.shots.Face,Mouth:()=>({at:mouth(),width:.10,height:.075,from:[.12,.02,1]}),Side:()=>({at:mouth(),width:.13,height:.10,from:[1,.05,.35]}),Bust:stage.shots.Bust}
let shot=params.get('shot')??'Face',speed=1,mood='As written',checked=null,busy=false,part=null,gauge=null
const FEEL={'As written':true,None:null,Smile:{Smile:.8},Laugh:{Laugh:.8},Angry:{Anger:1},Sad:{Sad:1},Surprised:{Surprise:.8}}

function resize(){
  renderer.setSize(innerWidth,innerHeight,false)
  const bare=document.body.classList.contains('bare'),narrow=innerWidth<=760
  rig.size(innerWidth,innerHeight,{left:0,right:bare||narrow?0:312,top:0,bottom:bare?0:narrow?innerHeight*.4+90:150})
  strip.width=strip.clientWidth*devicePixelRatio;strip.height=strip.clientHeight*devicePixelRatio
}
addEventListener('resize',resize)

// ---- the controls
function draw(){
  const section=(title,...kids)=>make('section',{},...(title?[make('h2',{textContent:title})]:[]),...kids),row=(...b)=>make('div',{className:'row'},...b)
  const pick=(options,value,set)=>row(...options.map(o=>{const b=make('button',{type:'button',textContent:o.label??o});b.setAttribute('aria-pressed',(o.id??o)===value);b.addEventListener('click',()=>{set(o.id??o);draw()});return b}))
  const kids=[pick(people.map(p=>({id:p.id,label:p.name})),who.id,id=>{const u=new URL(location);u.searchParams.set('c',id);location.href=u})]
  if(part){
    const lines=make('div',{className:'row lines'},...part.lines.map(l=>{const b=make('button',{type:'button'},make('span',{textContent:l.text}),make('small',{textContent:part.takes.find(t=>t.id===l.id).mood}));b.setAttribute('aria-pressed',part.line===l.id);b.addEventListener('click',()=>{part.line=l.id;speak();draw()});return b}))
    kids.push(section('Lines',lines),section('Voice',pick(part.voices.map(v=>({id:v,label:part.names[v]})),part.voice,v=>{part.voice=v;speak()}),make('p',{textContent:part.about[part.voice].about,style:'margin-top:6px'}),make('p',{textContent:part.note,style:'margin-top:6px'})),
      section('Mood',pick(Object.keys(FEEL),mood,m=>{mood=m;speak()})),section('Speed',pick([{id:1,label:'Real'},{id:.5,label:'Half'},{id:.25,label:'Quarter'}],speed,v=>{speed=v;speak()})),
      section('Mouth movement',pick([{id:.75,label:'Small'},{id:1,label:'Normal'},{id:1.35,label:'Large'}],part.movement,v=>{part.movement=v;speak()})),
      section('View',pick(Object.keys(shots),shot,n=>{shot=n;rig.fit(shots[n]())})))
    const check=make('button',{type:'button',textContent:busy?'Checking':'Check every line',disabled:busy});check.addEventListener('click',examine)
    kids.push(section('Do the lips meet?',row(check),...(checked?[facts(checked)]:[make('p',{textContent:'Runs all lines frame by frame and measures the lips on the drawn face.',style:'margin-top:6px'})])))
  }else kids.push(section('',make('p',{textContent:features.list.get('speech')?.note||'Loading the voice'})))
  el('panel').replaceChildren(...kids)
}
const facts=({sum:s})=>{const d=make('dl');for(const [k,v] of [['m, b, p that closed',`${s.met} of ${s.closures}`],['worst gap while shut',`${s.least_mm[1]} mm`],['closed before the sound',`${s.early_ms[0]} to ${s.early_ms[2]} ms`],['opened after it',`${s.late_ms[0]} to ${s.late_ms[2]} ms`],['f, v: lip to teeth',`${s.tooth_mm[2]} mm at worst`]])d.append(make('dt',{textContent:k}),make('dd',{textContent:v}));return d}
async function examine(){busy=true;part.stop();draw();await new Promise(r=>setTimeout(r,30));checked=await audit({stage,features,hold:v=>{paused=v}});paused=false;busy=false;draw()}
const speak=()=>{scrub=null;part.show(null);line=null;return part.say(part.line,{mood:FEEL[mood],rate:speed}).catch(e=>{console.error(e);stage.caption(e.message)})}

// ---- the strip: the recording, the sounds, and what the lips do
let line=null,scrub=null
const waves=new Map()
async function wave(file){
  if(!waves.has(file)){
    waves.set(file,null)
    const b=await new OfflineAudioContext(1,1,22050).decodeAudioData(await (await fetch(`${animationRoot(stage.id)}/lab/speech/${part.folder}/${file}`)).arrayBuffer()),x=b.getChannelData(0),n=Math.ceil(b.duration*200),out=new Float32Array(n)
    for(let i=0;i<n;i++){let m=0;for(let k=Math.floor(i*x.length/n);k<(i+1)*x.length/n;k++)m=Math.max(m,Math.abs(x[k]));out[i]=m}
    waves.set(file,out)
  }
  return waves.get(file)
}
const FROM=-.45,TAIL=.35,TOP=20 // seconds shown around a line; mm at the top of the strip
function paint(){
  const at=part?.at,take=at?.take??part?.takes.find(t=>t.id===part.line&&t.voice===part.voice)
  if(!take)return
  if(line?.take!==take){line={take,gap:new Float32Array(Math.ceil((take.seconds+TAIL-FROM)*120)).fill(NaN)};if(take.file)wave(take.file)}
  const c=strip.getContext('2d'),W=strip.width,H=strip.height,d=devicePixelRatio,X=t=>(t-FROM)/(take.seconds+TAIL-FROM)*W,base=H-22*d,Y=mm=>base-clamp(mm/TOP,0,1)*(base-20*d),css=n=>getComputedStyle(document.documentElement).getPropertyValue(n)
  c.clearRect(0,0,W,H)
  c.fillStyle=css('--shut')+'66';for(const s of take.shut)c.fillRect(X(s.shut),14*d,X(s.open)-X(s.shut),base-14*d)
  c.fillStyle=css('--bite')+'44';for(const [s,a,b] of take.sounds)if(s==='F'||s==='V')c.fillRect(X(a),14*d,X(b)-X(a),base-14*d)
  const w=waves.get(take.file)
  if(w){c.fillStyle='#8a857d88';for(let i=0;i<w.length;i++){const h=w[i]*(base-20*d)*.9;c.fillRect(X(i/200),(base+16*d)/2-h/2,Math.max(1,W/w.length*.7),h)}}
  c.font=`${11*d}px ui-sans-serif,system-ui,sans-serif`;c.textAlign='center'
  for(const [s,a,b] of take.sounds){if(s==='.')continue;c.fillStyle=/^[MBP]$/.test(s)?css('--shut'):/^[FV]$/.test(s)?css('--bite'):css('--dim');c.fillText(s.toLowerCase(),X((a+b)/2),H-8*d)}
  c.strokeStyle='#fff';c.lineWidth=1.6*d;c.beginPath();let pen=-99 // the last measured place. Where nothing was drawn for a tenth of a second, nothing is claimed
  line.gap.forEach((g,i)=>{if(Number.isNaN(g))return;const x=X(FROM+i/120),y=Y(g);i-pen<12?c.lineTo(x,y):c.moveTo(x,y);pen=i});c.stroke()
  if(at){c.strokeStyle=css('--on');c.beginPath();c.moveTo(X(at.t),6*d);c.lineTo(X(at.t),base);c.stroke()}
  strip.setAttribute('aria-valuetext',at?`${at.t.toFixed(2)} seconds`:'at rest')
}
const seek=e=>{const take=line?.take;if(!take)return;part.stop();const r=strip.getBoundingClientRect();scrub=clamp(FROM+(e.clientX-r.left)/r.width*(take.seconds+TAIL-FROM),FROM,take.seconds+TAIL);part.show(take,scrub)}
strip.addEventListener('pointerdown',e=>{strip.setPointerCapture(e.pointerId);seek(e)})
strip.addEventListener('pointermove',e=>{if(e.buttons)seek(e)})
strip.addEventListener('keydown',e=>{const k={ArrowLeft:-1,ArrowRight:1}[e.key];if(!k||!line)return;e.preventDefault();part.stop();scrub=clamp((scrub??0)+k/60,FROM,line.take.seconds+TAIL);part.show(line.take,scrub)})

// ---- the camera
let held=null
canvas.addEventListener('pointerdown',e=>{held=e.pointerId;canvas.setPointerCapture(e.pointerId);rig.still()})
canvas.addEventListener('pointermove',e=>{if(held===e.pointerId)rig.turn(e.movementX,e.movementY)})
for(const k of ['pointerup','pointercancel'])canvas.addEventListener(k,()=>{held=null})
canvas.addEventListener('wheel',e=>{e.preventDefault();rig.zoom(Math.exp(clamp(e.deltaY*.0018,-.5,.5)),2*e.clientX/innerWidth-1,1-2*e.clientY/innerHeight)},{passive:false})
for(const k of ['pointerup','keydown','touchend'])addEventListener(k,()=>stage.sound.start(),{capture:true,passive:true})
addEventListener('keydown',e=>{
  if(e.target.closest?.('input')||e.metaKey||e.ctrlKey)return
  if(e.key==='h'){document.body.classList.toggle('bare');resize()}
  if(e.key===' '&&e.target===document.body){e.preventDefault();part?.playing?part.stop():speak()}
})
if(params.has('bare'))document.body.classList.add('bare')

// ---- the loop: the calls the playground makes, in its order
let clock=0,last=0,paused=false
function tick(dt,show=true){
  clock+=dt
  stage.before(dt,clock);features.early(dt,clock);stage.pose();stage.air(dt,clock);features.late(dt,clock)
  const at=part?.at
  if(gauge&&at&&line?.take===at.take){const i=Math.round((at.t-FROM)*120);if(i>=0&&i<line.gap.length)line.gap[i]=gauge.read(5).gap}
  rig.step(dt);stage.after(dt,clock)
  if(show){stage.render();features.check();paint()}
}
function frame(now){requestAnimationFrame(frame);const dt=clamp((now-last)/1000,0,.05);last=now;if(!paused)tick(dt)}
resize()
draw()
rig.fit(shots[shot]?.()??shots.Face(),false)
rig.step(0)
await renderer.compileAsync(stage.scene,stage.camera).catch(()=>{})
requestAnimationFrame(frame)
await features.open(stage,['mouth','speech','expressions',...(params.get('with')?.split(',')??[])])
part=stage.others.speech??null
if(part){
  const at=stage.others.expressions?.face.space.about.places??part.places
  lips=[0,1,2].map(k=>(P.getComponent(at.rimUp3,k)+P.getComponent(at.rimLow3,k))/2)
  try{gauge=new Gauge(stage,await (await fetch('/lab/speech/lips.json')).json(),at)}catch(e){console.warn('no measuring',e)}
}
draw()
rig.fit(shots[shot]?.()??shots.Face(),false)
// For tests: stop the clock, or run it by hand.
window.talk={stage,features,rig,get part(){return part},audit:o=>audit({stage,features,hold:v=>{paused=v}},o),hold:v=>{paused=v},advance:(s,rate=60)=>{for(let i=0,n=Math.round(s*rate);i<n;i++)tick(1/rate,i===n-1);return clock},shoot:n=>{shot=n;rig.fit(shots[n](),false)},speak,T}
