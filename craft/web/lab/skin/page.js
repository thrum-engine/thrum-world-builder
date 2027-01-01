// Before and after, under five lights, from a whole face down to two centimetres of cheek. The colour is read with a virtual colour meter and
// set against measurements of real people; the cost is read from the graphics card's own clock.
// Address: ?c=henrik&light=Side&shot=Cheek&mode=Split&tone=idris&plain=1

import * as T from 'three'
import {Rig} from '../camera.js'
import {build} from '../panel.js'
import {cast,makeRenderer,openStage} from '../stage.js'
import {attach} from '../skin.js'
import {Lights,RIGS} from './lights.js'
import {Meter} from './meter.js'
import {camera} from './film.js'

const el=id=>document.getElementById(id),params=new URLSearchParams(location.search),canvas=document.querySelector('canvas'),clamp=(x,a,b)=>Math.min(b,Math.max(a,x))
const make=(tag,props={},...kids)=>{const e=Object.assign(document.createElement(tag),props);e.append(...kids);return e}
const renderer=makeRenderer(canvas,'desk'),people=await cast()
renderer.debug.onShaderError=(gl,program,vs,fs)=>{for(const s of [vs,fs]){const l=gl.getShaderInfoLog(s);if(l?.trim()){const src=gl.getShaderSource(s).split('\n'),n=+(/ERROR: \d+:(\d+)/.exec(l)?.[1]??0);console.error('shader fault',l.slice(0,600),src.slice(Math.max(0,n-3),n+2).join('\n'))}}}
if(params.has('plain'))document.body.classList.add('plain') // the picture alone, without panel and title

class Close extends Rig{ // the shared camera, allowed much nearer
  zoom(f,x=0,y=0){
    const g=this.goal,c=this.camera,to=clamp(g.dist*f,.028,6),k=to/g.dist,tan=Math.tan(c.fov*Math.PI/360)
    this.a.set(1,0,0).applyQuaternion(c.quaternion);this.b.set(0,1,0).applyQuaternion(c.quaternion)
    const ox=(this.inset.right-this.inset.left)/this.w
    g.at.addScaledVector(this.a,(x+ox)*tan*c.aspect*g.dist*(1-k)).addScaledVector(this.b,y*tan*g.dist*(1-k))
    g.dist=to;this.untouched=false
  }
  turn(dx,dy){const s=clamp(this.now.dist/.25,.25,1);super.turn(dx*s,dy*s)}
}

let TONES=[]
const state={mode:params.get('mode')??'Split',light:params.get('light')??'Side',shot:params.get('shot')??'Face',tone:params.get('tone')??'own',split:.5,alive:params.has('alive'),curve:params.get('curve')??'Camera'}
const CURVES={Camera:camera(T,+(params.get('contrast')??1.35)),AgX:T.AgXToneMapping,Neutral:T.NeutralToneMapping}
renderer.toneMapping=CURVES[state.curve]
let stage,part,lights,rig,meter,clock=0,reading=null,cost=null,sites={},ready=false

function mirror(){ // the old material wears the same suit, touch and water as the new one
  const {shaders}=stage
  for(const e of shaders.of(part.material).edits)if(e.topic!=='skin')shaders.patch(part.old,e.topic,e.edit)
}
function findSites(){
  const s=stage,S=s.surface,e=['EyeLeft','EyeRight'].map(n=>s.bone(n).getWorldPosition(new T.Vector3())),y=(e[0].y+e[1].y)/2,half=e[0].x-(e[0].x+e[1].x)/2,mid=(e[0].x+e[1].x)/2
  const out={},n=[0,0,0]
  const hit=(name,ox,oy,oz,dx,dy,dz,height,lean=[0,0,0])=>{
    const h=S.cast(ox,oy,oz,dx,dy,dz,3)
    if(!h)return
    S.smooth(h,n)
    out[name]={at:new T.Vector3(h.x,h.y,h.z),normal:new T.Vector3(...n),width:height,height,from:[n[0]+lean[0],n[1]+lean[1],n[2]+lean[2]]}
  }
  const front=(name,x,dy,height,lean)=>hit(name,mid+x,y+dy,1.2,0,0,-1,height,lean)
  front('Forehead',half*.35,.046,.05);front('Cheek',half*1.12,-.034,.062);front('Pores',half*.62,-.034,.020)
  front('Nose',.004,-.040,.055,[.45,.05,0]);front('Lips',0,-.0705,.056,[.35,.05,0])
  hit('Ear',1.2,y-.004,s.bone('Head').getWorldPosition(new T.Vector3()).z+.012,-1,0,0,.095,[0,0,.55])
  return out
}
const shots=()=>({Face:()=>stage.shots.Face(),...Object.fromEntries(['Ear','Nose','Lips','Cheek','Pores'].filter(k=>sites[k]).map(k=>[k,()=>sites[k]])),Hand:()=>stage.shots.Hands()})

function light(name){state.light=name;lights.use(name);part.redo();draw()}
function shoot(name,ease=true){state.shot=name;rig.fit((shots()[name]??shots().Face)(),ease);if(!ease)rig.step(0);draw()}
function tone(id){
  state.tone=id
  part.tone(id==='own'?null:id)
  read()
}
function read(){reading=meter.read(state.tone==='own');draw()}

async function meet(id){
  const person=people.find(p=>p.id===id)??people[0]
  el('say').hidden=false;el('say').textContent=`Loading ${person.name}`
  ready=false
  if(stage){part.dispose();const s=stage;stage=null;s.dispose()}
  const s=await openStage({renderer,id:person.id,name:person.name,tier:'desk'})
  s.camera.near=.006;s.camera.far=30
  s.floor.visible=false
  rig=new Close(T,s.camera)
  s.play('Still')
  if(!state.alive)for(const k of ['blink','gaze'])s.replaced.add(k)
  s.before(0,clock);s.settle();s.air(.001,clock)
  stage=s
  lights=new Lights(s)
  part=await attach(s)
  mirror()
  TONES=[{id:'own',label:'Own'},...Object.keys(part.tones).filter(k=>k!==person.id).map(k=>({id:k,label:k[0].toUpperCase()+k.slice(1)}))]
  meter=new Meter(s,part,lights)
  sites=findSites()
  resize()
  lights.use(state.light)
  shoot(state.shot,false)
  tone(state.tone)
  el('say').hidden=true;ready=true
  document.title=`Skin: ${person.name}`
  const url=new URL(location);url.searchParams.set('c',person.id);history.replaceState(null,'',url)
  el('who').replaceChildren(...people.map(p=>{const b=make('button',{type:'button',textContent:p.name});b.setAttribute('aria-pressed',p.id===person.id);b.addEventListener('click',()=>meet(p.id));return b}))
}

// ---- drawing
function half(which){
  lights.side(which)
  const b=stage.body
  b.material=which==='new'?part.material:part.old
  renderer.render(stage.scene,stage.camera)
  b.material=part.material
}
function picture(){
  const w=innerWidth,h=innerHeight,x=Math.round(w*state.split)
  if(state.mode!=='Split'){half(state.mode==='Before'?'old':'new');return}
  renderer.setScissorTest(true)
  renderer.setScissor(0,0,x,h);half('old')
  renderer.setScissor(x,0,w-x,h);half('new')
  renderer.setScissorTest(false)
}
function tick(dt){
  clock+=dt
  const s=stage
  s.before(dt,clock);s.pose();s.air(dt,clock)
  rig.step(dt)
  const d=rig.now.dist,tall=2*d*Math.tan(s.camera.fov*Math.PI/360)
  lights.aim(clamp(tall*.75,.13,1.2),tall<.45?s.face():rig.now.at)
  lights.side('new')
  part.step(dt,clock)
  s.after(dt,clock)
}
let last=0,paused=false
function frame(now){
  requestAnimationFrame(frame)
  const dt=clamp((now-last)/1000,0,.05);last=now
  if(!ready||paused)return
  tick(dt);picture()
}

// ---- cost, from the card's own clock
const gl=renderer.getContext(),timer=gl.getExtension('EXT_disjoint_timer_query_webgl2')
async function timed(work,n=48){
  const waiting=[],got=[]
  for(let i=0;i<n;i++){
    const q=gl.createQuery();gl.beginQuery(timer.TIME_ELAPSED_EXT,q);work();gl.endQuery(timer.TIME_ELAPSED_EXT);waiting.push(q)
    await new Promise(r=>setTimeout(r,14))
    while(waiting.length&&gl.getQueryParameter(waiting[0],gl.QUERY_RESULT_AVAILABLE)){const o=waiting.shift();if(!gl.getParameter(timer.GPU_DISJOINT_EXT))got.push(gl.getQueryParameter(o,gl.QUERY_RESULT)/1e6);gl.deleteQuery(o)}
  }
  got.sort((a,b)=>a-b)
  return got[Math.floor(got.length/2)]??null
}
async function measureCost(){
  if(!timer||cost==='busy')return
  cost='busy';draw();paused=true
  const size=renderer.getDrawingBufferSize(new T.Vector2()),out={size:`${size.x} × ${size.y}`}
  const cpu=(f,n=60)=>{const a=[];for(let i=0;i<n;i++){const s=performance.now();f();a.push(performance.now()-s)}a.sort((x,y)=>x-y);return a[n>>1]}
  part.awake=true
  out.before=await timed(()=>half('old'));out.now=await timed(()=>half('new'));lights.side('new');out.light=await timed(()=>part.step(1/60,clock));out.script=cpu(()=>part.step(1/60,clock),20)
  part.awake=false;paused=false;cost=out;draw()
  return out
}

// ---- the panel
const COLUMNS=[['L','Lightness',20,80],['C','Strength',4,30],['h','Hue',15,80]]
function chart(){
  const g=(n,a,...k)=>{const e=document.createElementNS('http://www.w3.org/2000/svg',n);for(const [x,v] of Object.entries(a))e.setAttribute(x,v);e.append(...k);return e}
  const rows=reading.rows,W=290,top=20,step=24,wide=66,x0=84,svg=g('svg',{viewBox:`0 0 ${W} ${top+step*rows.length+4}`,width:'100%',id:'chart',role:'img','aria-label':'Lightness, colour strength and hue at each place, against measured people'})
  COLUMNS.forEach(([k,label,lo,hi],c)=>{
    const x=v=>x0+c*(wide+4)+wide*clamp((v-lo)/(hi-lo),0,1)
    svg.append(g('text',{x:x0+c*(wide+4),y:11},label))
    rows.forEach((r,i)=>{
      const y=top+step*i+step/2,band=r.people?.[k]
      if(!c)svg.append(g('text',{x:0,y:y+4,class:'n'},r.name))
      svg.append(g('line',{x1:x0+c*(wide+4),x2:x0+c*(wide+4)+wide,y1:y,y2:y,stroke:'#3b3935'}))
      if(band)svg.append(g('rect',{x:x(band[0]),y:y-6,width:Math.max(2,x(band[1])-x(band[0])),height:12,rx:3,fill:'#6f6a61'}))
      svg.append(g('circle',{cx:x(r.old[k]),cy:y,r:3.6,fill:'none',stroke:'#9fb4c9','stroke-width':1.8}),g('circle',{cx:x(r.now[k]),cy:y,r:4,fill:'#e0ab82',stroke:'#201f1d','stroke-width':1}))
    })
  })
  return svg
}
let waiting=0
function draw(){if(!waiting)waiting=requestAnimationFrame(()=>{waiting=0;paint()})}
function paint(){
  if(!stage||!part||!meter)return
  const section=(t,...k)=>make('section',{},make('h2',{textContent:t}),...k),note=t=>make('p',{className:'note',textContent:t}),pick=(options,value,set)=>build({kind:'pick',options,value,set})
  const f=(v,n=1)=>v==null?'–':v.toFixed(n),kids=[]
  kids.push(section('Compare',pick(['Before','Split','Now'],state.mode,v=>{state.mode=v;layout();draw()})))
  kids.push(section('Light',pick(Object.keys(RIGS).filter(k=>!RIGS[k].hidden),state.light,light),note(RIGS[state.light].about)))
  kids.push(section('Film curve',pick(Object.keys(CURVES),state.curve,v=>{state.curve=v;renderer.toneMapping=CURVES[v];draw()}),note({AgX:'Used by the viewer today. Takes about 40% of the colour out of light skin.',Neutral:'Made for shop pictures. Cancels surface reflection, which turns dark skin orange.',Camera:'A little contrast, as every camera adds, and colours left alone.'}[state.curve])))
  kids.push(section('Look at',pick(Object.keys(shots()),state.shot,shoot)))
  if(TONES.length>1)kids.push(section('Whose melanin and blood',pick(TONES,state.tone,tone),note(state.tone==='own'?`${stage.name}: melanin ${part.person.melanin_pct}%, blood ${part.person.blood_pct}%, from the photographs`:`Measured from ${TONES.find(t=>t.id===state.tone).label}'s photographs, on ${stage.name}'s sculpt`)))
  if(reading)kids.push(section('Colour against measured people',chart(),note(`Filled: now. Ring: before. Grey: ${reading.group}. Read with even white light, shine included, as the instruments do.`)))
  kids.push(section('Cost',cost==='busy'?note('Measuring'):cost?make('table',{innerHTML:`<tr><th>Graphics card</th><th>ms</th></tr><tr><td>Picture before</td><td>${f(cost.before,2)}</td></tr><tr><td>Picture now</td><td>${f(cost.now,2)}</td></tr><tr><td>Light maps, while moving</td><td>${f(cost.light,2)}</td></tr><tr><td>Script for the maps</td><td>${f(cost.script,2)}</td></tr>`}):note('Nothing measured yet.'),
    ...(cost&&cost!=='busy'?[note(`At ${cost.size} pixels. When nothing moves, the maps are not redrawn.`)]:[]),...(cost==='busy'?[]:[build({kind:'button',name:'Measure',press:measureCost})])))
  kids.push(section('Try',...part.controls.map(build)))
  const y=el('panel').scrollTop
  el('panel').replaceChildren(...kids);el('panel').scrollTop=y
}

function layout(){
  const on=state.mode==='Split',x=innerWidth*state.split
  el('divide').hidden=!on;el('divide').style.left=x+'px'
  for(const [k,s] of [['was','right'],['now','left']]){el(k).hidden=!on;el(k).style.left=el(k).style.right='';el(k).style[s]=(s==='left'?x+16:innerWidth-x+16)+'px'}
}
function resize(){
  const plain=document.body.classList.contains('plain'),narrow=innerWidth<=760
  renderer.setSize(innerWidth,innerHeight,false)
  rig?.size(innerWidth,innerHeight,{left:0,right:plain||narrow?0:340,top:10,bottom:!plain&&narrow?innerHeight*.44:10})
  if(!resize.done){resize.done=true;state.split=plain||narrow?.5:(innerWidth-340)/2/innerWidth}
  layout()
}
addEventListener('resize',()=>{resize.done=false;resize()})
let drag=null
canvas.addEventListener('pointerdown',e=>{canvas.setPointerCapture(e.pointerId);const n=2*e.clientX/innerWidth-1,m=1-2*e.clientY/innerHeight,h=e.shiftKey?stage.pick(n,m):null;drag={x:e.clientX,y:e.clientY,press:!!h};if(h)stage.touch.take(0,h,stage.ray.ray);rig.still()})
canvas.addEventListener('pointermove',e=>{if(!drag||drag.press)return;rig.turn(e.clientX-drag.x,e.clientY-drag.y);drag.x=e.clientX;drag.y=e.clientY})
for(const k of ['pointerup','pointercancel'])canvas.addEventListener(k,()=>{if(drag?.press)stage.touch.drop(0);drag=null})
canvas.addEventListener('wheel',e=>{e.preventDefault();rig.zoom(Math.exp(clamp(e.deltaY*(e.ctrlKey?.011:.0018),-.5,.5)),2*e.clientX/innerWidth-1,1-2*e.clientY/innerHeight)},{passive:false})
el('divide').addEventListener('pointerdown',e=>el('divide').setPointerCapture(e.pointerId))
el('divide').addEventListener('pointermove',e=>{if(e.buttons){state.split=clamp(e.clientX/innerWidth,.03,.97);layout()}})
el('divide').addEventListener('keydown',e=>{const d={ArrowLeft:-.02,ArrowRight:.02}[e.key];if(d){state.split=clamp(state.split+d,.03,.97);layout()}})

requestAnimationFrame(frame)
if(params.has('keep'))import.meta.hot?.on('vite:beforeFullReload',()=>{throw new Error('?keep: this page ignores a changed file')})
// For tests and stills: run a fixed number of frames whatever the browser does with the tab.
window.study={T,renderer,get stage(){return stage},get part(){return part},get lights(){return lights},get meter(){return meter},get rig(){return rig},get reading(){return reading},state,shoot,light,tone,read,meet,measureCost,RIGS,
  mode(m){state.mode=m;layout();draw()},get ready(){return ready},
  async post(name){const b=await (await fetch(this.still.toDataURL('image/jpeg',.95))).blob();await fetch(`http://127.0.0.1:5987/${name}.jpg`,{method:'POST',mode:'no-cors',body:b});return name+' '+b.size},
  async sheet(rows,w=560,h=640,warm=5){
    paused=true
    const cols=rows[0].length,c=make('canvas',{width:w*cols,height:h*rows.length}),x=c.getContext('2d'),was=renderer.getPixelRatio()
    renderer.setPixelRatio(1);renderer.setSize(w,h,false);rig.size(w,h,{left:0,right:0,top:0,bottom:0})
    for(let j=0;j<rows.length;j++)for(let i=0;i<rows[j].length;i++){
      const q=rows[j][i]
      if(q.light&&q.light!==state.light)light(q.light)
      if(q.tone&&q.tone!==state.tone)tone(q.tone)
      state.mode=q.mode??'Now';if(q.curve)renderer.toneMapping=CURVES[state.curve=q.curve];q.set?.(window.study)
      if(q.shot)shoot(q.shot,false)
      if(q.turn){rig.goal.yaw=rig.now.yaw=q.turn[0];rig.goal.pitch=rig.now.pitch=q.turn[1]??0}
      this.run(warm)
      x.drawImage(renderer.domElement,i*w,j*h,w,h)
      x.fillStyle='#fff';x.font='17px system-ui';x.shadowColor='#000';x.shadowBlur=4;x.fillText(q.label??[state.light,state.mode,q.shot??'',q.tone??''].join(' '),i*w+10,j*h+24);x.shadowBlur=0
    }
    renderer.setPixelRatio(was);resize()
    let o=el('sheet');if(!o){o=make('img',{id:'sheet'});o.style.cssText='position:fixed;inset:0;width:100%;height:100%;object-fit:contain;background:#111;z-index:50';document.body.append(o)}
    o.src=c.toDataURL('image/jpeg',.94);o.hidden=false
    this.still=c;paused=false
    return `${c.width} x ${c.height}`
  },curves:CURVES,run(n=1){for(let i=0;i<n;i++){tick(1/60);picture()}},hold(v){paused=v}}
await meet(params.get('c')??people[0].id)
