// The page for meeting a finished character. It owns the camera, the tools and the panel; the character itself is stage.js, pointer and clock are play.js.
// Address: ?c=henrik picks the character, ?only=hair,skin loads just those features, ?cost=1 opens the cost table, ?tier=phone the light version.

import {calibrationCast,requireActor} from './cast.js'
import * as T from 'three'
import {Rig} from './camera.js'
import {Features,TOPICS} from './features.js'
import {Controls,build,title} from './panel.js'
import {Cost} from './cost.js'
import {Play} from './play.js'
import {cast,guessTier,makeRenderer,openStage} from './stage.js'
import {slots} from './shaders.js'
import {compare} from './wind.js'

const el=id=>document.getElementById(id),params=new URLSearchParams(location.search),canvas=document.querySelector('canvas')
const make=(tag,props={},...kids)=>{const e=Object.assign(document.createElement(tag),props);e.append(...kids);return e}
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x))
const icon=d=>`<svg viewBox="0 0 24 24" aria-hidden="true">${d}</svg>`
const ICONS={
  touch:'<path d="M8 12.500V6a1.500 1.500 0 0 1 3 0v5M11 10.500a1.500 1.500 0 0 1 3 0v1.200a1.500 1.500 0 0 1 3 0v1a1.300 1.300 0 0 1 2.500 0V16c0 3-2 5-5 5h-1.500c-2 0-3.200-.8-4.300-2.300L5.500 14.500c-.8-1.300 1-2.500 2-1.400z"/>',
  water:'<path d="M12 3.500c3 4 5.500 6.800 5.500 10a5.500 5.500 0 0 1-11 0c0-3.200 2.500-6 5.500-10zM9.500 14.500a2.700 2.700 0 0 0 2.300 2.500"/>',
  air:'<path d="M3 9h10.500a2.500 2.500 0 1 0-2.300-3.500M3 13h15a2.500 2.500 0 1 1-2.300 3.500M3 17h7.500a2 2 0 1 1-1.800 2.800"/>',
  light:'<circle cx="12" cy="12" r="3.600"/><path d="M12 3.500v2M12 18.500v2M3.500 12h2M18.500 12h2M6 6l1.400 1.400M16.600 16.600L18 18M18 6l-1.400 1.400M7.400 16.600L6 18"/>',
  more:'<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
  sound:'<path d="M4 9.500v5h3.500L12 18.500v-13L7.500 9.500zM15.500 9.500a3.500 3.500 0 0 1 0 5M18 7a7 7 0 0 1 0 10"/>',
  mute:'<path d="M4 9.500v5h3.500L12 18.500v-13L7.500 9.500zM16 10l4.500 4.500M20.500 10L16 14.500"/>'
}
const say=(text,bad)=>{el('say').textContent=text;el('say').classList.toggle('bad',!!bad)}

const tier=guessTier(),people=calibrationCast(await cast(),params.has('hairtry')&&params.get('c'))
let renderer
try{renderer=makeRenderer(canvas,tier)}catch{say('This browser cannot draw in 3D. A current Safari, Chrome, Edge or Firefox can.',true);el('bar').hidden=true;throw new Error('no WebGL')}
if(!people.length){say('There is no character here yet. Build one with thrum_pipeline.sculpt.joint.actor --publish.',true);el('bar').hidden=true;throw new Error('no characters published')}

let stage=null,rig=null,tool='touch'
const only=params.get('only')?.split(',').filter(Boolean),topics=(params.get('fault')?['faults']:[]).concat(only??TOPICS).filter((t,i,a)=>a.indexOf(t)===i)
const features=new Features(()=>{
  panel.draw();lost()
  if(!stage||el('load').hidden)return
  const all=[...features.list.values()],part=all.find(f=>f.state==='loading')
  if(part){
    say(`Loading ${title(part.topic).toLowerCase()} for ${stage.name}`)
    const done=all.filter(f=>f.state!=='waiting'&&f.state!=='loading').length
    el('bar').firstElementChild.style.transform=`scaleX(${.55+.45*done/all.length})`
  }
}),panel=new Controls(el('panel')),cost=new Cost(el('cost'),renderer,features)
features.listen(renderer)
const play=new Play({canvas,renderer,features,cost,tool:()=>tool,runs:()=>canvas.classList.contains('here'),began:()=>el('hint').classList.add('gone'),each:dt=>{
  // Faces ease in; they do not snap.
  for(const n in faceGoal){const v=stage.set[n]??0,g=faceGoal[n];if(v!==g)stage.set[n]=Math.abs(g-v)<.004?g:v+(g-v)*(1-Math.exp(-dt/.11))}
}})

// What had to be left out is said on the page itself, because on a phone the panel is closed.
function lost(){
  const out=[...features.list.values()].filter(f=>f.state==='broken'||f.state==='off'&&f.note),b=el('lost')
  b.hidden=!out.length||params.has('bare')
  b.textContent=out.length===1?`Left out: ${title(out[0].topic)}. ${out[0].plain}`:out.length?`Left out: ${out.map(f=>title(f.topic)).join(', ')}. The panel says why.`:''
}
el('lost').addEventListener('click',()=>openPanel(true))

// ---- who
function whoButtons(){el('who').replaceChildren(...people.map(p=>{const b=make('button',{type:'button',textContent:p.name});b.setAttribute('aria-pressed',p.id===stage?.id);b.addEventListener('click',()=>meet(p.id));return b}))}
let meeting=0
async function meet(id){
  const person=requireActor(people,id)
  if(stage?.id===person.id)return
  const turn=++meeting
  canvas.classList.remove('here')
  el('tools').hidden=true
  panel.show([])
  el('load').hidden=false;el('bar').hidden=false
  say(`Loading ${person.name}`)
  if(stage){features.close();const old=stage;play.stage=stage=null;old.dispose()}
  const start=performance.now()
  try{
    const next=await openStage({renderer,id:person.id,name:person.name,tier,progress:(f,bytes)=>{if(turn!==meeting)return;el('bar').firstElementChild.style.transform=`scaleX(${.55*f})`;if(f>=1)say(`Waking ${person.name}`);cost.bytes=bytes}})
    if(turn!==meeting){next.dispose();return}
    stage=next
  }catch(e){
    if(turn!==meeting)return
    console.error(e)
    el('bar').hidden=true
    say(`${person.name} could not be loaded. ${e.message}`,true)
    whoButtons()
    return
  }
  stage.caption=caption
  stage.redraw=()=>panel.draw() // for a part whose choices have changed
  play.rig=rig=new Rig(T,stage.camera)
  play.stage=stage
  stage.play(params.get('clip')??'Idle')
  stage.before(0,play.clock)
  stage.settle()
  resize()
  rig.fit(stage.shots[shotName]?.()??stage.shots.Face(),false)
  rig.step(0)
  if(sounding)stage.sound.start()
  stage.after(0,play.clock)
  const built=performance.now()
  stage.warm()
  await renderer.compileAsync(stage.scene,stage.camera).catch(()=>{})
  if(turn!==meeting)return
  stage.spent.shaders=performance.now()-built
  stage.spent.stage=built-start-stage.spent.fetch-(stage.spent.unpack??0)-(stage.spent.build??0)
  // Keep the animation clock stopped while features are still attaching.
  // The first visible picture must use one pose for the body, hair and clothes.
  await features.open(stage,topics,{complete:true})
  if(turn!==meeting)return
  const clip=params.get('clip')
  if(clip&&stage.clip!==clip)stage.play(clip)
  if(params.get('clock')==='held')play.hold(true)
  play.tick(1/60,true)
  cost.opened=performance.now()-start
  el('bar').firstElementChild.style.transform='scaleX(1)'
  canvas.classList.add('here')
  el('load').hidden=true
  el('tools').hidden=false
  document.title=person.name
  const url=new URL(location);url.searchParams.set('c',person.id);history.replaceState(null,'',url)
  whoButtons()
  panel.show(sections())
  pick(tool)
  hint(tier==='phone'||matchMedia('(pointer: coarse)').matches?'Take hold of the skin and pull. Drag beside it to turn, pinch to come closer.':'Take hold of the skin and pull. Drag beside it to turn, scroll to come closer.')
  if(tier!=='phone')stage.sharpen()
}

// ---- words on the screen
let hintEnds=0
function hint(text,ms=6500){el('hint').textContent=text;el('hint').classList.remove('gone');clearTimeout(hintEnds);hintEnds=setTimeout(()=>el('hint').classList.add('gone'),ms)}
let captionEnds=0
function caption(text,seconds){const c=el('caption');clearTimeout(captionEnds);c.textContent=text??'';c.hidden=!text;if(text)captionEnds=setTimeout(()=>{c.hidden=true},1000*(seconds??1.5+text.length*.06))}

// ---- sound starts with the first touch, wherever it lands
let sounding=false
const wake=()=>{sounding=true;stage?.sound.start()}
for(const k of ['pointerup','keydown','touchend'])addEventListener(k,wake,{capture:true,passive:true})
addEventListener('visibilitychange',()=>{const c=stage?.sound.context;if(!c)return;document.hidden?c.suspend():c.resume()})
let muted=false
const drawMute=()=>{const b=el('mute');b.innerHTML=icon(muted?ICONS.mute:ICONS.sound);b.setAttribute('aria-pressed',muted);b.setAttribute('aria-label',muted?'Sound is off':'Sound is on')}
el('mute').addEventListener('click',()=>{muted=!muted;stage?.sound.volume(stage.sound.level,muted);drawMute()})
drawMute()

// ---- tools
const TOOLS={
  touch:{label:'Touch',hint:'Hold to press. Drag to pull.'},
  water:{label:'Water',hint:'Tap to throw a splash. Hold to pour.',with:()=>[build({name:'Dry off',kind:'button',press:()=>stage.water.dry()})]},
  air:{label:'Air',hint:'Hold on the character to use the dryer.',with:()=>[build({name:'Breeze',kind:'range',min:0,max:1,step:.01,value:stage.wind.level,set:v=>{stage.wind.level=v}})]},
  light:{label:'Light',hint:'Drag anywhere to move the light.'}
}
Object.entries(TOOLS).forEach(([k,t],i)=>{
  const b=make('button',{type:'button',innerHTML:icon(ICONS[k])+`<span>${t.label}</span>`})
  b.dataset.tool=k
  b.setAttribute('aria-keyshortcuts',i+1)
  b.addEventListener('click',()=>{pick(k);hint(TOOLS[k].hint,3500)})
  el('tray').append(b)
})
function pick(k){
  tool=k
  el('tray').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.tool===k))
  const extra=stage?TOOLS[k].with?.()??[]:[]
  el('with').replaceChildren(...extra)
  el('with').hidden=!extra.length
  canvas.style.cursor={touch:'default',water:'crosshair',air:'crosshair',light:'move'}[k]
}

// ---- keys. The pointer is in play.js
addEventListener('keydown',e=>{
  if(e.ctrlKey||e.metaKey||e.altKey||e.target.closest?.('input,select,textarea'))return
  const names=Object.keys(TOOLS)
  if(names[+e.key-1]&&stage){pick(names[+e.key-1]);hint(TOOLS[tool].hint,3500)}
  else if(e.key==='Escape')closePanel()
  else if(e.key==='h'||e.key==='H')document.body.classList.toggle('bare')
  else if(stage&&(e.key==='+'||e.key==='='))rig.zoom(.8)
  else if(stage&&e.key==='-')rig.zoom(1.25)
  else if(stage&&(e.key==='0'||e.key==='Home'))shoot('Face')
  else if(e.key.startsWith('Arrow')&&(e.target===canvas||e.target===document.body)){play.held.add(e.key);e.preventDefault()}
})

// ---- the panel
let shotName=params.get('shot')??'Face'
const shoot=n=>{shotName=n;rig.fit(stage.shots[n]());panel.draw()}
const faceGoal={}
function sections(){
  const s=stage,look={skin:'Skin',clay:'Clay'}
  const out=[
    {title:'View',items:()=>[{kind:'pick',options:Object.keys(s.shots),value:shotName,set:shoot}]},
    {title:'Movement',items:()=>[{kind:'pick',options:[...s.clips,'Still'],value:s.clip,set:n=>{s.play(n);panel.draw()}}]},
    {title:'Face',items:()=>{
      if(s.replaced.has('face'))return []
      const faces=s.expressions.filter(n=>!n.startsWith('Blink')),pretty=n=>n.replace(/(?!^)([A-Z])/g,' $1').toLowerCase().replace(/^./,c=>c.toUpperCase())
      return [{kind:'chips',options:faces.map(n=>({id:n,label:pretty(n),on:(faceGoal[n]??0)>0})),toggle:n=>{const on=!(faceGoal[n]>0);for(const k of faces)faceGoal[k]=0;faceGoal[n]=on?1:0;panel.draw()}},
        {kind:'fold',label:'Fine control',items:s.expressions.map(n=>({name:pretty(n),kind:'range',min:0,max:1,step:.01,value:faceGoal[n]??0,set:v=>{faceGoal[n]=v;s.set[n]=v}}))}]
    }},
    {title:'Skin',items:()=>[{kind:'pick',options:['Skin','Clay'],value:s.uniforms.clay.value?look.clay:look.skin,set:n=>{s.uniforms.clay.value=+(n==='Clay');panel.draw()}},
      ...(s.about.natural_tone&&!s.replaced.has('skin')?[{name:'Natural tone',kind:'switch',value:s.uniforms.tone.value.x!==1,set:on=>s.uniforms.tone.value.set(...(on?s.about.natural_tone:[1,1,1]))}]:[]),
      ...(s.flesh&&!s.replaced.has('flesh')?[{name:'Soft flesh',kind:'switch',value:!!s.uniforms.fleshOn.value,set:on=>{s.uniforms.fleshOn.value=+on}}]:[])]},
    {title:'Light',items:()=>[{kind:'pick',options:Object.keys(s.light.places),value:s.light.name,set:n=>{s.light.use(n);panel.draw()}},{name:'Round',kind:'range',min:-180,max:180,step:1,value:s.light.angle,set:v=>{s.light.angle=v;s.light.place()}},{name:'Height',kind:'range',min:-15,max:80,step:1,value:s.light.height,set:v=>{s.light.height=v;s.light.place()}}]}
  ]
  return [...out.slice(0,3),{features},...out.slice(3),{title:'Sound and speed',items:()=>[{name:'Volume',kind:'range',min:0,max:1,step:.01,value:s.sound.level,set:v=>s.sound.volume(v)},{name:'What each part costs',kind:'switch',value:!el('cost').hidden,set:on=>cost.show(on)}]}]
}
const narrow=matchMedia('(max-width: 760px), (max-height: 520px)')
el('more').innerHTML=icon(ICONS.more)
const openPanel=on=>{el('panel').hidden=!on;document.body.classList.toggle('sheet',on);el('more').setAttribute('aria-pressed',on);el('more').setAttribute('aria-expanded',on);resize()}
const closePanel=()=>{if(!el('panel').hidden){openPanel(false);el('more').focus()}}
el('more').addEventListener('click',()=>openPanel(el('panel').hidden))

function resize(){
  const open=!el('panel').hidden,side=open&&!narrow.matches?304:0,under=open&&narrow.matches&&innerHeight>520?Math.min(innerHeight*.46,420):84
  document.documentElement.style.setProperty('--shift',side/2+'px')
  cost.fitSize(innerWidth,innerHeight)
  rig?.size(innerWidth,innerHeight,{left:0,right:side,top:narrow.matches?40:20,bottom:under})
}
addEventListener('resize',resize)
narrow.addEventListener('change',resize)
openPanel(!narrow.matches&&!params.has('bare'))
if(params.get('cost'))cost.show(true)

canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();canvas.classList.remove('here');el('load').hidden=false;el('bar').hidden=true;say('The graphics card let go of this page. Reload to bring the character back.',true)})
whoButtons()
if(params.has('keep'))import.meta.hot?.on('vite:beforeFullReload',()=>new Promise(()=>{}))
window.play={get stage(){return stage},get rig(){return rig},features,cost,meet,shoot:n=>shoot(n),tool:pick,hold:on=>play.hold(on),advance:(...a)=>play.advance(...a),bench:n=>play.bench(n),checkWind:()=>compare(T,renderer,stage.wind),textures:()=>slots(renderer),T}
await meet(params.get('c'))
