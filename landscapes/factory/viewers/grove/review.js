import {load,json} from './forest.js'
import {renderStudy} from './renderer.js'
import {navigation} from './walk.js'
const $=q=>document.querySelector(q),canvas=$('#view'),status=$('#status')
const fail=msg=>{status.hidden=false;status.textContent=msg}
window.addEventListener('unhandledrejection',e=>fail(String(e.reason)))
window.addEventListener('error',e=>fail(e.message))
const query=new URLSearchParams(location.search),manual=query.has('capture')
const studies=await json('/list')
const item=studies.find(s=>s.id===query.get('site'))||studies.find(s=>s.id==='river-bend')||studies[0]
if(!item)throw Error('Build at least one habitat first')
for(const s of studies)$('#biome').append(new Option(s.name,s.id,s.id===item.id,s.id===item.id))
$('#biome').onchange=e=>{query.set('site',e.target.value);location.search=query}
document.title=item.name+' · Field studies';$('#title').textContent=item.name
const lib=await load(item)
const first=lib.scene.views.find(v=>v.name===(query.get('mark')||'Opening'))||lib.scene.views[0]
await lib.pages.ensure(first.x,first.z)
const study=renderStudy(canvas,lib,{manual,scale:+query.get('scale')||(manual?1:0),shadow:+query.get('shadow'),exposure:+query.get('exposure')})
const {views}=lib.scene
if(!lib.scene.walk&&!lib.scene.roam)$('#tour').hidden=true
if(lib.scene.roam)$('#tour').innerHTML=lib.scene.walk?'<kbd>Space</kbd> Trail &nbsp; <kbd>G</kbd> Off trail &nbsp;':'<kbd>Space</kbd> Explore &nbsp;'
const {player,cleared,allowed,follow,roam,ground,floor,markPose,walk,sync}=navigation(lib)
const byID=lib.idsByName
let active='',pose,day=query.has('day')?1:0,run=-1,weather=0,wind=1,last,seconds=0,stats,reset=true
let lastTime=performance.now(),lastMeter=0,autoTour=false
let keys=new Set()
function light(){
  $('#light').textContent=weather===1?'Rain':weather===2?'Snow':day?'Daylight':'Dusk'
  study.lighting(day,weather===1?1:0,weather===2?.95:0)
  reset=true
}
const buttons=[]
let selection=0
async function relocate(view){
  const n=++selection
  const [x,z]=Array.isArray(view)?[view[0],view[2]]:[view.x,view.z]
  if(!await lib.pages.ensure(x,z)||selection!==n)return
  change(view)
  return true
}
function change(view){
  run=-1;pose=Array.isArray(view)?[...view]:markPose(view)
  active=view.name||''
  buttons.forEach(([name,b])=>b.setAttribute('aria-pressed',String(name===active)))
  reset=true
}
const select=name=>change(views.find(v=>v.name===name)||views[0])
function button(name,onclick){
  const b=document.createElement('button')
  b.textContent=name;b.onclick=onclick;buttons.push([name,b]);$('#views').append(b)
}
views.forEach(v=>button(v.name,()=>relocate(v)))
function pin(p){
  button(p.note.slice(0,22),async()=>{
    if(!await relocate(p.pose))return
    day=p.light;weather=p.weather??0;wind=p.wind??1;seconds=p.time??seconds
    if(p.cut!=null&&!!lib.scene.state&&p.cut!==cleared.has('cut/'+lib.scene.state.id))toggleCut()
    if(p.logHidden!=null&&p.logHidden!==cleared.has('windfall'))toggleLog()
    light()
  })
}
for(const p of await json('/pins'))if(p.id===item.id)pin(p)
function resize(){study.resize(innerWidth,innerHeight);reset=true}
window.addEventListener('resize',resize)
resize();light();select(query.get('mark')||'Opening')
function toggleHUD(){$('#hud').hidden=!$('#hud').hidden}
function toggleStats(){$('#readout').hidden=!$('#readout').hidden}
function toggleLight(){day=1-day;weather=0;light()}
function toggleLog(){
  if(!byID.has('windfall'))return
  const id='windfall',key=byID.get(id).key
  if(cleared.has(id)){cleared.delete(id);study.removed.delete(key)}else{cleared.add(id);study.removed.add(key)}
  reset=true
}
function toggleCut(){
  if(!lib.scene.state)return
  const key='cut/'+lib.scene.state.id
  if(cleared.has(key))cleared.delete(key);else cleared.add(key)
  study.cut(cleared.has(key));sync();reset=true
}
let annotation=null
function note(x,y){
  run=-1;keys.clear()
  const hit=study.pick(x,y)
  annotation={id:item.id,site:item.site,light:day,pose:[...pose],weather,wind,time:seconds,
    cut:!!lib.scene.state&&cleared.has('cut/'+lib.scene.state.id),logHidden:cleared.has('windfall'),hit}
  const name=hit.id?hit.id+' · '+hit.material+' · LOD '+hit.lod:hit.kind
  $('#where').textContent=[item.name,name,hit.ambiguous?'Mixed edge':'',hit.position?.map(v=>v.toFixed(2)).join(', ')].filter(Boolean).join(' · ')
  $('#note').showModal()
  $('textarea').focus()
}
canvas.oncontextmenu=e=>{
  e.preventDefault()
  const rect=canvas.getBoundingClientRect()
  note((e.clientX-rect.x)*canvas.width/rect.width,(e.clientY-rect.y)*canvas.height/rect.height)
}
$('#cancel').onclick=()=>$('#note').close()
$('form').onsubmit=async e=>{
  e.preventDefault()
  const p={...annotation,note:$('textarea').value.trim()}
  const response=await fetch('/pins',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)})
  if(!response.ok)throw Error('Could not save field note')
  pin(p);$('textarea').value='';$('#note').close()
}
$('#pin').onclick=()=>note();$('#stats').onclick=toggleStats;$('#light').onclick=toggleLight
let drag=null
canvas.onpointerdown=e=>{
  if(e.button!==0)return
  canvas.setPointerCapture(e.pointerId)
  drag=[e.clientX,e.clientY,pose[3],pose[4]];run=-1
}
canvas.onpointermove=e=>{
  if(!drag)return
  pose[3]=drag[2]-(e.clientX-drag[0])*.19
  pose[4]=Math.max(-85,Math.min(85,drag[3]-(e.clientY-drag[1])*.19))
}
canvas.onlostpointercapture=()=>drag=null
window.onkeydown=e=>{
  if($('#note').open||e.target.tagName==='SELECT'||e.metaKey||e.ctrlKey||e.altKey)return
  if(e.code==='Space'&&(lib.scene.walk||lib.scene.roam)||e.code==='KeyG'&&lib.scene.roam){
    e.preventDefault()
    if(!e.repeat&&run<0){
      autoTour=e.code==='KeyG'||!lib.scene.walk
      const start=autoTour?roam(0):follow(0)
      relocate(start).then(ok=>{if(ok)run=0}).catch(e=>fail(String(e)))
    }else if(!e.repeat)run=-1
    return
  }
  if(e.repeat)return
  keys.add(e.code)
  if(e.code==='KeyH')toggleHUD()
  if(e.code==='KeyL')toggleLight()
  if(e.code==='KeyP')note()
  if(e.code==='KeyM')toggleStats()
  if(e.code==='KeyX')toggleLog()
  if(e.code==='KeyC')toggleCut()
  if(e.code==='KeyR'){weather=(weather+1)%3;light()}
  if(e.code==='KeyF')wind=1-wind
  if(e.code.startsWith('Digit')&&views[+e.key-1])relocate(views[+e.key-1])
}
window.onkeyup=e=>keys.delete(e.code)
window.onblur=()=>{keys.clear();drag=null}
function advance(dt){
  const key=name=>+keys.has(name),forward=key('KeyW')-key('KeyS'),side=key('KeyD')-key('KeyA')
  const yaw=key('ArrowRight')-key('ArrowLeft'),elevation=key('ArrowUp')-key('ArrowDown')
  if(forward||side||yaw||elevation){
    run=-1
    let [x,y,z,angle,pitch]=pose
    angle+=yaw*dt*64
    pitch=Math.max(-85,Math.min(85,pitch+elevation*dt*46))
    const speed=(key('ShiftLeft')?player.sprintMps:player.walkMps)*dt/Math.max(1,Math.hypot(forward,side)),a=angle*Math.PI/180
    const dx=(Math.sin(a)*forward+Math.cos(a)*side)*speed,dz=(-Math.cos(a)*forward+Math.sin(a)*side)*speed
    const next=walk(x,z,dx,dz,allowed)
    pose=[next.x,forward||side?floor(next.x,next.z)+player.eyeHeight:y,next.z,angle,pitch]
  }else if(run>=0){
    const next=autoTour?roam(run):follow(run)
    if(lib.pages.has(next[0],next[2])){pose=next;run+=dt}
    if(run>(autoTour?lib.scene.roam.metres/player.walkMps:20))run=-1
  }
}
function display(t){
  if(t-lastMeter<290||$('#readout').hidden)return
  lastMeter=t
  const m=stats.measures.main
  $('#readout').textContent=[
    'Frame    '+last.toFixed(1)+' ms   '+stats.width+' × '+stats.height,
    'Main     '+m.triangles.toLocaleString('en')+' triangles   '+m.calls+' draws',
    'Cells    '+lib.pages.cells.size+' / '+Object.keys(lib.scene.layout.index).length+'   released '+lib.pages.metrics.evicted,
    'Plants   '+stats.visible+' instances   '+stats.levels.join(' / '),
    'Eye      '+pose.slice(0,3).map(v=>v.toFixed(2)).join('  '),
    'Angles   '+pose.slice(3).map(v=>v.toFixed(1)).join('°  ')+'°',
    'R Weather  F Wind  X Windfall  C Cut'
  ].join('\n')
}
function draw(options={}){
  stats=study.draw(pose,seconds,{reset,wind,quality:+query.get('quality')||1,...options})
  reset=false
  return stats
}
function frame(t){
  const dt=Math.max(.001,(t-lastTime)/1000)
  last=last?last*.88+dt*120:dt*1000
  lastTime=t
  if(!document.hidden&&!$('#note').open){
    advance(Math.min(.12,dt))
    if(!lib.pages.busy)lib.pages.ensure(pose[0],pose[2]).catch(e=>fail(String(e)))
    seconds+=Math.min(.12,dt);draw();display(t)
  }
  requestAnimationFrame(frame)
}
draw({all:true})
status.hidden=true
$('#hud').hidden=manual||query.has('clean')
window.grove={
  marks:views.map(v=>v.name),item,lib,study,follow,roam,ground,walkable:allowed,pick:study.pick,
  get state(){return stats},
  place(id){return byID.get(id)},
  async arrive(options={}){
    const v=options.mark&&views.find(v=>v.name===options.mark)
    const p=options.camera??(options.roam!=null?roam(options.roam,options.reverse):options.route!=null?follow(options.route):pose)
    const target=options.stand
    const ready=await lib.pages.ensure(target?.[0]??v?.x??p[0],target?.[1]??v?.z??p[2])
    if(!ready)throw Error('Travel superseded')
    if(target){
      const [x,z,yaw,pitch,height=player.eyeHeight]=target
      options={...options,camera:[x,floor(x,z)+height,z,yaw,pitch]}
    }
    return this.render({reset:true,...options})
  },
  render(options={}){
    const {mark,camera,route,t,daylight,climate,breeze,sync}=options
    if(mark)select(mark)
    if(camera)change(camera)
    if(route!=null)pose=follow(route)
    if(options.roam!=null)pose=roam(options.roam,options.reverse)
    if(daylight!=null||climate!=null){day=daylight??day;weather=climate??weather;light()}
    if(breeze!=null)wind=breeze
    seconds=t??options.roam??route??seconds
    const result=draw({all:true,...options})
    if(sync)study.pixels()
    return result
  },toggleLog,toggleCut
}
if(!manual)requestAnimationFrame(frame)

