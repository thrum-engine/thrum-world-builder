// The mouth on its own: the poses teeth have to survive, any angle, and a check that reads the skin back from the graphics card and
// measures it against the teeth. Address: ?c=henrik&pose=Smile&view=Side&teeth=average&keep=1

import * as T from 'three'
import {build} from '../panel.js'
import {cast,makeRenderer,openStage} from '../stage.js'
import {attach as attachFace} from '../expressions.js'
import {attach} from '../mouth.js'
import {added,check as measure,checkTongue,posedTeeth} from './check.js'

const el=id=>document.getElementById(id),params=new URLSearchParams(location.search),canvas=document.querySelector('canvas'),clamp=(x,a,b)=>Math.min(b,Math.max(a,x))
const make=(tag,props={},...kids)=>{const e=Object.assign(document.createElement(tag),props);e.append(...kids);return e}
if(params.has('bare'))document.body.classList.add('bare')

export const POSES={
  Closed:{},
  Parted:{JawOpen:.1,UpperLipUp:.12},
  Smile:{SmileTeeth:1},
  Bared:{SmileTeeth:.8,UpperLipUp:.7,LowerLipDown:.9,JawClose:1},
  Open:{JawOpen:.9},
  Laugh:{Laugh:1},
  'M B P':{JawOpen:.12,LipSeal:1,LipPress:.6},
  'F V':{JawOpen:.05,LipToTeeth:1},
  Oh:{JawOpen:.22,LipsRound:.8},
  Kiss:{Kiss:1},
  Yawn:{Yawn:1},
  'T D N L':{JawOpen:.16,UpperLipUp:.2,LowerLipDown:.2,TongueUp:1},
  Th:{JawOpen:.10,UpperLipUp:.2,TongueTeeth:1},
  'K G':{JawOpen:.45,TongueBack:1},
  Ee:{JawOpen:.08,SmileTeeth:.5,LowerLipDown:.5,TongueFront:1},
  'S Z':{JawOpen:.03,JawForward:.5,UpperLipUp:.25,LowerLipDown:.35,TongueUp:.8},
  Clenched:{JawClose:1},
  Forward:{JawForward:1},
  Sideways:{JawSide:.8}
}
const VIEWS={Front:[0,0,.30],Side:[38,0,.30],Other:[-38,0,.30],Below:[4,-24,.30],Close:[14,-2,.17],Face:[0,0,.62]}

const renderer=makeRenderer(canvas,'desk'),people=await cast()
renderer.debug.onShaderError=(gl,program,vs,fs)=>{for(const s of [vs,fs]){const l=gl.getShaderInfoLog(s);if(l?.trim()){const src=gl.getShaderSource(s).split('\n'),n=+(/ERROR: \d+:(\d+)/.exec(l)?.[1]??0);study.fault=l.trim().slice(0,300)+' | '+src.slice(Math.max(0,n-2),n+1).join(' / ');console.error('shader fault',study.fault)}}}
let stage=null,face=null,part=null,clock=0,awake=0,pose=params.get('pose')??'Closed',view=params.get('view')??'Front',goal={},shown={}
const cam={az:0,el:0,dist:.3,at:new T.Vector3(),now:null},forward=new T.Vector3()

function look(){
  const c=stage.camera,n=cam.now,a=n.az*Math.PI/180,e=n.el*Math.PI/180
  c.fov=2*Math.atan(.115/.62)*180/Math.PI*.9
  const {lips}=part,m=lips?.now
  if(m)cam.at.copy(m[0][16]).add(m[1][16]).multiplyScalar(.5),cam.at.y=lips.rest[0][16].y-.004-.3*Math.max(0,lips.rest[1][16].y-m[1][16].y),cam.at.z=lips.rest[0][16].z-.012
  if(n.dist>.45)cam.at.y+=.045*clamp((n.dist-.45)/.15,0,1)
  const head=stage.skeleton.bones.find(b=>b.name==='Head'),M=new T.Matrix4().multiplyMatrices(head.matrixWorld,stage.skeleton.boneInverses[stage.skeleton.bones.indexOf(head)])
  const at=cam.at.clone().applyMatrix4(M),d=n.dist*2.1
  c.position.set(at.x+d*Math.sin(a)*Math.cos(e),at.y+d*Math.sin(e),at.z+d*Math.cos(a)*Math.cos(e))
  c.lookAt(at);c.near=.05;c.far=20
  c.updateProjectionMatrix();c.updateMatrixWorld()
}
function tick(dt,draw=true,snap=false){
  clock+=dt
  const s=stage,k=snap?1:1-Math.exp(-dt/.09),layer=s.layer('page')
  for(const n of new Set([...Object.keys(goal),...Object.keys(shown)])){shown[n]=(shown[n]??0)+((goal[n]??0)-(shown[n]??0))*k;layer[n]=Math.abs(shown[n])<1e-4?0:shown[n]}
  for(const a of ['az','el','dist'])cam.now[a]+=(cam[a]-cam.now[a])*(snap?1:1-Math.exp(-dt/.12))
  cam.now.dist=Math.min(cam.now.dist,.6) // the head and no more; what shows of the shoulders wears the stage's suit
  if(!stage.replaced.has('suit'))stage.uniforms.suit.value=1
  s.before(dt,clock)
  s.gather?.()
  face.step(dt,clock);part.step(dt,clock)
  s.pose();s.air(dt,clock)
  look()
  s.after(dt,clock)
  if(draw)s.render()
}
let last=0
function frame(now){
  requestAnimationFrame(frame)
  const dt=clamp((now-last)/1000,0,.05);last=now
  if(!stage||!part||study.paused||now>awake)return
  tick(dt)
}
const wake=(ms=1600)=>{awake=performance.now()+ms}
function setPose(n){pose=n;goal={...POSES[n]};buttons();wake()}
function setView(n){view=n;[cam.az,cam.el,cam.dist]=VIEWS[n];buttons();wake()}
function buttons(){
  const row=(id,list,on,go)=>el(id).replaceChildren(...list.map(n=>{const b=make('button',{type:'button',textContent:n.label??n});b.setAttribute('aria-pressed',(n.id??n)===on);b.addEventListener('click',()=>go(n.id??n));return b}))
  row('who',people.map(p=>({id:p.id,label:p.name})),stage?.id,meet)
  row('pose',Object.keys(POSES),pose,setPose);row('view',Object.keys(VIEWS),view,setView)
}
function resize(){if(study.paused)return;renderer.setPixelRatio(Math.min(2,devicePixelRatio));renderer.setSize(innerWidth,innerHeight,false);if(stage){stage.camera.aspect=innerWidth/innerHeight;stage.camera.updateProjectionMatrix()}wake()}
addEventListener('resize',resize)

async function meet(id){
  const person=people.find(p=>p.id===id)??people[0]
  if(stage?.id===person.id)return
  el('about').textContent=`Loading ${person.name}`
  if(stage){part?.dispose();face?.dispose();stage.dispose();stage=part=face=null}
  const s=await openStage({renderer,id:person.id,name:person.name,tier:'desk'})
  s.play('Still')
  const f=await attachFace(s);f.life.level=0;f.life.shut=[0,0];s.others.expressions=f
  for(const r of f.replaces??[])s.replaced?.add(r) // or the first build's shapes come on top
  let m
  try{m=await attach(s)}catch(e){el('about').textContent=e.message;throw e}
  if(params.get('teeth')==='average')m.controls.find(c=>c.name==='Teeth').set('Average')
  s.others.mouth=m
  stage=s;face=f;part=m;shown={}
  cam.now??={az:cam.az,el:cam.el,dist:cam.dist}
  setView(view);setPose(pose)
  study.paused=false;resize()
  s.before(0,clock);s.settle();tick(0,false,true);tick(.016,true,true)
  const a=m.data.about
  el('about').textContent=`${person.name}. ${a.teeth==='fitted'?'Teeth fitted to pictures of this person':'The average teeth everybody gets'}.`
  el('more').replaceChildren(make('h2',{textContent:'By hand'}),...m.controls.map(build))
  for(const i of el('more').querySelectorAll('input,select'))i.addEventListener('input',()=>wake())
  const url=new URL(location);url.searchParams.set('c',person.id);history.replaceState(null,'',url)
  buttons()
  await renderer.compileAsync(s.scene,s.camera).catch(()=>{})
  wake(2500)
}

const study=window.study={T,renderer,POSES,VIEWS,cam,fault:null,paused:false,get stage(){return stage},get part(){return part},get face(){return face},tick,check:()=>({pose,...measure(stage,part,T),skin:added(stage,part),tongue:checkTongue(part,T)}),posedTeeth:()=>posedTeeth(part,T),setPose,setView,meet,wake,beside,
  settle(p,seconds=.6){goal=typeof p==='string'?{...POSES[p]}:{...p};pose=typeof p==='string'?p:JSON.stringify(p);tick(.016,false,true);for(let i=0;i<Math.round(seconds*60);i++)tick(1/60,false,true)},
  // rows of [pose, view or [az, el, dist], teeth]
  sheet(rows,w=420,h=360){
    study.paused=true
    const c=document.querySelector('canvas.sheet')??make('canvas',{className:'sheet'});c.width=w*rows[0].length;c.height=h*rows.length;document.body.append(c)
    const x=c.getContext('2d');renderer.setPixelRatio(1);renderer.setSize(w,h,false);stage.camera.aspect=w/h
    const out=[]
    rows.forEach((r,j)=>r.forEach(([p,v],i)=>{
      [cam.az,cam.el,cam.dist]=Array.isArray(v)?v:VIEWS[v]
      study.settle(p,.4);tick(.001,true,true)
      x.drawImage(canvas,i*w,j*h);x.fillStyle='#000a';x.fillRect(i*w,j*h,150,20);x.fillStyle='#fff';x.font='13px sans-serif';x.fillText(`${typeof p==='string'?p:''} ${Array.isArray(v)?v[0]:v}`,i*w+6,j*h+14)
    }))
    return out
  },
  // The generated picture beside our render of the same expression through the same camera. Works on this machine only: pictures stay in
  // the workspace, because their licence does not let them travel with a character.
  async compare(names,{root='/@fs/Users/ryannel/Workspace/thrum-studio/world-builder/craft/',w=400,rows=['Their own','Average']}={}){
    study.paused=true
    const list=await (await fetch(`${root}workspace/studies/mouth/real/${stage.id}/views.json`,{cache:'no-cache'})).json(),views=names?names.map(n=>list.find(v=>v.name.includes(n))).filter(Boolean):list
    const raw=face.raw('page'),head=stage.skeleton.bones.find(b=>b.name==='Head'),cell=views.map(v=>Math.round(w*v.crop[1]/v.crop[0])),high=Math.max(...cell)
    const c=document.querySelector('canvas.sheet')??make('canvas',{className:'sheet'}),x=(c.width=w*views.length,c.height=(1+rows.length)*high,document.body.append(c),c.getContext('2d')),teeth=part.controls.find(k=>k.name==='Teeth')
    const chins=[],say=(text,i,j)=>{x.fillStyle='#000a';x.fillRect(i*w,j*high,x.measureText(text).width+16,20);x.fillStyle='#fff';x.font='12px sans-serif';x.fillText(text,i*w+6,j*high+14)}
    for(const [i,v] of views.entries()){
      const img=new Image();img.src=root+v.picture;await img.decode()
      x.drawImage(img,...v.corner,...v.crop,i*w,0,w,cell[i])
      say('Generated: '+v.name.replace(stage.id+'_','')+(v.used?'':', not used in the fit'),i,0)
    }
    for(const [j,kind] of rows.entries()){
      teeth.set(kind);tick(1/60,false,true);study.settle('Closed',.3)
      for(const [i,v] of views.entries()){
        raw.set(face.pick(v.psi));part.settings.teethAt=part.jaw.touching(0,0)+v.angle
        for(let k=0;k<20;k++)tick(1/60,false,true)
        chins[i]=+part.asked.open.toFixed(1)
        const cam=stage.camera,inverse=stage.skeleton.boneInverses[stage.skeleton.bones.indexOf(head)],M=new T.Matrix4().multiplyMatrices(head.matrixWorld,inverse),R=v.R,t=v.t,n=.05,far=20,[x0,y0]=v.corner,[cw,ch]=v.crop
        const E=new T.Matrix4().set(R[0][0],R[0][1],R[0][2],t[0],-R[1][0],-R[1][1],-R[1][2],-t[1],-R[2][0],-R[2][1],-R[2][2],-t[2],0,0,0,1) // resting body to camera, y up and z backward
        E.multiply(M.invert()).invert().decompose(cam.position,cam.quaternion,cam.scale);cam.updateMatrixWorld()
        const X=p=>(p-v.size[0]/2)/v.f*n,Y=p=>-(p-v.size[1]/2)/v.f*n
        cam.projectionMatrix.makePerspective(X(x0),X(x0+cw),Y(y0),Y(y0+ch),n,far);cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert()
        renderer.setPixelRatio(1);renderer.setSize(w,cell[i],false)
        stage.after(0,clock);part.cave.step(stage,head,inverse);stage.render()
        x.drawImage(canvas,i*w,(j+1)*high);say(kind==='Average'?'Standard teeth':'Fitted teeth',i,j+1)
      }
      raw.fill(0);part.settings.teethAt=null
    }
    teeth.set('Their own')
    return views.map((v,i)=>[v.name,'teeth',+(part.jaw.touching(0,0)+v.angle).toFixed(1),'chin says',chins[i]])
  },
  // Each setting at several openings of the jaw, as short lines: where does it stop being right?
  sweep(sets,jaws=[0,.05,.1,.2,.3,.45,.6]){
    const out=[]
    for(const [name,set] of Object.entries(sets))for(const j of jaws){
      study.settle({JawOpen:j,...set},.5);const o=study.check()
      out.push([name,'jaw',j,`${o.jaw[0]}deg`,'| lip/tooth',o.lipInTooth.deep,'lining',o.liningInTooth.deep,'rows',o.teethApart,'| lips',o.lipsApart,'low-up',o.lipToTeeth,'moved',o.skin.most,'steep',o.skin.steep,'| tongue/tooth',o.tongue.inTooth,`(${o.tongue.count})`,'palate',o.tongue.abovePalate,'ridge',o.tongue.toRidge,'edge',o.tongue.toEdge].join(' '))
    }
    return out.join('\n')
  },
  // One line for each pose: deepest skin in a tooth, lining in gum, distance between the rows, jaw, lips.
  audit(list=Object.keys(POSES)){const row=o=>`${o.pose}: lip in tooth ${o.lipInTooth.deep} (${o.lipInTooth.count}), lining in tooth ${o.liningInTooth.deep} (${o.liningInTooth.count}) ${o.liningInTooth.where??''}, lining in gum ${o.liningInGum.deep} (${o.liningInGum.count}) ${o.liningInGum.where??''}, lip in gum ${o.lipInGum.deep}, nearest ${o.nearest}, teeth apart ${o.teethApart}, jaw ${o.jaw}, lips apart ${o.lipsApart}, lower lip to upper teeth ${o.lipToTeeth}, skin moved ${o.skin.most} at ${o.skin.where}, steepest ${o.skin.steep} at ${o.skin.there}`
    return list.map(p=>{study.settle(p,.4);return row(study.check())}).join('\n')+'\nfault: '+study.fault},
  done(){document.querySelector('canvas.sheet')?.remove();study.paused=false;resize()}
}
let drag=null
canvas.addEventListener('pointerdown',e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]})
canvas.addEventListener('pointermove',e=>{if(!drag)return;cam.az-=.35*(e.clientX-drag[0]);cam.el=clamp(cam.el+.3*(e.clientY-drag[1]),-50,50);drag=[e.clientX,e.clientY];wake()})
for(const k of ['pointerup','pointercancel'])canvas.addEventListener(k,()=>{drag=null})
canvas.addEventListener('wheel',e=>{e.preventDefault();cam.dist=clamp(cam.dist*Math.exp(e.deltaY*.0015),.07,.6);wake()},{passive:false})
if(params.has('keep'))import.meta.hot?.on('vite:beforeFullReload',()=>{throw new Error('?keep: this page ignores a changed file')})
// The comparison fills the window; a click anywhere, or Escape, goes back.
async function beside(){
  const b=el('beside'),label=b.textContent
  b.disabled=true;b.textContent='Rendering'
  try{
    await study.compare(['bared_front','bared_left45','bared_below','open_front','smile_front_s1','smile_right45'],{w:420})
    const back=()=>{document.querySelector('canvas.sheet')?.remove();removeEventListener('keydown',key);study.paused=false;setPose(pose in POSES?pose:'Closed');setView(view);resize()},key=e=>{if(e.key==='Escape')back()}
    document.querySelector('canvas.sheet').addEventListener('click',back,{once:true});addEventListener('keydown',key)
  }catch(e){console.error(e);el('about').textContent='The pictures are only on the machine they were made on.';study.paused=false;resize()}
  b.disabled=false;b.textContent=label
}
el('beside').addEventListener('click',beside)
requestAnimationFrame(frame)
await meet(params.get('c')??people[0].id)
study.ready=true
