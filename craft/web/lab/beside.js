// A photograph of somebody and our own picture of them, taken by the same camera. Cameras come from thrum_pipeline/sculpt/joint/portrait.py.
// Address: ?c=<actor>&photo=<cast>&light=Shade&high=900&only=skin,eyes&book=controls   (book: another file of cameras beside targets.json)
// For scripts: await beside.show('name',{light,angle,height}), beside.sheet(['a','b']) gives one picture of many pairs, beside.measure() the difference in numbers.

import {calibrationCast,requireActor} from './cast.js'
import * as T from 'three'
import {Features,TOPICS} from './features.js'
import {cast,makeRenderer,openStage} from './stage.js'

const el=id=>document.getElementById(id),params=new URLSearchParams(location.search),canvas=document.querySelector('canvas'),say=t=>{el('say').textContent=t}
// The close-ups are pictures of the shaved head, so the head beside them is the shaved one: load.js.
if(!params.has('head')&&/^close_ups/.test(params.get('book')??'')){params.set('head','shaved');history.replaceState(null,'','?'+params)}
// In their portraits people wear a grey shirt, and it shows whether the light is white. Whoever has none of their own keeps what they wear.
if(!params.has('wear')&&(params.get('book')??'targets')==='targets'){params.set('wear','portrait');history.replaceState(null,'','?'+params)}
if(params.has('keep'))import.meta.hot?.on('vite:beforeFullReload',()=>new Promise(()=>{}))
const AS=params.get('as')??'replay'
const HIGH=+(params.get('high')??Math.round(Math.min(820,(innerWidth-50)/2,innerHeight-130))),renderer=makeRenderer(canvas,'desk'),features=new Features(()=>{})
features.listen(renderer)
const people=calibrationCast(await cast(),params.get('c')),person=requireActor(people,params.get('c'))
const book=await fetch(`/actors/${person.id}/${(params.get('book')??'targets').replace(/\W/g,'')}.json`,{cache:'no-cache'}).then(r=>r.ok?r.json():{}).catch(()=>({}))
const option=(v,t=v)=>Object.assign(document.createElement('option'),{value:v,textContent:t})
el('who').append(...people.map(p=>option(p.id,p.name)));el('who').value=person.id
el('photo').append(...Object.keys(book).map(k=>option(k,k.replaceAll('_',' '))))

say(`Loading ${person.name}`)
const stage=await openStage({renderer,id:person.id,name:person.name,tier:'desk'})
stage.caption=()=>{}
el('place').append(option('Photograph','That of the photograph'),...Object.keys(stage.light.places).map(k=>option(k)))
stage.play('Still')
stage.portrait=true // calm, eyes open and into the lens, as in a portrait

let shot=null,clock=0,paused=false
const p=new T.Vector3(),o=new T.Vector3(),m=new T.Matrix4(),x=new T.Vector3(),y=new T.Vector3(),z=new T.Vector3()
// The camera belongs to the resting head, so it goes wherever the head goes.
function aim(){
  if(!shot)return
  const c=stage.camera,at=v=>stage.follow('Head',v),q=shot.camera
  o.copy(at(q.position))
  const way=(v,out)=>out.copy(at(q.position.map((a,i)=>a+v[i]))).sub(o).normalize()
  m.makeBasis(way(q.right,x),way(q.up,y),way(q.back,z)).setPosition(o)
  c.position.copy(o);c.quaternion.setFromRotationMatrix(m)
  c.fov=q.fov_y_deg;c.aspect=q.aspect;c.near=.05
  if(q.window)c.setViewOffset(1e3*q.aspect,1e3,...q.window.map(v=>1e3*v));else c.clearViewOffset() // a person from head to foot, seen by the camera of the head
  c.updateProjectionMatrix();c.updateMatrixWorld()
}
// In a portrait arms hang. Those of the sculpt stand out to the sides, and that widens the shoulders and turns the sleeves to the light.
const HANGS=(params.get('book')??'targets')==='targets'&&!params.has('arms')
const limbs=HANGS?['Left','Right'].map(k=>['Arm','ForeArm','Hand'].map(n=>stage.actor.getObjectByName(k+n))):[]
const upright=new Map(limbs.flat().filter(Boolean).map(b=>[b,b.quaternion.clone()])),turn=new T.Quaternion(),above=new T.Quaternion()
function hang(){
  for(const [arm,fore,hand] of limbs)if(arm&&fore&&hand)for(const [bone,end,out,ahead] of [[arm,fore,.13,-.03],[fore,hand,.09,.16]]){
    bone.quaternion.copy(upright.get(bone));bone.updateWorldMatrix(true,true)
    x.setFromMatrixPosition(end.matrixWorld).sub(y.setFromMatrixPosition(bone.matrixWorld)).normalize()
    z.set(Math.sign(x.x)*out,-1,ahead).normalize()
    bone.parent.getWorldQuaternion(above);turn.setFromUnitVectors(x,z)
    bone.quaternion.premultiply(above).premultiply(turn).premultiply(above.invert())
  }
}
const wideOf=q=>q.window?q.window[2]/q.window[3]:q.aspect
function tick(dt,draw=true){
  clock+=dt
  stage.before(dt,clock);features.early(dt,clock);hang();stage.pose();stage.air(dt,clock);features.late(dt,clock);aim();stage.after(dt,clock)
  if(draw)features.draw(()=>stage.render())
  features.check()
}
const settle=(seconds,rate=30)=>{const was=paused;paused=true;for(let i=0,n=Math.ceil(seconds*rate);i<n;i++)tick(1/rate,i>n-4);paused=was}

// Where the person in the photograph looks. portrait.py tells where the picture shows both pupils; the line of sight through each meets the eyeball there. Without it
// she looks into the lens, which nobody does who is photographed from the side.
function sight(){
  const eyes=stage.others.eyes,q=shot.camera
  if(!eyes?.gaze)return
  eyes.gaze.on=false
  if(shot.view==='side'){Object.assign(eyes.gaze,{on:true,yaw:0,pitch:0});return} // in profile she looks past the camera
  if(!shot.pupils||shot.face)return
  const high=Math.tan(q.fov_y_deg*Math.PI/360),w=q.window??[0,0,q.aspect,1],sum=[0,0,0]
  for(const e of eyes.forms){
    const [u,v]=shot.pupils[e.centre[0]>0?1:0],h=(2*(w[0]+u*w[2])/q.aspect-1)*high*q.aspect,k=(1-2*(w[1]+v*w[3]))*high // the person's left is on +x
    const d=q.right.map((r,i)=>r*h+q.up[i]*k-q.back[i]),l=Math.hypot(...d),c=q.position.map((p,i)=>p-e.centre[i]),deep=(eyes.about.eye.limbus+.4)*e.size*.001 // the cornea lifts the pupil a little
    const b=c.reduce((s,x,i)=>s+x*d[i]/l,0),far=b*b-c.reduce((s,x)=>s+x*x,0)+deep*deep,t=-b-Math.sqrt(Math.max(0,far))
    c.forEach((x,i)=>sum[i]+=(x+d[i]/l*t)/deep/2)
  }
  const m=Math.hypot(...sum),deg=180/Math.PI
  Object.assign(eyes.gaze,{on:true,yaw:Math.atan2(sum[0],sum[2])*deg,pitch:Math.asin(sum[1]/m)*deg})
}

// A picture out of a film (filmed.py) comes with the face it shows, as numbers: ours takes on the same. With &as=speech she says the line herself, held at that moment.
// In the film she looks into the lens, and the lids that were read there have gone along with the eyes, so ours need not follow them a second time.
function pose(){
  const {expressions,speech,hair,eyes}=stage.others,film=expressions?.raw?.('film'),own=AS==='speech'&&shot.say,read=shot.face&&!own
  if(film){film.fill(0);if(read)film.set(expressions.pick(shot.face))}
  if(expressions?.face){const c=read&&eyes?.forms?.length?[0,1,2].map(i=>shot.camera.position[i]-eyes.forms.reduce((s,e)=>s+e.centre[i]/eyes.forms.length,0)):[0,0,1];expressions.face.looked=Math.asin(c[1]/Math.hypot(...c))}
  if(speech?.show)own?speech.show(shot.say.take,shot.say.t):speech.show(null)
  hair?.long?.show?.(!shot.bald)
}

async function show(name,{light,angle,height,wait=1.2}={}){
  shot=book[name]
  if(!shot)throw new Error(`no photograph called ${name}`)
  const w=Math.round(HIGH*wideOf(shot.camera)),img=el('real')
  img.src=`/actors/${person.id}/${shot.picture}`;await img.decode()
  Object.assign(img.style,{height:HIGH+'px',width:w+'px'})
  // The photograph was brought down from four times as many points each way. Ours is drawn finer than it is shown, too, or its hair and edges look ragged beside hers.
  renderer.setPixelRatio(+params.get('fine')||Math.max(1,Math.min(2,2400/HIGH)));renderer.setSize(w,HIGH)
  pose();sight()
  const L=stage.light
  const place=light??params.get('light')??(shot.lamp?'Photograph':shot.light??'Window')
  place==='Photograph'&&shot.lamp?L.borrow(shot.lamp):L.use(place)
  await L.ready
  if(angle!=null)L.angle=angle
  if(height!=null)L.height=height
  L.place()
  el('photo').value=name;el('place').value=L.name;el('angle').value=L.angle;el('height').value=L.height
  stage.look.on=true;aim();stage.look.target.copy(stage.camera.position)
  settle(wait)
  stage.look.target.copy(stage.camera.position)
  settle(.4)
  say([...features.list.values()].filter(f=>f.state!=='on').map(f=>`${f.topic}: ${f.note||f.state}`).join('\n')||`${shot.camera.lens_mm.toFixed(0)} mm lens, ${shot.camera.metres_away.toFixed(1)} m away. The face in the photograph lies ${shot.camera.face_mm[0]} mm off the sculpt.`)
  return shot
}

// Both pictures as plain pixels of the same size.
function pair(high=HIGH){
  const w=Math.round(high*wideOf(shot.camera)),grab=s=>{const c=Object.assign(document.createElement('canvas'),{width:w,height:high}),g=c.getContext('2d',{willReadFrequently:true});g.imageSmoothingQuality='high';g.drawImage(s,0,0,w,high);return c}
  features.draw(()=>stage.render())
  return {w,high,photo:grab(el('real')),ours:grab(canvas)}
}
async function sheet(rows,high=560){
  const out=[]
  for(const r of rows){const [name,opts]=Array.isArray(r)?r:[r,{}];await show(name,opts);out.push(pair(high))}
  const w=Math.max(...out.map(q=>q.w*2+8)),c=document.createElement('canvas');c.width=w;c.height=out.length*(high+8)
  const g=c.getContext('2d');g.fillStyle='#191816';g.fillRect(0,0,c.width,c.height)
  out.forEach((q,i)=>{g.drawImage(q.photo,0,i*(high+8));g.drawImage(q.ours,q.w+8,i*(high+8))})
  return c
}

// How the two differ, place by place on the head: colour (Lab), and how much fine detail there is at three sizes.
const PLACES={forehead:[0,.052,.0],'left cheek':[.036,-.028,0],'right cheek':[-.036,-.028,0],nose:[0,-.022,0],lips:[0,-.062,0],chin:[0,-.092,0],neck:[0,-.15,-.03],'hair, top':[.02,.105,-.04],'hair, left':[.092,-.12,-.03],'hair, right':[-.092,-.12,-.03]}
const lin=v=>v<=10.31475?v/3294.6:((v/255+.055)/1.055)**2.4,f3=t=>t>.008856?Math.cbrt(t):7.787*t+16/116
const lab=(r,g,b)=>{r=lin(r);g=lin(g);b=lin(b);const X=f3((.4124*r+.3576*g+.1805*b)/.9505),Y=f3(.2126*r+.7152*g+.0722*b),Z=f3((.0193*r+.1192*g+.9505*b)/1.089);return [116*Y-16,500*(X-Y),200*(Y-Z)]}
function measure(){
  const q=pair(1000),eyes=stage.eyesAt(),out={}
  for(const [k,d] of Object.entries(PLACES)){
    x.copy(stage.follow('Head',stage.eyeRest.map((v,i)=>v+d[i]))).sub(stage.camera.position).normalize()
    const hit=stage.surface.cast(...stage.camera.position.toArray(),...x.toArray(),20)
    if(!hit)continue
    p.copy(stage.camera.position).addScaledVector(x,hit.t).project(stage.camera)
    const cx=Math.round((p.x+1)/2*q.w),cy=Math.round((1-p.y)/2*q.high),n=Math.round(.018/(eyes.distanceTo(stage.camera.position)*2*Math.tan(stage.camera.fov*Math.PI/360))*q.high)
    const read=c=>{const a=c.getContext('2d').getImageData(cx-n,cy-n,2*n,2*n).data,s=[0,0,0];for(let i=0;i<a.length;i+=4){const l=lab(a[i],a[i+1],a[i+2]);s[0]+=l[0];s[1]+=l[1];s[2]+=l[2]}return s.map(v=>+(v/(a.length/4)).toFixed(1))}
    out[k]={photo:read(q.photo),ours:read(q.ours)}
  }
  return out
}

const names=Object.keys(book)
if(!names.length)say(`No photographs of ${person.name} have been laid out yet. Run thrum_pipeline.sculpt.joint.portrait.`)
else{
  stage.settle();shot=book[params.get('photo')??names[0]]??book[names[0]]
  renderer.setSize(Math.round(HIGH*wideOf(shot.camera)),HIGH);aim()
  // Without `presence` nobody holds the head still: in a portrait from the side it turns to the camera, and the photograph's lamp then stands on the wrong side of the face.
  const only=params.get('only')?.split(',')
  if(only&&!only.includes('presence'))only.splice(only.indexOf('motion')+1,0,'presence')
  await features.open(stage,only??TOPICS)
  for(let i=0;i<120&&[...features.list.values()].some(f=>f.state==='loading');i++){tick(1/60);await new Promise(r=>setTimeout(r,250))}
  await stage.sharpen?.()
  await show(params.get('photo')??names[0])
}
el('who').addEventListener('change',e=>{location.search='?c='+e.target.value})
el('photo').addEventListener('change',e=>show(e.target.value))
el('place').addEventListener('change',e=>show(el('photo').value,{light:e.target.value}))
for(const k of ['angle','height'])el(k).addEventListener('input',e=>{stage.light[k]=+e.target.value;stage.light.place()})
let last=0
requestAnimationFrame(function frame(now){requestAnimationFrame(frame);const dt=Math.min(.05,(now-last)/1000);last=now;if(!paused&&shot)tick(dt)})
window.beside={show,sheet,measure,pair,settle,tick,stage,features,renderer,T,book,hold:v=>{paused=v}}
document.title=`${person.name} beside the photograph`
