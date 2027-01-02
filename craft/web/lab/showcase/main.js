// The page for visitors, /showcase.html: Ciara, what she can do, and the photograph she was made from beside her. She herself is stage.js and the parts that plug into
// it, as on playground.html; pointer and clock are play.js. Here is what is only this page's: how it opens, its words and buttons, and what they ask of her.
// Address: ?open=voice begins with that chapter, ?seed=3 gives the same small movements every time, ?c=<actor> selects a registered character.
// ?tier=desk shows the live one on a phone, too. For scripts: await showcase.ready, await showcase.open('close','eyes'), showcase.tour.play(). tests/showcase_pictures.py
// goes through all of it.

import * as T from 'three'
import {Features,TOPICS} from '../features.js'
import {Play} from '../play.js'
import {cast,guessTier,makeRenderer,openStage} from '../stage.js'
import {chapters} from './chapters.js'
import {selectAnimation,checkAnimation,films,animationRoot} from '../animation.js'
import {available,displayName,family,openingPortrait,optionsFor,portraits,readyChapters,selectActor} from './cast.js'
import {Fineness} from './fineness.js'
import {Hand} from './hand.js'
import {Layers} from './layers.js'
import {css,inks,placeAt,shaded,washed} from './paper.js'
import {Photograph,Sitting} from './photograph.js'
import {reference} from './reference.js'
import {offerPool} from './pool.js'
import {Tour} from './tour.js'
import {View} from './view.js'

const el=id=>document.getElementById(id),params=new URLSearchParams(location.search),canvas=document.querySelector('canvas'),tier=guessTier()
const make=(tag,props={},...kids)=>{const e=Object.assign(document.createElement(tag),props);e.append(...kids);return e}
const wait=s=>new Promise(r=>setTimeout(r,1000*s)),read=(v,...a)=>typeof v==='function'?v(...a):v
const narrow=matchMedia('(max-width: 820px)'),calm=matchMedia('(prefers-reduced-motion: reduce)').matches,touchy=matchMedia('(pointer: coarse)').matches
import.meta.hot?.on('vite:beforeFullReload',()=>new Promise(()=>{})) // somebody is looking at her: a file saved elsewhere must not start her anew

// ---- words that come and go
const spoken=(node,text)=>{node.classList.toggle('here',!!text);if(text)node.replaceChildren(make('span',{textContent:text}))}
let captionEnds=0,hintEnds=0
function caption(text,seconds){clearTimeout(captionEnds);if(text)hint('');spoken(el('caption'),text);if(text)captionEnds=setTimeout(()=>spoken(el('caption'),''),1000*(seconds??1.5+text.length*.06))}
function hint(text,seconds=6){clearTimeout(hintEnds);spoken(el('hint'),text);if(text)hintEnds=setTimeout(()=>spoken(el('hint'),''),1000*seconds)}
function state(text,share,bad=false){const s=el('state');s.classList.toggle('here',!!text);s.classList.toggle('bad',bad);if(text)s.firstElementChild.textContent=text;if(share!=null)s.querySelector('i').style.transform=`scaleX(${share})`}
const stop=(text,e)=>{state(text,null,true);throw e??new Error(text)}

// ---- who
const people=await cast(),person=selectActor(people,params.get('c'))
if(!person)stop('This build is unavailable. Check the character in the page address.')
const name=displayName(person),title=document.querySelector('h1')
document.title=title.textContent=name
title.classList.toggle('long',name.length>8)
canvas.setAttribute('aria-label',name+'. Drag or use the arrow keys to turn, scroll or press plus and minus to zoom.')
const loading='Loading '+name
const home=`/actors/${person.id}/`,book=await fetch(home+'targets.json').then(r=>r.ok?r.json():{}).catch(()=>({}))
const PORTRAITS=portraits(person.id,book)
const photograph=new Photograph({root:el('photo'),line:el('line'),live:canvas,home,book})
let FIRST=PORTRAITS[0]?.id

let side={},view=null
function resize(){
  const w=innerWidth,h=innerHeight,css=getComputedStyle(document.documentElement),px=n=>parseFloat(css.getPropertyValue(n))||0,low=narrow.matches?el('sheet').getBoundingClientRect().height:0
  side=narrow.matches?{left:0,right:0}:{left:px('--left'),right:px('--right')}
  photograph.size(w,h,{...side,top:narrow.matches?66:0,bottom:low})
  p.cost?.fitSize(w,h)
  if(p.layers?.halved)p.layers.set(p.layers.split)
  view?.size(w,h,{...side,top:narrow.matches?66:22,bottom:narrow.matches?low+16:74})
}

// ---- the page, as chapters.js and tour.js see it
const p={
  T,touchy,name,photograph,portraits:PORTRAITS,stage:null,facts:{},tool:null,sits:null,feeling:null,state:'Calm',clothes:'portrait',place:'photo',aside:0,air:0,strength:.9,turning:0,
  part:t=>p.stage?.others[t]??null,
  clock:()=>play.clock,
  caption,hint,
  pictureOf:id=>photograph.url(id),
  open:(...a)=>open(...a),

  // ---- framings
  // She follows the camera with her eyes. Where that would turn her out of the picture somebody else stands before her (`meets`), whom she looks at instead.
  shoot(name,seconds=1.5){p.shot=name;p.turning=0;view.fit(shots[name],{seconds});p.part('presence')?.talkTo(shots[name].meets??null)},
  turnRound(){view.loose();p.turning=2*Math.PI;p.part('presence')?.talkTo(ahead)},

  // ---- her photograph beside her
  async beside(name){
    const turn=++sat,here=()=>turn===sat
    p.sits=name;paint()
    if(!photograph.shown){await photograph.put(name);if(!here())return;photograph.set(1);photograph.show(true)}
    else{photograph.lined(false);photograph.slide(1,.4);await wait(.45);if(!here())return;await photograph.put(name)}
    await wait(.32)
    if(!here())return
    behind(photograph.shot)
    await dressed('portrait')
    await wait(1.6) // cloth and hair come to rest
    if(!here())return
    photograph.lined(true)
    photograph.slide(.5,1.3)
    hint('Drag the line to compare. Drag anywhere else to turn the view.',7)
  },
  unsit(){
    sat++;p.sits=null
    photograph.show(false);sitting.end()
    p.light(p.place);p.wear(p.clothes)
  },

  // ---- what she wears and where she stands. Remembered, so that it is there again after a photograph.
  async wear(id){p.clothes=id;paint();await dressed(id)},
  async light(id){
    p.place=id;p.aside=0;paint()
    const L=p.stage.light,lamp=book[FIRST]?.lamp
    if(id==='photo'?L.now===borrowed:L.name===id)return
    if(id!=='photo'){ // the picture of the place first, so that she is never gone for longer than a blink
      const slow=setTimeout(()=>p.awake&&state('The light is on its way',.5),350)
      await L.fetch(id).catch(e=>console.warn('No photograph of this place',e))
      clearTimeout(slow);if(p.awake)state('')
      if(p.place!==id)return
    }
    await veil(async()=>{if(id==='photo'&&lamp){L.borrow(lamp);borrowed=L.now}else L.use(id==='photo'?'Daylight':id);if(p.awake)await facing(.6)})
    paint()
  },

  // ---- her face, her blood, her voice, her feet
  feel(name){
    const ex=p.part('expressions');if(!ex)return
    if(name===p.feeling)name=null
    p.feeling=name;ex.chosen=name??'Calm';ex.strength=p.strength;ex.feel(name,p.strength)
  },
  strongly(v){p.strength=v;const ex=p.part('expressions');if(ex&&p.feeling){ex.strength=v;ex.feel(p.feeling,v)}},
  body(name){if(p.feeling)p.feel(null);p.state=name;p.part('living')?.feel(name)}, // her face at rest, so that one sees what the blood does
  speak(id){p.quiet();p.lastLine=id;return p.part('speech')?.say(id)},
  converse(){
    if(p.talking)return p.quiet()
    p.quiet();p.talking=true
    p.part('presence')?.converse(7).catch(e=>console.error('conversation',e)).finally(()=>{p.talking=false;paint()})
  },
  quiet(){p.reference?.release();if(p.talking)p.part('presence')?.quit();p.talking=false;p.part('speech')?.stop();caption('')},
  move(name){p.stage.play(name);if(name!=='Sit')p.part('motion')?.clear?.()}, // the stool goes when nobody needs it
  layer(id){const l=layers.list.find(l=>l.id===id);layers.show(id);if(l)p.shoot(l.shot,1.2);if(layers.halved&&!p.compared){p.compared=true;hint('Drag the line to compare.',7)}},

  // ---- the page's own finger
  meet(seconds=4){p.meeting=play.clock+seconds},
  use(tool){p.tool=tool;canvas.classList.toggle('aim',tool==='water'||tool==='air'||tool==='comb')},
  async poke(where){
    p.shoot(where==='arm'?'arm':'near '+where,1.2)
    if(!await arrived(.15))return
    const [spot,steps]=SPOTS[where]
    if(await hand.show(()=>contact(where,spot),steps(innerHeight/900),'touch'))hint('Your turn: hold to press, drag to stretch.')
  },
  async pour(){if(await arrived(.2)&&await hand.show(()=>onSkin(head(.03,.075,0)),[[0,0,1.1],[-46,6,1]],'water'))hint('Your turn: hold the pointer to pour.')},
  async blow(){if(await arrived(.2)&&await hand.show(()=>onSkin(head(.05,-.02,0)),[[0,0,1.2],[30,40,1.2]],'air'))hint('Your turn: hold the pointer on the hair.')}
}

// The names stand there from the first moment, so that nothing moves when she arrives.
let list=chapters(p)
function navigation(){
  el('chapters').replaceChildren(...list.map(c=>make('button',{type:'button',textContent:c.name,disabled:!p.awake,onclick:()=>open(c.id)})))
}
navigation()
el('say').textContent=FIRST?'Reference photograph. '+loading+'…':loading+'…'

// ---- Phones. What a phone can carry of her is not fit to be seen yet: her hair comes out in straight sticks. The whole of her takes more memory than a phone gives a
// page. So phones show the photographs and say so. ?tier=phone and ?tier=desk ask for her all the same.
if(tier==='phone'&&!params.has('tier')){
  document.body.classList.remove('loading');document.body.classList.add('still')
  resize();addEventListener('resize',resize)
  el('say').textContent=FIRST?'These reference photographs were generated for '+name+'. Open this page on a computer to see the live model.':'Open this page on a computer to see the live model.'
  const row=make('div',{className:'pictures'}),show=async id=>{for(const b of row.children)b.setAttribute('aria-pressed',b.name===id);await photograph.put(id);photograph.show(true)}
  p.portraits=await openingPortrait(PORTRAITS,id=>photograph.put(id))
  FIRST=p.portraits[0]?.id
  row.append(...p.portraits.map(o=>make('button',{type:'button',name:o.id,onclick:()=>show(o.id)},make('img',{src:photograph.url(o.id),alt:''}),o.name)))
  el('options').append(row)
  if(FIRST){photograph.show(true);row.firstElementChild.setAttribute('aria-pressed','true')}
  else el('say').textContent='No photographs are available. Open this page on a computer to see the live model.'
  window.showcase={still:true,photograph,list:[],errors:[],ready:Promise.resolve()}
  await new Promise(()=>{}) // and that is all there is
}

// ---- the graphics card
let renderer
try{renderer=makeRenderer(canvas,tier)}catch(e){stop('This browser cannot draw in 3D, so only her photograph is here. Open the page in Chrome to see the live model.',e)}
const selected=await selectAnimation(person.id,location.hostname).catch(e=>stop(e.message,e))
const packages=available(person.id,TOPICS,(url,opts)=>fetch(animationRoot(person.id)+url,opts))
const otherVoice=packages.then(async topics=>{
  if(!topics.includes('speech'))return false
  if(selected)return selected.partners.some(id=>family(id)!==family(person.id))
  for(const key of new Set(people.map(a=>a.id))){
    if(family(key)!==family(person.id)&&(await available(key,['speech'])).length)return true
  }
  return false
})
const features=new Features(progress)
features.listen(renderer)
const STANDS=new Set(['Idle','Still','Stand','Sit'])
const cost=p.cost=new Fineness(renderer,features,()=>view.flying||!!p.part('speech')?.playing||!STANDS.has(p.stage.clip)||play.fingers.size>0||!!photograph.sweep||p.turning>0)
cost.hold=true
resize()
addEventListener('resize',resize)
p.portraits=await openingPortrait(PORTRAITS,id=>photograph.put(id))
FIRST=p.portraits[0]?.id
if(FIRST)photograph.show(true)
else el('say').textContent=loading+'…'

// ---- her
const WORDS={motion:'movement',skin:'skin',eyes:'eyes',mouth:'mouth',softbody:'soft tissue',clothing:'clothes',hair:'hair',living:'blood',presence:'attention',speech:'voice',expressions:'feelings'}
function progress(){
  if(p.awake){const gone=[...features.list.values()].filter(f=>f.state==='broken'||f.state==='off'&&f.note);if(gone.length)state(`Not everything could be loaded (${gone.map(f=>WORDS[f.topic]??f.topic).join(', ')}). Loading the page again often helps.`,null,true);return}
  const all=[...features.list.values()],now=all.find(f=>f.state==='loading'),there=all.filter(f=>f.state==='on').length
  if(all.length)state(now?`${loading} · ${WORDS[now.topic]??now.topic}`:loading,.35+.65*there/all.length)
}
state(loading,.02)
if(!params.has('wear')){const url=new URL(location);url.searchParams.set('wear','portrait');history.replaceState(null,'',url)} // clothing.js reads there what she puts on first
const stage=await openStage({renderer,id:person.id,name,tier,progress:f=>state(loading,.02+.33*f)}).catch(e=>stop('Could not load '+name+'. Check the connection and reload.',e))
p.stage=stage;canvas.page=p // for scripts that watch her from her first frame on
stage.caption=caption
stage.redraw=()=>paint()
view=new View(T,stage.camera);view.calm=calm
photograph.stage=stage;photograph.view=view
photograph.left=()=>{sat++;p.sits=null;photograph.show(false);sitting.end();hint('');paint()} // the visitor turns her: no photograph fits any more

const sitting=new Sitting(stage),hand=new Hand(el('hand'),null),layers=p.layers=new Layers(p,el('cut'),()=>({...side,bottom:narrow.matches?el('sheet').getBoundingClientRect().height:0}))
let sat=0,borrowed=null
// All her photographs were lit from where the camera stood. So that light stays with whoever looks; else one would go round to a side of her that no lamp reaches.
const round=back=>Math.atan2(back[0],back[2])*180/Math.PI
const BARE=/Head|Jaw|Eye|ForeArm|Hand/ // the bones under face, forearms and hands. Only there does skin answer to a finger
const play=new Play({canvas,renderer,features,cost,tool:()=>p.tool,glance:1.3,
  reach:(tool,topic,hit)=>tool!=='touch'||topic==='body'&&BARE.test(stage.skeleton.bones[stage.surface.skinIndex[4*stage.surface.index[3*hit.tri]]].name),
  began:f=>{if(f.id!=='page')hint('')},
  each(dt){
    sitting.each();photograph.step(dt);layers.step(dt);attend()
    if(borrowed&&stage.light.now===borrowed)stage.light.turn(borrowed.key.az+p.aside+round(stage.camera.matrixWorld.elements.slice(8,11))-round(book[FIRST].camera.back))
    if(p.awake&&(since+=dt)>.07)tint()
    if(sitting.on)play.lookEnds=Infinity
    if(p.turning>0){const a=Math.min(p.turning,dt*.9);p.turning=play.fingers.size?0:p.turning-a;view.goal.yaw+=a;if(p.turning<=0)p.part('presence')?.talkTo(null)}
  },
  posed:dt=>{sitting.posed(dt);p.reference?.follow(p.talking?null:p.part('speech')?.now)}})
hand.play=play;p.play=play;p.view=view

// ---- where the camera can go. In metres, measured from between her eyes; lens in degrees, long for what is close, as in portraits.
const eye=stage.eyeRest,head=(x,y,z)=>stage.follow('Head',[eye[0]+x,eye[1]+y,eye[2]+z]),tall=stage.shots.Full().height/1.04
const rest=n=>{const i=stage.skeleton.bones.findIndex(b=>b.name===n);return new T.Vector3().setFromMatrixPosition(new T.Matrix4().copy(stage.skeleton.boneInverses[i]).invert())}
const ahead=new T.Vector3(0,eye[1]-.02,1.9),elbow=rest('LeftForeArm'),wrist=rest('LeftHand'),arm=k=>stage.follow('LeftForeArm',elbow.clone().lerp(wrist,k).toArray())
const shots={
  face:{at:()=>head(0,-.035,0),width:.30,height:.36,lens:15,from:[.16,.03,1]},
  bust:{at:()=>head(0,-.12,0),width:.46,height:.56,lens:17,from:[.22,.04,1]},
  skin:{at:()=>head(.030,-.030,0),width:.066,height:.072,lens:12,from:[.5,.04,1],quick:4},
  eyes:{at:()=>head(0,-.004,0),width:.106,height:.05,lens:12,from:[.1,.0,1],quick:4},
  mouth:{at:()=>head(0,-.064,0),width:.088,height:.075,lens:13,from:[.16,-.02,1],quick:4},
  hair:{at:()=>head(0,-.075,-.05),width:.40,height:.46,lens:16,from:[-1,.12,.62],meets:ahead},
  comb:{at:()=>head(0,-.095,-.01),width:.46,height:.46,lens:16,from:[.42,.05,1]},
  cheek:{at:()=>head(.028,-.03,0),width:.15,height:.165,lens:13,from:[.42,.04,1],quick:4},
  hands:{at:()=>stage.shots.Hands().at,width:.2,height:.24,lens:15,from:[.75,.14,1]},
  arm:{at:()=>arm(.45),width:.26,height:.28,lens:15,from:[.8,.2,1]},
  half:{at:()=>new T.Vector3(0,tall*.74,.02),width:.95,height:.98,lens:20,from:[.2,.04,1],quick:0},
  whole:{at:()=>new T.Vector3(0,tall/2,0),width:.8,height:tall*1.05,lens:22,from:[.3,.06,1],quick:0},
  move:{at:()=>new T.Vector3(0,tall*.56,0),width:1.35,height:tall*1.22,lens:24,from:[.72,.09,1],quick:0}
}
for(const [k,s] of Object.entries({'near cheek':'cheek','near nose':'cheek'}))shots[k]={...shots[s]}
Object.assign(shots['near nose'],{at:()=>head(.005,-.025,0),from:[.55,.0,1]})
p.shots=shots
// The camera stands still, however long that takes on this computer. False when something else has been asked for meanwhile.
let calls=0
async function arrived(more){
  const mine=++calls
  while(view.flying)await wait(.04)
  await wait(more)
  return mine===calls
}
// Right, down, seconds: the way a finger goes from there, on a window 900 pixels high.
const SPOTS={
  cheek:[()=>head(.04,-.045,-.01),k=>[[0,0,1.1],[38*k,14*k,.6],[38*k,14*k,.5],[0,0,.35]]],
  nose:[()=>head(.002,-.035,.02),k=>[[0,0,.8],[34*k,-10*k,.5],[34*k,-10*k,.4],[-20*k,0,.5],[0,0,.3]]],
  arm:[()=>arm(.4),k=>[[0,0,1.1],[46*k,18*k,.6],[46*k,18*k,.5],[0,0,.35]]]
}
// A finger may push her lips about, but neither open them nor draw them far: the light inside the mouth comes from how far the face itself has opened it (mouth/cave.js), so a mouth
// that is pulled open is a dark hole, and its lining comes out through the cheek when a corner is pulled a centimetre aside (mouth/under.js). Once both know of the finger, this goes.
const PARTED=.0012,DRAWN=.004,upward=new T.Vector3(),held=new T.Vector3(),pull=new T.Vector3(),turnedBy=new T.Quaternion(),soft=(x,most)=>most*Math.tanh(x/most)
{const {touch}=stage,step=touch.step
touch.step=function(dt){
  const lips=p.part('mouth')?.lips?.rest
  if(lips)touch.hands.forEach((h,i)=>{
    const c=touch.uniforms.handRest.value[i];if(!h.on||h.topic!=='body'||!c.w)return
    let near=Infinity,line=0;for(const q of lips[0]){const d=q.distanceTo(c);if(d<near){near=d;line=q.y}}
    if(near>=c.w)return
    const share=(1-(near/c.w)**2)**3,way=c.y>line?1:-1 // so much of its pull reaches the line where the lips meet
    upward.set(0,1,0).applyQuaternion(stage.bone('Head').getWorldQuaternion(turnedBy))
    pull.copy(h.point).sub(touch.base(h,held))
    const apart=way*pull.dot(upward);if(apart>0)pull.addScaledVector(upward,way*(soft(apart,PARTED/share)-apart))
    const far=pull.length();if(far>1e-6)h.point.copy(held).addScaledVector(pull,soft(far,DRAWN/share)/far)
  })
  step.call(touch,dt)
}}
// A target inside the head moves across the surface as the head turns.
// Track the actual fitted tip, including the current facial expression.
let tipTriangle
function contact(where,spot){
  const tissue=stage.touch.tissue,S=stage.surface
  if(where==='nose'&&tissue){
    if(tipTriangle===undefined){
      // A ray to the exact shared edge or vertex can miss every
      // adjacent triangle after rounding. Aim at an interior point.
      let best=Infinity
      const {x,y,z}=tissue.center,R=S.position,I=S.index
      for(let i=0;i<I.length;i+=3){
        if(tissue.table.nose[I[i]]<128||tissue.table.lining[I[i]])continue
        const a=3*I[i],b=3*I[i+1],c=3*I[i+2]
        const d=(R[a]+R[b]+R[c]-3*x)**2+(R[a+1]+R[b+1]+R[c+1]-3*y)**2+(R[a+2]+R[b+2]+R[c+2]-3*z)**2
        if(d<best){best=d;tipTriangle=i/3}
      }
    }
    if(tipTriangle!==undefined){
      const {x,y,z}=S.place({tri:tipTriangle,b1:1/3,b2:1/3})
      return new T.Vector3(x,y,z)
    }
  }
  if(where==='arm'){
    // The free hand can cross the forearm during the demonstration.
    // Slide along the same bone to an exposed spot instead of touching
    // the fingers in the foreground or the body behind it.
    for(const k of [.4,.56,.27,.68,.78]){
      const point=onSkin(arm(k),h=>stage.skeleton.bones[S.skinIndex[4*S.index[3*h.tri]]].name.startsWith('LeftForeArm'))
      if(point)return point
    }
    return null
  }
  return onSkin(spot())
}
// The skin that the camera sees in the direction of a point.
const way=new T.Vector3()
function onSkin(point,accept=null){
  const o=stage.camera.position,d=way.copy(point).sub(o).normalize(),h=stage.surface.cast(o.x,o.y,o.z,d.x,d.y,d.z,20)
  return h&&(!accept||accept(h))?new T.Vector3(o.x+d.x*h.t,o.y+d.y*h.t,o.z+d.z*h.t):null
}

// ---- changes that cannot glide happen behind a moment of white
let veils=0
async function veil(change){
  if(photograph.shown&&photograph.split===1||!p.awake)return change()
  const mine=++veils
  canvas.classList.add('away')
  await wait(calm?.02:.3)
  try{await change()}finally{tint();await wait(.12);if(mine===veils)canvas.classList.remove('away')}
}
async function dressed(id){
  const c=p.part('clothing')
  if(!c||c.wears===id||!c.sets.some(s=>s.id===id))return
  const slow=setTimeout(()=>p.awake&&state('The outfit is on its way',.5),500)
  try{await c.wear(id)}catch(e){console.error('clothes',e)}
  clearTimeout(slow);if(p.awake)state('')
  paint()
}
// She sits down behind the photograph: its camera, its light.
function behind(shot){
  sitting.begin(shot)
  view.fit(photograph.framing,{seconds:0})
  stage.light.borrow(shot.lamp);if(shot===book[FIRST])borrowed=stage.light.now
  tint()
}

// ---- what lies behind the words, and their ink (paper.js)
let told='',since=0
const HEIGHTS=[.8,.4,0,-.4,-.8],SIDES=[[.95,.78,.6],[.97,.8,.63]],ROWS=[.85,.62,.39,.16,-.07,-.3,-.53,-.8],LOCKS=[[.02,.13],[-.10,.15],[-.22,.17]],over=new T.Vector3() // LOCKS: how far above her eyes, how far round, there is hair
function tint(){
  since=0
  const at=SIDES.flatMap((xs,i)=>HEIGHTS.map(y=>{
    const sum=[0,0,0];let n=0
    for(const x of xs)for(const dy of [-.13,.13]){const c=placeAt(T,stage,stage.aim((i?1:-1)*x,y+dy).ray.direction);if(c){n++;c.forEach((v,k)=>sum[k]+=v)}}
    return n?sum.map(v=>v/n):[1,1,1]
  })),now=inks(at),n=HEIGHTS.length,set=document.documentElement.style,half=a=>[a.slice(0,n),a.slice(n)]
  // How much of her is behind them.
  const locks=LOCKS.map(([up,r])=>[head(0,up,-.075),r]),loose=Math.min(.2,.045/view.now.high*2*innerHeight/innerWidth) // cloth stands off the skin by up to so much
  const skin=(x,y)=>{const {origin:o,direction:d}=stage.aim(x,y).ray;return locks.some(([c,r])=>over.copy(c).sub(o).cross(d).length()<r)||!!stage.surface.cast(o.x,o.y,o.z,d.x,d.y,d.z,20)}
  const hers=SIDES.map((xs,i)=>{
    let k=0
    for(const x of xs)for(const y of ROWS){const s=i?1:-1;if(skin(s*x,y)||skin(s*(x-loose),y))k++}
    return Math.min(1,k/4)
  }),short=half(now.short).map(a=>+a.some(Boolean))
  p.paper={...now,hers}
  const looks={ink:now.ink,'--paper-left':washed(half(now.papers)[0]),'--paper-right':washed(half(now.papers)[1]),'--shade-left':shaded(half(now.shades)[0],now.ink),'--shade-right':shaded(half(now.shades)[1],now.ink),
    '--cover-left':Math.max(hers[0],short[0]),'--cover-right':Math.max(hers[1],short[1]),'--ground':css(now.page),'--soft':`rgb(${css(now.soft)})`},key=JSON.stringify(looks)
  if(key===told)return
  told=key
  document.body.dataset.ink=now.ink
  for(const k in looks)if(k!=='ink')set.setProperty(k,looks[k])
}

// ---- her attention
// Whoever is spoken to looks up. She does so when a chapter opens, and goes on for some seconds; her own mind (presence/mind.js) sees to the rest.
p.meeting=0
let asks=0
function attend(){
  const m=p.part('presence')?.mind
  if(!m||play.clock>p.meeting||m.line||m.other||m.went||sitting.on||stage.motion?.prop||shots[p.shot]?.meets)return
  if(m.at.kind==='eyes'){m.until=Math.max(m.until,m.time+1);if(p.meeting-play.clock>2)m.blinks.next=Math.max(m.blinks.next,m.blinks.time+.9)}
  else if(play.clock>asks){asks=play.clock+.4;m.until=Math.min(m.until,m.time)}
}
// Goes on once she looks at the visitor with open eyes, or after so many seconds.
async function facing(longest){
  const m=p.part('presence')?.mind,end=performance.now()+1000*longest
  p.meet()
  while(m&&!sitting.on&&!shots[p.shot]?.meets&&performance.now()<end&&(m.at.kind!=='eyes'||m.time-m.at.since<.8||m.gaze.turning||m.blinks.time-m.blinks.last<.45))await wait(.03)
}
p.facing=facing;p.tint=tint

// ---- chapters and their choices
let now=null,chosen=null,turn=0,comparisonReady,movementReady
const optionsOf=c=>optionsFor(c,p)
p.offers=(id,option)=>{
  const c=list.find(c=>c.id===id)
  return !!c&&(!option||optionsOf(c).some(o=>o.id===option))
}
function address(id,choice){
  if(tour.on)return
  const url=new URL(location)
  url.searchParams.set('c',person.id)
  url.searchParams.set('open',id)
  url.searchParams.delete('compare')
  if(choice)url.searchParams.set('choice',choice)
  else url.searchParams.delete('choice')
  history.replaceState(null,'',url)
}
async function open(id,option){
  const c=list.find(c=>c.id===id),mine=++turn
  if(!c||!p.awake)return
  // Resolve only the requested chapter's local catalogue before looking
  // up a comparison deep link. The other chapters open independently.
  const films=id==='voice'?comparisonReady:id==='move'?movementReady:null
  if(films){
    await films
    if(mine!==turn)return
  }
  if(now!==c){
    if(now?.id==='move'&&p.part('motion')?.mine?.row.ball){
      p.reference?.watch(false)
      await veil(async()=>{
        if(mine!==turn)return
        p.part('motion')?.leaveProp()
        await wait(.35)
      })
      if(mine!==turn)return
    }
    const old=now
    if(!old&&photograph.shown){photograph.show(false);sitting.end()} // still at the opening
    now=c;chosen=null
    hand.stop();hint('')
    old?.close?.(p)
    p.part('expressions')?.hold(null)
    p.use(c.tool??null)
    draw()
    address(id)
    p.meet()
    const first=c.open?.(p)
    if(!option||!p.offers(id,option))option=first
  }
  if(option&&mine===turn)await choose(option)
}
function choose(id){
  const o=optionsOf(now).find(o=>o.id===id)
  if(!o)return
  chosen=id
  address(now.id,id)
  if(now.id==='pose'){
    const panel=el('portrait-pose'),img=panel.querySelector('img')
    img.alt=name+' · '+o.name
    img.src=animationRoot(person.id)+'/lab/expressions/'+encodeURIComponent(person.id)+'/pictures/'+encodeURIComponent(id)+'.jpg'
    panel.hidden=false
  }
  hand.stop();p.part('expressions')?.hold(null)
  const going=o.go(p)
  paint()
  return going
}
function draw(){
  const box=el('options'),nodes=[]
  el('say').textContent=read(now.say,p)
  el('portrait-pose').hidden=true
  box.classList.toggle('voice',now.id==='voice')
  box.classList.toggle('many',!!now.many)
  let shelf=null
  for(const o of optionsOf(now)){
    if(o.voices){
      const group=make('div',{className:'deliveries'})
      group.setAttribute('role','group');group.setAttribute('aria-label','Speaking voice')
      for(const d of o.voices){
        const b=make('button',{type:'button',onclick:()=>{takeOver();d.go(p);paint()}},d.name)
        b.option=d;group.append(b)
      }
      nodes.push(group);continue
    }
    if(o.title){nodes.push(make('h2',{textContent:o.title}));continue}
    if('min' in o){
      const input=make('input',{type:'range',min:o.min,max:o.max,step:(o.max-o.min)/200,oninput:()=>o.set(p,+input.value)});input.value=o.value(p)
      nodes.push(make('label',{},o.name,input));input.option=o
      continue
    }
    const b=make('button',{type:'button',onclick:()=>{takeOver();choose(o.id)}});b.option=o
    if(o.picture){b.append(make('img',{src:o.picture,alt:'',loading:'lazy'}));if(!shelf)nodes.push(shelf=make('div',{className:'pictures'}))}
    b.append(o.name)
    ;(shelf??nodes)[shelf?'append':'push'](b)
  }
  box.replaceChildren(...nodes)
  box.scrollLeft=0;box.scrollTop=0;el('chapter').scrollTop=0
  el('chapters').querySelectorAll('button').forEach((b,i)=>{b.setAttribute('aria-current',list[i]===now);if(list[i]===now&&narrow.matches)b.scrollIntoView({behavior:calm?'auto':'smooth',inline:'center',block:'nearest'})})
  paint()
}
// What is on right now, which may have changed by itself: a jump ends, a line is over.
function paint(){
  if(!now)return
  let said=''
  for(const b of el('options').querySelectorAll('button')){
    const o=b.option,on=o.on?!!o.on(p):o.id===chosen
    if(b.getAttribute('aria-pressed')!==String(on))b.setAttribute('aria-pressed',on)
    if(o.id===chosen)said=read(o.say,p)??''
  }
  const about=el('about'),key=`${now.id} ${chosen} ${p.clothes} ${said}`
  if(about.told!==key){
    about.told=key;about.textContent=said
    const more=said&&optionsOf(now).find(o=>o.id===chosen)?.more
    if(more)Promise.resolve(more()).then(n=>{if(about.told===key)about.append(n)})
  }
  el('chapter').classList.toggle('told',!!said)
}
setInterval(()=>{if(p.awake&&!document.hidden)paint()},300)

// ---- a minute by itself
const tour=p.tour=new Tour(p,()=>{el('tour').textContent=tour.on?'Stop':'Show me around';document.body.classList.toggle('touring',tour.on)})
const takeOver=()=>{tour.stop();hand.stop()}
el('tour').addEventListener('click',()=>tour.on?tour.stop():tour.play())
for(const k of ['pointerdown','keydown','wheel','touchstart'])addEventListener(k,e=>{
  if(k==='keydown'&&['Shift','Control','Alt','Meta','Tab'].includes(e.key))return
  if(!e.target.closest?.('#tour'))takeOver()
},{capture:true,passive:true})

// ---- sound begins with the first touch, because browsers want it so
let muted=false
for(const k of ['pointerup','keydown','touchend'])addEventListener(k,()=>stage.sound.start(),{capture:true,passive:true})
addEventListener('visibilitychange',()=>{const c=stage.sound.context;if(c)document.hidden?c.suspend():c.resume()})
el('sound').addEventListener('click',()=>{muted=!muted;stage.sound.volume(stage.sound.level,muted);el('sound').textContent=muted?'Sound off':'Sound on';el('sound').setAttribute('aria-pressed',muted)})

// ---- keys, while the picture has them
canvas.addEventListener('keydown',e=>{
  if(e.ctrlKey||e.metaKey||e.altKey||!p.awake)return
  if(e.key==='+'||e.key==='=')view.zoom(.8)
  else if(e.key==='-')view.zoom(1.25)
  else if(e.key==='0'||e.key==='Home')view.shot.through?null:view.fit(view.shot)
  else if(e.key.startsWith('Arrow')){view.loose();play.held.add(e.key);e.preventDefault()}
})
canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();document.body.classList.add('loading');photograph.set(1);photograph.lined(false);photograph.show(true);state('The graphics card let go of this page. Load it again to go on.',null,true)})

// ---- she comes
stage.play('Still')
stage.before(0,0);stage.settle()
if(FIRST){behind(book[FIRST]);sitting.hang=1}else p.shoot('face',0)
resize()
view.step(0)
stage.after(0,0)
stage.warm()
await renderer.compileAsync(stage.scene,stage.camera).catch(()=>{})
play.rig=view;play.stage=stage
await features.open(stage,await packages)
while([...features.list.values()].some(f=>f.state==='loading'||f.state==='waiting'))await wait(.2) // a slow part goes on by itself
{const url=new URL(location);url.searchParams.delete('wear');history.replaceState(null,'',url)}
try{checkAnimation(selected,stage)}catch(e){stop(e.message,e)}
p.release=selected?.release
p.reference=reference(el('chapter'),films(person.id)+(p.part('speech')?.folder??family(person.id))+'/',p)
play.inspect=()=>p.reference.inspecting
if(['localhost','127.0.0.1','[::1]'].includes(location.hostname)){
  offerPool(title,people,person,p)
  if(p.part('speech'))comparisonReady=p.reference.load()
  if(p.part('motion'))movementReady=p.reference.loadMovements(films(person.id)+person.id+'/motion/')
}
p.air=stage.wind.level
if(p.part('presence')?.mind?.own)p.part('presence').mind.own.meet=1.4 // the studies' control 'Eye contact': somebody has come to see her
const scalp=p.part('hair')?.data?.scalp,strands_=p.part('hair')?.long?.own?.note.grown??scalp?.strands
p.facts.hair=scalp?`Some ${Math.round(strands_/1000)},000 hairs, each as thin as a real one. ${p.part('hair').guides.count} of them react to their own weight, the wind and the shoulders, and lead the others.`:''
layers.ready()
p.clothes=p.part('clothing')?.wears??null
p.hasPartner=await otherVoice
list=readyChapters(list,p)
navigation()
if(FIRST)behind(book[FIRST])
if(tier!=='phone')await stage.sharpen()
state(loading,1)
await wait(1.8) // shaders of the last parts, cloth and hair at rest
await facing(1.5)
p.awake=true
cost.hold=false;cost.gap=16.7
document.body.classList.remove('loading')
state('');progress()
el('chapters').querySelectorAll('button').forEach(b=>{b.disabled=false});el('tour').disabled=false
// The line passes over her photograph, and behind it she is there.
let opened
window.showcase={T,stage,view,play,features,cost,photograph,sitting,layers,tour,hand,page:p,list,open,ready:new Promise(r=>{opened=r}),errors:features.said}
const begin=list.some(c=>c.id===params.get('open'))?params.get('open'):'close'
if(FIRST&&!tour.on&&!now&&!params.has('open')&&!calm){
  photograph.lined(true)
  photograph.slide(.5,1.5)
  caption('Reference on the left. Live model on the right.',3.4)
  await wait(3.2)
}
if(FIRST&&!tour.on&&!now&&!params.has('open')&&!calm){
  photograph.slide(0,1.4)
  await wait(1.45)
}
if(!p.sits){photograph.show(false);sitting.end()}
if(!tour.on&&!now){
  const wanted=params.get('open')
  open(begin,params.get('choice')).then(()=>{
    if(begin==='move'&&now?.id===begin&&params.get('compare')==='1'&&params.get('choice')!=='reference'){
      p.reference.watch(true);paint()
    }
    if(wanted&&wanted!==begin)hint('This build does not include that chapter yet.')
    else if(begin==='close')hint(`Drag to turn the view, ${touchy?'pinch':'scroll'} to zoom.`,7)
  })
}
opened()
