// Movement taken from films (thrum_pipeline/sculpt/joint/mocap), and what everybody else needs to know about it. Contract: workspace/studies/MOTION.md.
//
// Clips are in /lab/motion/<character>/: clips.json says what is there, <name>.bin holds the turns of every bone, 60 a second. They run on the stage's own
// mixer, so whatever adds to a pose afterwards works as before. A filmed clip takes the place of a simple one of the same name.
//
// Between two clips nothing is mixed: the new one plays at once, and what the body still has of the old one, place and swing, dies away on top of it.
// Somebody who is told to walk starts from standing first, and stops before doing anything else.

import {Leftover,Sampler,Soles,releaseStance} from './motion/blend.js'
import {followsProp,openingStep,placeTake,replants,seatOnFloor} from './motion/course.js'
import {standingFrame} from './presence/stance.js'
import {Hands} from './motion/hands.js'
import {Ball} from './motion/ball.js'
import {Stool} from './motion/stool.js'
import {Tread} from './motion/tread.js'
import {strideAt,exitAt} from './motion/stride.js'

import {animationRoot} from './animation.js'
const from=new URLSearchParams(location.search).get('moves')??'' // `&moves=_try`: clips that are not published yet, from /lab/motion/_try/
const DEFAULT='/lab/motion/'+(/^\w+$/.test(from)?from+'/':''),FADE=.35
const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),ease=(a,b,x)=>{const t=clamp((x-a)/(b-a));return t*t*(3-2*t)}
const json=url=>fetch(url,{cache:'no-cache'}).then(r=>r.ok&&!/text\/html/.test(r.headers.get('content-type')??'')?r.json():null).catch(()=>null)

// How far others may join in, by kind of clip: legs, trunk, head, arms, hands. `rest` 1 hands the whole body over.
const ROOM={
  Idle:{kind:'still',rest:1,free:[1,1,1,1,1]},Stand:{kind:'still',rest:0,free:[0,.4,1,0,.2]},Still:{kind:'still',rest:0,free:[0,0,0,0,0]},Listen:{kind:'still',rest:0,free:[0,.6,1,0,.3]},Sit:{kind:'still',rest:0,free:[0,.6,1,0,.3]},Talk:{kind:'act',rest:0,free:[0,.2,.5,0,0]},
  cycle:{kind:'cycle',rest:0,free:[0,.2,.15,0,.3]},act:{kind:'act',rest:0,free:[0,.2,.25,0,0]},spoken:{kind:'act',rest:0,free:[0,0,0,0,0]}
}
const EFFORT=[[0,0],[.6,.12],[1.3,.25],[2.6,.6],[4,1]] // metres a second, breath
const GAITS=['Walk','Jog','Run']

function build(T,row,s){
  const loop=row.loop,n=row.samples,keys=n+(loop?1:0),times=Float32Array.from({length:keys},(_,i)=>i/row.fps),tracks=[],root=new Float32Array(3*keys)
  for(let i=0;i<keys;i++)for(let k=0;k<3;k++)root[3*i+k]=s.place[3*(i%n)+k]
  tracks.push(new T.VectorKeyframeTrack('Hips.position',times,root))
  row.bones.forEach((name,b)=>{
    const v=new Float32Array(4*keys)
    for(let i=0;i<keys;i++){
      const o=4*((i%n)*s.m+b);let d=1
      if(i){d=0;for(let k=0;k<4;k++)d+=v[4*(i-1)+k]*s.turn[o+k]}
      for(let k=0;k<4;k++)v[4*i+k]=(d<0?-1:1)*s.turn[o+k]
    }
    tracks.push(new T.QuaternionKeyframeTrack(name+'.quaternion',times,v))
  })
  return new T.AnimationClip(row.name,times[keys-1],tracks)
}

// The face out of the same film, as numbers that mean the same on every character (face_reader.py).
async function acting(f,home){
  const r=await fetch(home+f.file,{cache:'no-cache'}).catch(()=>null)
  return r?.ok?{...f,data:new Int16Array(await r.arrayBuffer()),own:null}:null
}
// In a distant film the corners and opening can still time a smile. Use the
// actor's own photographed shapes. A full face reading takes precedence.
export function sampleSmile(track,t){
  const {values,clock}=track
  let at=track.from+t*track.rate
  if(clock?.length>1){
    const x=clamp(60*t,0,clock.length-1),i=Math.min(clock.length-2,Math.floor(x))
    at=clock[i]+(clock[i+1]-clock[i])*(x-i)
  }
  at=clamp(at,0,values.length-1)
  const i=Math.floor(at),a=values[i],b=values[Math.min(i+1,values.length-1)]
  return [a[0]+(b[0]-a[0])*(at-i),a[1]+(b[1]-a[1])*(at-i)]
}
// It goes along with the body for as long as nobody speaks aloud: a voice has the mouth to itself.
class Acting{
  constructor(stage){this.stage=stage;this.level=0;this.last=null;this.layer=stage.layer('motion');this.all=null}
  step(dt,clip,t){
    const {stage}=this,ex=stage.others.expressions,f=clip?.face
    const smile=clip?.row.smile
    if(smile||this.layer.Smile||this.layer.SmileTeeth){
      const [closed,open]=smile&&ex&&!f&&!stage.others.speech?.now?.talking?sampleSmile(smile,t):[0,0]
      const w=1-Math.exp(-dt/.09)
      for(const [key,value] of [['Smile',closed],['SmileTeeth',open]]){
        const old=this.layer[key]??0
        this.layer[key]=value===0&&old<.001?0:old+w*(value-old)
      }
    }
    if(!ex?.raw||!f&&!this.level){this.layer.Talk=0;return}
    if(f&&this.last!==f){this.last=f;if(f.own?.by!==ex){f.own={by:ex,list:[]};const x=new Float32Array(f.numbers);for(let i=0;i<f.samples;i++){for(let k=0;k<f.numbers;k++)x[k]=f.data[i*f.numbers+k]*f.scale;f.own.list.push(Float32Array.from(ex.pick(x)))}}}
    const on=f&&!stage.others.speech?.now?.talking?1:0
    this.level+=(on-this.level)*(1-Math.exp(-dt/.09));if(!on&&this.level<.004)this.level=0
    const out=ex.raw('motion'),{own,from,rate,samples}=this.last
    if(f)this.at=clamp(from+t*rate,0,samples-1.001)
    const i=Math.floor(this.at),u=this.at-i,a=own.list[i],b=own.list[i+1]
    for(let k=0;k<out.length;k++)out[k]=this.level*(a[k]*(1-u)+b[k]*u)
    this.layer.Talk=this.level
  }
  end(){this.stage.others.expressions?.raw?.('motion').fill(0);this.stage.unlayer?.('motion')}
}

// The ground runs under somebody who walks. She stays where she is, so camera, light, cloth and hair need not follow her; what one sees is a camera that travels
// beside her at her own speed. The lines are the stage's own (floor.js, `&grid=1`): they show themselves while she is on her way, and go when she has stood for a while.
class Ground{
  constructor(ground){Object.assign(this,{of:ground,way:[0,0],show:0,rest:9});this.given=this.set=ground?.grid??0}
  // drift: how fast the ground goes past, metres a second to her left and forward
  step(dt,drift){
    for(const i of [0,1])this.way[i]-=drift[i]*dt
    const g=this.of;if(!g)return
    g.run?.set(this.way[0]%1000,this.way[1]%1000)
    if(g.grid!==this.set)this.given=g.grid // somebody else has switched the lines
    const goes=Math.hypot(...drift)>.05
    this.rest=goes?0:this.rest+dt
    this.show+=((this.rest<1.5?.6:0)-this.show)*(1-Math.exp(-dt/(goes?.25:.8)));if(this.show<.004)this.show=0
    this.set=g.grid=Math.max(this.given,this.show)
  }
  end(){if(this.of)this.of.grid=this.given}
}

const PRESS=.0012 // metres a bare sole gives way under somebody who stands

export async function attach(stage){
  const root=animationRoot(stage.id),HOME=root?root+'/lab/motion/':DEFAULT
  const {T,mixer}=stage,rows=await json(`${HOME}${stage.id}/clips.json`)??[]
  // Incidental gestures are picked by index. Preserve catalogue order
  // even when a cached file arrives before the first item.
  const own=new Map(await Promise.all(rows.map(async row=>{
    const r=await fetch(`${HOME}${stage.id}/${row.file}?${row.bytes}`,{cache:'no-cache'})
    if(!r.ok)throw new Error(`the movement “${row.name}” is missing`)
    const sampler=new Sampler(row,await r.arrayBuffer()),clip=build(T,row,sampler),action=mixer.clipAction(clip)
    if(!row.loop){action.setLoop(T.LoopOnce);action.clampWhenFinished=true}
    return [row.name,{row,clip,action,sampler,replants:replants(row),long:clip.duration,face:row.face?await acting(row.face,`${HOME}${stage.id}/`):null}]
  })))
  const theirs=stage.play,given=stage.clips,floor=new Ground(stage.ground),left=new Leftover(T,stage.skeleton.bones),soles=new Soles(T,stage.skeleton,new Tread(T,stage.skeleton,stage.surface)),hands=new Hands(T,stage.skeleton),hidden=new Set(rows.filter(r=>r.hidden).map(r=>r.name))
  stage.clips=[...new Set([...rows.map(r=>r.name).filter(n=>!hidden.has(n)),...given])]

  // ---- which clip follows which
  let mine=null,goal=stage.clip,queue=[],waited=0,was=null,begun=false,gone=false
  // Once an object is in hand it must stay there until the recorded
  // grasp has been undone. The last requested action wins during a return.
  let returning=false,course=null
  const go=(name,at=0,stay=false)=>{ // now
    returning=false
    const next=own.get(name)
    if(!next){
      if(mine){left.drop();mine.action.fadeOut(FADE);mine=null}
      course=null
      theirs(name)
      return
    }
    // A step that changes the base of support also changes where the
    // next take begins. Keep that floor through gestures and gait changes.
    if(mine?.replants&&stage.motion.support)course=standingFrame(T,stage.motion.support.feet)
    placeTake(T,next,course)
    const alone=!mine
    if(alone)theirs('') // the stage's own clip fades out by itself
    else if(mine!==next)mine.action.stop()
    left.catch(next.sampler,at,next.row,mixer.time,dt=>soles.begin(left,next.sampler,at,stay,dt,name==='Idle'&&!!stage.others.presence))
    const prepare=left.started&&!!openingStep(next.row,at)
    next.action.reset().setEffectiveWeight(1).setEffectiveTimeScale(prepare?0:1)
    next.action.time=at;next.action.play()
    mine=next
  }
  const moving=c=>!!c&&c.row.loop&&c.row.speed>0
  const landing=(c,t)=>strideAt(c,t).phase
  const atPhase=(c,p)=>{const l=c.row.landings??[0],b=l.length>1?l[1]:l[0]+c.long;return (l[0]+p*(b-l[0]))%c.long}
  // Between walking, standing and sitting lie clips of their own: out of what she does now, then into what is asked for.
  // From one gait into another: the clip that lies between them, when the right foot comes round, and then on; without one at once, in step.
  function road(a,b,now){
    const c=own.get(a+'To'+b)
    return c?[{name:c.row.name,phase:c.row.enter??0},{name:b,at:c.row.leave??0}]:[{name:b,at:now?atPhase(own.get(b),landing(now,now.action.time)):0}]
  }
  function decide(landed=false){
    const want=own.get(goal),now=mine
    queue=[];waited=0;was=null
    // Let an incidental step land before cutting to an action that
    // starts from two planted feet. A new request replaces the last.
    if(!landed&&now&&(now===doing||now.replants)&&want&&now.row.contacts?.length&&stage.motion.plant.includes(0)){
      queue=[{land:true,name:goal}]
      return
    }
    if(now?.row.ball&&now.action.time>=now.row.ball.reach){
      returning=true
      now.action.paused=false
      now.action.setEffectiveTimeScale(-1).play()
      return
    }
    // A requested clip can coincide with a background gesture. Promote
    // it so the explicit performance is visible and runs until its end.
    if(now&&now===want&&now===doing&&goal!=='Idle')doing=null
    if(now&&now===want&&now.row.loop)return
    if(!goal||goal==='Still'){go(goal);return}
    if(now?.row.hidden&&own.has(now.row.then)&&(now.row.then===goal||moving(own.get(now.row.then)))){queue=[{name:now.row.then,at:now.row.leave??0,ask:now.row.then!==goal}];return} // she is on her way: there first
    if(moving(now)&&moving(want)){queue=road(now.row.name,goal,now);if(queue[0].phase==null){const n=queue.shift();go(n.name,n.at)}return}
    const way=[],half=now?.row.hidden?own.get(now.row.then)?.row.outof:null // halfway down to a chair she sits down first
    if(moving(now)){
      const stop=own.get('Stop'+now.row.name)??own.get('Stop')
      // Whoever jogs or runs falls into a walk first, unless there is a stop of its own for that.
      if(stop&&now.row.name!=='Walk'&&stop.row.name==='Stop'&&own.has('Walk'))way.push(...road(now.row.name,'Walk',now))
      if(stop)way.push({name:stop.row.name,phase:stop.row.enter??0})
    }else if(own.has(now?.row.outof??half))way.push({name:now.row.outof??half})
    const last={name:goal}
    if(moving(want)){
      const start=own.get('Start'+goal)??own.get('Start')
      if(start&&begun){
        way.push({name:start.row.name})
        if(goal!=='Walk'&&start.row.name==='Start'&&own.has('Walk')){ // a step or two of walking, then faster
          way.push({name:'Walk',at:start.row.leave??0});const on=road('Walk',goal);if(on.length>1){way.push(on[0]);last.at=on[1].at}else last.phase=0
        }else last.at=start.row.leave??0
      }
    }else if(own.has(want?.row.into)&&begun)way.push({name:want.row.into})
    queue=[...way,last]
    if(queue[0].phase==null&&!half){const n=queue.shift();go(n.name,n.at??0)}
  }
  const mineToo=stage.play=n=>{
    if(gone){theirs(n);return}
    if(own.get(n)?.row.seat)chair.leaves=false // it is needed again
    const same=n===goal&&(own.get(n)?.row.loop??true)&&!queue.length&&(mine?mine===own.get(n)||n==='Idle'&&mine===doing:true)
    goal=n
    if(!same||!own.has(n))decide()
    stage.clip=own.has(n)||given.includes(n)?n:'Still'
  }
  // A line that was filmed whole, body and all, to its own recording: as long as the voice speaks it, she does what she did in that film, on the clock of the
  // sound. Only somebody who stands there does; who walks or sits goes on with that. Afterwards she goes back to what she was doing.
  let said=null,heard=0
  function listen(){
    const talk=stage.others.speech?.now,take=talk?.take??null,acts=()=>mine?.row.line===(take??said)?.id
    if(take!==said){
      const name=take&&[...own.values()].find(c=>c.row.line===take.id&&c.row.voice===take.voice)?.row.name,stands=mine&&(mine.row.loop&&!mine.row.speed&&!mine.row.seat||mine===doing)&&!queue.length
      if(name&&(stands||mine?.row.line)){queue=[{name:goal}];go(name,clamp(talk.time+own.get(name).row.before,0,1))}
      else if(said&&acts()&&heard<said.seconds-.4){queue=[];go(goal)} // somebody cut her short
      said=take
    }
    if(take&&acts()){heard=talk.time;mine.action.time=clamp(heard+mine.row.before,0,mine.long-.02)}
  }
  // Nobody who waits stands still. Every few seconds she does something that she did in her films (`ease` in clips.json): shifts her weight, turns a foot, rubs
  // an arm. In between presence.js has her. Not while she speaks or listens, and never the same twice in a row where there is a choice.
  const small=[...own.values()].filter(c=>c.row.ease),seed=+(new URLSearchParams(location.search).get('seed')??0);let dice=seed?seed*7919%2147483647:0,pause=1.6,last=null,doing=null
  const chance=()=>seed?(dice=dice*48271%2147483647)/2147483647:Math.random()
  function wait(dt){
    if(goal!=='Idle'||!small.length||!mine||queue.length)return
    const o=stage.others,busy=o.speech?.now?.talking||o.speech?.now?.take||o.speech?.now?.shoulder?.[0]>0||(o.presence?.now.listening??0)>.3
    if(doing){
      if(mine!==doing)doing=null
      // An incidental take can already be in progress when speech
      // starts. Yield to the speaker on the first planted pair. This
      // path is only for a background action, never an explicit one.
      else if(busy&&(!mine.row.contacts?.length||stage.motion.plant.every(Boolean))){
        doing=null
        pause=1.5
        go('Idle',0,true)
      }
      else if(mine.row.loop&&mine.action.time+dt>=mine.long-.02){doing=null;go('Idle',0,true)}
      return
    }
    if(busy){pause=Math.max(pause,1.5);return}
    if(mine.row.name!=='Idle'||(pause-=dt)>0)return
    const list=small.length>1?small.filter(c=>c!==last):small
    last=doing=list[Math.floor(chance()*list.length)];pause=3+6*chance();go(doing.row.name,0,true)
  }
  // Nobody who has just come to a stand stands like a post: the weight goes over to one leg, the arms swing out. She did that when she stood for her film, from `settle` on.
  const settles=[...own.values()].find(c=>c.row.settle!=null),arrives=c=>!!settles&&!c.row.loop&&!!(c.row.pace||c.row.seat)
  const done=e=>{
    if(!mine||e.action!==mine.action)return
    if(mine.row.ball){
      // The recording includes a hold. Lower it along the same path,
      // then hand over to the next action with both hands free.
      if(e.direction>0){goal='Idle';decide();return}
      returning=false
      stage.clip=goal
      decide()
      return
    }
    // The incidental take can end before the next simulation tick
    // observes the landing. Keep the requested action in that case.
    if(queue[0]?.land){doing=null;decide(true);return}
    const next=queue.shift()
    if(doing===mine){doing=null;go('Idle',0,true)}
    else if(next?.name==='Idle'&&goal==='Idle'&&arrives(mine)){doing=last=settles;pause=3+6*chance();go(settles.row.name,settles.row.settle,true)}
    else if(next){go(next.name,next.at??0);if(next.ask)decide()}
    else{goal=mine.row.then??'Idle';decide(true);stage.clip=goal}
  }
  mixer.addEventListener('finished',done)

  // ---- what the others read
  const now=stage.motion={clip:stage.clip,kind:'still',rest:1,free:{legs:1,trunk:1,head:1,arms:[1,1],hands:[1,1]},plant:[1,1],speed:0,ground:[0,0],path:floor.way,effort:0,phase:0}
  // Who owns the body changes hands in one stroke without a jolt at either end. presence.js bends `rest` once more (3x²-2x³) before it uses it, which is undone here.
  let hold=0,firm=0
  const hand={from:1,to:1,t:1,T:.6,w:1},unbend=w=>.5-Math.sin(Math.asin(clamp(1-2*w,-1,1))/3)
  function passes(want,dt){
    if(want!==hand.to){hand.from=hand.w;hand.to=want;hand.t=0;hand.T=want>hand.from?.75:.6}
    const u=hand.t=Math.min(1,hand.t+dt/hand.T);hand.w=hand.from+(hand.to-hand.from)*u*u*u*(10+u*(6*u-15))
    return unbend(hand.w)
  }
  const part=(list,side,t,loop,long)=>{for(const c of list)if(c.part.startsWith(side)&&(t>=c.start&&t<c.end||loop&&c.end>=long-.02&&t<c.end-long))return 1;return 0}
  const stays=(list,side,t,loop,long)=>{const c=list.filter(c=>c.part.startsWith(side)&&t>=c.start&&t<c.end);if(!c.length)return 0;const end=Math.max(...c.map(c=>c.end));return end<long-.02||!loop?end-t:c.some(c=>c.start<.02)?Infinity:end-t+Math.max(0,...list.filter(c=>c.part.startsWith(side)&&c.start<.02).map(c=>c.end))} // seconds until that foot is lifted
  function tell(dt){
    const c=mine,row=c?.row,name=row?.name??stage.clip,room=row?.ball?ROOM.spoken:ROOM[name]??ROOM[row?.line?'spoken':row?(moving(c)||row.pace?'cycle':'act'):name==='Walk'?'cycle':'act'],long=c?.long??1,t=c?c.action.time:0
    now.heading=course?2*Math.atan2(course.spin.y,course.spin.w):0
    now.clip=c&&c===doing?'Idle':name;now.kind=row&&!row.loop?'act':room.kind;now.phase=c?clamp(t/long):0
    const drift=row?.pace?c.sampler.drift(t,[0,0]):row?.ground??[0,-(row?.speed??0)],soon=row?.pace?1:1-Math.exp(-dt/.12)
    for(const i of [0,1])now.ground[i]+=(drift[i]-now.ground[i])*soon
    now.speed=Math.hypot(...now.ground)
    // Taking over and handing back both take a moment, so nobody has to jump.
    const ends=row&&!row.ball&&(!row.loop||c===doing)&&(queue[0]?queue[0].name==='Idle'&&!arrives(c):(row.then??'Idle')==='Idle'),want=(ends&&releaseStance(row,long-t))||(returning&&t<.45&&goal==='Idle')?1:room.rest,k=1-Math.exp(-dt/.1)
    now.rest=passes(want,dt)
    const f=now.free,[legs,trunk,head,arms,hands]=room.free
    f.legs+=(legs-f.legs)*k;f.trunk+=(trunk-f.trunk)*k;f.head+=(head-f.head)*k
    const steps=soles.shift?.t>0?soles.legs.indexOf(soles.shift.L):-1 // a small step in place, which the clip knows nothing of
    for(const i of [0,1]){f.arms[i]+=(arms-f.arms[i])*k;f.hands[i]+=(hands-f.hands[i])*k;now.plant[i]=i===steps?0:row?part(row.contacts,i?'Right':'Left',t,row.loop,long):1}
    // Breath follows effort over many seconds, up faster than down.
    let e=0
    for(let i=1;i<EFFORT.length;i++){const [a,x]=EFFORT[i-1],[b,y]=EFFORT[i];if(now.speed>=a)e=x+(y-x)*clamp((now.speed-a)/(b-a))}
    now.effort+=(e-now.effort)*(1-Math.exp(-dt/(e>now.effort?9:22)))
  }
  function step(dt){
    begun=true
    // Stopping waits for the right foot, which is never more than two steps away.
    if(queue[0]?.land){
      waited+=dt
      if(now.plant.every(Boolean)||(!mine?.replants&&waited>.6))decide(true)
    }
    const next=queue[0]
    if(next?.phase!=null&&moving(mine)&&dt>0){
      const {chosen,phase,late,seconds,span}=exitAt(mine,mine.action.time,next,own)
      waited+=dt
      if(was!=null&&late<was||waited>1.5*span){
        queue.shift();was=null;waited=0
        go(chosen.row.name,moving(chosen)?atPhase(chosen,phase):late<.3?seconds:0)
      }
      else was=late
    }
    listen();wait(dt);tell(dt)
    face.step(dt,mine,mine?.action.time??0)
    ball.step(dt,mine)
    now.prop=mine?.row.ball?ball.mesh.position:null
    now.followsProp=followsProp(mine?.row,mine?.action.time,returning)
    now.seat=seatOnFloor(mine?.row.seat??own.get(queue.at(-1)?.name)?.row.seat??null,course);chair.step(dt,now.seat,floor.way)
    left.step(dt,on=>{
      if(on)return soles.coast(dt/left.dt)
      const p=stage.others.presence?.now,t=mine?.action.time
      // The feet she stood on stay where they are when a clip begins; when she stands by herself again, presence.js has them, and takes them over where they are.
      hold=hand.to<hand.from?1:Math.max(hold-dt/.25,1-now.rest)
      firm=hand.t<1?1:Math.max(firm-dt/.25,hold) // while the body goes from one owner to the other, no foot that stands may feel it
      // A procedural stance already points the knee along the adopted foot.
      // Only the recorded part of the pose still needs its knee to follow
      // the heading change made by the contact solver.
      const standing=p?.standing??0,recorded=1-standing*standing*(3-2*standing)
      if(mine)soles.step(dt,mine.sampler,t,now.plant,hold,['Left','Right'].map(s=>stays(mine.row.contacts,s,t,mine.row.loop,mine.long)),firm,left.gone*recorded)
      return soles.ground(dt,p?.standing??0,p?.plant??[.5,.5],PRESS,mine?.sampler,t,now.plant,left.t<left.long)
    },mixer.time)
    // The blend knows how long the weight transfer takes only after
    // acquiring the old feet. Until then keep the starting clock set in go().
    if(mine&&!mine.row.line&&!left.pending)
      mine.action.timeScale=returning?-1:left.wait>0?ease(left.wait-.12,left.wait+.12,left.t):1
    if(dt>0)now.support=soles.note()
    hands.step(dt,mine?worn():null,1-now.rest)
    // A thumb can cross the index midway through the inertial blend
    // even if both endpoints were clear. Include the tail into Idle.
    if(left.pending||left.t<left.long||(now.rest>0&&now.rest<1)){
      stage.others.presence?.body?.settleFingers?.()
    }
    if(now.prop)ball.carry(hands)
    floor.step(dt,now.ground)
    // The sole is soft: with a floor to press on, the flesh flattens instead of sinking in.
    const soft=stage.others.softbody
    if(soft!==flesh){flesh=soft;if(rows.length)soft?.set?.({knobs:{floor:0}})}
  }
  // The clothes as they were drawn last, for hands that lie on them.
  const cloth={at:null,faces:null,parts:[]}
  function worn(){
    const w=stage.others.clothing,skins=w?.dresser?.solver
    if(!skins?.faces||!w.head?.garments||!w.on?.some(Boolean)||w.uniforms?.laid?.value)return null
    cloth.at=skins.at;cloth.faces=skins.faces;cloth.parts=w.head.garments.filter((g,k)=>w.on[k]).map(g=>g.points)
    return cloth
  }
  let flesh=null
  const face=new Acting(stage),ball=new Ball(T,stage.scene,stage.skeleton),chair=new Stool(T,stage.scene),stands=new URLSearchParams(location.search).get('seat')==='1'?[...own.values()].find(c=>c.row.seat)?.row.seat:null
  if(stands)chair.step(0,stands,floor.way,true) // it has stood there all along
  if(own.has(stage.clip)){const n=stage.clip;go(n);stage.clip=n} // the stage's own clip stops, and with it goes the name
  return {
    step,clips:own,now,left,soles,hands,go,get mine(){return mine},get queue(){return queue},
    // A cut to another scene has no prop. Movement changes within the
    // same scene still finish putting it down first.
    leaveProp(){
      if(!mine?.row.ball)return
      queue=[];waited=0;was=null
      stage.clip=goal='Idle'
      go(goal,0,true)
      now.prop=null;now.followsProp=false
      if(ball.mesh)ball.fade(1,false)
    },
    controls:rows.length?[]:undefined,
    // Puts away what she sat on. If she still sits there, or is about to, she gets up first.
    clear(){if(own.get(goal)?.row.seat)stage.play('Idle');chair.clear()},
    dispose(){
      mixer.removeEventListener('finished',done)
      flesh?.set?.({knobs:{floor:-1000}});face.end();ball.end();floor.end()
      const n=goal
      gone=true
      for(const {action,clip} of own.values()){action.stop();mixer.uncacheClip(clip)}
      if(stage.play===mineToo)stage.play=theirs // the soft body may have put its own over mine
      stage.clips=given;delete stage.motion
      chair.end()
      stage.play(given.includes(n)?n:'Idle')
    }
  }
}
