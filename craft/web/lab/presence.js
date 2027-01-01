// Somebody is home. She looks at you and away again, breathes, stands on one leg and then on the other, finds something for her hands, and moves with what she
// says and with what she hears. From the skeleton, the skin and the expressions of any character; nothing is recorded, nothing comes round again.
//
// presence/mind.js decides what she looks at and what a line asks for · gaze.js shares the way out between eyes, head and chest · stance.js weight and balance ·
// arms.js arms and hands · breath.js · talk.js what goes with words · body.js puts it on the bones. Who moves which bones when: workspace/studies/MOTION.md,
// who writes what on the face: FACE.md. Where the numbers come from: workspace/studies/speech/PLAN.md.

import {Body} from './presence/body.js'
import {Breath,Effort,swell} from './presence/breath.js'
import {Blinks,Gaze,directionTo} from './presence/gaze.js'
import {Mind} from './presence/mind.js'
import {habits} from './presence/motion.js'
import {Reel} from './presence/film.js'
import {SAID} from './presence/arms.js'
import {releaseIdleArms,shoulders} from './presence/shoulders.js'
import {Other} from './presence/other.js'

const DEG=180/Math.PI,clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),ease=x=>{x=clamp(x);return x*x*(3-2*x)}
const HANDS={'As it comes':null,'Hanging':'hang','One holding the other':'together','On the hip':'hip','Holding the arm':'elbow','Behind the back':'behind'}

export async function attach(stage){
  const {T,skeleton,surface,camera,look}=stage,{bones}=skeleton,M=new T.Matrix4(),me=stage.id.replace(/-v\d+$/,''),V=()=>new T.Vector3()
  const pivots=skeleton.boneInverses.map(m=>{const p=V().setFromMatrixPosition(M.copy(m).invert());return [p.x,p.y,p.z]})
  // Everybody has habits of their own and keeps them: the better hand, the leg they like to stand on, their pace. ?seed=3 makes chance the same every time, for tests.
  const seed=new URLSearchParams(location.search).get('seed'),random=seed?habits('run '+seed):Math.random,habit=habits(me),stance=stage.about?.stance??{}
  const body=new Body(T,{bones,pivots,surface},random,habit,{feet:stance.feet_out,room:stance.arms_out}),{arms}=body
  const layer=stage.layer('presence'),gaze=new Gaze(random),breath=new Breath(random,habit),work=new Effort(),other=new Other(stage,me)
  const breadth=body.rig.at.LeftArm.distanceTo(body.rig.at.RightArm),tracked={}
  let blinked=null // the last blink on her face that this file knows of
  const blinks=new Blinks(random,full=>{const l=stage.others.expressions?.life;if(l?.blink){l.told=true;l.blink(stage.time,full,l.bearing?.slow);l.told=false}else stage.blink();blinked=l?.lastBlink??null})
  const mind=new Mind({gaze,blinks,breath,stance:body.stance,arms},random,habit)
  mind.swallow=()=>stage.others.expressions?.life?.gulp?.()
  // What a listener feels: played by the expression study, unless the visitor has picked a feeling. Nothing: back to what was there.
  const stir=mix=>{const e=stage.others.expressions;if(e.chosen&&e.chosen!=='Calm')return;e.feel(mix??e.mood)}
  const now={talking:0,listening:0,thinking:0,breath:0,effort:0,gaze:'eyes',plant:[.5,.5],standing:0},stats={ms:0}
  let own=0,standing=false,level=0,hands=null,talk=0
  const cloth={at:null,faces:null,parts:[]}

  // ---- gestures out of a film: every clip of this person whose name begins with Talk, as soon as the motion study has one
  let reel=null,filmed=true,had
  function films(){
    had=stage.others.motion;reel=null
    const talk=had?.clips instanceof Map?[...had.clips.values()].filter(c=>/^Talk/.test(c.row.name)):[]
    if(talk.length)try{reel=new Reel(body.rig,talk,SAID)}catch(e){console.warn('No gestures out of the film:',e)}
    mind.film=filmed&&reel?.cuts.length?reel:null
  }

  // ---- breath under the skin: the soft body moves its own points by this much, so clothes and light follow
  let flesh=null
  function puff(){
    const s=stage.others.softbody
    if(!s?.swell||!s.bends){flesh=null;return}
    if(flesh?.of!==s){
      const {rest}=s.bones,on=[],unit=[],o=[0,0,0]
      s.bends.forEach((p,r)=>{const x=rest[4*p],y=rest[4*p+1],z=rest[4*p+2],h=body.marks.height(y);if(h>0&&h<1.2&&swell(x,h,z,body.marks.profile(h),o,0,body.stance.size)>4e-5){on.push(r);unit.push(...o)}})
      flesh={of:s,on:Uint32Array.from(on),unit:Float32Array.from(unit)}
    }
    const {on,unit}=flesh,{swell:to}=s
    for(let i=0;i<on.length;i++){const r=4*on[i],u=3*i;to[r]=unit[u]*level;to[r+1]=unit[u+1]*level;to[r+2]=unit[u+2]*level}
  }

  const right=V(),upward=V(),a=V(),zero=V(),seen=V()
  // Where the visitor's eyes are. While her face is in the picture, that is the camera. A picture of her hands or feet has no eyes behind it down there: then
  // the visitor stands a step further back, eye to eye with her.
  let handling=null
  let partner=null // whom she talks to, when that is not whoever looks through the camera
  function visitor(){
    if(partner){seen.copy(partner);right.copy(seen).sub(body.eyeAt).setY(0).normalize();right.set(right.z,0,-right.x);upward.set(0,1,0);return}
    right.setFromMatrixColumn(camera.matrixWorld,0);upward.setFromMatrixColumn(camera.matrixWorld,1)
    seen.copy(camera.position);a.copy(body.eyeAt).project(camera)
    if(a.z<1&&Math.abs(a.x)<1.08&&Math.abs(a.y)<1.08)return
    seen.sub(body.eyeAt).setY(0);const d=seen.length();if(d<.05)seen.set(0,0,1.6);else seen.multiplyScalar(Math.max(1.6,d)/d)
    seen.add(body.eyeAt);seen.y-=.03
  }
  // How close the picture is: 1 when her face fills it, 0 from the waist up. Then she stays on her mark, or a face would wander out of the picture.
  function close(){
    a.copy(body.eyeAt).project(camera);if(!(a.z<1&&Math.abs(a.x)<1.3&&Math.abs(a.y)<1.3))return 0
    const h=2*camera.position.distanceTo(body.eyeAt)*Math.tan(camera.fov/2/DEG)/(camera.zoom||1);return 1-ease((h*Math.min(camera.aspect,1.3)-.5)/.35)
  }
  const ctx={viewer:seen,right,upward,eye:body.eyeAt,look,touch:null,lamp:[0,0],speech:null,other:null,mood:{},wish:null,arms:body.ctx,cut:false}

  function step(dt,t){
    const start=performance.now(),{others,motion}=stage,ex=others.expressions,said=others.speech?.now,wish=ex?.wish,still=clamp(wish?.still??0)
    dt=Math.min(dt,.1);if(others.motion!==had)films()
    // ---- how much of her body is hers now, and how much the clip's
    const clip=motion?.clip??stage.clip,rest=clip==='Still'?0:motion?clamp(motion.rest):+(clip==='Idle'),free=clip==='Still'?0:Math.max(said?.film??0,motion?clamp(motion.free?.head??.6):clip==='Idle'?1:.6) // brows, mouth and head of a line come out of one film, whatever film the body is from
    // Head and gaze are expressed relative to the actor's current forward.
    ctx.heading=gaze.heading=motion?.heading??0
    if(rest>.02&&!standing){standing=true;own=0;body.adopt(stage.actor,gaze,motion?.support)}
    own=rest>own?Math.min(rest,own+dt/.55):Math.max(rest,own-dt/.35)
    if(rest<=.02&&own<=.02){standing=false;own=0}
    // ---- what there is to see and hear
    visitor()
    const {key}=stage.light;ctx.lamp=directionTo(zero,a.copy(key.position).sub(key.target.position),ctx.heading)
    body.ctx.top=!!others.clothing?.on?.[1]&&!others.clothing.uniforms?.laid?.value // a loose top over underwear, which the arms keep off
    const worn=others.clothing,skins=worn?.dresser?.solver // the cloth as drawn, so that hands hang beside wide shorts and not in them
    if(skins?.faces&&worn.head?.garments&&worn.on?.some(Boolean)&&!worn.uniforms?.laid?.value){cloth.at=skins.at;cloth.faces=skins.faces;cloth.parts=worn.head.garments.filter((g,k)=>worn.on[k]).map(g=>g.points);body.ctx.cloth=cloth}else body.ctx.cloth=null
    ctx.touch=stage.hands.find(h=>h.on)?.point??null
    mind.feel=ex?.feel?stir:null;ctx.mood=typeof ex?.mood==='object'&&ex.mood||{};ctx.wish=wish;mind.often=ex?.life?.bearing?.blink??1
    const line=said?.take?{take:said.take,t:said.time}:null
    ctx.cut=!line&&talk>0;talk=line&&line.take.seconds-line.t>.25?1:0
    ctx.speech=line;ctx.other=other.step();if(ctx.other){others.speech?.hear?.(ctx.other.take,ctx.other.t);ctx.heard=said?.hears?.take===ctx.other.take?said.hears:null} // heard: how she listened to such a line in a film
    const speed=motion?.speed??(clip==='Walk'?1.3:0),effort=ctx.effort=work.step(dt,speed,body.bones.Hips.position.y);ctx.going=clamp((speed-.2)/.4)
    // ---- decide, breathe, stand
    // A filmed line brings face and head with it, so what they would do otherwise goes as far as the film has come in.
    const was=ex?.life?.lastBlink??null;if(was!==blinked){blinked=was;blinks.saw(mind.rate)} // a feeling has shut her eyes
    const item=motion?.followsProp===false?null:motion?.prop??null
    if(item!==handling){
      handling=item
      if(item)mind.look('hand',ctx,{point:item,hold:Infinity,manner:'thing'})
      else if(mind.at.kind==='hand')mind.leaveHand(ctx)
    }
    const o=mind.step(dt,ctx),w=wish?.head,[lift,left,tilt]=said?.head??[0,0,0],share=1-(said?.alone??0),laugh=Math.max(wish?.shake??0,.9*mind.shaking)
    level=breath.step(dt,{hear:mind.now.listening,wish:wish?.breath,shake:laugh,moving:effort})
    const recorded=standing&&own>0?shoulders(said,breadth,tracked):null
    if(recorded)recorded.mix*=ease(own)
    const skull=standing&&own>0&&!look.on&&!ctx.touch&&!handling&&said?.skull?.[0]>0?said.skull:null
    const lock=skull?Math.min(1,skull[0])*ease(own):0
    const heldArms=standing&&own>0&&releaseIdleArms(said,hands,arms,body.ctx)
    if(own>.3&&!recorded){
      if(!skull)body.stance.live(dt,{still,busy:Math.max(mind.now.listening*.7,mind.now.talking*.3),mark:close()})
      if(!mind.line&&own>.95&&!hands&&!heldArms)arms.live(body.ctx,{still,calm:mind.now.listening})
    }
    // When the speaker was filmed, her eyes and the head following them
    // are already in the performance. A direct interaction still takes priority.
    const filmEyes=look.on||ctx.touch||mind.at.kind==='hand'?null:said?.gaze,freeLook=1-Math.max(lock,clamp(filmEyes?.[2]??0))
    const all={skull,lock,heading:ctx.heading,filmEyes,recorded,still,breath:level,shrug:o.shrug+1.5*laugh+3.1*(wish?.shoulders??0),chin:0,
      chest:{yaw:freeLook*gaze.chest.x*(own>.5?1:0)+.22*o.side+o.turn,pitch:o.lean+1.2*laugh+40*(w?.forward??0),roll:.18*o.roll+o.bend},
      head:{side:ctx.heading*DEG+freeLook*gaze.head[0].x+share*(o.side+DEG*(w?.yaw??0))+left,up:freeLook*gaze.head[1].x+share*(o.up-DEG*(w?.pitch??0))+lift-(1-lock)*2.5*(ex?.life?.swallow??0),roll:share*(o.roll+DEG*(w?.roll??0))+tilt}}
    body.pose(dt,all)
    body.write(ease(own),free,gaze,all)
    puff()
    // ---- on the face: brows with the words, a little warmth for a friendly line. Everything else there belongs to the expressions
    layer.BrowOuterUp=share*o.outer;layer.BrowInnerUp=share*o.inner;layer.BrowDown=share*o.low;layer.Smile=share*o.smile
    // Out of breath, air goes through the mouth: lips apart, a little wider as it comes in, and nothing presses them together meanwhile.
    const pant=ease((effort-.08)/.3)*share*(1-mind.now.talking);layer.JawOpen=pant*(.05+.04*clamp(level/2));layer.NostrilsWide=.12*pant*clamp(level/2)
    if(pant>.1&&ex?.life?.letGo){ex.life.letGo(.25);ex.life.nextThought=Math.max(ex.life.nextThought,(ex.life.t??0)+.9)}
    // ---- where the eyes meet, for eyeballs that turn in on near things
    const eyes=mind.at.kind==='eyes'
    if(!look.on){if(handling)look.target.copy(handling);else if(eyes||freeLook<.5)look.target.copy(seen);else{const [side,u]=gaze.g.map(v=>v/DEG),s=side+ctx.heading;look.target.set(Math.sin(s),Math.tan(u),Math.cos(s)).multiplyScalar(1.8).add(body.eyeAt)}}
    now.talking=mind.now.talking;now.listening=mind.now.listening;now.thinking=mind.now.thinking;now.breath=level;now.effort=breath.effort;now.standing=own
    now.gaze=freeLook<.5?'film':eyes?mind.spot==='mouth'?'mouth':'eyes':mind.at.kind==='aside'?'away':'thing';now.plant[0]=body.stance.out.load;now.plant[1]=1-now.plant[0]
    stats.ms+=(performance.now()-start-stats.ms)*.05
  }

  // ---- a conversation with somebody else who has a voice, turn by turn
  let talks=0
  const pause=s=>new Promise(r=>setTimeout(r,1000*s))
  async function converse(turns=8){
    const mine=++talks,speech=stage.others.speech,on=()=>mine===talks&&stage.others.presence===part
    if(!speech)throw new Error('Turn on the voice first.')
    await other.find()
    const script=other.script.slice(0,turns)
    for(const [i,[who,line]] of script.entries()){
      if(!on())return false
      if(who===me){if(!await speech.say(line))break;await pause(.35+.7*random())}
      else if(script[i+1]?.[0]===me){other.say(line);await other.near(.45+.35*random())} // whoever is about to answer draws breath while the other one is still finishing
      else{if(!await other.say(line))break;await pause(.05+.45*random())}
    }
    return on()
  }
  const quit=()=>{talks++;other.stop();stage.others.speech?.stop?.()}

  const flinchWas=stage.flinch // water or a sudden gust: the page says so by its flinch
  stage.flinch=(amount=1)=>{flinchWas(amount);if(amount>.35)mind.start(clamp(amount,.4,1.2))}

  const part={
    replaces:['gaze','blinking','breath','sway'],now,stats,body,mind,gaze,breath,other,step,converse,quit,get reel(){return reel},
    // For other features and for games: look at a point for a while, be startled, do something with the hands.
    lookAt:(point,seconds=2)=>mind.look('hand',ctx,{point,hold:seconds}),
    talkTo(point){partner=point?V().copy(point):null}, // somebody's eyes; she looks and speaks to them while the camera goes round her. null: the camera again
    start:size=>mind.start(size),
    hands(kind,side){hands=kind;if(kind)arms.go(kind,body.ctx,{side});else arms.until=arms.time+1},
    get controls(){return [
      {name:'A conversation',kind:'button',main:true,hint:'With somebody else who has a voice, so that you see how she listens',press(){converse().catch(e=>{stage.caption(e.message,4);console.warn(e)})}},
      {name:'Quiet, please',kind:'button',press:quit},
      {name:'Hands',kind:'choice',main:true,options:Object.keys(HANDS),value:'As it comes',set:k=>part.hands(HANDS[k])},
      {name:'Other leg',kind:'button',hint:'Shift the weight to the other leg',press(){body.stance.shift(-Math.sign(body.stance.w.goal||1)*.9)}},
      {name:'Eye contact',kind:'range',min:.3,max:1.6,step:.05,value:1,set(v){mind.own.meet=v}},
      {name:'Talking hands',kind:'range',min:0,max:1.6,step:.05,value:1,set(v){mind.gestures=v}},
      reel&&{name:'Gestures as filmed',kind:'switch',value:filmed,hint:`${reel.cuts.length} movements out of the film of this person talking. Off: only the written ones, which everybody shares`,set(on){filmed=on;films()}}
    ]},
    dispose(){quit();stage.flinch=flinchWas;stage.others.softbody?.swell?.fill(0);for(const k in layer)layer[k]=0;look.on=false}
  }
  return part
}
