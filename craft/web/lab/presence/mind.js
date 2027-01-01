// What is on her mind: whom or what she looks at, for how long, and what a line, a touch or the pointer changes about that.
//
// Alone with somebody who says nothing she looks at them for a few seconds, then at something in the room, and back. Speakers look at the other one 20 to 65%
// of the time, listeners 30 to 80% (Argyle and others; Ho, Foulsham and Kingstone 2015). On a face the eyes go from one eye to the other and to the mouth.
// The places in the room and the lengths are by eye.

import {clamp,ease} from './rig.js'
import {recordedPosture} from './shoulders.js'
import {Deck,Stroke,bell,wait} from './motion.js'
import {directionTo,far} from './gaze.js'
import {dip,flash,listening,manner,nod,shake,speaking} from './talk.js'

const REACH=64 // degrees to the side up to which she turns to somebody as a matter of course

export class Mind{
  constructor(parts,random,habit=random){
    Object.assign(this,parts,{random,time:0,at:{kind:'eyes',since:0},spot:'left',spotAt:0,until:1.5+2*random(),deck:new Deck(random),words:new Deck(random),line:null,other:null,later:[],held:0})
    this.pose={side:new Stroke(),up:new Stroke(),roll:new Stroke(),lean:new Stroke(),chin:new Stroke()}
    this.moves=[];this.brows=[];this.warm=new Stroke();this.gasp={t:-9,size:0};this.laugh=null
    this.own={tilt:(habit()<.5?-1:1)*(.6+1.2*habit()),meet:.9+.25*habit()}
    this.now={talking:0,listening:0,thinking:0};this.style=manner()
    this.stat={meet:0,away:0}
    this.follow={on:false,next:0,back:0,seen:[0,0]};this.felt={on:false,next:0}
  }

  // ---- places. ctx.viewer: the visitor's eyes, ctx.eye: hers, ctx.lamp: [side, up] of the main light
  things(ctx){
    const v=ctx.toViewer,l=clamp(ctx.lamp[0],-58,58),away=l<0?1:-1
    return {window:[l,clamp(ctx.lamp[1]*.5,2,13)],floor:[-away*17,-30],floor2:[away*21,-24],behind:[v[0]+11,v[1]+1.5],behind2:[v[0]-13,v[1]+.5],far:[away*43,-5],low:[away*31,-19],corner:[away*23,13]}
  }
  // The visitor's face. From far away it is taken as no smaller than at two metres, or her eyes would seem to stare.
  viewer(ctx,spot=this.spot){
    const {viewer:c,right:r,upward:u,eye}=ctx,k=Math.max(1,c.distanceTo(eye)/2),x=spot==='mouth'?0:spot==='left'?-.033:.033,y=spot==='mouth'?-.07:0,p=this.p??=c.clone()
    return directionTo(eye,p.copy(c).addScaledVector(r,k*x).addScaledVector(u,k*y),ctx.heading)
  }
  direction(ctx){
    const {at}=this
    if(at.kind==='eyes'||at.kind==='mouth')return this.viewer(ctx)
    if(at.kind==='pointer')return directionTo(ctx.eye,ctx.look.target,ctx.heading)
    if(at.kind==='touch'||at.kind==='hand')return directionTo(ctx.eye,at.point,ctx.heading)
    return at.dir
  }
  // Finishing with a prop does not undo a turn. Find the visitor
  // only if she can look at them from where she now stands.
  leaveHand(ctx){
    if(Math.abs(this.viewer(ctx,'right')[0])<REACH)this.look('eyes',ctx,{hold:2})
    else this.look('thing',ctx,{dir:[0,0],hold:2})
  }
  // Turns to something. kind: eyes, thing, aside, pointer, touch, hand
  look(kind,ctx,{dir,point,hold=1.5,manner:way,late,slow}={}){
    const {gaze,blinks,random}=this
    if(kind==='eyes'){this.spot=random()<.8?(random()<.55?'right':'left'):'mouth';this.spotAt=this.time+.5+.9*random()}
    this.at={kind,dir,point,since:this.time};this.until=this.time+hold
    const d=this.direction(ctx),a=gaze.to(d,way??(kind==='eyes'?'face':kind==='aside'?'glance':'thing'),{late,slow:(slow??1)/Math.sqrt(this.style.tempo)})
    if(!this.filmed)blinks.shift(a,this.rate)
    // A turn of the head brings a slightly different way of holding it.
    if(a>7&&!this.line&&!this.other){this.hold({side:1.4*bell(random),up:.8*bell(random),roll:this.own.tilt+1.5*bell(random),T:.6+.4*random()})}
    return a
  }
  aside(ctx,far=1){ // where nobody is: to look for a word
    const {random}=this,v=ctx.toViewer,s=(random()<.5?-1:1)*(v[0]>25?-1:v[0]<-25?1:1),up=random()<.55
    return [v[0]+s*far*(14+13*random()),v[1]+(up?5+9*random():-9-11*random())*far-this.style.low]
  }
  hold({side=0,up=0,roll=0,T=.6}){const t=T/Math.sqrt(this.style.tempo);this.pose.side.go(side,t);this.pose.up.go(up,t*1.1);this.pose.roll.go(roll,t*1.2)}
  get rate(){return (13+10*this.now.talking-3*this.now.listening)*(this.often??1)}
  get filmed(){return !!(this.line?.take.face?.blinks||!this.line&&this.other?.film)} // such a line, or whoever listens as in a film, blinks when the film did, and at no other time

  // ---- lines, her own and the other one's
  speak(take,lead,ctx){this.glows=0;this.style=manner({...this.mood,...take.feel});if(this.lens)this.style.meet=40;this.line={take,i:0,cues:speaking(take,this.random,{lead,style:this.style,hands:this.gestures??1,deck:this.words,film:this.film,time:this.time})};if(!recordedPosture(take)&&this.random()<.4)this.stance.next.shift=Math.min(this.stance.next.shift,this.time+.3+1.2*this.random())
    // A hand still up from the line before comes down, unless this one needs it at once.
    if(this.arms.kind==='talk'&&!(this.line.cues.find(c=>c.what==='gesture')?.t<.8))this.do({what:'rest'},ctx,0)
  }
  hear(take,film=null){this.other={take,film,i:0,cues:listening(take,this.random,film)};if(this.random()<.45)this.stance.next.shift=Math.min(this.stance.next.shift,this.stance.time+.4+1.6*this.random())}
  run(line,t,ctx){
    while(line.cues[line.i]?.t<=t){const c=line.cues[line.i++];if(t-c.t<.4||/rest|meet|exhale|sink/.test(c.what))this.do(c,ctx,t)}
  }
  do(c,ctx,t){
    const {random,time,breath,arms,blinks}=this,near=Math.abs(ctx.toViewer[0])<REACH+14
    switch(c.what){
      case 'breathe':breath.ready(c.seconds,c.T);break
      case 'exhale':breath.speak(c.seconds);break
      case 'think':this.now.think=1;this.look('aside',ctx,{dir:this.aside(ctx),hold:9,manner:c.brief||random()<.6?'glance':'thing'});break
      case 'glance':this.look('aside',ctx,{dir:this.aside(ctx,.7),hold:9});break
      case 'look':this.look('aside',ctx,{dir:[ctx.toViewer[0]+c.left,ctx.toViewer[1]-c.down],hold:9,manner:'glance'});break
      case 'meet':this.now.think=0;if(this.at.kind!=='eyes'&&near)this.look('eyes',ctx,{hold:9});this.until=time+(c.hold??9);break
      case 'blink':blinks.now(this.rate);break
      case 'hold':this.hold(c);break
      case 'dip':case 'nod':case 'shake':this.moves.push({...c,at:time-(t-c.t)});break
      case 'brow':this.brows.push({...c,at:time-(t-c.t)});break
      case 'lean':this.pose.lean.go(c.by,.8+.5*random());break
      case 'warm':if(!this.feel){this.warm.go(c.size,.9);this.warmEnds=time+c.until-t}break // only as long as nobody else sees to the face
      case 'feel':if(!this.line){this.feel?.(c.mix);this.glows=0}break
      case 'glow':this.feel?.(c.mix);this.glows=time+c.lasts;break
      case 'settle':arms.likes=c.likes??null;if(arms.kind==='hang'||arms.kind==='talk')arms.until=Math.min(arms.until,arms.time+c.within);break
      case 'start':this.start(c.size);break
      case 'gesture':{
        arms.sight={from:ctx.viewer,face:ctx.eye};const i=arms.leading(),k=c.cut?[i,1-i].find(k=>arms.film(k,this.film,c.cut,c.T,c.size,!!c.more)):undefined;if(k!=null){arms.talking=k;break}
        const two=random()<(arms.both(c.name)??0)*clamp(c.size+.2)
        arms.say(i,c.name,c.T,c.size);two?arms.say(1-i,arms.other(c.name),c.T*(1.04+.14*random()),c.size*(.5+.4*random())):arms.free(1-i,ctx.arms)
        arms.talking=i;break
      }
      case 'beat':arms.pulse(c.size);break
      case 'sink':arms.sink(c.by);break
      case 'swallow':this.swallow?.();break
      case 'laugh':this.laugh={from:time-(t-c.t),to:time+c.until-t,ha:c.ha??[]};break
      case 'rest':if(arms.kind==='talk')arms.go('hang',ctx.arms,{slow:1.25/Math.sqrt(this.style.tempo)}),arms.until=arms.time+2+7*random();break
    }
  }
  // Something sudden: she draws in air, the shoulders come up, the eyes shut and look again.
  start(size=1){
    if(this.time-this.gasp.t<.8)return
    this.gasp={t:this.time,size};if(!this.filmed)this.blinks.now(this.rate);if(this.breath.state!=='talk')this.breath.in(1.1+.5*size,.28)
    this.spotAt=this.time+.3
  }
  // Laughing aloud: the chest lets go of its air in bursts, one for every ha that is heard, and is still for a moment after the last.
  get shaking(){
    const l=this.laugh,s=this.time-(l?.from??0);if(!l||this.time>l.to+.7)return 0
    let v=0;for(const t of l.ha){const q=s-t+.03;v+=q<0?Math.exp(-((q/.045)**2)):Math.exp(-((q/.085)**2))}
    return Math.min(1.2,v)*(1-.35*clamp(s/3))
  }
  // How strong it is now: up within a tenth of a second, gone within one.
  get startled(){const s=this.time-this.gasp.t;return s<0||s>1.6?0:this.gasp.size*(s<.11?ease(0,.11,s):1-ease(.2,1.3,s))}

  // ctx: {viewer, right, upward, eye, look, touch: Vector3|null, lamp, speech: {take, t}|null, other: {take, t}|null, mood: {Smile: .8}, wish, arms, still, going: 0..1 on her way, effort: 0..1}
  step(dt,ctx){
    const t=this.time+=dt,{random,gaze,blinks,now,pose}=this,wish=ctx.wish?.look
    ctx.toViewer=this.viewer(ctx,'right');this.mood=ctx.mood
    // ---- whose turn it is
    if(ctx.speech&&ctx.speech.take!==this.line?.take)this.speak(ctx.speech.take,Math.max(.1,-ctx.speech.t),ctx)
    if(!ctx.speech&&this.line){ // cut short, or over: what comes after the last word still happens
      const l=this.line;if(ctx.cut||l.i>=l.cues.length)this.line=null;else{l.after=(l.after??l.last??l.take.seconds)+dt;this.run(l,l.after,ctx)}
      if(!this.line&&ctx.cut){now.think=0;if(this.arms.kind==='talk')this.do({what:'rest'},ctx,0)}
    }else if(this.line){this.line.last=ctx.speech.t;this.run(this.line,ctx.speech.t,ctx)}
    if(ctx.other&&ctx.other.take!==this.other?.take)this.hear(ctx.other.take,ctx.heard)
    if(!ctx.other&&this.other){const o=this.other,cut=(o.last??0)<o.take.seconds-.3;if(cut&&!this.line){this.feel?.(null);this.pose.lean.go(0,.9)}if(cut||o.i>=o.cues.length){this.other=null;this.arms.likes=null}else{o.after=(o.after??o.last??o.take.seconds)+dt;this.run(o,o.after,ctx)}}
    else if(this.other){this.other.last=ctx.other.t;this.run(this.other,ctx.other.t,ctx)}
    const talks=ctx.speech&&ctx.speech.t>-.45&&ctx.speech.t<ctx.speech.take.seconds+.1?1:0,hears=ctx.other?1:0,k=1-Math.exp(-dt/.35)
    now.talking+=(talks-now.talking)*k;now.listening+=(hears*(1-talks)-now.listening)*k;now.thinking+=((now.think??0)-now.thinking)*k
    if(!this.line){this.style=manner(ctx.mood);if(hears)this.style.meet=Math.max(1.15,this.style.meet)} // whoever listens keeps looking, whatever they feel
    // ---- what she looks at
    const free=!talks&&!hears,reach=Math.abs(ctx.toViewer[0]),near=reach<REACH,{follow,felt}=this
    // On her way she looks where she goes, and a little beside it. As she comes to a stop she looks up, at whoever is there.
    const going=ctx.going>.5,ahead=hold=>this.look('thing',ctx,{dir:[7*bell(random),-3+3*bell(random)],hold})
    // A turn may put the visitor behind the actor. A pending
    // fixation on that visitor can no longer be followed.
    if(ctx.heading!==this.heading){
      this.heading=ctx.heading
      if(!near&&free&&this.at.kind==='eyes')ahead(1.5+1.5*random())
    }
    if(going!==!!this.went){
      this.went=going
      if(free&&!felt.on&&/eyes|thing|aside/.test(this.at.kind)){if(!going&&near)this.look('eyes',ctx,{hold:2.6+2*random()});else if(!going||this.at.kind!=='eyes')ahead(1.5+1.5*random())}
    }
    if(wish?.hold>.5){if(this.at.kind!=='eyes')this.look('eyes',ctx,{hold:2})}
    else if(ctx.touch&&!felt.on&&!talks){felt.on=true;felt.next=t+.14+.1*random()}
    else if(!ctx.touch)felt.on=false
    if(felt.on&&t>felt.next&&!talks){
      // Whoever is touched looks there, then at whoever did it.
      const d=directionTo(ctx.eye,ctx.touch,ctx.heading),can=ctx.touch.distanceTo(ctx.eye)>.17&&Math.abs(d[0])<80&&d[1]>-66
      if(this.at.kind!=='touch'&&can){this.look('touch',ctx,{point:ctx.touch,hold:9,manner:'thing'});felt.next=t+.8+.9*random()}else{this.look('eyes',ctx,{hold:3});felt.next=t+2.2+2.5*random()}
    }else if(!felt.on&&this.at.kind==='touch')this.look('eyes',ctx,{hold:2.2+2*random()})
    else if(ctx.look.on&&free&&!felt.on&&!(wish?.hold>.5)){
      const d=directionTo(ctx.eye,ctx.look.target,ctx.heading)
      if(!follow.on||this.at.kind!=='pointer'&&t>follow.next&&far(d,follow.seen)>7){
        if(!follow.on)follow.next=t+.16+.12*random()
        follow.on=true
        if(t>=follow.next&&far(d,ctx.toViewer)>3){this.look('pointer',ctx,{hold:9});follow.back=t+1.1+1.6*random()}
      }else if(this.at.kind==='pointer'){follow.seen=d;if(t>follow.back){this.look('eyes',ctx,{hold:3+2*random()});follow.next=t+.9+1.6*random()}}
    }else if(this.at.kind==='pointer'){follow.on=false;this.look('eyes',ctx,{hold:2+2*random()})}
    else follow.on=ctx.look.on&&follow.on
    if(free&&!felt.on&&this.at.kind!=='pointer'&&t>this.until){
      const met=this.at.kind==='eyes',m=clamp(this.style.meet*this.own.meet,.3,1.4)
      if(going){if(near&&!met&&random()<.35)this.look('eyes',ctx,{hold:wait(random,1.4*m,.4,.8,3)});else ahead(wait(random,2.4,.45,1,6))}
      else if(near&&(!met||random()<.12))this.look('eyes',ctx,{hold:wait(random,2.7*m,.5,1.1,8)})
      else if(this.lens)this.look('eyes',ctx,{hold:2+2*random()}) // `lens`: she speaks into a camera, as in her films, and does not look aside for words
      else if(!near&&!met&&random()<ease(118,70,reach)*.4)this.look('eyes',ctx,{hold:wait(random,1.5,.4,.7,3),manner:'thing'}) // over the shoulder, and not for long
      else{
        // Somebody out of breath looks up and around: eyes on the floor would look like shame.
        const T=this.things(ctx),down=ctx.effort>.12?0:1,name=this.deck.pick(near?{window:1.3,behind:1.1,behind2:1,floor:.8*down,floor2:.7*down,far:.8,low:.6*down,corner:.4}:{window:1,floor:down,floor2:down,far:1,low:.8*down,corner:.6},t,34),d=T[name],away=wait(random,(near?1.6:2.8)/m,.5,.5,near?5:8)
        this.look('thing',ctx,{dir:[clamp(d[0]+2.4*bell(random),-66,66),d[1]+1.6*bell(random)-.6*this.style.low],hold:away,manner:away<1.1&&random()<.75?'glance':'thing'})
        this.roam=t+.35+.7*random()
      }
    }
    // ---- fixations within that
    if(this.at.kind==='eyes'&&t>this.spotAt){
      const u=random(),mouth=hears?.36:talks?.10:.17
      const next=u<mouth?'mouth':u<mouth+(1-mouth)*.55?'right':'left'
      this.spotAt=t+wait(random,hears||talks?.95:.75,.55,.22,3.2)
      if(next!==this.spot)this.spot=next // the gaze notices by itself and jumps
    }else if(this.at.kind==='thing'&&t>this.roam&&this.until-t>.3){const d=this.at.dir;this.at.dir=[d[0]+3.6*bell(random),d[1]+2.2*bell(random)];this.roam=t+wait(random,.6,.45,.25,1.6)}
    this.stat[this.at.kind==='eyes'?'meet':'away']+=dt
    const d=this.direction(ctx)
    if(wish){d[0]+=wish.yaw*57.3;d[1]+=wish.pitch*57.3}
    gaze.step(dt,d)
    blinks.step(dt,this.rate,this.filmed||this.brows.some(b=>t-b.at<.2)||now.think&&random()<.7)
    // ---- the way the head is held on top of that
    for(const k in pose)pose[k].step(dt)
    let down=0,side=0;this.moves=this.moves.filter(m=>t-m.at<2.5)
    for(const m of this.moves){const s=t-m.at;if(m.what==='dip')down+=dip(s,m.size);else if(m.what==='nod')down+=nod(s,m);else side+=shake(s,m)}
    let outer=0,inner=0,low=0;this.brows=this.brows.filter(b=>t-b.at<2)
    for(const b of this.brows){const v=b.size*flash(t-b.at,b.span);if(b.down)low=Math.max(low,v);else if(b.inner)inner=Math.max(inner,v);else outer=Math.max(outer,v)}
    if(this.warmEnds&&t>this.warmEnds){this.warmEnds=0;this.warm.go(0,1.4)}
    if(this.glows&&t>this.glows){this.glows=0;this.feel?.(null)}
    this.warm.step(dt)
    const g=this.startled,[turn,bow,bend,yaw,nod_,tilt]=this.arms.roll(dt)
    this.out={side:pose.side.x+side+yaw,up:pose.up.x-down+2.2*g-nod_,roll:pose.roll.x-tilt,lean:pose.lean.x-1.8*g+bow,turn:turn-.22*yaw,bend:bend+.18*tilt,shrug:4.5*g,outer:outer+.5*g,inner,low,smile:this.warm.x}
    return this.out
  }
}
