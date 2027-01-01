// What a living face and head do by themselves: blinks, glances, breath, swallowing, small thoughts that cross a face, and carrying out what a feeling asks of
// eyes, head and breath (feelings.js). Pure numbers in and out, no drawing, so it also runs in Node. Seconds and radians, unless a name says degrees.
//
// Measured sources. Blink: closing 76 ms, shut 58 ms, opening 165 ms to 97 percent and 273 ms to the end (Kwon and others 2013, 25 people).
// Blink rate: 17 a minute at rest (Bentivoglio and others 1997, 150 people; they found 26 in conversation). In 110 s of films of Ciara talking there are 18,
// so 10 a minute, each in a pause or on the first small word of a phrase; and that is what she is put beside. Eye jumps: 21 ms plus 2.2 ms for each degree.
// Laughter: about 210 ms from one "ha" to the next (Provine and Yong 1991). Swallowing: about once a minute awake, under a second long.
// From a generated clip of Ciara: how far a usual laugh opens. Everything else is a judgement by eye.

const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),ease=(a,b,x)=>{const t=clamp((x-a)/(b-a));return t*t*(3-2*t)},D=Math.PI/180
export const CHANNELS=['brows','lids','face','lips','jaw']

// Noise that wanders like a living thing: slow drifts with small quick ones on top, about -1..1.
export class Drift{
  constructor(random=Math.random){this.f=Array.from({length:5},(_,i)=>[.07*1.9**i*(.8+.4*random()),6.28*random(),1/1.55**i]);this.sum=this.f.reduce((s,q)=>s+q[2],0)*.62}
  at(t){let s=0;for(const [f,p,a] of this.f)s+=a*Math.sin(6.2832*f*t+p+1.7*Math.sin(2.1*f*t+p));return s/this.sum}
}

// Faces held as they are, to put beside a picture and for tests: a level for each shape and region. Feelings do not use these.
export class Moods{
  constructor(names){this.names=names;this.level=Object.fromEntries(names.map(n=>[n,[0,0,0,0,0]]));this.goal=null}
  hold(mix){this.goal=mix??{}}
  step(dt){if(!this.goal)return;const k=1-Math.exp(-dt/.12);let busy=false;for(const n of this.names){const to=this.goal[n]??0,L=this.level[n];for(let c=0;c<5;c++){L[c]+=(to-L[c])*k;if(Math.abs(to-L[c])<1e-4)L[c]=to;else busy=true}}if(!busy)this.goal=null}
}

// How far shut the lids are, s seconds into a blink.
export function blinkCurve(s,full=1,slow=1){
  s/=slow
  if(s<0||s>.60)return 0
  return full*(s<.076?ease(0,.076,s):s<.134?1:s<.299?1-.95*ease(.134,.299,s):.05*(1-ease(.299,.572,s)))
}
const calm=()=>({look:{yaw:0,pitch:0,hold:0},head:{pitch:0,yaw:0,roll:0,forward:0},rate:1,deep:1,hold:0,nose:0,shoulders:0,still:0,blink:1,slow:1,droop:0,shiver:0,tears:0,grave:0,bright:0,pace:[.6,.9]})

export class Life{
  constructor(random=Math.random){
    const d=()=>new Drift(random)
    Object.assign(this,{random,t:0,level:1,posing:false,talking:0,habit:1,bearing:calm(),
      blinks:[],wide:[0,0],shut:[0,0],nextBlink:1.2,lastBlink:-1,count:0,lid:[0,0],lidTo:[0,0],
      glance:{yaw:0,pitch:0},eye:{from:[0,0],to:[0,0],at:-1,next:.5,span:.03,look:[0,0]},gazing:true,away:null,
      breath:{phase:.2,deep:1,rate:14,rise:0,flow:0},puffs:[],
      list:[],extra:{},swallow:0,gulps:[],nextGulp:16+22*random(),
      nextThought:1.5+2*random(),thoughts:[],poise:{yaw:0,pitch:0,roll:0},
      head:{yaw:0,pitch:0,roll:0,forward:0},lean_:{yaw:[0,0],pitch:[0,0],roll:[0,0],forward:[0,0]},nods:[],
      small:Object.fromEntries(['brow','browSide','lid','lidSide','corner','cornerSide','press','jaw','yaw','pitch','roll','apex','lean','shiver','shiver2'].map(k=>[k,d()])),
      laugh:0,ha:.5,shake:0,bout:{at:-1,beats:0,next:0,size:1}})
  }
  // Sitting for a picture (`stage.portrait`): from the very next frame the eyes are open and look straight ahead, and nothing happens on the face but what is asked for.
  pose(on){
    if(on!==this.posing){this.posing=on;for(const c in this.lean_)this.lean_[c]=[0,0];this.nextBlink=this.t+1+2*this.random();this.nextThought=this.t+1.5+2*this.random();this.eye.next=this.t}
    if(!on)return
    for(const k of ['blinks','puffs','list','gulps','nods'])this[k]=[]
    this.lid=[0,0];this.lidTo=[0,0];this.away=null;this.nextGulp=Math.max(this.nextGulp,this.t+9)
    Object.assign(this.bearing,{look:{yaw:0,pitch:0,hold:1},still:1,droop:0,shiver:0})
  }
  // About 1, sometimes half, sometimes twice: sizes and gaps in living things are uneven like this.
  uneven(spread=.35){const u=this.random()||1e-6,v=this.random();return Math.exp(spread*Math.sqrt(-2*Math.log(u))*Math.cos(6.2832*v)-spread*spread/2)}

  // ---- blinks
  gap(){return Math.max(.35,60/((17-7*this.talking)*this.bearing.blink)*this.uneven(.55))}
  blink(t,full,slow){
    if(this.posing||t-this.lastBlink<.25||t>this.wide[0]&&t<this.wide[1])return // wide: from when to when a feeling keeps the eyes open, whoever wants them shut
    const {random}=this
    this.lastBlink=t;this.count++
    this.blinks.push({t,full:full??(random()<.14?.55+.3*random():1),slow:(slow??this.bearing.slow)*(.92+.22*random()),late:.004*(random()-.5)})
    this.nextBlink=t+this.gap()
    if(random()<.06)this.nextBlink=t+.38+.12*random() // now and then a double one
    // The lids never come to rest exactly where they were, nor both alike.
    const rest=.055*random();this.lidTo=[rest+.018*random(),rest+.018*random()]
  }

  // ---- small acts. A gesture rises, stays and goes; name: a single movement, or one region of a face such as 'Smile.face'. side 1: her left only, -1: her right.
  gesture(name,size,{up=.3,hold=.2,down=.5,side=0,at=0}={}){
    const weaker=1-.28*this.random(),first=this.random()<.5
    this.list.push({name,size,t:this.t+at,up,hold,down,k:side?[side>0?1:0,side>0?0:1]:first?[1,weaker]:[weaker,1],late:side?0:.02*this.random()})
  }
  // A feeling that comes takes the face over: every small act under way is let go within so many seconds.
  letGo(secs=.3){for(const q of this.list)q.gone??=[this.t,this.t+secs]}
  nodding(size,n=1){let at=this.t;for(let i=0;i<n;i++){const span=(.36+.14*this.random())*(i?.9:1);this.nods.push({t:at,size:size*D*(.75+.5*this.random())*.8**i,span,axis:'pitch'});at+=span*.92}}
  shaking(size,n=2){let at=this.t,s=this.random()<.5?1:-1;for(let i=0;i<n;i++){this.nods.push({t:at,size:s*size*D*.75**i,span:.3,axis:'yaw'});at+=.24;s=-s}}
  puff(n=1,size=.4){const start=this.t+.02;for(let i=0;i<n;i++)this.puffs.push({t:start+i*(.17+.05*this.random()),size:size*(.7+.6*this.random())*.85**i});this.breath.phase=Math.max(this.breath.phase,.42)}
  sigh(deep=1.8){this.breath.phase=0;this.breath.deep=deep;this.gesture('LipsForward',.05*deep,{up:.3,hold:.2,down:.7,at:1.5});this.gesture('Sad.brows',.05*deep,{up:.7,hold:.3,down:1.2})}
  gulp(t=this.t){
    if(this.gulps.length||this.talking>.4)return
    this.gulps.push({t,size:.8+.4*this.random()});this.nextGulp=t+Math.max(14,42*this.uneven(.45))
    if(this.random()<.55)this.blink(t+.12+.2*this.random(),undefined,1.25)
  }
  // Degrees from whoever she looks at: to her left and down. f: the feeling that asks. For so many seconds, or until something else comes.
  lookAt(f,side,down,hold,secs){const g={yaw:side*D*(.8+.4*this.random()),pitch:-down*D*(.8+.4*this.random()),hold};if(secs)f.look={...g,until:f.age+secs*(.8+.4*this.random())};else f.look=f.glance=g}

  // ---- what speech tells: a stressed syllable, a pause coming up, a breath before a phrase
  tell(what,amount,t){
    if(what==='stress'){
      const kind=this.random()
      if(kind<.45)this.nods.push({t,size:.02*amount,span:.42,axis:'pitch'});else if(kind<.8)this.gesture('BrowOuterUp',.42*amount,{up:.12,hold:.04,down:.2})
      this.stressed=t
    }else if(what==='pause'&&amount>.12){
      if(t-this.lastBlink>.9&&this.random()<.65)this.blink(t+.03)
      if(this.random()<.4*Math.min(1,amount))this.wander(8+8*this.random(),.5+1.1*this.random())
    }else if(what==='breath'){this.breath.deep=1+.9*amount;this.breath.phase=0}
  }
  // Look away for a moment, and come back.
  wander(far,secs,up=(this.random()-.55)*.9,side=(this.random()<.5?1:-1)){const a=[side*far*D,up*far*D];if(!this.guided){this.away={look:a,until:this.t+secs};this.eye.next=this.t}return a}

  // ---- Something crosses her mind. Eyes, brows and mouth take part together, each time others and otherwise; never the same kind twice running.
  // The presence study may be the one that turns her eyes (`guided`). Then a look at something brings the brows with it, through `looked`.
  looked(up){if(this.level&&this.bearing.still<.6&&this.random()<.65)this.think(up>2?'recall':up<-11?'weigh':'notice')}
  think(now){
    const {random:r,habit}=this,s=clamp(this.uneven(.3),.5,1.5),side=(r()<.62?1:-1)*habit,g=(...a)=>this.gesture(...a),long=.8+.5*r(),free=this.talking<.3
    const bright=(this.bearing.bright??0)>.3,kinds={notice:3,recall:2.2,weigh:bright?0:2,amuse:1.7*clamp(1-2*(this.bearing.grave??0)),mouth:free?2.6:0,brow:1.6,settle:1.8,sigh:free?.35:0}
    if(this.guided)kinds.notice=kinds.recall=kinds.weigh=0
    let sum=0,pick='brow'
    for(const k in kinds){if(this.thoughts.includes(k))kinds[k]*=.12;sum+=kinds[k]}
    let u=r()*sum
    for(const k in kinds)if((u-=kinds[k])<0){pick=k;break}
    pick=now??pick
    if(bright&&pick==='weigh')pick=this.bearing.grave>.3?'settle':'amuse' // nobody frowns over a thought while something pleases them: eyes that sink are a smile to oneself
    this.thoughts=[pick,...this.thoughts].slice(0,2)
    if(pick==='notice'){
      const secs=.45+.8*r(),a=this.wander(9+9*r(),secs,(r()-.45)*.7)
      if(a[1]>0||r()<.5)g('BrowOuterUp',.26*s,{up:.14,hold:.3*long,down:.5});g('LidWide',.16*s,{up:.1,hold:secs*.6,down:.35})
      if(r()<.45)this.blink(this.t+secs+.02)
    }
    if(pick==='recall'){ // for a memory the eyes go up and aside, and the brows go with them
      const secs=1.1+1.5*r();this.wander(12+8*r(),secs,.55+.3*r(),side)
      g('BrowInnerUp',.30*s,{up:.35,hold:secs*.7,down:.7});g('BrowOuterUp',.30*s,{up:.4,hold:secs*.6,down:.7,side:r()<.6?side:0})
      if(free)r()<.5?g('JawOpen',.018*s,{up:.4,hold:secs*.6,down:.5}):g('CornerIn',.32*s,{up:.35,hold:secs*.6,down:.5,side:-side})
      if(r()<.7)this.blink(this.t+secs)
      if(r()<.35)this.nods.push({t:this.t+secs+.1,size:1.6*D,span:.45,axis:'pitch'})
    }
    if(pick==='weigh'){ // weighing something: the eyes sink, the brows come together
      const secs=1+1.6*r();this.wander(9+7*r(),secs,-.8-.5*r(),side)
      g('Worry.brows',.18*s,{up:.5,hold:secs*.7,down:.8});g('BrowDown',.12*s,{up:.45,hold:secs*.6,down:.7});g('LidTight',.18*s,{up:.3,hold:secs*.6,down:.6})
      if(free)r()<.6?g('LipsIn',.22*s,{up:.35,hold:.4*long,down:.5,at:.2}):g('CornerIn',.32*s,{up:.4,hold:.5*long,down:.6,side,at:.2})
      if(r()<.6)this.blink(this.t+secs+.05)
    }
    if(pick==='amuse'){
      const secs=.9+1.4*r();g('Smile.face',.24*s,{up:.55,hold:secs,down:1.6});g('CornerUp',.14*s,{up:.5,hold:secs*.8,down:1.4,side});g('CheekUp',.20*s,{up:.5,hold:secs*.7,down:1.1});g('LidTight',.12*s,{up:.4,hold:secs*.7,down:.9})
      if(free&&r()<.45){this.t+=.35;this.puff(1+(r()<.3),.3);this.t-=.35}
      if(r()<.4)this.wander(8+6*r(),.6+.6*r(),-.7)
    }
    if(pick==='mouth'){
      const k=r()
      if(k<.34)g('LipsIn',.28*s,{up:.28,hold:.3*long,down:.45});else if(k<.58)g('CornerIn',.40*s,{up:.35,hold:.5*long,down:.6,side})
      else if(k<.78){g('ChinUp',.18*s,{up:.35,hold:.4*long,down:.6});g('CornerDown',.10*s,{up:.4,hold:.4*long,down:.6})}
      else{g('LipsIn',.2*s,{up:.2,hold:.1,down:.25});g('JawOpen',.022*s,{up:.25,hold:.2,down:.4,at:.35})} // lips let go of each other
    }
    if(pick==='brow'){const k=r();if(k<.4)g('BrowOuterUp',.28*s,{up:.25,hold:.4*long,down:.8,side});else if(k<.7&&!bright)g('BrowDown',.22*s,{up:.4,hold:.6*long,down:.9});else g('BrowInnerUp',.26*s,{up:.4,hold:.6*long,down:.9})}
    if(pick==='settle'){this.poise={yaw:(r()-.5)*5*D,pitch:(r()-.45)*3*D,roll:(r()-.5)*5*D};if(r()<.5)this.blink(this.t+.08)}
    if(pick==='sigh')this.sigh(1.35+.4*r())
    this.nextThought=this.t+Math.max(1.3,3.4*this.uneven(.5))*(1+2.2*this.bearing.still)
  }

  step(dt,t){
    this.t=t
    const {random:r,eye,breath,small,bearing:B}=this,on=this.posing?0:this.level,quiet=on*(1-.85*B.still)
    // ---- blinks
    if(on&&!this.ordered&&t>this.nextBlink&&!(this.stressed>t-.18))this.blink(t)
    this.blinks=this.blinks.filter(b=>t-b.t<1.6)
    this.shut[0]=this.shut[1]=0
    for(const b of this.blinks){this.shut[0]=Math.max(this.shut[0],blinkCurve(t-b.t,b.full,b.slow));this.shut[1]=Math.max(this.shut[1],blinkCurve(t-b.t-b.late,b.full,b.slow))}

    // ---- gestures under way
    this.list=this.list.filter(q=>t-q.t-q.late<q.up+q.hold+q.down&&!(t>q.gone?.[1]))
    const e=this.extra={},give=(n,l,h)=>{const q=e[n]??=[0,0];q[0]+=l;q[1]+=h}
    let droop=B.droop
    for(const q of this.list){
      const v=i=>{const s=t-q.t-(q.k[i]<1?q.late:0);return s<=0?0:q.size*q.k[i]*(q.gone?1-ease(q.gone[0],q.gone[1],t):1)*(s<q.up?ease(0,q.up,s):s<q.up+q.hold?1:1-ease(q.up+q.hold,q.up+q.hold+q.down,s))}
      const l=on*v(0),h=on*v(1)
      if(q.name==='droop')droop+=(l+h)/2;else if(q.name==='nod')this.sink=(l+h)/2*D;else give(q.name,l,h)
    }
    if(!this.list.some(q=>q.name==='nod'))this.sink=0
    for(const i of [0,1]){
      this.lid[i]+=(this.lidTo[i]*on-this.lid[i])*(1-Math.exp(-dt/.09));this.lidTo[i]+=.004*dt // they sink a little until the next blink
      this.shut[i]=1-(1-this.shut[i])*(1-clamp(droop*on+this.lid[i],0,.85))
    }

    // ---- swallowing: lips closed, chin up, a small bow, breath held
    if(on&&t>this.nextGulp&&B.hold<.3)this.gulp(t)
    this.gulps=this.gulps.filter(g=>t-g.t<1.3);this.swallow=0
    for(const g of this.gulps){
      const s=t-g.t,bump=(a,b,c,d)=>ease(a,b,s)*(1-ease(c,d,s))*g.size*on
      give('LipsIn',.42*bump(0,.22,.6,1.0),.42*bump(0,.22,.6,1.0));const chin=.34*bump(.14,.40,.55,1.0);give('ChinUp',chin,chin);const tuck=.24*bump(.05,.3,.6,1.1);give('CornerIn',tuck,tuck)
      this.swallow=Math.min(1,bump(.18,.46,.56,.95))
    }

    // ---- Eyes hold still and jump. Meeting your eye they go from one of yours to the other and to the mouth; a feeling or a thought sends them elsewhere.
    if(this.away&&t>this.away.until){this.away=null;eye.next=t}
    const l=B.look,moved=Math.hypot(l.yaw-eye.look[0],l.pitch-eye.look[1])
    if(moved>1.3*D){eye.next=Math.min(eye.next,t);eye.look=[l.yaw,l.pitch]}
    if(t>=eye.next){
      const spot=[[-.018,.006],[.018,.006],[0,-.030],[0,0]][Math.floor(4*r())],free=(1-l.hold)*on,a=this.away?.look??[0,0],tiny=(this.away?.3:1)*(1-.6*B.still)*on
      eye.from=[this.glance.yaw,this.glance.pitch]
      eye.to=[on*l.yaw+free*a[0]+tiny*spot[0]+on*.006*(r()-.5),on*l.pitch+free*a[1]+tiny*spot[1]+on*.005*(r()-.5)]
      const far=Math.hypot(eye.to[0]-eye.from[0],eye.to[1]-eye.from[1])/D
      eye.at=t;eye.span=.021+.0022*far;eye.next=t+(this.away||l.hold>.6?.45+.8*r():.35+1.5*r()**1.6)*(1+B.still)
      if(far>11&&r()<.45&&!this.ordered)this.blink(t+.01)
    }
    const s=ease(0,1,(t-eye.at)/eye.span)
    this.glance.yaw=eye.from[0]+(eye.to[0]-eye.from[0])*s;this.glance.pitch=eye.from[1]+(eye.to[1]-eye.from[1])*s

    // ---- breathing: in quicker than out, then a rest. Held while a feeling holds it, and while swallowing
    const stop=Math.max(B.hold,this.swallow>.05?1:0)
    if(stop<.5)breath.phase+=dt*breath.rate*B.rate/60
    if(breath.phase>=1){breath.phase-=1;breath.deep=r()<.04?1.7:.8+.4*r();breath.rate=14*(.88+.26*r())}
    const p=breath.phase,deep=breath.deep*B.deep,rise=on*deep*(p<.38?ease(0,.38,p):1-ease(.38,.86,p))
    breath.flow=dt?(rise-breath.rise)/dt:0;breath.rise=rise

    // ---- Laughing comes in bouts. The mouth opens on every beat and closes halfway in between, a little less each time as the air runs out;
    // then a breath, with a smile left on the face, until the next bout. `ha` is how far into the open laugh the mouth is, the rest is smile.
    // In a generated clip of Ciara laughing the jaw hangs 9 to 10 mm open, less than half of what the picture of her widest laugh shows, so that is
    // the usual size here. One bout in seven is a big one.
    const bout=this.bout
    if(this.laugh>.45&&t>bout.next){bout.at=t;bout.beats=4+Math.floor(5*r());bout.size=(.8+.4*r())*(r()<.15?1.6:1);bout.next=t+.21*bout.beats+.5+1.3*r();breath.phase=.40;breath.deep=1.5}
    const since=t-bout.at,long=.21*bout.beats,going=bout.at>=0&&since<long&&this.laugh>.1,beat=going?Math.sin(Math.PI*(since/.21%1))**2:0,air=going?1-.55*since/long:0
    this.shake=this.laugh*bout.size*beat*air
    const open=going?Math.min(1,bout.size*air*(.40+.30*beat)):bout.at>=0?.30*(1-ease(.1,.5,since-long))+.06:.5
    this.ha+=(open-this.ha)*(1-Math.exp(-dt/.035))
    if(!on){this.ha=1;this.shake=0} // a still face laughs at its widest

    // ---- a short push of air through the nose
    this.puffs=this.puffs.filter(q=>t-q.t<.3)
    let push=0
    for(const q of this.puffs){const s=t-q.t;if(s>0)push+=on*q.size*ease(0,.05,s)*(1-ease(.08,.26,s))}
    this.shake+=push
    // ---- the nostrils open as air comes in
    const flare=clamp(breath.flow*.20*(1+1.6*B.nose))+.9*push+.10*B.nose*on
    if(flare>.01)give('NostrilsWide',flare,flare)

    // ---- the rest of the face is never quite still, and never the same on both sides
    const w=(k,size,mid=0)=>quiet*(mid+size*small[k].at(t)),brow=w('brow',.13,.02),tilt=w('browSide',.055),corner=w('corner',.10,.045),skew=w('cornerSide',.065),lid=w('lid',.06,.045),lidSkew=w('lidSide',.03)
    for(const i of [0,1]){
      const k=i?-1:1,one=(n,v)=>v>0&&give(n,i?0:v,i?v:0),b=brow+k*tilt,c=corner+k*skew
      one('BrowInnerUp',.8*b);one('BrowOuterUp',.55*b);one('BrowDown',-.6*b);one('CornerUp',c);one('CornerDown',-.8*c);one('LidTight',lid+k*lidSkew)
    }
    const press=w('press',.12,-.02)*(1-this.talking);if(press>0)give('LipsIn',press,press)
    const jaw=w('jaw',.007,.002)*(1-this.talking)*(1-this.swallow);if(jaw>0)give('JawOpen',jaw,jaw)
    if(B.shiver&&on){const q=B.shiver*(.6+.4*small.shiver.at(.5*t))*Math.sin(57*t+3*small.shiver2.at(2*t));if(q>0)give('ChinUp',.10*q,.10*q);give('LidTight',.05*(1+q)*B.shiver,.05*(1+q)*B.shiver)}
    if(on&&t>this.nextThought){if(B.still<.65&&!this.gulps.length)this.think();else this.nextThought=t+1.5+2*r()}

    // ---- head: what the feeling wants, where she holds it, a little towards what she looks at, nods, breath
    const h=this.head,rest=1-clamp(B.look.hold),gone=this.away?.look??[0,0],[up,back]=B.pace
    for(const c in h){
      const q=this.lean_[c],size=c==='forward'?.01:D,want=on*(B.head[c]*size+(c==='forward'?0:rest*this.poise[c])+(c==='yaw'?.22*rest*gone[0]+.10*l.yaw:c==='pitch'?-.18*rest*gone[1]:0))
      const pace=B.head[c]?up:back,k=3.36/pace,n=Math.min(dt,.05)/2
      for(let j=0;j<2;j++){q[1]+=n*(k*k*(want-q[0])-1.9*k*q[1]);q[0]+=n*q[1]}
      h[c]=q[0]
    }
    this.nods=this.nods.filter(q=>t-q.t<q.span)
    for(const q of this.nods)if(t>q.t)h[q.axis]+=on*q.size*Math.sin(Math.PI*(t-q.t)/q.span)
    if(!this.steady){h.yaw+=quiet*.016*small.yaw.at(t);h.pitch-=quiet*.010*small.pitch.at(t);h.roll+=quiet*.011*small.roll.at(t)}
    // Who laughs rocks: a bow, then the head goes back, about once a second and 3 degrees either way, less as the air runs out (three films of Ciara laughing).
    const rock=going?air*Math.min(1,bout.size)*Math.sin(6.2832*since/.95)*ease(0,.3,since):0;this.rocks=(this.rocks??0)+(rock-(this.rocks??0))*(1-Math.exp(-dt/.09))
    h.pitch+=.028*this.swallow-.006*breath.rise-this.laugh*(.015-.055*this.rocks)-.010*this.shake+(this.sink??0)
    if(B.shiver&&on)h.yaw+=.0022*B.shiver*Math.sin(61*t+2*small.shiver.at(t))
  }
  // A held face still breathes a little and leans to one side.
  apex(t){return this.posing?1:1+.05*this.level*this.small.apex.at(1.7*t)}
  lean(t){return this.posing?0:.10*this.level*this.small.lean.at(.35*t)}
}
