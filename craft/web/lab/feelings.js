// What feelings do. A feeling is not one face held at some strength: every part of it has its own start, speed and end, the two sides differ, eyes, head and
// breath take part, and things happen while it lasts. Pure numbers, no drawing, so it also runs in Node. Seconds, degrees, shares of 1.
//
// Measured by others: a meant smile takes 0.5 to 0.75 s to come and is even on both sides; a polite one is quicker, less even and is switched off (Schmidt, Ambadar,
// Cohn and Reed 2006; Ekman and Friesen 1982). Surprise is over within a second. Embarrassment runs in a fixed order over about five seconds: eyes down at 0.7,
// lips pressed at 1.4, a smile at 2.1, head turned away and down at 3 (Keltner 1995). A startle shuts the eyes within 50 ms before they fly open.
// Everything else is a judgement by eye, checked against photographs and film of two generated people.

const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),ease=(a,b,x)=>{const t=clamp((x-a)/(b-a));return t*t*(3-2*t)},mix=(a,b,t)=>a+(b-a)*t
export const CHANNELS=['brows','lids','face','lips','jaw']

// A part of a feeling. what: a shape, or one region of a whole-face shape as in 'Sad.brows'. Then how much, when it starts, how long it takes, how long it takes to go.
// uneven: how much weaker the lesser side is; lag: how much later it comes; one: only on the leading side (1) or the other (-1); then [share, from, to]: what is left of
// it after a while; stay: how long it waits before it goes; above: strength of the feeling below which it does not appear.
const p=(what,size,at,rise,fade,more)=>({what,size,at,rise,fade,uneven:.05,lag:.015,stay:0,...more})
const all=(shape,size,at,rise,fade,more={})=>CHANNELS.map((c,i)=>p(`${shape}.${c}`,size,at+[0,.05,.03,.10,.12][i],rise*[.7,.65,1.1,1,.95][i],fade*[.8,.9,1.2,.9,.7][i],more))
// Where to look: degrees from the person looked at, to the leading side and down; hold: how much the feeling decides about it; for how long, or until something else comes.
const look=(side,down,hold=.9,secs=0)=>(L,f)=>L.lookAt(f,side*f.side,down,hold,secs)
const both=(...l)=>(L,f)=>{for(const g of l)g(L,f)}
const move=(name,size,up,hold,down,side)=>(L,f)=>L.gesture(name,size*f.strength,{up,hold,down,side:side&&side*f.side})
const nod=(size,n=1)=>L=>L.nodding(size,n)

// head: pitch down, yaw and roll to the leading side, forward in cm, then start, time to get there and time to go back. breath: rate and depth as factors, hold in seconds
// from the start. blink: how often against usual, and how slow. wide: from when to when nothing may shut the eyes. still: how much the small movements freeze. droop: how far the upper lids hang. sway: how much the
// strength wavers while it lasts. like: which of the person's own faces says which side leads. when: things that happen once, now: things that come again after gaps of so many seconds, end: what happens as it lets go.
export const FEELINGS={
  // A soft smile with closed lips that is meant: the eyes are in it.
  Warmth:{face:[p('Smile.face',1,0,.75,1.7),p('Smile.lids',1,.10,.60,1.1),p('Smile.lips',1,.04,.75,1.5),p('Smile.brows',1,.08,.5,1.0),p('BrowOuterUp',.14,0,.22,.5,{then:[.3,.3,.9]})],
    head:[{roll:3.5,pitch:-1,forward:.3},.1,1.0,1.5],gaze:.4,blink:[.9,1],sway:.14,trace:['Smile.face',.13,5],
    now:[[4,10,move('CheekUp',.22,.35,.4,.9)],[7,16,both(look(6,7,.7,.7),move('Smile.face',.15,.4,.6,1.2))]]},
  // Joy at seeing somebody: a flash of the brows, then cheeks and lids, and the lips part only once the corners are past halfway.
  Joy:{face:[p('BrowOuterUp',.55,0,.15,.4,{then:[.15,.28,.7]}),p('SmileTeeth.face',1,.10,.62,1.8,{then:[.84,1.6,3.6]}),p('SmileTeeth.lids',1,.16,.52,1.1,{then:[.85,1.6,3.6]}),p('SmileTeeth.lips',1,.44,.42,1.1,{above:.25,then:[.8,1.6,3.6]}),
      p('SmileTeeth.jaw',1,.44,.42,.9,{above:.25,then:[.7,1.6,3.6]}),p('SmileTeeth.brows',1,.2,.5,1.1)],
    head:[{roll:4,pitch:-2.5,forward:.8},.05,.55,1.6],breath:{rate:1.15,deep:1.4},gaze:.6,blink:[.85,1],sway:.17,trace:['Smile.face',.18,6],
    when:[[.12,L=>{if(L.random()<.4)L.blink(L.t)}],[.75,nod(2.2)],[1.1,L=>L.puff(2,.35)]],
    now:[[3,7,move('CheekUp',.25,.3,.5,.8)],[5,11,L=>L.puff(2+Math.floor(2*L.random()),.4)],[6,14,look(7,3,.6,.6)]]},
  // Politeness uses the same corners and nothing else. It comes fast, one side does more, it stands still, and it is switched off.
  'Polite smile':{face:[p('Smile.face',.60,0,.30,.28,{uneven:.24,lag:.07,then:[.55,1.3,1.7]}),p('Smile.lips',.6,0,.30,.28,{then:[.5,1.3,1.7]}),p('LipsWide',.22,.03,.26,.25,{then:[.5,1.3,1.7]}),p('CornerIn',.30,.05,.3,.3,{uneven:.3})],
    head:[{pitch:1.2},.02,.3,.4],gaze:.5,blink:[1.1,1],sway:.02,
    when:[[.22,nod(2.6)],[1.45,look(10,4,.5,.9)]],now:[[3.5,6,move('Smile.face',.28,.25,.6,.25)],[4,8,look(9,3,.5,.8)]],end:L=>L.blink(L.t+.05)},
  // Something is very funny and must not be: the lips are pressed shut, the corners get away from them again and again, and the breath comes out of the nose.
  'Holding back a laugh':{face:[p('Smile.face',.46,0,.4,1.4,{uneven:.12,lag:.04}),p('LipsIn',.85,.18,.25,.4),p('CornerIn',.45,.2,.3,.5),p('ChinUp',.30,.25,.3,.6),p('CheekUp',.35,.1,.4,1.0),p('LidTight',.22,.1,.4,.9),p('CornerDown',.18,.3,.3,.4)],
    head:[{pitch:3,yaw:2},.3,.5,1.2],breath:{rate:1.1,deep:.7,hold:1.2},gaze:.3,blink:[1.3,1],sway:.3,trace:['Smile.face',.22,5],
    when:[[.9,'leak'],[1.2,look(16,10,.95,1.3)]],now:[[1.5,3.4,'leak'],[3,6,look(15,9,.95,1.1)],[4,9,move('BrowOuterUp',.3,.2,.4,.6)]]},
  // Laughter, in and out, as five films of one person have it. In: the corners go first, cheeks and lower lids .04 s after them, the lips part after .12 s into a wide
  // smile with teeth, and only from there the jaw sinks, in steps: a third, two thirds after a second, all of it after two and a half, if the laugh is that big. The brows come down half a second in. She rocks: bows, and throws the head back (life.js). Out: the brows let go first, then the
  // jaw closes step by step over a second and a half, while the smile grows wider before the lips meet over it. The eyes are the last to open.
  Laughter:{face:[p('Laugh.brows',1,.30,.95,.95,{stay:.05}),p('Laugh.lids',1,.05,.34,2.1,{stay:.35}),p('Laugh.face',1,0,.36,1.7,{stay:.8}),p('SmileTeeth.lips',.62,.10,.30,.6,{then:[0,.8,2.2]}),p('Laugh.lips',.38,.12,.40,1.15,{stay:.55}),p('Laugh.lips',.62,.80,1.2,1.15,{stay:.55}),
      p('Laugh.jaw',.38,.16,.36,1.2,{stay:.5}),p('Laugh.jaw',.33,.78,.45,1.3,{stay:.1,above:.25}),p('Laugh.jaw',.29,1.7,.90,1.3,{above:.5})],
    head:[{pitch:-2,roll:3,forward:-.4},.05,.5,1.5],gaze:.3,blink:[.6,1.1],sway:.1,trace:['Smile.face',.45,6],now:[[2.5,6,look(12,8,.7,.9)]],
    end:(L,f)=>{const k=f.strength;L.gesture('Smile.face',.6*k,{up:1.1,hold:1.8,down:2.6,at:.7});L.gesture('Smile.lips',.75*k,{up:.9,hold:1.8,down:2.3,at:1.2});L.gesture('Smile.lids',.6*k,{up:1.2,hold:1.6,down:2.4,at:.5});L.sigh(1.5)}},
  // Real surprise is short. It opens, holds for a breath, and then the head comes back to look again.
  Surprise:{face:[p('Surprise.brows',1,.02,.18,.8,{then:[.42,.55,1.5]}),p('Surprise.lids',1,0,.12,.5,{then:[.38,.5,1.2]}),p('Surprise.jaw',1,.05,.20,.45,{then:[.22,.5,1.1]}),p('Surprise.lips',1,.05,.22,.5,{then:[.35,.5,1.2]}),p('Surprise.face',1,.04,.25,.6,{then:[.5,.6,1.4]})],
    head:[{pitch:-3,forward:-1.0},.03,.2,.7],back:[{pitch:1,forward:.9,roll:4},1.0,.7],breath:{rate:1,deep:1.6,hold:.9},gaze:1,blink:[.5,1],wide:[0,1],still:.7,sway:.05,
    when:[[.02,look(0,0,1,2.2)],[1.05,L=>L.blink(L.t)],[1.35,L=>L.blink(L.t)],[1.2,move('Doubt.brows',.45,.35,.9,.7)]],now:[[3,7,look(5,2,.8,.5)]]},
  // Fear: the eyes shut for a moment, then fly open and stay on it. The head goes back, the breath stops, the mouth is pulled wide. It lets go bit by bit.
  Fear:{face:[p('Surprise.brows',.40,.07,.17,1.5,{then:[.75,1,2.5]}),p('Worry.brows',1.05,.10,.26,2.0),p('LidTight',.22,.2,.3,.9),p('Surprise.lids',.95,.09,.10,.9,{then:[.72,.9,2.2]}),p('LidWide',.55,.09,.10,.8,{then:[.6,.9,2.2]}),p('MouthStretch',.85,.10,.24,1.1,{then:[.65,1,2.2],uneven:.12}),
      p('Surprise.jaw',.36,.06,.18,.6,{then:[.4,.8,1.8]}),p('Worry.lips',.35,.2,.4,.9),p('NostrilsWide',.8,.08,.2,.8,{then:[.6,1,2]})],
    head:[{pitch:-3,forward:-2.0,yaw:-2},.05,.16,1.6],breath:{rate:2.1,deep:.55,hold:1.5},shoulders:.8,gaze:1,blink:[.2,.8],wide:[.2,2.5],still:.9,shiver:.5,sway:.08,
    when:[[0,L=>L.blink(L.t,.95,.6)],[.12,look(7,-1,1)],[2.6,look(-8,2,1)],[3.1,look(7,-1,1)]],now:[[1.6,3.4,look(-7,3,1,.35)],[7,14,L=>L.gulp()]],end:L=>{L.sigh(1.6);L.blink(L.t+.25);L.blink(L.t+.6);L.gulp(L.t+1.2)}},
  // Sadness is slow. The eyes sink first and stop seeing, the brows follow, the mouth last. Then a swallow, a chin that is hard to hold, a look up.
  Sadness:{face:[p('Sad.brows',.85,.35,1.3,2.4,{uneven:.1,lag:.08}),p('Sad.lids',.8,.25,1.4,1.6),p('Sad.face',.55,.9,1.7,2.0),p('Sad.lips',.55,1.0,1.6,1.8),p('Sad.jaw',.5,1,1.5,1.5),p('BrowInnerUp',.30,.3,1.2,2.2)],
    head:[{pitch:6,roll:3,yaw:3,forward:-.4},.3,1.9,2.4],breath:{rate:.85,deep:.9},shoulders:-.6,gaze:.85,blink:[.9,1.55],droop:.10,still:.3,tears:1,sway:.12,trace:['Sad.brows',.18,5],
    when:[[.05,look(9,16,.95)],[2.4,L=>L.gulp()],[4.2,'tremble'],[5.4,look(0,1,.8,1.6)],[5.5,move('LipsIn',.45,.4,.9,.7)]],
    now:[[6,13,L=>L.gulp()],[5,11,'tremble'],[8,18,L=>L.sigh(1.9)],[5,10,look(0,1,.8,1.7)],[6,12,move('LipsIn',.4,.4,.9,.8)]],end:L=>{L.sigh(1.5);L.blink(L.t+.3)}},
  Worry:{face:[p('Worry.brows',1,0,.55,1.3,{uneven:.14}),p('Worry.lids',1,.05,.45,.9),p('Worry.face',.8,.15,.7,1.1),p('Worry.lips',.8,.25,.6,.9),p('Worry.jaw',.8,.3,.5,.7)],
    head:[{pitch:2,forward:1.0,roll:3},.1,.8,1.3],breath:{rate:1.2,deep:.85},gaze:.5,blink:[1.35,1],sway:.14,
    now:[[2,5,look(9,5,.8,.7)],[4,9,move('LipsIn',.5,.3,.7,.5)],[5,10,move('CornerIn',.45,.35,.6,.6,1)],[9,18,L=>L.gulp()]]},
  // Anger that is held: everything stops, the eyes lock, the brows come down fast. Lips and jaw set. In the end she looks away and lets the air out.
  Anger:{face:[p('Anger.brows',1,0,.26,1.9,{lag:.03}),p('Anger.lids',1,.08,.24,1.2),p('Anger.face',1,.16,.5,1.3),p('Anger.lips',1,.25,.5,1.1),p('Anger.jaw',1,.25,.5,1.0),p('LipsIn',.34,.5,.6,.8),p('NostrilsWide',.45,.2,.3,1.0),p('LidTight',.18,.15,.3,.9),p('ChinUp',.14,.6,.7,.9)],
    head:[{pitch:4.5,forward:1.2},.15,.7,1.4],breath:{rate:1.15,deep:1.5,nose:1},gaze:1,blink:[.25,1],still:.8,sway:.10,
    when:[[.05,look(0,0,1)],[2.2,move('LipsIn',.35,.25,.9,.6)]],now:[[2.5,6,move('LipsIn',.35,.25,.8,.6)],[3,7,move('BrowDown',.22,.2,.6,.8)],[4,9,move('LidTight',.3,.2,.7,.6)]],end:both(look(18,9,.95,1.5),L=>{L.sigh(1.7);L.blink(L.t+.1)})},
  Disgust:{face:[p('Disgust.face',1,0,.30,.7,{uneven:.14,then:[.55,.9,2]}),p('Disgust.brows',1,.05,.28,.9,{then:[.6,.9,2]}),p('Disgust.lids',1,.05,.26,.7,{then:[.6,.9,2]}),p('Disgust.lips',1,.05,.34,.6,{then:[.5,.9,2]}),p('Disgust.jaw',1,.08,.34,.6,{then:[.4,.9,2]})],
    head:[{pitch:-3,yaw:-8,forward:-1.2,roll:-2},.08,.40,1.2],breath:{rate:1,deep:.7,hold:1.1},gaze:.7,blink:[1,1.2],sway:.12,trace:['CornerDown',.12,2],
    when:[[.9,look(-14,6,.9,1.2)],[.5,L=>L.blink(L.t,.7)]],now:[[3,7,move('NoseWrinkle',.45,.2,.35,.6)],[4,8,look(-12,6,.9,.9)]],end:L=>{L.shaking(3,2);L.sigh(1.2)}},
  // Contempt is one-sided and cold: a corner tightens, the lids sink, the head tips back, and the look travels down and away.
  // Built on the person's own one-sided smile, so its folds come along; the eyes have no part in it.
  Contempt:{like:'Smirk',face:[p('Smirk.face',1,0,.55,.9,{uneven:0}),p('Smirk.lips',1,.05,.5,.8,{uneven:0}),p('CornerIn',.55,.1,.5,.9,{one:1}),p('NoseWrinkle',.45,.12,.45,.8,{one:1}),p('BrowOuterUp',.45,.25,.5,1.0,{one:1}),p('CornerDown',.22,.2,.6,.8,{one:-1}),p('LidTight',.28,.1,.5,.9),p('ChinUp',.22,.2,.6,.8)],
    head:[{pitch:-5.5,yaw:-5,roll:-2,forward:-.6},.1,.9,1.3],breath:{rate:.9,deep:1,nose:.6},gaze:.95,blink:[.5,1.9],droop:.16,still:.5,sway:.06,
    when:[[.05,look(0,0,1)],[1.3,L=>L.blink(L.t,1,1.9)],[1.9,look(0,14,1,.8)],[2.8,look(0,0,1)],[3.9,look(-20,3,1,1.4)],[1.6,L=>L.puff(1,.35)]],now:[[4,9,look(-19,4,1,1.3)],[5,11,move('CornerIn',.35,.3,.6,.7,1)]]},
  // Interest is the mildest and most worn of all: eyes a little wider, head forward and tilted, and small nods.
  Interest:{face:[p('BrowOuterUp',.38,0,.45,1.1,{uneven:.18}),p('BrowInnerUp',.30,.05,.5,1.1),p('LidWide',.42,.02,.35,.9),p('Smile.face',.18,.3,.9,1.5),p('LipsForward',.07,.4,.8,.9),p('JawOpen',.016,.5,.9,.8)],
    head:[{roll:6,pitch:1.5,forward:1.8,yaw:2},.12,1.0,1.4],breath:{rate:1,deep:.95},gaze:.85,blink:[.7,1],sway:.18,
    when:[[.05,look(0,0,.95,4)],[1.4,both(nod(2.6),move('BrowOuterUp',.25,.18,.2,.5))]],now:[[6,9,look(0,0,.9,3.5)],[2.4,5.5,L=>L.nodding(1.8+1.2*L.random(),1+Math.floor(2*L.random()))],[3,7,move('BrowOuterUp',.26,.18,.25,.6)],[6,13,move('Smile.face',.22,.5,.8,1.2)]]},
  // Doubt starts in the eyes. They narrow, then one brow goes up, then the mouth pulls aside.
  Doubt:{like:'Doubt',face:[p('LidTight',.42,0,.40,.8,{then:[.6,1.6,3]}),p('Doubt.brows',1.2,.35,.45,1.0,{uneven:0,then:[.85,1.8,3.2]}),p('Doubt.lids',1.1,.35,.45,.9,{uneven:0}),p('Doubt.face',1.2,.55,.6,.9,{uneven:0}),p('Doubt.lips',1.2,.55,.6,.9,{uneven:0}),p('BrowDown',.3,.4,.5,.9,{one:-1}),p('ChinUp',.35,.6,.6,.8)],
    head:[{roll:-5,yaw:-7,pitch:-1.5,forward:-.4},.25,.8,1.2],gaze:.9,blink:[.8,1.1],sway:.10,
    when:[[.05,look(0,0,1)],[1.9,look(-13,-5,.9,.9)],[2.9,move('LipsForward',.20,.35,.5,.6)]],now:[[3.5,8,look(-13,-6,.9,.9)],[4,9,move('LidTight',.3,.3,.6,.6)],[5,10,move('LipsForward',.18,.4,.5,.6)]]},
  // Embarrassment runs in a known order: eyes down, lips pressed on a smile that comes anyway, crooked, the head turned away, and a glance up to see.
  Embarrassment:{face:[p('LipsIn',.62,.65,.32,.5,{then:[.55,1.9,2.8]}),p('CornerIn',.45,.65,.35,.6),p('Smile.face',.62,1.15,.60,2.0,{uneven:.38,lag:.09,then:[.7,2.4,4]}),p('Smile.lids',.5,1.25,.6,1.2),p('CornerDown',.20,.9,.4,.6),p('BrowInnerUp',.32,.5,.6,1.4)],
    head:[{yaw:11,pitch:9,roll:3},.95,.9,1.7],breath:{rate:1.2,deep:.8},shoulders:.3,gaze:.95,blink:[1.7,1],still:.1,sway:.18,trace:['Smile.face',.2,4],
    when:[[.05,look(15,15,1)],[.5,L=>L.blink(L.t)],[2.7,both(look(2,1,1,.65),move('BrowInnerUp',.35,.2,.4,.5))],[4.6,both(look(0,1,1,.9),move('Smile.face',.2,.3,.6,1))]],now:[[3,6,both(look(1,1,1,.7),move('BrowInnerUp',.35,.2,.4,.5))],[5,10,move('LipsIn',.35,.25,.6,.5)],[5,9,look(-8,17,1,.9)]]},
  // Tiredness lives in the lids: they sink, are pulled up again with the brows, and shut for longer. Now and then a yawn behind closed lips.
  Tiredness:{face:[p('CornerDown',.16,.3,1.8,1.6),p('JawOpen',.014,.6,2,1.2),p('BrowOuterUp',.16,.8,1.6,1.6),p('LidTight',.08,.3,1.5,1.2)],
    head:[{pitch:4,roll:2.5,forward:-.5},.4,2.6,2.0],breath:{rate:.8,deep:1.2},shoulders:-.5,gaze:.6,blink:[1.35,2.4],droop:.34,sinking:1,still:.35,tears:.35,sway:.1,
    when:[[.1,look(3,9,.7)],[3.2,'sink']],now:[[5,10,'sink'],[13,26,'yawn'],[6,12,look(-8,11,.8,2.2)],[15,30,L=>L.sigh(1.9)]]}
}
// Names from the first round, and what a line of speech may ask for.
export const ALSO={Smile:'Warmth',SmileTeeth:'Joy',Laugh:'Laughter',Sad:'Sadness'}
// Faces that are only a face, for whoever asks for them by name.
// Nothing amusing crosses the mind in the first ones: a polite smile that reaches the eyes is another feeling. And no frown crosses the second ones.
const GRAVE=new Set(['Polite smile','Surprise','Fear','Sadness','Worry','Anger','Disgust','Contempt','Tiredness']),BRIGHT=new Set(['Warmth','Joy','Polite smile','Holding back a laugh','Laughter'])
const plain={Kiss:all('Kiss',1,0,.40,.55),Frown:all('Frown',1,0,.55,.8),Scrunch:all('Scrunch',1,0,.32,.6),Yawn:all('Yawn',1,0,1.3,1.6),Smirk:all('Smirk',1,0,.55,.9)}
const known=n=>FEELINGS[n]??(plain[n]&&{face:plain[n],sway:.1})
export const NAMES=Object.keys(FEELINGS)

export class Feelings{
  constructor(life,random=Math.random){Object.assign(this,{life,random,on:new Map(),muscles:new Map()})}

  // The recorded face includes its own reaction. Let the previous
  // expression fade without queuing a blink, sigh or glance over it.
  giveWay(){
    for(const f of this.on.values()){
      if(f.gone<0)f.gone=0
      f.glance=f.look=null
      f.filmed=true
    }
  }

  // Feel one thing, or several at once: feel('Joy', .8), feel({Joy: .5, Surprise: .3}). Nothing, or feel(null): let go of everything.
  feel(mood,strength=1){
    const want={},mix_=typeof mood==='string'?{[mood]:strength}:mood??{}
    for(const [n,k] of Object.entries(mix_)){const name=ALSO[n]??n;if(k>.001&&known(name))want[name]=clamp(k)}
    for(const [n,f] of this.on)if(!(n in want)&&f.gone<0){f.gone=0;f.look=f.glance;known(n).end?.(this.life,f)}
    let fresh=false,wide=null
    for(const [n,k] of Object.entries(want)){
      const f=this.on.get(n)
      if(f&&f.gone<0){f.strength=k;continue}
      fresh=true
      const {random}=this,F=known(n)
      wide??=F.wide
      // No two are alike: faster or slower, each part a little stronger or weaker, and the leading side is mostly this person's usual one.
      this.on.set(n,{name:n,strength:k,level:f?.level??0,age:0,gone:-1,side:F.like?this.life.sides?.[F.like]??1:(random()<.78?1:-1)*this.life.habit,speed:.85+.35*random(),jitter:F.face.map(()=>.88+.24*random()),drift:F.face.map(()=>6.28*random()),
        next:(F.now??[]).map(([a,b])=>a+(b-a)*random()),done:0,look:null,glance:null})
    }
    const {life}=this,t=life.t
    if(fresh)life.letGo()
    if(wide)life.wide=[t+wide[0],t+wide[1]]
    else if(fresh&&this.random()<.55){life.blink(t+.03);life.wide=[t+.1,t+.9]} // a change of heart is often a blink, and one is enough
  }

  muscle(what){let m=this.muscles.get(what);if(!m){const [shape,channel]=what.split('.');m={shape,channel:channel?CHANNELS.indexOf(channel):-1,x:[0,0],v:[0,0],to:[0,0],rise:.4,fade:.6};this.muscles.set(what,m)}return m}

  step(dt,t){
    const {life,on,muscles,random}=this,wish=life.bearing={look:{yaw:0,pitch:0,hold:0},head:{pitch:0,yaw:0,roll:0,forward:0},rate:1,deep:1,hold:0,nose:0,shoulders:0,still:0,blink:1,slow:1,droop:0,shiver:0,tears:0,grave:0,bright:0,pace:[.6,.9]}
    for(const m of muscles.values())m.to[0]=m.to[1]=0
    let best=-1
    for(const [n,f] of on){
      const F=known(n),k=f.strength,going=f.gone>=0,s=f.age*f.speed
      f.age+=dt;if(going)f.gone+=dt
      f.level+=((going?0:k)-f.level)*(1-Math.exp(-dt/(going?.7:.35)))
      // ---- the face
      F.face.forEach((q,i)=>{
        const m=this.muscle(q.what),lead=f.side>0?0:1
        for(let side=0;side<2;side++){
          const first=side===lead,since=s-q.at-(first?0:q.lag)
          if(since<0||(going&&f.gone>q.stay)||(q.one&&(q.one>0)!==first))continue
          let v=q.size*f.jitter[i]*(q.above?k*clamp((k-q.above)/(1-q.above)*1.4):k)*(q.one||first?1:1-q.uneven)
          if(q.then)v*=mix(1,q.then[0],ease(q.then[1],q.then[2],since))
          if(F.sway&&since>1)v*=1+F.sway*ease(1,2.5,since)*(Math.sin(.9*s+f.drift[i])*.6+Math.sin(2.3*s+1.7*f.drift[i])*.4)
          m.to[side]+=v;m.rise=q.rise/f.speed;m.fade=q.fade/f.speed
        }
      })
      // ---- what is left of it for a while
      if(going&&!f.filmed&&F.trace){const [what,size,secs]=F.trace;if(f.gone<secs*(.6+.8*f.jitter[0]-.5)){const m=this.muscle(what);m.to[0]=Math.max(m.to[0],size*k);m.to[1]=Math.max(m.to[1],size*k*.9)}}
      // ---- what happens
      if(!going){
        const {when=[],now=[]}=F
        if(!f.order)f.order=[...when].sort((a,b)=>a[0]-b[0])
        while(f.done<f.order.length&&s>=f.order[f.done][0])this.act(f.order[f.done++][1],f)
        now.forEach(([a,b,g],i)=>{if(f.age>f.next[i]){this.act(g,f);f.next[i]=f.age+a+(b-a)*random()}})
      }
      // ---- eyes, head and breath go along
      const e=f.level
      if(f.look?.until&&f.age>f.look.until)f.look=f.glance
      const l=going?(f.gone<1.6?f.look:null):f.look
      if(l&&l.hold*k>=best){const w=Math.min(1,.35+.85*k);best=l.hold*k;wish.look={yaw:w*l.yaw,pitch:w*l.pitch,hold:Math.min(1,l.hold*(.6+.6*k))}}
      else if(F.gaze&&best<0)wish.look.hold=Math.max(wish.look.hold,.5*F.gaze*e)
      if(F.head&&!going&&s>F.head[1]){
        const [h,,rise,fade]=F.head,b=F.back&&s>F.back[1]?F.back:null,g=b?b[0]:h
        for(const c in g)wish.head[c]+=k*(c==='yaw'||c==='roll'?f.side:1)*g[c]
        wish.pace=[b?b[2]:rise/f.speed,fade]
      }else if(F.head)wish.pace=[wish.pace[0],F.head[3]]
      const B=F.breath
      if(B){wish.rate*=mix(1,B.rate??1,e);wish.deep*=mix(1,B.deep??1,e);wish.nose=Math.max(wish.nose,(B.nose??0)*e);if(B.hold&&!going&&s>.12&&s<B.hold)wish.hold=Math.max(wish.hold,ease(.1,.5,k))}
      wish.shoulders+=(F.shoulders??0)*e;wish.still=Math.max(wish.still,(F.still??0)*e);wish.shiver=Math.max(wish.shiver,(F.shiver??0)*e);if(GRAVE.has(n))wish.grave=Math.max(wish.grave,e);if(BRIGHT.has(n))wish.bright=Math.max(wish.bright,e);wish.tears=Math.max(wish.tears,(F.tears??0)*e*ease(2,7,f.age))
      if(F.blink){wish.blink*=mix(1,F.blink[0],e);wish.slow=Math.max(wish.slow,mix(1,F.blink[1],e))}
      wish.droop=Math.max(wish.droop,(F.droop??0)*e)
      if(going&&f.level<.004&&f.gone>7)on.delete(n)
    }
    // ---- muscles speed up, slow down and barely overshoot
    const h=Math.min(dt,.05)/3
    for(const m of muscles.values())for(let i=0;i<2;i++){
      const to=m.to[i],up=to>=m.x[i],w=3.36/(up?m.rise:m.fade),z=up?.82:1
      for(let j=0;j<3;j++){m.v[i]+=h*(w*w*(to-m.x[i])-2*z*w*m.v[i]);m.x[i]+=h*m.v[i]}
      if(!to&&Math.abs(m.x[i])<2e-4&&Math.abs(m.v[i])<1e-3)m.x[i]=m.v[i]=0
    }
  }

  act(g,f){
    const {life:L}=this,k=f.strength
    if(typeof g==='function')return g(L,f)
    if(g==='leak'){ // the smile gets away for a moment, air bursts out of the nose, and the lips catch it again
      L.gesture('Smile.face',.42*k,{up:.22,hold:.25+.3*L.random(),down:.55});L.gesture('CheekUp',.3*k,{up:.2,hold:.4,down:.6});L.puff(1+Math.floor(3*L.random()),.55*k)
      L.gesture('LipsIn',.35*k,{up:.15,hold:.3,down:.4,at:.45});if(L.random()<.35)L.gesture('Smile.lips',.6*k,{up:.12,hold:.12,down:.25,at:.1})
    }
    if(g==='tremble')for(let i=0;i<4+Math.floor(3*L.random());i++)L.gesture('ChinUp',(.18+.16*L.random())*k,{up:.07,hold:.02,down:.09,at:i*(.15+.05*L.random())})
    if(g==='sink'){ // the lids go down by themselves, and are pulled up again
      const secs=1.4+1.6*L.random();L.gesture('droop',(.32+.22*L.random())*k,{up:secs,hold:.25+.5*L.random(),down:.28});L.gesture('nod',4.5*k,{up:secs,hold:.3,down:.35});L.gesture('BrowOuterUp',.42*k,{up:.25,hold:.5,down:1.2,at:secs+.3})
    }
    if(g==='yawn'){
      L.gesture('JawOpen',.17*k,{up:1.3,hold:.9,down:.7});L.gesture('LipsIn',.75*k,{up:.9,hold:1.3,down:.6});L.gesture('ChinUp',.45*k,{up:1.0,hold:1.1,down:.6});L.gesture('NostrilsWide',1.1*k,{up:.8,hold:1.3,down:.6})
      L.gesture('LidTight',.75*k,{up:1.1,hold:1.0,down:.5});L.gesture('BrowInnerUp',.5*k,{up:1.0,hold:1.0,down:.8});L.gesture('droop',.45*k,{up:1.2,hold:.9,down:.5});L.sigh(2.3);L.blink(L.t+3.1);L.blink(L.t+3.5)
    }
  }
  // How much of each feeling there is right now, for whoever goes along with it: blood, tears, posture.
  felt(out={}){for(const n in out)out[n]=0;for(const [n,f] of this.on)out[n]=f.level;return out}
}
