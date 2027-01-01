// What goes with words: her own, and those of somebody she listens to. One line in, a list of things to do and when, before the first word is heard.
//
// Measured on nine filmed lines of two people (43 stressed vowels): the head rises .6 degrees a tenth of a second before the middle of the vowel, then
// drops; the drop is 1.2 degrees in the middle, 80% of them between .25 and 3.3, lowest .12 s after. Within a line the head turns over 6 to 13 degrees
// and nods over 4 to 9. Speakers begin looking away, look back about .75 s in, and end on the listener (Ho, Foulsham and Kingstone 2015).
// Which gesture goes with which word is a short list by eye.

import {clamp} from './rig.js'
import {bell} from './motion.js'
import {BEAT} from './arms.js'
import {recordedPosture} from './shoulders.js'

export const textOf=take=>take.words.map(([a,b,from,to])=>({text:take.text.slice(a,b).toLowerCase().replace(/[^\p{L}'’]/gu,''),from,to}))
export const stresses=take=>take.sounds.filter(s=>s[3]).map(([,a,b,much])=>({t:(a+b)/2,from:a,to:b,much}))
// Stretches of talk between pauses, or between commas where the voice runs on.
export function phrases(take,gap=.22){
  const out=[],W=take.words
  textOf(take).forEach((w,i)=>{const p=out.at(-1),cut=i&&/[,.!?;:–]/.test(take.text.slice(W[i-1][1],W[i][0]));if(p&&w.from-p.to<gap&&!(cut&&p.to-p.from>.5)){p.to=w.to;p.words.push(w)}else out.push({from:w.from,to:w.to,words:[w]})})
  for(const p of out)p.stresses=stresses(take).filter(s=>s.t>=p.from-.05&&s.t<=p.to+.05)
  return out
}

// Which movement a word asks for.
const NO=/^(no|not|never|nobody|nothing|don't)$/
const MEANS=[
  [/^(i|me|my|mine|myself)$/,{self:1.1,open:.5}],[/^(you|your|yours|you'd|you're)$/,{offer:1.6,open:.4}],[/^(all|every|everything|everybody|always|big|above|far|huge|long|five|years)$/,{wide:1.4,size:.7}],
  [/^(no|not|never|nobody|nothing|don't|enough|stop|can't|won't)$/,{stop:1.2,away:1}],[/^(one|two|three|single|first|second|once)$/,{count:1.5}],[/^(maybe|think|believe|perhaps|help|show|let|together)$/,{offer:1.1,open:.9,draw:.5}],
  [/^(here|this|that|there|back|away|moved|move)$/,{away:.9,offer:.9}],[/^(welcome|friend|come|please|thanked|thank)$/,{open:1.4,offer:.8}]
]
const PLAIN={open:1,beat:1.1,offer:.6,size:.5,draw:.55,away:.35}

// Feelings change how much of all this there is: tempo, size of gestures, how readily she meets the eye, how far down she looks when she looks away (degrees),
// how much the head moves. Faces, bowed heads and held breath come from the expressions; this is only what is left to do for the rest of the body. By eye.
const CALM={tempo:1,size:1,meet:1,low:0,head:1}
const MANNER={
  Warmth:{meet:1.15,head:1.05},Joy:{tempo:1.14,size:1.2,meet:1.1,head:1.25},'Polite smile':{size:.9,meet:1.05,head:.95},'Holding back a laugh':{tempo:1.1,size:.7,meet:.7,head:1.1},Laughter:{tempo:1.2,size:1.1,meet:.9,head:1.2},
  Surprise:{tempo:1.15,size:1.1,meet:1.2,head:1.1},Fear:{tempo:1.1,size:.5,meet:.9,head:.8},Sadness:{tempo:.68,size:.35,meet:.45,low:6,head:.62},Worry:{tempo:1.05,size:.6,meet:.7,low:2,head:.9},Anger:{tempo:1.18,size:1.1,meet:1.35,head:.95},
  Disgust:{tempo:.95,size:.8,meet:.8,head:.9},Contempt:{tempo:.9,size:.8,meet:.9,head:.9},Interest:{tempo:1.05,meet:1.2,head:1.05},Doubt:{tempo:.9,size:.8,meet:.9},Embarrassment:{size:.6,meet:.5,low:5,head:.9},Tiredness:{tempo:.7,size:.5,meet:.7,low:4,head:.6}
}
const OLD={Smile:'Warmth',SmileTeeth:'Joy',Laugh:'Laughter',Sad:'Sadness'}
export function manner(levels){ // levels: {Sadness: .75, …}
  const m={...CALM};let left=1
  for(const [k,v] of Object.entries(levels??{})){const o=MANNER[OLD[k]??k];if(!o||!(v>.02))continue;const w=Math.min(left,clamp(v/.8));left-=w;for(const q in m)m[q]+=w*((o[q]??CALM[q])-CALM[q])}
  return m
}

// What is left of a feeling when the last word is said. By eye.
const LEFT={Joy:{Warmth:.5,Interest:.2},Laughter:{Joy:.4,Warmth:.3},Warmth:{Warmth:.3,Interest:.3},Sadness:{Sadness:.4},Anger:{Anger:.32}}

// Her own line. Times count from the first sample of the recording; everything before 0 happens while she breathes in.
export function speaking(take,random,{lead=.42,style=CALM,hands=1,deck=null,film=null,time=0}={}){
  const P=phrases(take),cues=[],seen=take.face?/^(hold|dip|brow|shake|blink|swallow)$/:null // a line whose face was filmed brings its own head, brows and blinks
  const carried=recordedPosture(take)?/^(lean|gesture|beat|sink|start)$/:null
  const add=(t,what,more={})=>{const c={t,what,...more};if(!seen?.test(what)&&!carried?.test(what))cues.push(c);return c},end=take.seconds,effort=take.effort??1
  if(!P.length)return cues
  // A measured closure drives the lids directly. Triggering the idle blink
  // as well would decide duration and fullness a second time, at random.
  if(seen&&!take.face.blinkTrack?.length)for(const t of take.face.blinks??[])cues.push({t:t-.12,what:'blink'})
  // ---- breath: in before the line and in every pause long enough
  // The recording says when one hears her draw breath; the ribs start a little sooner. Without that: before the line, and in every pause long enough.
  if(take.breaths?.length)for(const [a,b] of take.breaths){const next=P.find(p=>p.from>b-.05)??P[0];add(Math.max(-lead,a-.10),'breathe',{seconds:next.to-next.from,T:b-Math.max(-lead,a-.10)+.02})}
  else{add(-lead,'breathe',{seconds:P[0].to-P[0].from,T:lead+P[0].from-.04});P.slice(1).forEach((p,i)=>{const gap=p.from-P[i].to;if(gap>.3)add(P[i].to+.04,'breathe',{seconds:p.to-p.from,T:gap-.08})})}
  for(const p of P)add(p.from,'exhale',{seconds:p.to-p.from})
  for(const [a,b] of take.laughs??[])add(a,'laugh',{until:b,ha:(take.ha??[]).filter(t=>t>=a&&t<=b).map(t=>t-a)})
  // ---- eyes: away while the thought forms, then on the listener; now and then away at a pause; on the listener at the end
  // A cry, an order and a laugh are not thought up: they go straight into the other one's face.
  const blurted=/^[^.,;:?]*!/.test(take.text)||(take.feel?.Anger??0)>.3||!!take.laughs?.length,shuts=take.face?.blinks?.find(t=>t>P[0].from-.3&&t<P[0].from+.8)
  // With a filmed face the eyes come back behind the lids, if the film has a blink there.
  const back=seen?shuts!=null?Math.max(shuts-.02,.35-lead):P[0].from+.1+.5*random():P[0].from+.45+.8*random(),turn=!blurted&&random()<(seen?.8:.72)/style.meet&&end>1.6
  if(take.face?.gaze?.length){
    // The film supplies the gaze. Settle the idle gaze on the listener
    // under it so there is no stray glance as control comes back.
    add(-lead,'meet');add(Math.max(back+.1,end-.42),'meet',{hold:2.8+2.4*random()})
  }else if(seen){
    if(turn){add(-lead+.02+.1*random(),'think',{until:back,brief:true});add(back,'meet')}else add(-lead,'meet')
    P.slice(1).forEach((p,i)=>{if(p.from>back+1.2&&p.from<end-1.1&&random()<.4/style.meet){add(P[i].to-.12+.1*random(),'glance');add(p.from+.2+.4*random(),'meet')}})
    add(Math.max(back+.1,end-.42),'meet',{hold:2.8+2.4*random()})
  }else if(turn){add(-lead+.02+.1*random(),'think',{until:back});add(back,'meet')}else add(-lead,'meet')
  if(!seen)P.slice(1).forEach((p,i)=>{if(p.from<end-1.1&&random()<.5/style.meet){add(P[i].to-.12+.1*random(),'glance');add(p.from+.25+.5*random(),'meet')}else if(random()<.45)add(P[i].to+.05+.1*random(),'blink')})
  // Nobody talks into somebody's eyes for four seconds on end: in a long stretch they wander off once and come back.
  if(!seen)for(const p of P)if(p.to-p.from>1.7&&random()<.62/style.meet){const a=Math.max(back+.5,p.from+(.3+.3*random())*(p.to-p.from)),b=a+.45+.75*random();if(b<end-.5){add(a,'glance');add(b,'meet')}}
  if(!seen){add(Math.max(back+.1,end-.42),'meet',{hold:2.4+2.2*random()});if(random()<.75)add(end+.06+.2*random(),'blink')}
  if((take.feel?.Sadness??0)>.9)add(end+.45+.4*random(),'swallow') // near tears
  // A camera take already includes the reaction and release. A second
  // scripted expression after that would also change the next entrance.
  const [said,much]=Object.entries(take.feel??{}).sort((a,b)=>b[1]-a[1])[0]??['Warmth',.3]
  if(take.face?.capture?.clock!=='camera')add(end+.4+.9*random(),'glow',{mix:Object.fromEntries(Object.entries(LEFT[said]??LEFT.Warmth).map(([k,v])=>[k,v*clamp(much/.6,.5,1.2)])),lasts:said==='Warmth'?1.7+1.6*random():2.7+2.6*random()})
  // ---- head: another way of holding it for each phrase, a dip on the stressed words
  P.forEach((p,i)=>{
    const long=p.to-p.from,turns=long>1.7?[p.from-.12,p.stresses.find(s=>s.t>p.from+.4*long)?.from??p.from+.5*long]:[p.from-.12],k=style.head
    turns.forEach(t=>add(t,'hold',{side:3.4*k*bell(random),up:1.2*k*bell(random),roll:2.0*k*bell(random),T:.42+.3*random()}))
    const top=Math.max(...p.stresses.map(s=>s.much),0)
    for(const s of p.stresses){
      if(random()<(s.much>=top-.01?.95:.62))add(s.t,'dip',{size:clamp(1.25*Math.exp(.62*bell(random))*(.55+.75*s.much)*k*(effort>1.2?1.15:1),.25,4.4)})
      if(random()<.20+.30*s.much*(s.much>=top-.01?1:.3))add(s.from-.05,'brow',{size:(.22+.38*s.much)*k,span:.26+.22*random(),down:(take.feel?.Anger??0)>.3})
    }
    const no=p.words.find(w=>NO.test(w.text));if(no&&random()<.55)add(no.from-.05,'shake',{size:(2.2+1.6*random())*k,turns:2+Math.floor(2*random())})
    if(i===P.length-1)add(p.to-.1,'hold',{side:1.5*bell(random),up:-.6,roll:1.6*bell(random),T:.6})
  })
  // ---- hands: one movement for a thought, there when its strongest word comes, kept until the thought is over
  const size=hands*style.size*(.75+.45*(effort-.8)/.5),chance=hands?clamp(.30+.42*size,0,.95):0
  const taken=new Set();let last=-1,busy=-1,prev=null // when the last stroke came, and in which phrase; and what it was, if it was filmed
  P.forEach((p,i)=>{
    if(p.to-p.from<.35||!p.stresses.length||random()>chance)return
    const wants={...PLAIN};let hit=null
    for(const w of p.words)for(const [re,o] of MEANS)if(re.test(w.text)){const s=p.stresses.find(s=>s.t>=w.from-.02&&s.t<=w.to+.02);for(const k in o)wants[k]=(wants[k]??0)+o[k]*(s?1.5:.55);if(s&&(!hit||s.much>hit.much))hit=s}
    hit??=p.stresses.reduce((a,b)=>b.much>a.much?b:a)
    const stroke=(hit,size,given=null)=>{
      // What was filmed comes first, as long as it is fresh; a film that would have to run half as fast again is left out.
      const at=time+hit.t*.01,goes=given?null:film?.after(prev?.cut,hit.t-last,at,taken)??null
      if(goes){ // the film goes on
        prev.more=true;taken.add(goes);const start=Math.max(last+.02,hit.t-goes.T-.03)
        prev=add(start,'gesture',{name:goes.names[0],cut:goes,T:hit.t-.03-start,size:prev.size,until:p.to});last=hit.t;return
      }
      const likes=film?Object.fromEntries(Object.entries(wants).map(([k,w])=>[k,film.has(k,at,taken)?3*w:w])):wants,name=given?given.names[0]:deck?deck.pick(likes,at,40):'open'
      let cut=given??film?.pick(name,at,random,taken)??null,T=(cut?clamp(cut.T,.3,1.2):clamp(.50+.26*random(),0,.9))/Math.sqrt(style.tempo),start=Math.max(hit.t-T-.03,last+.12,-lead+.06)
      if(cut&&hit.t-.03-start<cut.T/1.5)cut=null
      const cue=add(start,'gesture',{name,cut,T:Math.max(.26,hit.t-.03-start),size:clamp(size*(.75+.5*random()),.3,1.3),until:p.to});last=hit.t;prev=cut?cue:null
    }
    // Two movements that belong together rather than one, if there is a stress before the word at the right distance.
    const pair=film&&random()<.75?film.before(p.stresses.filter(s=>s.t>last+.5&&s.t<hit.t-.25),hit.t,wants,time,random,taken):null;if(pair){taken.add(pair[0]);stroke(pair[1],size,pair[0])}
    stroke(hit,size)
    // A long thought gets a second movement, a smaller one, on a word that comes well after the first.
    for(const s of p.stresses)if(film?.after(prev?.cut,s.t-last,time+s.t*.01,taken)&&random()<.8)stroke(s,size)
    const more=p.stresses.find(s=>s.t>last+1.05);if(more&&random()<.62)stroke(more,.7*size)
    for(const s of p.stresses)if(s.t>last+.28)add(s.t+.02-BEAT,'beat',{size:(.5+.8*s.much)*size})
    busy=i
    // Then the hands sink, half or all the way, unless the next thought takes them along.
    if(i<P.length-1)add(p.to-.05+.3*random(),'sink',{by:.35+.4*random()})
  })
  if(busy>=0)add(P[busy].to+(busy===P.length-1?.12:.5)+.4*random(),'rest')
  return cues.sort((a,b)=>a.t-b.t)
}

// What somebody else's feeling stirs in whoever listens: seldom the same one. Names as in feelings.js. And what the hands like to do meanwhile. By eye.
const STIRS={
  Joy:{face:{Joy:.5,Warmth:.35}},Laughter:{face:{Joy:.65}},Warmth:{face:{Interest:.5,Warmth:.3}},Surprise:{face:{Interest:.7}},
  Sadness:{face:{Worry:.5,Interest:.2},hands:{elbow:2.4,clasp:2.2,hip:0,thigh:.3}},Worry:{face:{Worry:.4,Interest:.3},hands:{elbow:1.8,clasp:1.6,hip:.2}},Fear:{face:{Worry:.55},hands:{elbow:2,clasp:2,hip:0}},
  Anger:{first:{Surprise:.35},face:{Worry:.45},hands:{elbow:2.6,clasp:1.6,hip:0,behind:0}},Tiredness:{face:{Interest:.3,Worry:.2}}
}
const strongest=feel=>Object.entries(feel??{}).sort((a,b)=>b[1]-a[1])[0]?.[0]??'Warmth'

// Somebody else's line: she looks at them, holds her head for it, nods where a thought of theirs ends, stirs at an important word, and lets it show on her face what the
// words do to her, a moment after they were said. film: when she blinks and where she looks in a film in which she listens to such a line; face and head come from that too, and what
// the words stir only shows once the film has faded.
export function listening(take,random,film=null){
  const P=phrases(take),cues=[],seen=film?/^(hold|glance|nod|brow|warm|blink)$/:null,add=(t,what,more={})=>{if(!seen?.test(what))cues.push({t,what,...more})},end=take.seconds,feel=take.feel??{},sad=feel.Sadness??0,cross=feel.Anger??0,glad=Math.max(feel.Joy??0,feel.Laughter??0)
  if(!P.length)return cues
  const side=random()<.5?1:-1,heard=strongest(feel),stirs=STIRS[heard]??STIRS.Warmth,much=clamp(.55+.6*(feel[heard]??.4),.6,1.15),by=k=>Object.fromEntries(Object.entries(k).map(([n,v])=>[n,v*much]))
  add(-.2,'meet');add(.1+.25*random(),'hold',{side:1.5*bell(random),up:.4,roll:side*(3.2+2.4*random()),T:.7+.3*random()});add(.2+.3*random(),'lean',{by:cross>.3?-1.2-.8*random():1.2+1.1*random()})
  // ---- her face: open to it at first; then, once she has understood, what it stirs; and it lingers a while
  const hit=P[0].stresses.reduce((a,b)=>!a||b.much>a.much?b:a,null),later=P.flatMap(p=>p.stresses).find(s=>s.t>Math.max(1.1,.34*end))?.t??.4*end
  // A film that shows it by itself needs no help: then only what is left of it, as the film fades.
  const shown=(film?.shows??0)>.5
  if(!shown)add(stirs.first?(hit?.t??.3)+.18:.05,'feel',{mix:stirs.first??{Interest:.5}})
  add(shown?end+.1+.4*random():take.laughs?.length?Math.max(.5,take.laughs[0][0]+.3+.2*random()):stirs.first?(hit?.t??.3)+1.1:later+.25+.35*random(),'feel',{mix:by(stirs.face)})
  add(end+1.3+1.6*random(),'feel',{mix:null})
  add(.4+.6*random(),'settle',{likes:stirs.hands,within:.3+1.8*random()})
  if(cross>.3)add(P[0].from+.22,'start',{size:.6})
  P.forEach((p,i)=>{
    const strong=p.stresses.reduce((a,b)=>!a||b.much>a.much?b:a,null),done=i===P.length-1
    if(strong&&random()<.34)add(strong.t+.20+.12*random(),'brow',{size:.25+.3*random(),span:.5+.4*random(),inner:sad>.3||random()<.4,down:cross>.3})
    const nod=(done?.72:.42)*(cross>.3?.45:1)
    if(p.to-p.from>.4&&random()<nod)add(p.to+(done?.12:-.06)+.16*random(),'nod',{size:(sad?1.8:2.4)+1.8*random(),turns:random()<.5?1:random()<.7?2:3,f:sad?1.5:1.9+.6*random()})
    else if(random()<.6)add(p.to+.08+.15*random(),'blink')
    if(!seen&&!done&&p.to>1.2&&random()<.45){add(p.to+.05,'glance');add(p.to+.55+.6*random(),'meet')}
    if(!done&&i>0&&random()<.35)add(p.to+.1,'hold',{side:2*bell(random),up:.3,roll:-side*(2+3*random()),T:.8})
  })
  if(glad>.3)add(take.laughs?.[0]?.[0]??P[0].from+.5,'warm',{size:(take.laughs?.5:.35)+.25*random(),until:end+.8}) // a laugh is catching
  add(end+.25,'lean',{by:0})
  for(const t of film?.blinks??[])cues.push({t:t-.12,what:'blink'})
  for(const [from,to,left,down] of film?.looks??[])cues.push({t:from,what:'look',left,down},{t:to,what:'meet'})
  return cues.sort((a,b)=>a.t-b.t)
}

// Shapes of head movements, in degrees down from where the head is held. s: seconds from the middle of the vowel, or from the start.
const hump=(x,w)=>Math.exp(-x*x/(2*w*w))
export const dip=(s,size)=>size*(.56*hump(s-.125,.080)-.52*hump(s+.10,.062))
export const nod=(s,{size,turns,f})=>{const x=s*f;if(x<0||x>=turns)return 0;const k=Math.floor(x);return size*[1,.62,.38,.25][k]*Math.sin(Math.PI*(x-k))**2}
export const shake=(s,{size,turns,f=2})=>{const x=s*f;if(x<0||x>=turns)return 0;return size*Math.sin(2*Math.PI*x)*Math.sin(Math.PI*x/turns)**.6}
export const flash=(s,span)=>s<0||s>span+.5?0:s<.12?s/.12*(2-s/.12):s<.12+span*.4?1:Math.max(0,1-(s-.12-span*.4)/(span*.6+.2))**2
