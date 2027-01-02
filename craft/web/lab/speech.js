import {animationRoot} from './animation.js'
import {addSkull} from './presence/skull.js'
import {addShoulders} from './presence/shoulders.js'
import {observation,contact,SAMPLE_WIDTH} from './mouth/capture.js'
// A character that talks. The recording is the clock: every frame asks what is being heard at this instant, and lips, jaw and tongue are put where
// that sound needs them. How sounds become movement: speech/sounds.js. How movement becomes this face: speech/lips.js.
// How speech shares the mouth with moods and with the teeth: workspace/studies/FACE.md.

import {loadFace} from './face.js'
import {Filmed} from './speech/filmed.js'
import {reading} from './speech/readings.js'
import {recording} from './speech/recordings.js'
export {speaker as person} from './speech/recordings.js'
import {Listening,course,fitting} from './speech/hears.js'
import {Lips} from './speech/lips.js'
import {QUIET,Track} from './speech/sounds.js'

const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x))
const SHOWN=.022 // seconds from here until the picture is on the screen
const READY=.45  // seconds from being asked to the start of the recording: she looks at whom she speaks to. Then one hears her draw breath, for about half a second
const SOON=.25   // the same when she must not wait, or has just been speaking
const CLOSE_MM=3 // the teeth meet about this far above rest
const LAST=x=>clamp((x-.8)*5) // mouth's own contact step only has the last bit left to do; closing the same gap twice would come too soon
const TONGUE=['JawForward','TongueUp','TongueTeeth','TongueBack','TongueFront']

export async function attach(stage){
  const root=animationRoot(stage.id)
  const [book,data]=await Promise.all([recording(stage.id,(url,opts)=>fetch(root+url,opts)),loadFace(stage.id)])
  if(!book)throw Error(`“${stage.id}” has no voice yet. Give one in thrum_pipeline/sculpt/joint/speech/cast.json and build it.`)
  const {folder,script}=book,{body,meshes}=stage,{takes}=script
  const lips=new Lips(data.space,body.geometry.attributes.position.array,meshes.UpperTeethGums.geometry.attributes.position.array),{n,first,jawShape,jawMm}=lips
  const layer=stage.layer('speech'),mine=new Float64Array(n),mood=new Float64Array(n),out=new Float64Array(n),moving=new Float32Array(first+n),goal={},sounds=new Map()
  const now={talking:false,sound:'',loud:0,line:null,take:null,time:0,ends:0,head:null,blink:0,gaze:[0,0,0],shoulder:new Float64Array(6),skull:new Float64Array(10),film:0,alone:0} // head: how a filmed line holds it (up, left, tilted right, in degrees). film: how far a film has the face, 0 to 1. alone: how far whatever else was on it is gone
  let playing=null,shown=null,quiet=true,gone=false,teeth=meshes.UpperTeethGums.geometry

  // ---- Somebody has to show the face. If the expressions feature is not there, a private copy of it does, with nothing on its mind.
  // The mouth feature borrows one too. Two would collide, so with mouth there speech leaves it to mouth and speaks through the named values alone.
  let alone=null,coming=null
  const face=()=>stage.others.expressions??alone
  const borrow=()=>{coming??=import('./expressions.js').then(m=>stage.others.expressions||gone?null:m.attach(stage)).then(p=>{if(!p)return;if(stage.others.expressions||stage.others.mouth||gone){p.dispose();return}p.life.level=0;alone=p}).catch(e=>console.error('speech could not show the face',e)).finally(()=>{coming=null})}

  // ---- sound, placed at the mouth
  const P=body.geometry.attributes.position,places=data.space.about.places,between=[0,1,2].map(k=>(P.getComponent(places.rimUp3,k)+P.getComponent(places.rimLow3,k))/2),mouth=()=>stage.follow('Head',between)
  const audioBuffer=file=>{ // decoded once
    if(!sounds.has(file))sounds.set(file,(async()=>{const {context}=await stage.sound.ready;return context.decodeAudioData(await (await fetch(`${root}/lab/speech/${folder}/${file}`)).arrayBuffer())})().catch(e=>{sounds.delete(file);throw e}))
    return sounds.get(file)
  }

  // The face of the film that was made to a recording, if there is one: decoded once for each face that shows it.
  const films=new Map()
  function filmed(take){
    const about=take.face,ex=face()
    if(!about||!ex?.pick)return null
    let f=films.get(take)
    if(f?.by!==ex){
      f={by:ex,is:null};films.set(take,f)
      const pick=async()=>new Filmed(about,new Int16Array(await (await fetch(`${root}/lab/speech/${folder}/${about.file}?${about.samples}`,{cache:'no-cache'})).arrayBuffer()),x=>ex.pick(x),take)
      f.wait=pick().then(is=>{f.is=is}).catch(e=>console.error(`the filmed face of “${take.id}” is missing`,e))
    }
    return f
  }

  // What is left of a filmed face when its last word is said: it plays on to its end and fades. Cut short, it stands still and fades at once.
  let tail=null
  const leave=(film,t,since,more)=>{const row=new Float32Array(face().raw('film').length);tail={film,t,since,cut:false,heard:false,level:now.film,solo:now.alone/Math.max(now.film,1e-3),row,head:[...(now.head??[0,0,0])],...more}} // solo: how far it was alone on the face
  function linger(raw,head,share=1){ // adds a share of that to the face and to how the head is held; returns how much of it there is
    const t=tail.t+stage.time-tail.since,l=tail.cut?1-clamp((stage.time-tail.since)/.3):tail.film.level(t)
    if(l<=0){tail=null;return 0}
    if(!tail.cut)tail.film.read(t,tail.row)
    for(let k=0;k<raw.length;k++)raw[k]+=share*l*tail.row[k]
    const turn=tail.cut?tail.head:tail.film.head(t);for(let k=0;k<3;k++)head[k]+=share*turn[k]*(tail.cut?l:1)
    const at=tail.cut?tail.t:t,weight=share*l*(tail.cut?tail.level:1)
    tail.film.addGaze?.(at,share*l,now.gaze)
    addShoulders(tail.film.about?.shoulders,at,weight,now.shoulder)
    addSkull(tail.film.about?.skull,at,weight,now.skull)
    now.blink=clamp(now.blink+weight*(tail.film.blink?.(at)??0))
    if(!now.mouth)now.mouth=observation(tail.film.about?.mouth,at,weight,now.rim??=new Float32Array(SAMPLE_WIDTH),tail.film.about?.capture?.source)
    return share*l
  }
  function relax(dt){
    const ex=face(),raw=ex?.raw('film'),head=[0,0,0]
    raw?.fill(0);mine.fill(0)
    const l=raw?linger(raw,head):0
    if(!l){tail=null;rest();return}
    now.film=l;now.alone=l*tail.solo;hold(ex,now.alone,dt)
    for(const k in layer)layer[k]=0
    layer.Talk=l;for(let k=0;k<n;k++)mine[k]=raw[first+k]
    now.head=head
  }

  // ---- Listening. What somebody else says comes in frame by frame (hear); a film of her listening to something like it goes under it, and fades when it is over.
  let ear=null,lastHeard=null
  function hear(take,t){
    if(ear?.take!==take){
      if(playing)return // whoever has begun to answer does not begin to listen
      const about=fitting(script.hears,take,lastHeard),film=about&&filmed(about.line??={id:about.film,face:about,sounds:[],seconds:about.heard,feel:about.feel})
      endEar();ear={take,t,is:null};lastHeard=about;now.hears=about?{take,shows:about.shows??1,...course(about,take)}:null
      if(film){const mine=ear;film.wait.then(()=>{if(film.is)mine.is=new Listening(film.is,about,take,mine.t)})}
    }
    ear.t=t;ear.at=stage.time
  }
  function endEar(){if(ear?.is&&now.film>0)leave(ear.is,ear.t,ear.at,{heard:true});ear=null}
  function attend(dt){
    const ex=face(),raw=ex?.raw('film'),{is}=ear,t=ear.t+stage.time-ear.at
    if(!raw)return
    quiet=false
    const l=is.level(t),head=[...is.head(t)];is.read(t,moving)
    for(let k=0;k<raw.length;k++)raw[k]=l*moving[k]
    // The film begins with a face at rest. A smile of the line before goes off only as she takes in what is being said, and nobody knows that from the first word.
    const u=clamp((t-is.begin)/1.7),goes=1-u*u*(3-2*u),solo=tail?.solo??0,more=tail?linger(raw,head,goes):0
    if(goes<.004)tail=null
    now.film=clamp(l+more);now.alone=clamp(is.alone(t)+more*solo);now.head=head;hold(ex,now.alone,dt)
    for(const k in layer)layer[k]=0
    layer.Talk=now.film;for(let k=0;k<n;k++)mine[k]=raw[first+k]
  }

  function hush(cut){
    const p=playing
    if(!p)return
    playing=null
    const film=filmed(p.take)?.is,t=film&&p.clock?p.clock():NaN
    if(t<film?.end)leave(film,t,stage.time,{cut,...cut&&{row:Float32Array.from(face().raw('film'))}})
    if(p.source){
      if(cut){p.gain.gain.setTargetAtTime(0,p.context.currentTime,.012);try{p.source.stop(p.context.currentTime+.08)}catch{}}
      setTimeout(()=>{p.gain.disconnect();p.out.disconnect()},200)
    }
    if(p.felt){const e=face();e?.feel(e.mood&&e.mood!=='Calm'?e.mood:null,e.strength)} // the visitor's own choice again
    if(cut)stage.caption('')
    Object.assign(now,{talking:false,sound:'',loud:0,line:null,take:null,time:0,ends:0,head:null,film:0,alone:0})
    now.gaze.fill(0);now.shoulder.fill(0);now.skull.fill(0);now.mouth=null;now.blade=null;now.blink=0
    p.done(!cut)
  }

  // How far the mouth moves: the recording's own effort (loud lines open wider) times what the visitor likes to see.
  const plan=(take,effort=take.effort??1)=>new Track(take,{effort:effort*part.movement})

  // line: the id of a line, or a whole take. voice: a name from `voices`. mood: true for the line's own, or {Smile: .5}, or null.
  // effort: 1 calm, 1.3 loud. rate: .5 is half speed. soon: with half the run-in, for a quick answer. Returns a promise: true when the line was spoken to the end, false when something cut it short.
  async function say(line,{voice=part.voice,mood:felt=true,effort,rate=1,soon=!!tail&&now.film>.5}={}){
    hush(true)
    const take=typeof line==='object'?line:reading(takes,line,voice)
    if(!take)throw new Error(`Nobody has recorded “${line}” for ${stage.name}.`)
    let done
    const ready=soon?SOON:READY,over=new Promise(f=>{done=f}),p=playing={take,track:plan(take,effort),done,told:-1}
    // Keep both controls on the reading that actually plays, including
    // when a particular line was never recorded in the previous voice.
    if(typeof line==='string'){
      part.voice=take.voice;part.line=take.id
      const [sentence,speaker]=part.controls
      if(sentence.value!==short(take.text)||speaker.value!==part.names[take.voice]){
        sentence.value=short(take.text);speaker.value=part.names[take.voice]
        stage.redraw?.()
      }
    }
    now.line=take.id;now.take=take;now.time=-ready
    const film=filmed(take)
    await film?.wait
    if(playing!==p)return over
    if(film?.is)film.is.begin=-ready
    if(stage.sound.context){
      const buffer=await audioBuffer(take.file)
      if(playing!==p)return over
      const c=p.context=stage.sound.context
      p.source=new AudioBufferSourceNode(c,{buffer,playbackRate:rate});p.gain=c.createGain();p.out=stage.sound.at(mouth())
      p.source.connect(p.gain).connect(p.out)
      const start=c.currentTime+ready/rate
      p.source.start(start)
      p.clock=()=>(stage.sound.now()-start+SHOWN)*rate
    }else{const start=stage.time+ready/rate;p.clock=()=>(stage.time-start)*rate} // no sound before the visitor's first touch: the lips still move, and the words are shown
    if(felt){const e=face();if(e){if(felt!==true||!film?.is)e.feel(felt!==true?felt:take.feel);else p.lets=true;p.felt=true}} // a filmed face brings its own feeling, and what she felt before goes as that comes
    stage.caption(take.text,(take.seconds+ready)/rate+.8)
    return over
  }

  // What the expressions are told as the line goes by: stresses, pauses, breaths. With presence there, that one reads the whole line and does it.
  function tell(p,t){
    p.cues??=[
      ...p.track.pauses.slice(0,-1).map(([a,b],i)=>({t:i?b-.36:-.40,what:'breath',much:clamp((i?b-a:.6)*.9)})).filter(c=>c.much>.3),
      ...p.track.pauses.slice(1).map(([a,b])=>({t:a+.03,what:'pause',much:b-a})),
      ...p.take.sounds.filter(s=>s[3]).map(s=>({t:s[1]-.03,what:'stress',much:s[3]}))
    ].sort((a,b)=>a.t-b.t)
    while(p.cues[p.told+1]?.t<=t){const c=p.cues[++p.told];if(t-c.t<.25&&!stage.others.presence)face()?.tell?.(c.what,c.much)}
  }

  // Which moment of which line the mouth should show now; null when there is nothing to say.
  function moment(){
    if(shown)return [shown.track,shown.t]
    const p=playing
    if(!p?.clock)return null
    const t=p.clock()
    if(t>p.track.to){hush(false);return null}
    tell(p,t)
    if(p.out?.positionX){const q=mouth();p.out.positionX.value=q.x;p.out.positionY.value=q.y;p.out.positionZ.value=q.z}
    return [p.track,t]
  }

  function rest(){
    quiet=true
    mine.fill(0)
    for(const k in layer)layer[k]=0
    now.head=null;now.film=now.alone=0;letGo()
    face()?.raw('film').fill(0)
  }

  // While a film plays, the film alone moves the face. What the face does by itself, a smile to itself, brows that drift, and what is left of a mood would come on top
  // of it: they fade as the film comes in and are back when it is over. Breath and swallowing continue. Eyes follow measured gaze where it is available.
  let own=1,held=null // how much of its own life the face has, and whose
  // l: how far that is gone. Feelings are taken along step by step, so that together with their own fading none of it is left at 1.
  function hold(ex,l,dt){
    const L=ex.life;if(!L?.small)return
    if(held?.L!==L)letGo()
    const k=clamp((1-l)/Math.max(own,1e-3))
    own=1-l
    if(!held){
      held={L,small:L.small};const blink=L.blink;L.blink=(...a)=>{if(L.told||own>.5)blink.apply(L,a)} // a change of heart would shut her eyes when they are open in the film; `told`: presence says so, for the film
      L.small=Object.fromEntries(Object.entries(held.small).map(([k,d])=>[k,/yaw|pitch|roll|shiver/.test(k)?d:{at:t=>own*d.at(t)}]))
    }
    if(l>.3)L.letGo?.(.25)
    L.nextThought=Math.max(L.nextThought,L.t+.9)
    for(const m of ex.feelings?.muscles?.values()??[])for(const i of [0,1]){m.x[i]*=k;if(m.v)m.v[i]*=k}
  }
  function letGo(){if(held){held.L.small=held.small;delete held.L.blink;held=null}own=1}

  // The filmed face, whole: brows, lids, cheeks, nostrils, mouth, jaw. Only the lips are led on for the last bit where two of them, or lip and teeth, have to touch,
  // because a film has 24 pictures a second and a “p” may lie between two.
  function follow(film,g,t,ex,dt){
    const raw=ex.raw('film'),all=film.read(t,moving),l=film.level(t),a=film.alone(t),how=part.movement,head=[...film.head(t)]
    film.addGaze(t,l,now.gaze)
    addShoulders(film.about.shoulders,t,l,now.shoulder)
    addSkull(film.about.skull,t,l,now.skull)
    now.blink=film.blink(t)*l
    now.mouth=observation(film.about.mouth,t,l*how,now.rim??=new Float32Array(SAMPLE_WIDTH),film.about.capture?.source)
    if(playing?.lets&&a>.3){playing.lets=false;ex.feelings.giveWay()}
    for(let k=0;k<raw.length;k++)raw[k]=l*(k<first?1:how)*all[k]
    // What the face was doing before goes as this comes in, and not a moment sooner.
    const goes=1-(tail?.heard?a:l),solo=tail?.solo??0,more=tail?linger(raw,head,goes):0
    if(goes<.004)tail=null // gone for good: it must not come back when this film fades
    now.film=clamp(l+more);now.alone=clamp(a+more*solo);now.head=head;hold(ex,now.alone,dt)
    for(let k=0;k<n;k++)out[k]=raw[first+k]
    const q=film.about.capture?.clock==='camera'?contact(now.mouth,g,now.contacts??={},film.about.capture):g
    layer.LipSeal=LAST(q.seal);layer.LipPress=q.press;layer.LipToTeeth=LAST(q.tuck)
    // On a registered performance the fitted mouth solves contact at
    // both contours. A second phoneme displacement would move the seam.
    if(!(now.mouth?.[104]>0&&stage.others.mouth?.lips))lips.touch(out,mood,q.seal,q.press,q.tuck,now.mouth?.[0])
    for(let k=0;k<n;k++)mine[k]=raw[first+k]=out[k]
    layer.Talk=Math.max(now.film,g.talk);layer.JawOpen=layer.JawClose=layer.JawForward=layer.LipsRound=layer.LipsWide=0
  }

  function move([track,t],dt){
    quiet=false
    const ex=face(),psi=ex?.face?.psi,g=track.at(t,goal),jaw=clamp(g.jaw/jawMm),fitted=stage.others.mouth
    // What the mood alone does to the mouth: the face of the last frame without my own share.
    for(let k=0;k<n;k++)mood[k]=psi?psi[first+k]-mine[k]:0
    if(meshes.UpperTeethGums.geometry!==teeth){teeth=meshes.UpperTeethGums.geometry;lips.bite(teeth.attributes.position.array)}
    layer.LipSeal=LAST(g.seal);layer.LipPress=g.press;layer.LipToTeeth=LAST(g.tuck)
    for(const k of TONGUE)layer[k]=g[k]
    const film=ex&&filmed(track.take)?.is
    layer.TongueLow=film&&track.tipLimit?(1-track.tipLimit(t))*part.movement:0
    now.blade=film&&track.blade?track.blade(t):null
    if(film)follow(film,g,t,ex,dt)
    else{
      now.head=null;now.film=now.alone=0;letGo()
      lips.shape(g,out)
      lips.touch(out,mood,g.seal,g.press,g.tuck)
      // The jaw goes out by name, so that whoever moves the teeth can read it; the lips as numbers, without the jaw's share.
      layer.Talk=g.talk;layer.JawOpen=jaw;layer.JawClose=fitted?clamp(-g.jaw/CLOSE_MM):0
      layer.LipsRound=ex?0:clamp(-g.wide/6);layer.LipsWide=ex?0:clamp(g.wide/6)
      if(ex){
        const raw=ex.raw('film'),named=fitted?g.jaw/jawMm:jaw
        raw.fill(0,0,first)
        for(let k=0;k<n;k++){raw[first+k]=out[k]-named*jawShape[k];mine[k]=raw[first+k]+jaw*jawShape[k]}
      }
    }
    // For the others.
    const s=track.take.sounds.find(s=>t>=s[1]&&t<s[2])
    now.talking=g.talk>.5;now.time=t;now.ends=track.take.seconds;now.sound=s&&s[0]!==QUIET?s[0]:''
    now.loud=clamp(((track.take.loud?.[Math.round(t*100)]??-60)+36)/40)
  }

  const part={
    now,lips,takes,folder,voices:Object.keys(script.voices),names:Object.fromEntries(Object.entries(script.voices).map(([k,v])=>[k,v.name??k])),about:script.voices,lines:[...new Map(takes.map(t=>[t.id,t.text]))].map(([id,text])=>({id,text})),note:script.note,
    voice:takes[0].voice,line:takes[0].id,movement:1,
    lineFor(voice,line){return reading(takes,line,voice,true)?.id},
    say,hear,stop:()=>hush(true), // hear(take, t): somebody else is saying this, and is t seconds into it
    get playing(){return playing},
    get at(){return shown?{take:shown.take,t:shown.t}:playing?.clock?{take:playing.take,t:playing.clock()}:null},
    // The face of a line is fetched when it is first needed; whoever steps through one without a pause waits for this first.
    async ready(take){await filmed(take)?.wait},
    // Hold the mouth at one moment of a line, without sound: for looking closely and for measuring. show(null) lets go.
    show(take,t){if(!take){shown=null;return}if(shown?.take!==take||shown.movement!==part.movement)shown={take,movement:part.movement,track:plan(take)};shown.t=t},

    step(dt,time){
      if(alone&&(stage.others.expressions||stage.others.mouth)){alone.dispose();alone=null}
      if((playing||shown)&&!face()&&!stage.others.mouth)borrow()
      now.gaze.fill(0);now.shoulder.fill(0);now.skull.fill(0);now.mouth=null;now.blade=null;now.blink=0
      const m=moment()
      if(ear&&(m||stage.time-ear.at>.15))endEar()
      if(m)move(m,dt)
      else if(ear?.is)attend(dt)
      else if(tail)relax(dt)
      else if(!quiet)rest()
      alone?.step(dt,time)
    },

    dispose(){
      hush(true)
      rest()
      gone=true
      alone?.dispose()
      for(const k in layer)delete layer[k]
    }
  }
  const short=s=>s.length>46?s.slice(0,s.lastIndexOf(' ',44))+' …':s,titles=new Map(part.lines.map(l=>[short(l.text),l.id]))
  part.controls=[
    {name:'Line',kind:'choice',main:true,options:[...titles.keys()],value:[...titles.keys()][0],set(v){part.line=titles.get(v);say(part.line)}},
    {name:'Voice',kind:'choice',main:true,options:part.voices.map(v=>part.names[v]),value:part.names[part.voice],hint:part.voices.map(v=>`${part.names[v]}: ${script.voices[v].about}`).join('. '),set(v){const voice=part.voices.find(k=>part.names[k]===v);say(part.lineFor(voice,part.line),{voice})}},
    {name:'Mouth movement',kind:'range',min:.6,max:1.6,step:.05,value:1,hint:'How far the mouth moves for the same sound',set(v){part.movement=v}},
    {name:'Say it again',kind:'button',main:true,press(){say(part.line)}}
  ]
  return part
}
