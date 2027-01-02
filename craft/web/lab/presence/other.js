// The other one in a conversation: somebody else with a voice, standing where the visitor stands. So one can see how a character listens.

import {animationRoot} from '../animation.js'
import {recording,speaker} from '../speech/recordings.js'

const AHEAD=.12 // seconds from asking to the first sound

const json=async url=>{const r=await fetch(url,{cache:'no-cache'}).catch(()=>null);return r?.ok&&!/html/.test(r.headers.get('content-type')??'')?r.json():null}
const cap=s=>s[0].toUpperCase()+s.slice(1)

export class Other{
  constructor(stage,me){Object.assign(this,{stage,me,now:null,sounds:new Map(),book:null,name:null})}
  // Who answers, and what the two of them say. script: [[person, line], …] in turn.
  async find(){
    if(this.book)return this
    const root=animationRoot(this.stage.id),request=(url,options)=>fetch(root+url,options)
    const all=root?null:await json('/lab/speech/conversations.json'),mine=all?.find(c=>c.some(([p])=>p===this.me))
    let partner
    const who=mine?.map(([p])=>p).find(p=>p!==this.me)
    const cast=root?(await json(root+'/films/pool.json'))?.members?.filter(a=>a.speech)??[]:await json('/actors/index.json')??[]
    for(const id of new Set([...cast.map(p=>p.id),...(who?[who]:[])])){
      const name=speaker(id)
      if(name===this.me||who&&name!==who)continue
      const found=await recording(id,request)
      if(found?.script.takes.length){
        partner={name,book:found.script,folder:found.folder}
        break
      }
    }
    if(!partner)throw new Error(who?`${cap(who)} has no voice yet.`:'There is nobody else with a voice yet.')
    if(mine)partner.script=mine
    else{
      const lines=b=>[...new Set(b.takes.map(t=>t.id))]
      const own=await recording(this.stage.id,request),other=lines(partner.book)
      if(!own?.script.takes.length)throw new Error(`${cap(this.me)} has no voice yet.`)
      partner.script=lines(own.script).flatMap((l,i)=>[[this.me,l],[partner.name,other[i%other.length]]])
    }
    return Object.assign(this,partner)
  }
  // Ends with true once it was said to the end.
  async say(line,voice=Object.keys(this.book.voices)[0]){
    this.stop()
    const {stage,sounds}=this,take=this.book.takes.find(t=>t.id===line&&t.voice===voice)??this.book.takes.find(t=>t.id===line)
    if(!take)throw new Error(`${cap(this.name)} does not know that line.`)
    let done;const over=new Promise(f=>{done=f}),p=this.playing={take,done}
    if(stage.sound.context){
      const {context:c}=await stage.sound.ready
      if(!sounds.has(take.file))sounds.set(take.file,await c.decodeAudioData(await (await fetch(`${animationRoot(stage.id)}/lab/speech/${this.folder}/${take.file}`)).arrayBuffer()))
      if(this.playing!==p)return over
      p.source=new AudioBufferSourceNode(c,{buffer:sounds.get(take.file)});p.out=stage.sound.at(stage.camera.position)
      p.source.connect(p.out);const start=c.currentTime+AHEAD
      p.source.start(start);p.clock=()=>stage.sound.now()-start
    }else{const start=stage.time+AHEAD;p.clock=()=>stage.time-start} // before the first touch there is no sound, only the words
    stage.caption(`${cap(this.name)}: ${take.text}`,take.seconds+AHEAD+.6)
    return over
  }
  // Ends when only that many seconds are left of what they are saying, or when they are silent.
  async near(seconds){while(this.playing&&!(this.playing.clock&&this.playing.take.seconds-this.playing.clock()<seconds))await new Promise(r=>setTimeout(r,30))}
  stop(){const p=this.playing;if(!p)return;this.playing=null;this.now=null;try{p.source?.stop()}catch{}p.out?.disconnect();p.done(false)}
  step(){
    const p=this.playing
    if(!p?.clock)return this.now=null
    const t=p.clock()
    if(t>p.take.seconds+.05){this.playing=null;this.now=null;setTimeout(()=>p.out?.disconnect(),200);p.done(true);return null}
    return this.now={take:p.take,t}
  }
}
