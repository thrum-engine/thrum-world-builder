// How a face goes with a recording, and how a body lives beside it (web/lab/speech, web/lab/presence), without a browser. Most of it on made-up lines,
// faces and lips whose truth is known; two parts need data that is built on the machine and are skipped without it.
import {existsSync,readFileSync,readdirSync,statSync} from 'node:fs'
import {test} from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {Filmed} from '../web/lab/speech/filmed.js'
import {Listening,course,fitting} from '../web/lab/speech/hears.js'
import {Lips} from '../web/lab/speech/lips.js'
import {Gauge} from '../web/lab/speech/measure.js'
import {Track,nearest} from '../web/lab/speech/sounds.js'
import {Breath,Effort} from '../web/lab/presence/breath.js'
import {character,measure} from '../web/lab/presence/check.mjs'
import {Blinks,Gaze} from '../web/lab/presence/gaze.js'
import {Deck,Stroke,habits,wait} from '../web/lab/presence/motion.js'
import {listening,manner,phrases,speaking} from '../web/lab/presence/talk.js'

const lab=new URL('../web/public/lab/',import.meta.url),there=f=>existsSync(new URL(f,lab)),near=(a,b,off,what='')=>assert.ok(Math.abs(a-b)<=off,`${what} ${a} is not ${b} (${off})`)
const most=(n,f)=>{let m=-1e9;for(let i=0;i<n;i++)m=Math.max(m,f(i));return m}

// ---- a line
// "Boom, five.": two times shut lips, two times the lip on the teeth.
const LINE={text:'Boom, five.',seconds:2,feel:{Joy:.6},words:[[0,4,.5,.95],[6,10,1.2,1.7]],
  sounds:[['.',0,.5,0],['B',.5,.58,0],['UW',.58,.82,.9],['M',.82,.95,0],['.',.95,1.2,0],['F',1.2,1.3,0],['AY',1.3,1.55,.6],['V',1.55,1.7,0],['.',1.7,2,0]],
  shut:[{sounds:[1,1],shut:.42,open:.57,rested:true,final:false},{sounds:[3,3],shut:.83,open:.95,rested:false,final:true}],loud:Array(200).fill(-6)}

test('the lips are shut exactly while the recording says so, and never on both at once',()=>{
  for(const face of [undefined,{film:'x'}]){
    const track=new Track({...LINE,face}),at=t=>track.at(t)
    for(const c of LINE.shut)for(const t of [c.shut,(c.shut+c.open)/2,c.open-.012])near(at(t).seal,1,.02,`shut at ${t}:`)
    for(const t of [.7,1.05,1.4])assert.ok(at(t).seal<.02,`open at ${t}: ${at(t).seal}`)
    near(at(1.25).tuck,1,.02,'f');near(at(1.62).tuck,1,.02,'v')
    assert.ok(most(400,i=>{const a=at(-.4+i/140);return a.seal+a.tuck})<=1.001)
  }
  const free=new Track(LINE)
  assert.ok(free.at(.75).forward>2,'an oo is round');assert.ok(free.at(1.4).open>free.at(.75).open+4,'an eye is open');near(free.at(2.5).open,.4,.3,'and in the end the mouth rests:')
})
test('the smoothest curve goes past what nobody insists on',()=>{
  const n=200,want=new Float64Array(n),weight=new Float64Array(n).fill(.001)
  for(const [a,b,v] of [[0,40,1],[160,200,3]])for(let i=a;i<b;i++){want[i]=v;weight[i]=1}
  want[100]=50
  const x=nearest(want,weight,.03,.005)
  near(x[20],1,.05);near(x[180],3,.05);assert.ok(most(n,i=>x[i])<3.4&&most(n,i=>-x[i])<0)
})

// ---- a filmed face
const film=(seconds,{from=24,rate=48,f=t=>Math.sin(5*t)}={})=>{
  const samples=Math.round((.5+seconds+1)*rate)+1,data=new Int16Array(samples*5)
  for(let i=0;i<samples;i++){const t=(i-from)/rate;data.set([f(t)/.0005,-f(t)/.0005,10/.002,0,-5/.002].map(Math.round),5*i)}
  return [{numbers:2,samples,rate,from,scale:.0005,turn:.002},data]
}
test('a filmed face is played as it was read, comes in before the line and goes after it',()=>{
  const face=new Filmed(...film(2),x=>x,{seconds:2,feel:LINE.feel,sounds:LINE.sounds}),out=new Float32Array(2)
  for(let t=-.4;t<2.9;t+=.0137){face.read(t,out);near(out[0],Math.sin(5*t),.002,`at ${t.toFixed(3)}:`);near(out[1],-out[0],1e-6)}
  assert.deepEqual([face.level(-.5),face.level(0),face.level(2.1),face.level(face.end)],[0,1,1,0])
  assert.deepEqual([...face.head(1)].map(v=>+v.toFixed(3)),[10,0,-5])
  assert.ok(face.alone(.3)<1&&face.alone(1)===1,'what was on the face before stays until the film has found its own')
  assert.ok(face.end>new Filmed(...film(2),x=>x,{seconds:2}).end+.5,'what moved her stays longer than a remark')
})
test('listening begins with the first word and ends with the last, however long the line is',()=>{
  const [about,data]=film(3),calm={...about,said:[0,3],feel:{Warmth:.3},shows:1,blinks:[.4,2.8],looks:[[1,1.4,12,3]]},glad={...calm,feel:{Joy:.6}},long={text:'',seconds:6,words:[[0,1,.5,1],[2,3,5,5.5]],feel:{Joy:.6}}
  assert.equal(fitting([calm,glad],long),glad);assert.equal(fitting([],long),null)
  const {blinks}=course(glad,long)
  near(blinks[0],.5+.4/.75,.01);near(blinks[1],5.5-.2/.75,.01)
  const heard=new Listening(new Filmed(about,data,x=>x,{seconds:3}),glad,long,.1),out=new Float32Array(2)
  heard.read(.5,out);near(out[0],0,.01,'first word');heard.read(5.5,out);near(out[0],Math.sin(15),.01,'last word')
  let last=null,jump=0;for(let t=.1;t<8;t+=1/60){heard.read(t,out);if(last!=null)jump=Math.max(jump,Math.abs(out[0]-last));last=out[0]}
  assert.ok(jump<.2,`it never jumps: ${jump}`);assert.equal(heard.level(.1),0);assert.equal(heard.level(20),0)
})

// ---- lips
test('the gauge sees how far two lips are apart',()=>{
  // Two bars, 40 mm wide, the lower edge of one GAP above the upper edge of the other; and a row of teeth that ends 1 mm above the lower lip.
  const bar=(y0,y1,p,t)=>{for(const x of [-.025,0,.025]){p.push(x,y0,.05,x,y1,.05,x,y0,.04,x,y1,.04)}const at=p.length/3-12;for(const k of [0,4])for(const [a,b,c,d] of [[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]])t.push([at+k+a,at+k+b,at+k+c],[at+k+a,at+k+c,at+k+d])}
  const read=gap=>{
    const p=[],up=[],low=[];bar(gap,gap+.008,p,up);bar(-.008,0,p,low);const n=p.length/3;p.push(.02,0,.045,-.02,0,.045)
    const teeth=[];for(let x=-.012;x<=.012;x+=.001)teeth.push(x,.001,.045,x,.008,.045)
    const stage={T,skeleton:{bones:[{name:'Head'}]},joints:new T.Matrix4().elements,meshes:{UpperTeethGums:{geometry:new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute(teeth,3))}},surface:{p:Float32Array.from(p),pose:v=>3*v}}
    return new Gauge(stage,{upper_lip:up,lower_lip:low},{mouthLeft:n,mouthRight:n+1}).read()
  }
  near(read(.006).gap,6,.01);near(read(0).gap,0,.001);near(read(.006).seen,6,.01);near(read(.006).tooth[1],1,.01);near(read(.006).width,40,.01);assert.equal(read(-.002).gap,0)
})
const people=there('expressions')?readdirSync(new URL('expressions',lab)).filter(id=>there(`expressions/${id}/face.json`)&&existsSync(new URL(`../actors/${id}/character.glb`,lab))):[],built=there('expressions/space.json')&&people.length
test('whatever a face does, the lips can be laid on each other and on the teeth',{skip:!built&&'the set of face movements has not been built on this machine'},()=>{
  const about=JSON.parse(readFileSync(new URL('expressions/space.json',lab))),raw=readFileSync(new URL('expressions/space.bin',lab)),space={about},K={int16:Int16Array,int32:Int32Array,uint32:Uint32Array,float32:Float32Array}
  for(const [k,{type,shape,at}] of Object.entries(about.arrays))space[k]=new K[type](raw.buffer.slice(raw.byteOffset+at,raw.byteOffset+at+K[type].BYTES_PER_ELEMENT*shape.reduce((a,b)=>a*b,1)))
  const rest=character(people.at(-1)).surface.position,at=(p,a)=>rest[3*about.places[p]+a],teeth=[]
  for(let x=-.012;x<=.012;x+=.001)for(const y of [.001,.009])teeth.push(at('rimUp3',0)+x,at('rimLow3',1)+y,at('rimUp3',2)-.004) // a straight row just behind the lips
  const lips=new Lips(space,rest,new Float32Array(teeth)),random=habits('lips'),shapes=['Smile','JawOpen','Sad','Anger','LipsFunnel','Joy','Surprise'].filter(k=>about.shapes.includes(k)),base=new Float64Array(64)
  assert.ok(shapes.length>2,about.shapes.join())
  for(let n=0;n<40;n++){
    base.fill(0)
    for(const k of shapes){const w=random()*(k==='JawOpen'?.5:.6);about.channels.forEach((_,c)=>{for(let i=0;i<64;i++)base[i]+=w*space.shapes[(about.shapes.indexOf(k)*about.channels.length+c)*about.numbers.length+about.numbers.length-64+i]/(c?1:1)})}
    const as=(seal,tuck)=>{const out=new Float64Array(64);lips.touch(out,base,seal,0,tuck);return lips.read(out.map((v,i)=>v+base[i]))},before=as(0,0)
    const shut=as(1,0),f=as(0,1)
    assert.ok(most(7,i=>Math.abs(shut.gap[i]))<.6,`from ${before.gap.map(v=>v.toFixed(1))} to ${shut.gap.map(v=>v.toFixed(2))} mm`)
    assert.ok(most(3,i=>Math.hypot(...f.tooth[i]))<.6,`the lower lip ends ${f.tooth.map(t=>Math.hypot(...t).toFixed(2))} mm from the teeth`)
  }
})

// ---- eyes, breath, strokes
test('eyes jump and hold, the head follows only a long way, and the gaze stays on the thing meanwhile',()=>{
  const gaze=new Gaze(habits('eyes')),go=(to,seconds,manner)=>{let at=null;const from=gaze.time;gaze.to(to,manner);for(let t=0;t<seconds;t+=1/240){gaze.step(1/240,to);if(at==null&&Math.hypot(gaze.g[0]-to[0],gaze.g[1]-to[1])<1)at=gaze.time-from}return at}
  for(let i=0;i<240;i++)gaze.step(1/240,[0,0])
  assert.ok(go([8,0],1,'glance')<.05);assert.ok(Math.abs(gaze.head[0].x)<1,'a glance leaves the head where it is')
  const took=go([45,5],1.6,'thing');assert.ok(took>.08&&took<.45,`${took} s for 40 degrees`)
  assert.ok(gaze.head[0].x>25&&gaze.head[0].x<45,`the head went ${gaze.head[0].x}`)
  const turned=new T.Quaternion().setFromEuler(new T.Euler(-gaze.head[1].x*Math.PI/180,gaze.head[0].x*Math.PI/180,0,'YXZ')).invert(),[side]=gaze.eyes(new T.Vector3(),turned)
  near(side+gaze.head[0].x,45,2.5,'eyes and head together')
})
test('blinks come unevenly, about as often as asked, and one that a film brings counts as hers',()=>{
  const at=[],b=new Blinks(habits('lids'),()=>at.push(b.time));for(let t=0;t<1200;t+=1/60)b.step(1/60,17)
  const gaps=at.slice(1).map((t,i)=>t-at[i]).sort((x,y)=>x-y)
  assert.ok(at.length/20>11&&at.length/20<23,`${at.length/20} a minute`);assert.ok(gaps[0]>=.3);assert.ok(gaps.at(-1)>2*gaps[gaps.length>>1])
  const c=new Blinks(habits('lids'),()=>{});let soon=0;for(let i=0;i<200;i++){c.time+=5;c.next=c.time+.1;c.saw(17);if(c.next-c.time<.5)soon++}
  assert.ok(soon<20,`${soon} of 200 blinks came right after one of the film`)
})
test('she draws breath before she speaks, and never jumps',()=>{
  const b=new Breath(habits('air')),dt=1/60;let ins=0,was=null,jump=0,state='';const run=(s,o)=>{for(let t=0;t<s;t+=dt){const x=b.step(dt,o);if(was!=null)jump=Math.max(jump,Math.abs(x-was)/dt);was=x;if(b.state==='in'&&state!=='in')ins++;state=b.state}}
  run(120);assert.ok(ins/2>9&&ins/2<20,`${ins/2} breaths a minute`)
  b.ready(3,.5);run(.52);assert.ok(b.level>1,`only ${b.level} full`);b.speak(3);run(3);assert.ok(b.level<.3);assert.ok(jump<9,`${jump} a second`)
  const e=new Effort();for(let t=0;t<20;t+=dt)e.step(dt,2.8,1);const after=e.x;for(let t=0;t<30;t+=dt)e.step(dt,0,1);assert.ok(after>.5&&e.x<.12*1.2,`${after} then ${e.x}`)
})
test('a stroke that changes its mind keeps its speed',()=>{
  const s=new Stroke(0).go(10,.6);let v=0,x=0,kick=0;for(let i=0;i<60;i++){if(i===15)s.go(-5,.6);const q=s.step(1/60),w=(q-x)*60;if(i)kick=Math.max(kick,Math.abs(w-v));v=w;x=q}
  assert.equal(s.x,-5);assert.equal(s.v,0);assert.ok(kick<15,`${kick}`)
})
test('habits belong to the name, waits and gestures do not come round',()=>{
  assert.deepEqual([1,2,3].map(habits('ann')),[1,2,3].map(habits('ann')));assert.notEqual(habits('ann')(),habits('bob')())
  const r=habits('x'),w=Array.from({length:500},()=>wait(r,2,.5,.5,8));assert.ok(Math.min(...w)>=.5&&Math.max(...w)<=8);near(w.sort((a,b)=>a-b)[250],2,.3)
  const deck=new Deck(r);let twice=0,was='';for(let i=0;i<200;i++){const k=deck.pick({a:1,b:1,c:1,d:1},i*3,12);twice+=k===was;was=k}
  assert.ok(twice<4,`${twice} times the same twice running`)
})
test('what goes with words lies on the words',()=>{
  const p=phrases(LINE);assert.deepEqual(p.map(q=>q.words.map(w=>w.text).join(' ')),['boom','five'])
  for(let i=0;i<20;i++){
    const does=speaking(LINE,habits('talk'+i)),hears=listening(LINE,habits('hear'+i)),times=l=>l.map(d=>d.t).filter(Number.isFinite)
    for(const t of times(does))assert.ok(t>-1.2&&t<LINE.seconds+3,`${t} s`)
    for(const t of times(hears))assert.ok(t>-1.2&&t<LINE.seconds+4,`${t} s`)
  }
  assert.ok(manner({Sadness:.8}).tempo<manner({Joy:.8}).tempo);assert.ok(manner({}).meet>0)
})

// ---- the whole of it: whoever was built last stands and talks. Everybody's own check is `node web/lab/presence/check.mjs <character>`.
const age=id=>statSync(new URL(`../actors/${id}/actor.json`,lab)).mtimeMs,live=(there('motion')?readdirSync(new URL('motion',lab)):[]).filter(id=>there(`motion/${id}/clips.json`)&&existsSync(new URL(`../actors/${id}/actor.json`,lab))).sort((a,b)=>age(a)-age(b)).at(-1)
test('somebody who stands and talks does nothing that nobody does, and it is noticed if they do',{skip:!live&&'nobody has been built on this machine'},()=>{
  const quiet=()=>{}
  assert.deepEqual(measure(live,2,true,null,null,quiet).wrong,[])
  const with_=fault=>measure(live,.4,true,null,p=>{const step=p.step;let n=0;p.step=dt=>{const o=step(dt);fault(p,++n);return o};return p.mind.film},quiet).wrong.join()
  assert.match(with_((p,n)=>{p.actor.position.x=.0004*n}),/a foot slides/)
  assert.match(with_((p,n)=>{if(n===300)p.bones.find(b=>b.name==='LeftHandIndex1').quaternion.set(NaN,0,0,1)}),/LeftHandIndex\d at .* has no place/)
  const still={};assert.match(with_(p=>{for(const b of p.bones)b.quaternion.copy(still[b.name]??=b.quaternion.clone());p.bones[0].position.copy(still.at??=p.bones[0].position.clone())}),/like a statue/)
})
