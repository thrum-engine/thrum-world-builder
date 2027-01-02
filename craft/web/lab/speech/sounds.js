import {articulation,tipLimit,bladeAt} from './articulation.js'

// From sounds and their times to movement: what jaw, lips and tongue do through a whole line, in millimetres, for any voice and any face.
// Pure numbers, no drawing, so it also runs in Node.
//
// Two kinds of movement, as phoneticians have it. Most sounds only ask for a shape, some insistently, some hardly at all: the curve taken is the
// smoothest one that passes near what each sound wants (Ezzat, Geiger and Poggio 2002). So "t" takes on the lips of its neighbours, "oo" is
// already round in the "s" of "soon", and short sounds do not quite get there. But m, b, p must close and f, v must touch, however short they
// are: those are movements of their own, timed on the recording and laid on top (lips.js makes them land).

// Sound: jaw, opening, corners outwards, lips pushed forward (mm from rest, on an average mouth;
// forward counts from where the jaw takes the lips by itself), and how much it insists on jaw, opening, corners.
// Set by eye within the ranges measured for English, then compared with pictures and clips of Ciara and Henrik speaking. To be fitted to filmed
// speech of a person who agreed to it. The same for every character.
const WANTS={
  IY:[4.3,8.5,3.5,0, 1,1,1],     IH:[5,8.5,3,0, .8,.8,.7],     EH:[10.5,13.5,3,0, 1,1,.7],    AE:[12.5,16,3.5,0, 1,1,.8],
  AA:[12,13.5,0,0, 1,1,.6],      AH:[8,9.5,.5,0, .9,.9,.5],    AX:[3,4.5,0,0, .45,.45,.25],   ER:[6,9,-2,3, .9,.9,.8],
  AO:[8.5,6.5,-4.5,5.5, 1,1.2,1.3], UH:[4,5,-4,4, .9,.9,.9],   UW:[2.3,3.5,-5.5,5.8, 1,1.2,1.9],
  W:[1.5,2,-6.5,5.2, .9,1.5,3],  R:[3,5,-3.5,4.3, .6,.6,.8],   Y:[1.5,4.5,1.5,1, .7,.6,.3],   L:[3.5,6,.5,0, .5,.3,.1],
  T:[0,3.5,0,0, .9,.35,.1],      D:[0,4,0,0, .9,.35,.1],       N:[1,5,0,0, .6,.3,.1],         TH:[4,6,0,0, 1,.6,.2],
  DH:[3.6,5.5,0,0, .8,.5,.2],    S:[-1,5.5,2,0, 1.6,.8,.3],    Z:[-1,5.5,2,0, 1.6,.8,.3],     SH:[-.8,6,-3.5,3.5, 1.6,1,1],
  ZH:[-.8,6,-3.5,3.5, 1.6,1,1],  CH:[-.8,6,-3.5,3.5, 1.6,1,1], JH:[-.8,6,-3.5,3.5, 1.6,1,1],  K:[4.5,7,1,0, .35,.2,.1],
  G:[4.5,6.5,.7,0, .35,.2,.1],   NG:[3.5,6,.5,0, .35,.2,.1],   HH:[5,6,0,0, .1,.1,0],         F:[-1.8,2,0,.5, 1.8,.5,.2],
  V:[-1.8,2,0,.5, 1.8,.5,.2],    M:[0,1,0,0, 1,.5,0],          B:[0,1,0,0, 1,.5,0],           P:[0,1,0,0, 1,.5,0]
}
// Vowels that move: from, to, and where in the vowel the change lies.
const GLIDES={
  AY:[[12.5,15,1.5,0, 1,1,.6],[4.5,7.5,2.5,0, .8,.8,.7],.58],   AW:[[12,13.5,1,0, 1,1,.6],[3.5,4.8,-5,4.6, .9,1,1.5],.55],
  EY:[[11,14,2.5,0, 1,1,.7],[4.3,7.5,3.5,0, .8,.8,.8],.5],      OW:[[9.5,11,-3.5,4.5, 1,1,1],[3.5,5,-5.5,5.2, .9,1,1.8],.5],
  OY:[[8.5,7,-4.5,5.5, 1,1.2,1.3],[4.3,7.5,2.5,0, .8,.8,.7],.55]
}
const VOWELS=new Set(['IY','IH','EH','AE','AA','AH','AX','ER','AO','UH','UW','AY','AW','EY','OW','OY'])
const TONGUE={TongueUp:{T:1,D:1,N:1,L:1,S:.75,Z:.75,CH:.8,JH:.8,SH:.6,ZH:.6},TongueTeeth:{TH:1,DH:.85},TongueBack:{K:1,G:1,NG:1},TongueFront:{IY:1,Y:1,IH:.6,EY:.7,EH:.35,AE:.2}}
const FORWARD={S:.35,Z:.35,SH:.5,ZH:.5,CH:.5,JH:.5} // of the jaw
export const PAUSE=.15,QUIET='.'
const RATE=200 // steps a second
// How far each curve looks around itself, in seconds. A jaw is heavier than a lip, and rounding spreads furthest.
const REACH={jaw:.034,open:.028,wide:.050,forward:.050}
const LEAD=.020 // seconds by which jaw and lips are ahead of what is heard. Contacts are not: those are timed on the recording itself
const LANDING=.090,PARTING=.075 // seconds for the lips to close from open, and to be fully free again
const LAST=.030 // the same where the face comes out of a film: there the lips are on their way already, and only the last bit is led
const SLIDE=.055 // and for the lower lip, which slides onto the teeth and off again rather than meeting something
const READY=.08 // seconds by which the mouth is open for a vowel after a silence, where nothing else holds it back
// Pauses. Inside a line the lips never quite close: they hang PARTED, and open for BREATH in the last SIGH seconds. Only the end brings them to REST.
const REST=[.4,.4,0,0,.5,.6,.4],PARTED=[1.2,2.2,0,0,.25,.25,.08],BREATH=[3.6,6.2,0,0,.3,.3,0],SIGH=.4
const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),smooth=x=>{x=clamp(x);return x*x*(3-2*x)}

// The smoothest curve that passes near the wanted values: least (distance² · insistence) + reach⁴ · bend² + a little tension against overshoot.
export function nearest(want,weight,reach,dt){
  const n=want.length,b=(reach/dt)**4,t=.6*(reach/dt)**2,d=new Float64Array(n),e=new Float64Array(n),f=new Float64Array(n),x=new Float64Array(n)
  for(let i=0;i<n;i++){d[i]=weight[i]+1e-4;x[i]=weight[i]*want[i]}
  for(let i=0;i+2<n;i++){d[i]+=b;d[i+1]+=4*b;d[i+2]+=b;e[i]-=2*b;e[i+1]-=2*b;f[i]+=b}
  for(let i=0;i+1<n;i++){d[i]+=t;d[i+1]+=t;e[i]-=t}
  // L D Lᵀ of a matrix with two bands either side; e and f become the bands of L.
  for(let i=0;i<n;i++){
    const u=e[i],v=f[i],p=d[i]
    if(i+1<n){e[i]=u/p;d[i+1]-=u*u/p;e[i+1]-=u*v/p;x[i+1]-=e[i]*x[i]}
    if(i+2<n){f[i]=v/p;d[i+2]-=v*v/p;x[i+2]-=f[i]*x[i]}
  }
  for(let i=n-1;i>=0;i--){x[i]/=d[i];if(i+1<n)x[i]-=e[i]*x[i+1];if(i+2<n)x[i]-=f[i]*x[i+2]}
  return x
}

const GESTURES=Object.keys(TONGUE),TIP_TIME=.07
const SHAPES=['jaw','open','wide','forward'],TIMED=['seal','press','tuck','JawForward','TongueUp','TongueTeeth','TongueBack','TongueFront','talk'],NAMES=[...SHAPES,...TIMED]

// The movement for a whole line. take: {sounds: [[sound, start, end, stress]], shut: [{shut, open, rested, final}], seconds, loud, effort}
export class Track{
  constructor(take,{effort=take.effort??1,before=.6,after=.6}={}){
    const {sounds,shut,seconds}=take,n=Math.ceil((before+seconds+after)*RATE)+1,dt=1/RATE
    Object.assign(this,{take,from:-before,to:seconds+after,n})
    for(const k of NAMES)this[k]=new Float32Array(n)
    const index=t=>Math.round((t-this.from)*RATE),each=(a,b,f)=>{for(let i=Math.max(0,index(a));i<=Math.min(n-1,index(b));i++)f(i,this.from+i*dt)}
    const want={},weight={}
    for(const k in REACH){want[k]=new Float64Array(n);weight[k]=new Float64Array(n)}
    const ask=(a,b,[jaw,open,wide,forward,wj,wo,wc],big=1)=>{
      const soft=Math.min(.012,(b-a)/3)
      each(a,b,(i,t)=>{
        const w=smooth((t-a+dt)/(soft+dt))*smooth((b-t+dt)/(soft+dt))
        for(const [k,v,q] of [['jaw',jaw,wj],['open',open,wo],['wide',wide,wc],['forward',forward,wc]])if(w*q>weight[k][i]){weight[k][i]=w*q;want[k][i]=v*(k!=='jaw'&&k!=='open'?Math.sqrt(big):v>0&&open>5?big:1)} // stress opens an open vowel wider, but rounds an "oo" more
      })
    }
    // ---- how loud each vowel is, against the others of the line: louder opens wider, about 3% for each dB
    const dB=(a,b)=>{if(!take.loud)return null;let m=-99;for(let i=Math.floor(a*100);i<=b*100;i++)m=Math.max(m,take.loud[i]??-99);return m}
    const vowels=sounds.filter(s=>VOWELS.has(s[0])),levels=vowels.map(s=>dB(s[1],s[2])).filter(v=>v!==null).sort((x,y)=>x-y),middle=levels[levels.length>>1]??0
    // ---- pauses, and how early the mouth is ready for the sound after each
    const first=sounds.find(s=>s[0]!==QUIET)?.[1]??0,last=[...sounds].reverse().find(s=>s[0]!==QUIET)?.[2]??seconds
    const gaps=[[this.from,first],...sounds.filter(s=>s[0]===QUIET&&s[1]>first&&s[2]<last&&s[2]-s[1]>=PAUSE).map(s=>[s[1],s[2]]),[last,this.to]]
    this.pauses=gaps
    this.articulation=articulation(take,gaps)
    this.tipLimit=tipLimit(take.face,TIP_TIME)
    // A red strip narrower than the blade detector's two plateaux
    // can exclude contact, but does not locate the lower surface.
    this.tipContact=take.face?.tongueClear&&tipLimit(take.face,TIP_TIME,take.face.tongueClear)
    this.blade=bladeAt(take.face,TIP_TIME)
    const early=new Map()
    gaps.forEach(([a,b],g)=>{
      if(g===gaps.length-1)return ask(a+.10,b,REST)
      const next=sounds.findIndex(s=>s[0]!==QUIET&&s[1]>b-1e-6),s=sounds[next]?.[0],lead=VOWELS.has(s)||s==='HH'?Math.min(READY,.6*(b-a)):0
      early.set(next,lead)
      if(g>0){ask(a+.12,b-SIGH-.1,PARTED);ask(Math.max(a+.08,b-SIGH),b-.10-lead,BREATH)}
      else if(lead||'MBP'.includes(s))ask(a,b-lead-(lead?.15:.03),REST) // opens just in time; a line that begins with m, b or p begins with closed lips
      else{ask(a,b-.36,REST);ask(b-.34,b-.10,BREATH)}
    })
    // ---- the sounds
    for(const [q,[s,from,b,stress]] of sounds.entries()){
      if(s===QUIET)continue
      const v=VOWELS.has(s),h=v&&sounds[q-1]?.[0]==='HH'?1:0,a=sounds[q-h][1]-(early.get(q-h)??0) // an h already has the shape of its vowel
      const level=v?dB(from,b):null,big=v?effort*clamp(1+.03*((level??middle)-middle),.65,1.3)*(1+.25*(stress??0)):1
      const glide=GLIDES[s]
      if(glide){const m=from+(b-from)*glide[2];ask(a,m,glide[0],big);ask(m,b,glide[1],big)}
      else if(WANTS[s])ask(a,b,WANTS[s],big)
      const tongue=(k,size,lead)=>each(from-lead,b+TIP_TIME,(i,t)=>{this[k][i]=Math.max(this[k][i],size*smooth((t-from+lead)/lead)*smooth((b+TIP_TIME-t)/TIP_TIME))})
      for(const k in TONGUE)if(TONGUE[k][s])tongue(k,TONGUE[k][s],TIP_TIME)
      if(FORWARD[s])tongue('JawForward',FORWARD[s],.08)
    }
    for(const k in REACH)this[k].set(nearest(want[k],weight[k],REACH[k],dt))
    for(let i=0;i<n;i++)this.open[i]=Math.max(0,this.open[i])
    // ---- lips that must touch. They arrive while still moving fast, press, and spring apart.
    const bites=sounds.filter(s=>s[0]==='F'||s[0]==='V').map(s=>[s[1]-(s[0]==='V'?.010:0),s[2]-.006]) // v hums before it hisses, so the lip is there first
    const land=(k,a,b,q)=>{
      const slides=take.face&&k==='tuck';let near=slides?SLIDE:take.face?LAST:LANDING,part=slides?SLIDE:take.face?LAST:PARTING
      if(k==='seal')for(const [s,e] of bites){ // from the teeth to the other lip and back is a short way: "five brave", "above", "him for"
        if(e<a+.03&&e>a-LANDING)near=Math.min(near,clamp(a-e+.024,.028,LANDING))
        if(s>b-.03&&s<b+.08)part=Math.min(part,.045)
      }
      each(a-near,b+part,(i,t)=>{const v=t>=a&&t<=b?1:slides?smooth(t<a?(t-a+near)/near:1-(t-b)/part):t<a?clamp((t-a+near)/near)**(near<.05?1.3:1.7):clamp(1-(t-b)/part)**1.6;this[k][i]=Math.max(this[k][i],v)})
      if(q)each(a,b,(i,t)=>{this.press[i]=Math.max(this.press[i],q*Math.sin(Math.PI*clamp((t-a)/(b-a)))**.7)})
    }
    for(const c of shut){const plosive=sounds.slice(c.sounds[0],c.sounds[1]+1).some(s=>s[0]!=='M');land('seal',c.shut-.004,c.open-.004,Math.min(1,(plosive?.75:.45)*Math.sqrt(effort)))}
    for(const [a,b] of bites)land('tuck',a,b)
    // A lip cannot do both at once: as far as it closes against the other lip, it leaves the teeth.
    for(let i=0;i<n;i++)this.tuck[i]=Math.min(this.tuck[i],1-this.seal[i])
    // ---- how much the mouth is talking: up before the first sound, down after the last, and in long pauses
    const busy=[];for(const [a,b] of gaps.slice(1,-1))if(b-a>1.3)busy.push([a+.3,b-.5])
    let on=first-.15
    for(const [a,b] of [...busy,[last+.15,null]]){each(on-.12,a+.12,(i,t)=>{this.talk[i]=Math.max(this.talk[i],smooth((t-on+.12)/.12)*smooth((a+.12-t)/.12))});on=b}
  }

  // The goal at a moment, read between two steps.
  at(t,out={}){
    const read=(names,t)=>{const x=clamp((t-this.from)*RATE,0,this.n-1.001),i=Math.floor(x),f=x-i;for(const k of names)out[k]=this[k][i]+f*(this[k][i+1]-this[k][i])}
    read(SHAPES,t+LEAD);read(TIMED,t)
    if(this.articulation)read(GESTURES,this.articulation(t))
    if(this.tipLimit||this.tipContact){
      const limit=Math.min(this.tipLimit?.(t)??1,this.tipContact?.(t)??1)
      out.TongueUp=Math.min(out.TongueUp,limit)
      out.TongueTeeth=Math.min(out.TongueTeeth,limit)
    }
    return out
  }
}
