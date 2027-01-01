// The face that goes with a recording: 383 numbers, against rest, 48 times a second, read from a film that was made to this very sound (perform.py), and how the head
// is held with it. Between two rows it follows the smoothest curve that passes through them.

import {QUIET} from './sounds.js'

const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),smooth=x=>{x=clamp(x);return x*x*(3-2*x)}
// The film comes in while she gets ready to speak and is there when the recording begins, which is when one hears her draw breath. But every film starts from her resting
// face, so what was on her face before stays on top of it until the film has found an expression of its own: OVER seconds after the first word. Otherwise a smile would be
// wiped off before every glad answer. Afterwards the film gives the face back slowly, and what moved her stays longer than a remark.
const OVER=.45,OUT=1.5,MOVED=2.8

export class Filmed{
  // about: `face` of a take. data: its numbers. pick: expressions' own way from 383 numbers to those it keeps. seconds: how long the recording is.
  constructor(about,data,pick,{seconds,feel={},sounds=[]}){
    const {numbers:n,samples,scale,turn}=about,wide=n+3,x=new Float32Array(n)
    Object.assign(this,{about,samples})
    this.rows=Array.from({length:samples},(_,i)=>{for(let k=0;k<n;k++)x[k]=data[i*wide+k]*scale;return Float32Array.from(pick(x))})
    this.turns=Array.from({length:samples},(_,i)=>[0,1,2].map(k=>data[i*wide+n+k]*turn))
    const moved=clamp((Math.max(0,...Object.entries(feel).map(([k,v])=>k==='Warmth'?0:v))-.2)/.4)
    this.first=-about.from/about.rate;this.begin=this.first;this.speaks=sounds.find(s=>s[0]!==QUIET)?.[1]??0
    // A recorded performance includes its own follow-through. Hold the
    // actual expression until the last measured pose, then release it in
    // the same time as the entrance. The directed mood is for unfilmed
    // voices. It must not extend a grin over the following reply.
    if(about.capture?.clock==='camera'){
      this.fade=Math.max(seconds,(samples-1-about.from)/about.rate)
      this.end=this.fade+Math.max(.12,-this.first)
    }else{
      this.fade=seconds+.2;this.end=this.fade+OUT+moved*(MOVED-OUT)
    }
    this.turn=[0,0,0]
  }
  level(t){return smooth((t-this.begin)/Math.max(.12,-this.begin))*smooth((this.end-t)/(this.end-this.fade))}
  // How far nothing else is on the face.
  alone(t){
    // Multi-view takes include her preparation in camera time. A prior
    // expression fading on the phoneme clock would overlap that movement.
    const level=this.level(t)
    return this.about.capture?.clock==='camera'?level:Math.min(level,smooth((t-this.begin)/(this.speaks+OVER-this.begin)))
  }
  weights(t){
    const x=clamp(this.about.from+t*this.about.rate,0,this.samples-1.001),i=Math.floor(x),u=x-i,at=j=>Math.min(this.samples-1,Math.max(0,j))
    return [[at(i-1),((2-u)*u-1)*u/2],[i,((3*u-5)*u*u+2)/2],[at(i+1),((4-3*u)*u+1)*u/2],[at(i+2),(u-1)*u*u/2]]
  }
  read(t,out){
    const w=this.weights(t),[a,b,c,d]=w.map(([j])=>this.rows[j]),[p,q,r,s]=w.map(v=>v[1])
    for(let k=0;k<out.length;k++)out[k]=p*a[k]+q*b[k]+r*c[k]+s*d[k]
    return out
  }
  // How the head is held, in degrees: up, to her left, tilted to her right.
  held(t,share=1){
    this.turn.fill(0)
    for(const [j,w] of this.weights(t))for(let k=0;k<3;k++)this.turn[k]+=share*w*this.turns[j][k]
    return this.turn
  }
  // Recorded exposures can be irregularly spaced on the new voice.
  // Interpolation stays within both measured lid openings.
  blink(t){
    const samples=this.about.blinkTrack
    if(!samples?.length||t<samples[0][0]||t>samples.at(-1)[0])return 0
    let i=0,j=samples.length-1
    while(j-i>1){
      const k=(i+j)>>1
      if(samples[k][0]<t)i=k
      else j=k
    }
    const a=samples[i],b=samples[j],f=b[0]>a[0]?clamp((t-a[0])/(b[0]-a[0])):0
    return clamp(a[1]+f*(b[1]-a[1]))
  }
  // Local eye angles about the speaker's own rest, on the face clock.
  // Keep the summed weight, so one line can give way to another or to life.
  addGaze(t,level,to){
    const samples=this.about.gaze
    if(!samples?.length||!(level>0))return
    let i=0,j=samples.length-1
    while(j-i>1){
      const k=(i+j)>>1
      if(samples[k][0]<t)i=k
      else j=k
    }
    const a=samples[i],b=samples[j],f=b[0]>a[0]?clamp((t-a[0])/(b[0]-a[0])):0
    for(let d=0;d<2;d++)to[d]+=level*(a[d+1]+f*(b[d+1]-a[d+1]))
    to[2]+=level
  }
  head(t){return this.held(t,this.level(t))}
}
