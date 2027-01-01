// How somebody listens, out of films in which they do nothing else: `hears` in speech.json, one film for each mood of what is said to them (perform.py, listens).
// Laid under whatever they hear, the start of the film on its first word and the end on its last. If it is much shorter or longer than what was said in the film,
// the middle is left out or runs on slower: what counts is how they begin to listen, and what it did to them when it was over.

const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),smooth=x=>{x=clamp(x);return x*x*(3-2*x)}
const IN=.7,OUT=2.2 // seconds in which listening comes over a face and leaves it

// Which film: the one with the feeling nearest to what is said, then the nearest in length, and rather one in which the face shows something; not the same twice running if another
// one is almost as good.
export function fitting(list,take,last=null){
  const span=s=>s[1]-s[0],off=h=>{let d=0;for(const k of new Set([...Object.keys(h.feel??{}),...Object.keys(take.feel??{})]))d+=Math.abs((h.feel?.[k]??0)-(take.feel?.[k]??0));return d+.4*Math.abs(Math.log(span(h.said)/span(spoken(take))))+.3*(1-(h.shows??1))+(h===last?.35:0)}
  return list?.length?list.reduce((a,b)=>off(b)<off(a)?b:a):null
}
const spoken=take=>take.words?.length?[take.words[0][2],take.words.at(-1)[3]]:[0,take.seconds??3]

// Start on start and end on end: which moment of the film belongs to a moment of the line, at its beginning and at its end, and where one goes over into the other.
function laid(about,take){
  const [a,b]=spoken(take),[c,d]=about.said,rate=clamp((d-c)/Math.max(.3,b-a),.75,1.3)
  return {a,b,c,d,rate,from:t=>c+(t-a)*(t<a?1:rate),to:t=>d+(t-b)*(t>b?1:rate),middle:(a+b)/2}
}
// When she blinks and where she looks while she listens, in the seconds of the line: {blinks: [t], looks: [[from, to, degrees to her left, degrees down]]}.
export function course(about,take){
  const {a,b,c,d,rate,middle}=laid(about,take),when=f=>{const t=a+(f-c)/(f<c?1:rate),u=b+(f-d)/(f>d?1:rate);return t<middle?t:u>middle?u:null}
  return {blinks:(about.blinks??[]).map(when).filter(t=>t!=null),looks:(about.looks??[]).map(([from,to,...dir])=>[when(from),when(to),...dir]).filter(([p,q])=>p!=null&&q!=null&&q>p+.1)}
}

// One film under one line, in the seconds of that line. The same questions can be put to it as to the film of a line of her own (filmed.js).
export class Listening{
  constructor(film,about,take,begin){
    const {a,b,d,from,to,middle}=laid(about,take),last=film.first+(film.samples-1)/about.rate
    Object.assign(this,{film,begin,from,to,middle,wide:clamp((b-a)/4,.25,.8),shows:about.shows??1})
    this.fade=b+Math.max(.3,last-d-.2);this.end=this.fade+OUT;this.row=null;this.turn=[0,0,0]
  }
  level(t){return smooth((t-this.begin)/IN)*smooth((this.end-t)/(this.end-this.fade))}
  alone(t){return this.shows*this.level(t)} // a film without any feeling in it leaves that to her own
  read(t,out){
    const w=smooth((t-this.middle)/this.wide+.5),{film}=this
    if(w<1)film.read(this.from(t),out)
    if(w>0){const more=this.row??=new Float32Array(out.length);film.read(this.to(t),more);for(let k=0;k<out.length;k++)out[k]=w<1?out[k]+w*(more[k]-out[k]):more[k]}
    return out
  }
  head(t){
    const w=smooth((t-this.middle)/this.wide+.5),l=this.level(t),a=[...this.film.held(this.from(t))],b=this.film.held(this.to(t))
    for(let k=0;k<3;k++)this.turn[k]=l*(a[k]+w*(b[k]-a[k]))
    return this.turn
  }
}
