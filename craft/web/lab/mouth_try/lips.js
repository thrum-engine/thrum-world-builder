// Lips: the two edges as 33 places across the mouth, brought together or to the teeth, and the pass on the graphics card that carries
// skin along with them and keeps every point of lips, cheeks and lining outside the teeth.

import * as T from 'three'
import {Taught} from './jaw.js'

const WIDE=512,N=33,clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),smooth=(a,b,x)=>{const t=clamp((x-a)/(b-a));return t*t*(3-2*t)}
const FULL='void main(){gl_Position=vec4(vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.),0.,1.);}'
const LOW_SHARE=.64 // of the way to meet, the lower lip goes this much
const SAG=.0021,SOON=.04 // a lower lip that has let go of the upper one hangs this much lower, in metres, where no picture of this person says how much; it is there once the jaw has opened this much
const MOST=.006 // metres an edge may be moved to where the pictures have it
const WIDER=0 // metres that each edge of the opening, as the pictures' own contrast shows it (mouth_moods.rim), lies inside of where a finder of lips sees it, in film and page alike
const BRIM=.014,THICK=.004 // metres past the red's border in which the skin stops going along with it, and as far as that border may be moved
const CORNERS=4 // places from a corner within which an outline has less and less to say about how high the lips are, where nobody has looked for the true end of the mouth
const CALM=.012,CALMER=50 // metres round a corner where the face's movements are spread out, and how many times a point takes over from its neighbours
const ZIP=[.0025,.0065,60] // metres round a corner in which the skin is drawn smooth altogether, and past which it stays as it is; how many times a point goes towards its neighbours
const CORNER=[.003,.010] // metres round a corner of the mouth in which the skin goes all the way with it, and past which it does not at all
const TOUCH=.0007 // metres between the lips that still count as closed: in a resting face's portrait they are hardly further apart, and wet lips cling
const WEB=9 // places over which the lips come together in depth towards the one where they touch: what one sees of a corner is a web, no step
const SURE=.001 // metres that lips which touch in a film are taught to press together, so that a pose near that one shuts them as well
const BLUNT=[.35,1.2],PARTED=.0003 // how fast, in metres a metre, an opening's edges may run together at its ends, and metres apart that count as open
const TIPS=.008 // metres from a corner over which the lips follow it to where the pictures have it
const ROUND=2 // places to either side from which one sees which way an edge runs
const RIM=.001 // on f and v the lower lip's rim stands this much above the cutting edges, as in the generated clips, so that its inside touches them

const NOTHING={close:0,forward:0,side:0,seal:0,press:0,teeth:0,talk:0,open:0,loose:0},STILL={turn:new T.Matrix3(),move:new T.Vector3(),still:true}

export class Lips{
  constructor(renderer,data,face,jaw,index){ // index: the body's triangles
    const {about}=data,high=face.high
    Object.assign(this,{renderer,data,face,jaw,high})
    const picture=(a,w,h,f,type,filter=T.NearestFilter)=>{const t=new T.DataTexture(a,w,h,f,type);t.minFilter=t.magFilter=filter;t.unpackAlignment=1;t.needsUpdate=true;return t}
    this.follow=new Float32Array(4*WIDE*high);this.shift=new Float32Array(4*WIDE*high)
    for(let i=0;i<this.follow.length;i+=4)this.follow[i+3]=-1 // not ours. -.05 is ours but free of the teeth
    data.vertex.forEach((v,i)=>{for(let k=0;k<4;k++){this.follow[4*v+k]=data.follow[4*i+k];this.shift[4*v+k]=data.shift[4*i+k]}})
    // The sculpt's lips meet nearly straight across. This person's own line, a dip under the bow for one, comes from their portrait (portrait.js): metres up for
    // each place. Both lips and the skin beside them go with it, and everything below takes that for the mouth at rest.
    const lift=data.portrait?.lift??0,level=data.portrait?.level?.map(v=>v+lift) // lift: how much higher the mouth as a whole sits than in the sculpt (mouth_shape.py)
    if(level)data.vertex.forEach((v,i)=>{const u=data.follow[4*i+1]+data.follow[4*i+2];if(data.follow[4*i+3]>-.5&&u>0){const c=clamp(data.follow[4*i],0,N-1),j=Math.min(N-2,c|0);this.shift[4*v+1]+=u*(level[j]+(c-j)*(level[j+1]-level[j]))}})
    // The skin of a corner goes along with the lips' last place, or the line would turn up into a hook there.
    if(level)for(const e of [0,N-1]){
      const own=level[e]-lift,mid=[0,0,0,0],at=(v,k)=>face.rest[4*v+k]
      data.vertex.forEach((v,i)=>{const f=data.follow;if(!(data.ink[4*i]>0)&&f[4*i+3]>-.5&&f[4*i+1]+f[4*i+2]>.9&&Math.abs(f[4*i]-e)<.3){for(let k=0;k<3;k++)mid[k]+=at(v,k);mid[3]++}})
      if(mid[3])data.vertex.forEach((v,i)=>{
        const f=data.follow;if(f[4*i+3]<=-.5)return
        const near=1-smooth(...CORNER,Math.hypot(at(v,0)-mid[0]/mid[3],at(v,1)-mid[1]/mid[3],at(v,2)-mid[2]/mid[3])),u=Math.max(0,f[4*i+1]+f[4*i+2]),c=clamp(f[4*i],0,N-1),j=Math.min(N-2,c|0)
        this.shift[4*v+1]+=near*(own-u*(level[j]+(c-j)*(level[j+1]-level[j])-lift))
      })
    }
    // And their shape: how far each point stands from where the sculpt has it, so that lips and the skin round them face the way they do in this person's portraits (mouth_shape.py).
    const shape=data.portrait?.shape
    if(shape?.count===data.vertex.length){const a=new Int16Array(Uint8Array.from(atob(shape.move),c=>c.charCodeAt(0)).buffer);data.vertex.forEach((v,i)=>{for(let k=0;k<3;k++)this.shift[4*v+k]+=a[3*i+k]*shape.unit})}
    this.zip(index)
    this.followMap=picture(this.follow,WIDE,high,T.RGBAFormat,T.FloatType)
    this.shiftMap=picture(this.shift,WIDE,high,T.RGBAFormat,T.FloatType)
    this.brimAt=new Float32Array(2*WIDE*high);this.brimMap=picture(this.brimAt,WIDE,high,T.RGFormat,T.FloatType);this.brim=Array.from({length:N},()=>new T.Vector2()) // how closely each point goes with the red's border above and below, and how far that has gone up
    // Colour of the lining, and how far inside it lies. Zero for skin that is not lining.
    const ink=this.ink=new Uint8Array(4*WIDE*high)
    data.vertex.forEach((v,i)=>{for(let k=0;k<4;k++)ink[4*v+k]=data.ink[4*i+k]})
    this.inkMap=picture(ink,WIDE,high,T.RGBAFormat,T.UnsignedByteType)
    // Two numbers a point. How far it goes along with what the jaw does by itself: the bone's own weight stops too suddenly for that.
    // And how closely it hangs from the lips' edge, for the lining. The other two bytes say which row of `calm` is its own, if any.
    const carry=this.carry=new Uint8Array(4*WIDE*high);for(let v=0;v<WIDE*high;v++){carry[4*v]=data.carry[2*v];carry[4*v+1]=data.carry[2*v+1]}
    // Both rows' reach one above the other, in half floats so that the card may blend between texels.
    const {angles,heights,step,base}=about.reach,half=new Uint16Array(angles*heights*2)
    for(let i=0;i<angles*heights;i++){half[i]=T.DataUtils.toHalfFloat(100*data.reach_upper[i]);half[angles*heights+i]=T.DataUtils.toHalfFloat(100*data.reach_lower[i])}
    this.reachMap=picture(half,angles,2*heights,T.RedFormat,T.HalfFloatType,T.LinearFilter)
    this.reachMap.internalFormat='R16F'
    this.angles=angles;this.heights=heights;this.stepY=step;this.base=base;this.axis=about.axis;this.span=about.span

    const V=()=>Array.from({length:N},()=>new T.Vector3())
    this.rest=[V(),V()];this.now=[V(),V()];this.move=[V(),V()];this.gone=[V(),V()];this.hold=[new Float32Array(N),new Float32Array(N)]
    this.peel=new Float32Array(N);this.touch=new Float32Array(N)
    this.motion=this.gather(data)
    this.calmMap=picture(this.spread(index),this.motion.n,Math.max(1,this.calm.size),T.RGBAFormat,T.HalfFloatType)
    // Lining and skin are two meshes that share the lips' edge. What a person's pictures add to an expression is known for the skin only, so on that edge
    // the lining takes the skin's word for it, or a crack opens between them through which one sees the teeth.
    const place=v=>[0,1,2].map(k=>Math.round(1e6*face.rest[4*v+k])).join(),skin=new Map(),twins=[];this.twin=new Map()
    for(const v of data.vertex)if(!(ink[4*v]>0))skin.set(place(v),v)
    for(const v of data.vertex)if(ink[4*v]>0){const s=skin.get(place(v));if(s!==undefined){const k=32768+twins.push(s)-1;this.twin.set(v,s);carry[4*v+2]=k&255;carry[4*v+3]=k>>8}}
    const some=new Float32Array(256*Math.max(1,Math.ceil(twins.length/256)));some.set(twins);this.twinMap=picture(some,256,some.length/256,T.RedFormat,T.FloatType)
    this.carryMap=picture(carry,WIDE,high,T.RGBAFormat,T.UnsignedByteType)
    this.gap0=this.rest[0].map((u,i)=>u.y-this.rest[1][i].y)
    this.dragged=this.drag()
    this.passes()
    this.inner=this.lining()
    this.fix=this.taught=this.thick=this.drop=null;this.fixed=new Float32Array(4*N);this.crest=[0,.0012] // what the pictures of this person add to the edges: across and up for each place, upper lip first. crest: how far inside its edge the part of a lip lies that one sees last from the front, in metres
  }

  // A sculpt's lips part once more before they end, and each corner is a pit one looks into. A person's lie on each other to the last, and where they end the skin is all but level.
  // So round each corner the skin is drawn smooth, with the two edges tied together as if they were one surface, and the lining goes along behind.
  zip(index){
    const {data,face:{rest:R},shift:S,follow:F}=this,N3=WIDE*this.high,own=new Uint8Array(N3),key=v=>[0,1,2].map(k=>Math.round(1e6*R[4*v+k])).join(),skin=new Map(),P=v=>new T.Vector3(R[4*v]+S[4*v],R[4*v+1]+S[4*v+1],R[4*v+2]+S[4*v+2])
    data.vertex.forEach((v,i)=>{own[v]=data.ink[4*i]>0?2:1;if(own[v]===1)skin.set(key(v),v)}) // 1 skin, 2 lining
    const edge=new Map();data.vertex.forEach(v=>{if(own[v]===2){const s=skin.get(key(v));if(s!==undefined)edge.set(s,v)}}) // where both begin
    this.zipped=[0,N-1].map(e=>{
      const middle=new T.Vector3();let n=0;for(const v of edge.keys())if(Math.abs(F[4*v]-e)<1.3){middle.add(P(v));n++}
      if(!n)return 0
      middle.multiplyScalar(1/n)
      const now=new Map(),share=new Map(),beside=new Map();data.vertex.forEach(v=>{if(own[v]===1){const p=P(v),d=p.distanceTo(middle);if(d<ZIP[1]+.004){now.set(v,p);share.set(v,1-smooth(ZIP[0],ZIP[1],d))}}})
      for(let t=0;t<index.length;t+=3){const f=[index[t],index[t+1],index[t+2]];if(f.every(v=>now.has(v)))for(const v of f){if(!beside.has(v))beside.set(v,new Map());for(const w of f)if(w!==v)beside.get(v).set(w,1)}}
      const rims=[...edge.keys()].filter(v=>now.has(v)),up=rims.filter(v=>F[4*v+1]>F[4*v+2]),low=rims.filter(v=>F[4*v+1]<=F[4*v+2])
      for(const [a,b] of [[up,low],[low,up]])for(const v of a){let best=null,d=1;for(const w of b){const q=Math.abs(F[4*v]-F[4*w]);if(q<d){d=q;best=w}}if(best!==null&&beside.has(v)&&beside.has(best)){beside.get(v).set(best,4);beside.get(best).set(v,4)}} // the two edges hold each other
      const was=new Map([...now].map(([v,p])=>[v,p.clone()]))
      for(let r=0;r<ZIP[2];r++){const next=new Map();for(const [v,p] of now){const w=share.get(v),b=beside.get(v);if(!(w>0)||!b)continue;const m=new T.Vector3();let s=0;for(const [q,k] of b){m.addScaledVector(now.get(q),k);s+=k}next.set(v,p.clone().lerp(m.multiplyScalar(1/s),.6*w))}for(const [v,p] of next)now.set(v,p)}
      let most=0;const move=new Map();for(const [v,p] of now){const d=p.clone().sub(was.get(v));move.set(v,d);most=Math.max(most,d.length());for(let k=0;k<3;k++)S[4*v+k]+=d.getComponent(k)}
      // The lining: as much as the nearest place on the edge, less the deeper it lies.
      data.vertex.forEach(v=>{if(own[v]!==2)return;const p=P(v);if(p.distanceTo(middle)>ZIP[1]+.008)return;const s=skin.get(key(v));let near=s!==undefined&&move.has(s)?s:null,d=0;if(near===null){d=1;for(const w of rims){const q=was.get(w).distanceTo(p);if(q<d){d=q;near=w}}}if(near!==null){const w=1-smooth(.002,.012,d);for(let k=0;k<3;k++)S[4*v+k]+=w*move.get(near).getComponent(k)}})
      return most
    })
  }

  // How each face number moves the lips' edges and the chin, read from the face's own movements.
  gather({lip_vertex:id,lip_share:share,chin}){
    const {face}=this,set=face.sets.find(s=>s.name==='low'),k=face.sets.indexOf(set),scale=face.space.about.scale,rest=face.rest,out={edges:new Float32Array(set.n*2*N*3),chin:new Float32Array(set.n*3),row:set.row,n:set.n}
    const add=(v,w,to,o,j)=>{const p=face.where[4*v+k];if(p<0)return;const q=3*(p+j*set.points),s=w*scale[set.row+j];to[o]+=s*set.data[q];to[o+1]+=s*set.data[q+1];to[o+2]+=s*set.data[q+2]}
    for(let l=0;l<2;l++)for(let i=0;i<N;i++){
      const o=2*(l*N+i),a=id[o],b=id[o+1],t=share[l*N+i],r=this.rest[l][i],s=this.shift
      r.set(0,0,0)
      for(const [v,w] of [[a,1-t],[b,t]]){r.x+=w*(rest[4*v]+s[4*v]);r.y+=w*(rest[4*v+1]+s[4*v+1]);r.z+=w*(rest[4*v+2]+s[4*v+2]);this.hold[l][i]+=w*this.carry[4*v]/255}
      for(let j=0;j<set.n;j++)for(const [v,w] of [[a,1-t],[b,t]])add(v,w,out.edges,3*(2*N*j+l*N+i),j)
    }
    for(let j=0;j<set.n;j++)for(const v of chin)add(v,1/chin.length,out.chin,3*j,j)
    return out
  }

  // Beside the corners a laugh presses the skin together so hard that it folds over itself and shows its back. So there each of the face's movements is
  // spread over a few millimetres of skin, except on the lips' own edge. What that adds to each point is kept for each movement: a row per point.
  spread(index){
    const {face,rest,ink,motion:{row,n},data}=this,set=face.sets.find(s=>s.name==='low'),k=face.sets.indexOf(set),scale=face.space.about.scale,R=face.rest,S=this.shift,near=new Map(),p=new T.Vector3(),much=[]
    this.calm=near
    data.vertex.forEach((v,i)=>{
      if(ink[4*v]>0||data.follow[4*i+3]<=-.5)return
      p.set(R[4*v]+S[4*v],R[4*v+1]+S[4*v+1],R[4*v+2]+S[4*v+2]);const e=p.x<this.axis[0]?0:N-1,far=p.distanceTo(rest[0][e]);if(far>CALM)return
      let line=1;for(const l of [0,1])for(let j=0;j<8;j++)line=Math.min(line,p.distanceTo(rest[l][Math.abs(e-j)]))
      const m=smooth(CALM,.65*CALM,far)*smooth(.0004,.0022,line);if(m>.01){near.set(v,near.size);much.push(m)}
    })
    const size=near.size,beside=much.map(()=>new Set()),own=new Map(),at=v=>{ // how each number of the face moves a point
      let a=own.get(v);if(a)return a
      own.set(v,a=new Float32Array(3*n));const o=face.where[4*v+k];if(o>=0)for(let j=0;j<n;j++)for(let c=0;c<3;c++)a[3*j+c]=scale[row+j]*set.data[3*(o+j*set.points)+c]
      return a
    }
    for(let t=0;t<index.length;t+=3)for(let q=0;q<3;q++){const i=near.get(index[t+q]);if(i!==undefined)for(let r=1;r<3;r++){const v=index[t+(q+r)%3];if(!(ink[4*v]>0))beside[i].add(v)}}
    const ids=[...near.keys()];let now=ids.map(v=>at(v).slice())
    for(let turn=0;turn<CALMER;turn++)now=now.map((a,i)=>{
      const b=new Float32Array(3*n),w=.7*much[i]/Math.max(1,beside[i].size)
      for(const v of beside[i]){const j=near.get(v),o=j===undefined?at(v):now[j];for(let c=0;c<3*n;c++)b[c]+=w*(o[c]-a[c])}
      for(let c=0;c<3*n;c++)b[c]+=a[c]
      return b
    })
    const half=new Uint16Array(4*n*Math.max(1,size));this.calmer=new Float32Array(3*n*size)
    ids.forEach((v,i)=>{const a=at(v);for(let j=0;j<n;j++)for(let c=0;c<3;c++){const d=now[i][3*j+c]-a[3*j+c];this.calmer[3*(i*n+j)+c]=d;half[4*(i*n+j)+c]=T.DataUtils.toHalfFloat(100*d)};this.carry[4*v+2]=(i+1)&255;this.carry[4*v+3]=(i+1)>>8})
    return half
  }
  // The same for one point on the processor: what that adds, numbers being those of the lower face.
  ease(v,numbers,from,p){const i=this.calm.get(v);if(i===undefined)return p;const {n}=this.motion,c=this.calmer;for(let j=0;j<n;j++){const w=numbers[from+j],o=3*(i*n+j);if(w){p.x+=w*c[o];p.y+=w*c[o+1];p.z+=w*c[o+2]}}return p}

  // How far the shared shape for an opening jaw pulls the upper lip's edge down. In people's pictures that lip stays where it is, so `solve`
  // takes it out again.
  drag(){
    const {about,shapes}=this.face.space,{edges,row,n}=this.motion,out=new Float32Array(N),J=about.shapes?.indexOf('JawOpen')??-1,C=about.channels?.length??0,M=about.numbers.length
    if(J>=0)for(let j=0;j<n;j++){let w=0;for(let c=0;c<C;c++)w+=shapes[(J*C+c)*M+row+j];if(w)for(let i=0;i<N;i++)out[i]+=w*edges[3*(2*N*j+i)+1]}
    return out
  }

  // How many metres of the middle teeth are in sight above and below. A lip that covers them all and more counts below zero.
  shows(){
    const [U,L]=[this.now[0][16],this.now[1][16]],e=this.e2??=[0,0],a=this.data.edge_lower,k=a.length/4|0,m=j=>(a[2*k-2+j]+a[2*k+j])/2,p=(this.p2??=new T.Vector3()).set(this.axis[0],m(0),this.axis[1]+m(1)).applyMatrix3(this.jaw.turn).add(this.jaw.move)
    this.edge(U.x,U.z,e);return [U.y-e[0],p.y-L.y]
  }

  // The points just inside each place on the edges. A lower lip's rim stands above its edge, so what one sees of it from the front is some of these.
  lining(){
    const {data,face:{rest:R},shift:S,rest}=this,out=[0,1].map(()=>Array.from({length:N},()=>[])),p=new T.Vector3()
    data.vertex.forEach((v,i)=>{
      const c=data.follow[4*i],u=data.follow[4*i+1],l=data.follow[4*i+2]
      if(data.ink[4*i]<=0||u+l<.02)return
      const k=u>l?0:1,j=Math.min(N-1,Math.max(0,Math.round(c)));p.set(R[4*v]+S[4*v],R[4*v+1]+S[4*v+1],R[4*v+2]+S[4*v+2])
      if(p.distanceTo(rest[k][j])<.0075)out[k][j].push(v)
    })
    return out
  }
  // What the face adds at each place on the edges beyond its numbers: this person's own expressions, the shapes from their films (face.beyond).
  beyond(out){
    const {face,data:{lip_vertex:id,lip_share:share}}=this,d=this.d4??=[0,0,0];out.fill(0)
    if(face.beyond)for(let k=0;k<2*N;k++)for(let e=0;e<2;e++){const w=e?share[k]:1-share[k];if(w){d.fill(0);face.beyond(id[2*k+e],d);for(let c=0;c<3;c++)out[3*k+c]+=w*d[c]}}
    return out
  }
  // Where the numbers of a face put one of them, lips and teeth included.
  lies(v,numbers,p){
    const {face}=this,{row,n}=this.motion,set=face.sets.find(s=>s.name==='low'),k=face.sets.indexOf(set),S=face.space.about.scale,at=face.where[4*v+k],o=4*v
    p.set(face.rest[o],face.rest[o+1],face.rest[o+2])
    if(at>=0)for(let j=0;j<n;j++){const q=3*(at+j*set.points),w=numbers[j]*S[row+j];if(w){p.x+=w*set.data[q];p.y+=w*set.data[q+1];p.z+=w*set.data[q+2]}}
    if(face.beyond){const d=this.d5??=[0,0,0];d.fill(0);face.beyond(this.twin.get(v)??v,d);p.x+=d[0];p.y+=d[1];p.z+=d[2]}
    return this.put(v,this.ease(v,numbers,0,p),STILL)
  }

  // What a pose of the lips looks like: where the face's numbers alone put both edges at every fourth place, their middle and how they lie to each other, in millimetres. The latter
  // counts more, because whether lips touch matters most.
  likeness(flat,out=new Float32Array(54)){
    for(let i=0,o=0;i<N;i+=4)for(let c=0;c<3;c++,o+=2){const u=1e3*flat[3*i+c]/3,l=1e3*flat[3*(N+i)+c]/3;out[o]=(u+l)/2;out[o+1]=1.414*(u-l)}
    return out
  }

  // This person's own lips, wherever their pictures show the mouth open. The face draws the opening from few numbers and comes within a millimetre or
  // three of it, which is the difference between teeth and no teeth. So both edges are laid on the outline mouth_moods.py found, through the
  // camera of each picture, and what was missing there is given to every pose as far as it is like that one (`Taught` in jaw.js). A dropped jaw has its own, because in speech the same
  // movement leaves the lips to the sounds. moods: what was read; names, shape(name): the expressions and their numbers; rest: degrees from the bite.
  // spoken: moments out of this person's talking films, read the same way (mouth_film.py), with their own numbers.
  learn(moods,names,shape,rest,spoken=[],known=null){
    if(known){this.fix=known.fix;this.drop=known.drop;this.crest=known.crest;return}
    const {jaw,face,motion:{row,n}}=this,psi=new Float32Array(this.face.size),c=new T.Vector3(),told=this.told={}
    const pose=(s,film)=>{face.suppose?.(s,film);psi.fill(0);psi.set(s,row);const a=jaw.correct(psi,row,jaw.read(this.chinMove(psi,c),{}));jaw.pose(Math.max(jaw.touching(0,0),a.open),a.forward,a.side)}
    const lay=(s,seen)=>{ // the edges' corrections for one expression, found in a few rounds because lips give way to teeth
      const add=new Float32Array(4*N);pose(s,seen.spoken);let miss=0
      for(let turn=0;turn<4;turn++){
        this.given=add;this.solve(psi,NOTHING,STILL,9)
        const step=new Float32Array(4*N),many=seen.lips.length;miss=0 // across for either lip, then how high the two meet, or would, and how far they are apart
        for(const pic of seen.lips){
          const apart=this.apart(pic)
          for(let i=0;i<N;i++){
            const [u,l]=[0,1].map(l=>this.toOutline(pic,l,i,s)),shut=apart[i]<0,m=shut?(u[1]+l[1])/2:LOW_SHARE*u[1]+(1-LOW_SHARE)*l[1],x=(u[0]+l[0])/2
            step[2*i]+=(shut?x:u[0])/many;step[2*(N+i)]+=(shut?x:l[0])/many;step[2*i+1]+=m/many;step[2*(N+i)+1]+=(shut?apart[i]-this.before[i]:u[1]-l[1])/many;miss+=(shut?2*m*m:u[2]*u[2]+l[2]*l[2])/many/(2*N)
          }
        }
        const even=(c,k)=>Array.from({length:N},(_,i)=>{let s=0,w=0;for(let d=-2;d<=2;d++){const j=i+d;if(j<0||j>=N)continue;const f=3-Math.abs(d);w+=f;s+=f*step[2*(c*N+j)+k]}return s/w}),[X,Y,Z,G]=[even(0,0),even(1,0),even(0,1),even(1,1)]
        for(let i=0;i<N;i++){
          const e=Math.min(i,N-1-i),m=Z[i]*(seen.lips[0].ended?.[i<16?0:1]?1:smooth(0,CORNERS,e)),g=G[i]*smooth(0,2,e),put=(o,v)=>{add[o]=clamp(add[o]+v,-MOST,MOST)}
          put(2*i,X[i]);put(2*(N+i),Y[i]);put(2*i+1,m+(1-LOW_SHARE)*g);put(2*(N+i)+1,m-LOW_SHARE*g)
        }
      }
      this.given=null;told[seen.name]=1e3*Math.sqrt(miss);return add
    }
    const plain=(s,film)=>{pose(s,film);this.given=new Float32Array(4*N);this.solve(psi,NOTHING,STILL,9);this.given=null;lies.push(this.flat.slice());gaps.push(this.before.slice())} // where the numbers alone put the edges
    const rows=[],aims=[],sure=[],lies=[],gaps=[],dropped=shape('JawOpen')
    // Where the mouth ends. The faces' numbers and the outlines have it where the detector puts a corner, and that slips inwards as soon as lips push forward or smile. The films show the
    // true end of the dark line (mouth_film.py), and how far past our corner that lies in a resting face is known from the same films: so much belongs to the drawn fold, not to the lips.
    const see=({R,t,f:F,c:o=[512,512]},p)=>{const z=R[6]*p.x+R[7]*p.y+R[8]*p.z+t[2];return [F*(R[0]*p.x+R[1]*p.y+R[2]*p.z+t[0])/z+o[0],F*(R[3]*p.x+R[4]*p.y+R[5]*p.z+t[1])/z+o[1],z/F]}
    const past={all:[[],[]]},half=a=>[...a].sort((x,y)=>x-y)[a.length>>1]
    for(const f of spoken)if(f.rest&&f.ends){pose(f.shape,true);this.given=new Float32Array(4*N);this.solve(psi,NOTHING,STILL,9);this.given=null;f.ends.forEach((e,k)=>{if(!e)return;const [x,y,m]=see(f.camera,this.now[0][k?N-1:0]),d=[(e[0]-x)*m,(e[1]-y)*m];past.all[k].push(d);((past[f.film]??=[[],[]])[k]).push(d)})}
    this.past=past;const beyond=(f,k)=>{const a=past[f.film]?.[k]?.length?past[f.film][k]:past.all[k];return a.length?[half(a.map(d=>d[0])),half(a.map(d=>d[1]))]:null}
    const ended=f=>{ // the outline with its ends where the mouth ends
      if(!f.ends||!f.lips)return f.lips
      const {upper,lower}=f.lips,U=upper.line.map(p=>[...p]),L=lower.line.map(p=>[...p])
      f.ends.forEach((e,k)=>{
        const b=e&&!e[2]&&beyond(f,k);if(!b)return // open right up to the end: the outline has it already
        const i=k?U.length-1:0,m=see(f.camera,this.rest[0][k?N-1:0])[2],to=[e[0]-b[0]/m,e[1]-b[1]/m],d=[0,1].map(c=>to[c]-(U[i][c]+L[i][c])/2)
        for(const line of [U,L]){const [x,y]=line[k?line.length-1:0];for(const p of line){const w=1-smooth(0,TIPS,m*Math.hypot(p[0]-x,p[1]-y));p[0]+=w*d[0];p[1]+=w*d[1]}}
      })
      return {...f.lips,upper:{...upper,line:U},lower:{...lower,line:L},ended:f.ends.map((e,k)=>!!e&&!!past.all[k].length)}
    }
    for(const name of names){
      const s=shape(name);if(!s)continue
      const seen=name==='JawOpen'?null:moods?.[name]
      if(seen?.lips?.length)plain(s),rows.push(s),aims.push(lay(s,{...seen,name})),sure.push(1)
      else if(!seen)plain(s),rows.push(s),aims.push(new Float32Array(4*N)),sure.push(.5)
    }
    for(const f of spoken){
      plain(f.shape,true)
      if(f.lips)rows.push(f.shape),aims.push(lay(f.shape,{lips:[ended(f)],name:f.name,spoken:true})),sure.push(1)
      else{ // the lips meet there: whatever is still open is shared out between them
        const add=new Float32Array(4*N);pose(f.shape,true);this.given=add;this.solve(psi,NOTHING,STILL,9);this.given=null
        for(let i=0;i<N;i++){const g=smooth(0,2,Math.min(i,N-1-i))*clamp(this.before[i]+TOUCH+SURE,0,MOST);add[2*i+1]=-(1-LOW_SHARE)*g;add[2*(N+i)+1]=LOW_SHARE*g}
        f.ends?.forEach((e,k)=>{
          const b=e&&beyond(f,k);if(!b)return
          const j=k?N-1:0,{R}=f.camera,[x,y,m]=see(f.camera,this.now[0][j]),u=(e[0]-x)*m-b[0],v=(e[1]-y)*m-b[1],dx=R[0]*u+R[3]*v,dy=R[1]*u+R[4]*v
          for(let i=0;i<N;i++){const w=1-smooth(0,TIPS,Math.abs(this.rest[0][i].x-this.rest[0][j].x));for(const l of [0,1]){add[2*(l*N+i)]+=w*dx;add[2*(l*N+i)+1]+=w*dy}}
        })
        rows.push(f.shape);aims.push(add);sure.push(1)
      }
    }
    this.taught={rows,aims:aims.map(a=>[...a].map(v=>1e3*v)),sure,lies,gaps};
    this.debug=(k)=>{ // how far the edges are from the outline, place by place: with what was asked for, and with what was learned
      const f=spoken[k],pic=ended(f),at=rows.indexOf(f.shape),out={name:f.name};if(!pic)return null
      for(const how of ['asked','learned']){const fix=this.fix;pose(f.shape,true);if(how==='asked'){this.given=aims[at];this.solve(psi,NOTHING,STILL,9);this.given=null}else this.solve(psi,NOTHING,STILL,9)
        out[how]=[0,1].map(l=>Array.from({length:N},(_,i)=>{const p=this.now[l][i],[u,v,m]=see(pic,p),line=(l?pic.lower:pic.upper).line,j=i<16?0:line.length-1,o=this.toOutline(pic,l,i,f.shape);return [+(1e3*o[2]).toFixed(2),+((line[j][0]-u)*m*1e3).toFixed(2),+((line[j][1]-v)*m*1e3).toFixed(2)]}))}
      return out}
this.fix=sure.includes(1)?new Taught([new Float32Array(54),...lies.map(f=>this.likeness(f))],[new Float32Array(4*N),...this.taught.aims],[1e6,...sure]):null // first the resting face, where nothing may be added
    const seen=moods?.JawOpen;this.drop=null
    if(dropped&&seen?.lips?.length){
      const open=w=>{for(let j=0;j<n;j++)psi[row+j]=w*dropped[j];return jaw.read(this.chinMove(psi,c),{}).open}
      psi.fill(0);let lo=0,hi=1.5;for(let i=0;i<30;i++){const w=(lo+hi)/2;open(w)<seen.open-rest?lo=w:hi=w}
      this.drop={w:lo,add:lay(dropped.map(v=>v*lo),{...seen,name:'JawOpen'})}
      this.crest=this.far.map(f=>f.slice(9,24).reduce((a,b)=>a+b/15,0))
    }
    face.suppose?.(null)
    for(const l of [0,1])for(let i=0;i<N;i++){this.now[l][i].copy(this.rest[l][i]);this.move[l][i].set(0,0,0);this.gone[l][i].set(0,0,0)}
    this.peel.fill(0);jaw.pose(0,0,0)
  }
  // How far one place of a lip is from the outline in a picture: metres across and up, and how far off that is square to the outline.
  // Where the red ends, above and below. Films show how thick a lip is in every pose, and that is learned as its edges are: the border goes up or down, the edge itself
  // stays, and so does the chin. past: how far beyond the border a point of the resting face lies (red.js), map: each point's place on the lips.
  learnBrims(spoken,past,map,known){
    const {data,face:{rest:R},shift:S,motion:{row,n},jaw,brimAt}=this,near=[0,1].map(()=>Array.from({length:N},()=>[])),p=new T.Vector3(),c=new T.Vector3(),psi=new Float32Array(this.face.size)
    this.thick=known?.thick??null;brimAt.fill(0)
    const seen=spoken.filter(f=>f.red&&f.camera)
    if(!past||!this.thick&&seen.length<8){this.brimMap.needsUpdate=true;return}
    data.vertex.forEach((v,i)=>{
      const m=map[4*v+3];if(data.ink[4*i]>0||m<.05||data.follow[4*i+3]<=-.5)return
      const at=map[4*v]/m,up=map[4*v+1]/m,d=map[4*v+2]/m,l=up>.5?0:1,e=past(R[4*v]+S[4*v],R[4*v+1]+S[4*v+1],l),r=clamp(d/Math.max(1e-4,d-e)),j=Math.round(at)
      const w=(e<0?r*r*(3-2*r):1-smooth(0,BRIM,e))*smooth(1,7,Math.min(at,N-1-at))*smooth(0,.4,m);brimAt[2*v]=w*up;brimAt[2*v+1]=w*(1-up)
      if(Math.abs(e)<.0018&&j>=0&&j<N&&m>.5)near[l][j].push([v,e])
    })
    this.brimMap.needsUpdate=true;if(this.thick)return
    for(const q of near.flat()){q.sort((a,b)=>Math.abs(a[1])-Math.abs(b[1]));q.length=Math.min(q.length,4)}
    const like=[],aims=[],sure=[]
    for(const f of seen){
      const {R:Q,t,f:lens,c:[cx,cy]=f.lips?.c??[512,512]}=f.camera,add=new Float32Array(2*N),have=new Float32Array(2*N)
      this.face.suppose?.(f.shape,true);psi.fill(0);psi.set(f.shape,row);const a=jaw.correct(psi,row,jaw.read(this.chinMove(psi,c),{}));jaw.pose(Math.max(jaw.touching(0,0),a.open),a.forward,a.side);this.solve(psi,NOTHING,STILL,9);like.push(this.likeness(this.flat))
      for(let l=0;l<2;l++)for(let i=0;i<N;i++){
        let X=0,Y=0,Z=0,E=0,W=0
        for(const [v,e] of near[l][i]){const k=1/(e*e+1e-7);this.lies(v,f.shape,p);const z=Q[6]*p.x+Q[7]*p.y+Q[8]*p.z+t[2];X+=k*(lens*(Q[0]*p.x+Q[1]*p.y+Q[2]*p.z+t[0])/z+cx);Y+=k*(lens*(Q[3]*p.x+Q[4]*p.y+Q[5]*p.z+t[1])/z+cy);Z+=k*z/lens;E+=k*e;W+=k}
        const line=f.red[l?'lower':'upper'];if(!W)continue
        X/=W;Z/=W;Y=Y/W-(l?1:-1)*E/W/Z;let best=1e9,off=0,end=true // in the picture down is positive
        for(let j=0;j<line.length-1;j++){ // the nearest place of the film's border: straight up, a border that runs down to a corner seemed four millimetres away when it was two to the side
          const [q,r]=[line[j],line[j+1]],a=r[0]-q[0],b=r[1]-q[1],s=((X-q[0])*a+(Y-q[1])*b)/(a*a+b*b||1),g=clamp(s),x=q[0]+g*a-X,y=q[1]+g*b-Y,d=Math.hypot(x,y)
          if(d<best){best=d;off=y;end=(j===0&&s<0)||(j===line.length-2&&s>1)}
        }
        if(end||best*Z>.006)continue
        add[l*N+i]=1e3*clamp(Q[4]*off*Z,-THICK,THICK);have[l*N+i]=1
      }
      const even=new Float32Array(2*N);for(let l=0;l<2;l++)for(let i=0;i<N;i++){let s=0,w=0;for(let d=-3;d<=3;d++){const j=i+d;if(j<0||j>=N||!have[l*N+j])continue;const k=4-Math.abs(d);s+=k*add[l*N+j];w+=k}even[l*N+i]=w?s/w:0}
      aims.push(even);sure.push(1)
    }
    this.face.suppose?.(null)
    this.thick=new Taught([new Float32Array(54),...like],[new Float32Array(2*N),...aims],[1e6,...sure])
    for(const l of [0,1])for(let i=0;i<N;i++){this.now[l][i].copy(this.rest[l][i]);this.move[l][i].set(0,0,0);this.gone[l][i].set(0,0,0)}
    for(const b of this.brim)b.set(0,0)
    this.peel.fill(0);jaw.pose(0,0,0)
  }

  // Where on an outline a place belongs: the piece of it, and how far along that.
  onLine({line,x:X,at},l,i){const m=line.length-1,x=this.rest[l][i].x;let k=0;while(k<X.length-2&&x>X[k+1])k++;const s=clamp(at[k]+(at[k+1]-at[k])*clamp((x-X[k])/(X[k+1]-X[k])))*m,j=Math.min(m-1,s|0);return [j,s-j]}
  // How far the lips are apart at each place of a picture, in metres. Where they touch it is below zero, as if the opening's two edges ran on through each other: only so
  // can a sum over the face's numbers say where a mouth begins to open. With nothing there, slits a millimetre high ran on to the corners.
  apart({R,t,f,upper,lower}){
    const p=this.now[0][16],mpp=(R[6]*p.x+R[7]*p.y+R[8]*p.z+t[2])/f,on=(from,l,i)=>{const [j,g]=this.onLine(from,l,i),{line}=from;return [0,1].map(e=>line[j][e]*(1-g)+line[j+1][e]*g)}
    const U=[],high=Array.from({length:N},(_,i)=>{const a=U[i]=on(upper,0,i),b=on(lower,1,i);return mpp*Math.max(0,b[1]-a[1])}),a=high.findIndex(v=>v>PARTED);let b=N-1;while(b>=0&&high[b]<=PARTED)b--
    if(a<0||b-a<4)return high.map(()=>-TOUCH)
    const steep=(e,d)=>clamp(high[e+3*d]/(mpp*Math.abs(U[e+3*d][0]-U[e][0])+1e-6),...BLUNT),[s,r]=[steep(a,1),steep(b,-1)]
    return high.map((v,i)=>i<a?-s*mpp*Math.abs(U[a][0]-U[i][0])-1e-6:i>b?-r*mpp*Math.abs(U[i][0]-U[b][0])-1e-6:v)
  }
  toOutline({R,t,f,c,upper,lower},l,i,numbers){
    const from=l?lower:upper,{line}=from,m=line.length-1,p=this.now[l][i],q=this.q5??=new T.Vector3()
    const see=p=>{const z=R[6]*p.x+R[7]*p.y+R[8]*p.z+t[2];return [f*(R[0]*p.x+R[1]*p.y+R[2]*p.z+t[0])/z+c[0],f*(R[3]*p.x+R[4]*p.y+R[5]*p.z+t[1])/z+c[1],z/f]}
    const [j,g]=this.onLine(from,l,i),aim=[0,1].map(e=>line[j][e]*(1-g)+line[j+1][e]*g)
    const a=line[Math.max(0,j-1)],b=line[Math.min(m,j+2)],w=Math.hypot(b[0]-a[0],b[1]-a[1])||1,tx=(b[0]-a[0])/w,ty=(b[1]-a[1])/w,side=l?1:-1,nx=side*ty,ny=-side*tx // along the outline, and square to it into the opening
    const [u,v,mpp]=see(p),far=(this.far??=[new Float32Array(N),new Float32Array(N)])[l];let rim=0;far[i]=0
    for(const w of this.inner[l][i]){const [a,b]=see(this.lies(w,numbers,q)),d=(a-u)*nx+(b-v)*ny;if(Math.abs((a-u)*tx+(b-v)*ty)*mpp<.0016&&d>rim){rim=d;far[i]=q.distanceTo(p)}}
    const off=(aim[0]-u)*nx+(aim[1]-v)*ny-WIDER/mpp*smooth(0,CORNERS+2,Math.min(i,N-1-i)),slip=.4*((aim[0]-u)*tx+(aim[1]-v)*ty),du=(off*nx+slip*tx)*mpp,dv=(off*ny+slip*ty)*mpp
    return [R[0]*du+R[3]*dv,R[1]*du+R[4]*dv,off*mpp]
  }

  // Where the present face carries the chin.
  chinMove(psi,out){const {chin,row,n}=this.motion;out.set(0,0,0);for(let j=0;j<n;j++){const w=psi[row+j];out.x+=w*chin[3*j];out.y+=w*chin[3*j+1];out.z+=w*chin[3*j+2]}return out}

  // How far out a row reaches at a point; which: 0 upper, 1 lower (the point is then given with the jaw at rest).
  reach(x,y,z,which){
    const {angles:A,heights:H,axis,span,stepY,base}=this,a=clamp((Math.atan2(x-axis[0],z-axis[1])*180/Math.PI+span)/(2*span)*A-.5,0,A-1.001),b=(y-base[which])/stepY-.5
    if(b<0||b>H-1.001)return 0
    const d=which?this.data.reach_lower:this.data.reach_upper,i=a|0,j=b|0,u=a-i,v=b-j,g=(m,n)=>d[n*A+m]
    return (1-u)*(1-v)*g(i,j)+u*(1-v)*g(i+1,j)+(1-u)*v*g(i,j+1)+u*v*g(i+1,j+1)
  }

  // Biting edge of the upper row at this angle: height and distance from the axis.
  edge(x,z,out){const e=this.data.edge_upper,n=e.length/2,t=clamp((Math.atan2(x-this.axis[0],z-this.axis[1])*180/Math.PI+this.span)/(2*this.span)*(n-1),0,n-1.001),i=t|0,f=t-i;out[0]=e[2*i]*(1-f)+e[2*i+2]*f;out[1]=e[2*i+1]*(1-f)+e[2*i+3]*f;return out}

  // extra: what the jaw does beyond what the face already shows (closing on the teeth, sliding), as a turn and a shift.
  solve(psi,want,extra,dt){
    this.psi=psi;for(let j=0;j<this.motion.n;j++)this.u.low.value[j]=psi[this.motion.row+j]
    const {rest,now,move,motion:{edges,row,n},hold,gap0,peel,axis}=this,flat=this.flat??=new Float32Array(2*N*3),v=this.v??=new T.Vector3(),e=this.e??=[0,0]
    this.beyond(flat) // a person's own folds and film shapes move the lips as well
    for(let j=0;j<n;j++){const w=psi[row+j];if(w)for(let c=0,o=6*N*j;c<6*N;c++)flat[c]+=w*edges[o+c]}
    for(let l=0;l<2;l++)for(let i=0;i<N;i++){
      const o=3*(l*N+i),p=now[l][i].set(rest[l][i].x+flat[o],rest[l][i].y+flat[o+1],rest[l][i].z+flat[o+2]),h=hold[l][i]
      if(h>0)p.addScaledVector(v.copy(p).applyMatrix3(extra.turn).add(extra.move).sub(p),h)
    }
    const seal=clamp(want.seal),press=clamp(want.press),bite=this.u.bite.value=clamp(want.teeth),{fixed,fix,drop,given}=this
    // What the face does beyond resting. A face at rest is the portrait's.
    const still=this.face.still;if(still!==this.stillOf||!this.calmly){this.stillOf=still;const q=this.calmly=new Float32Array(6*N);if(still)for(let j=0;j<n;j++){const w=still[row+j];if(w)for(let c=0,o=6*N*j;c<6*N;c++)q[c]+=w*edges[o+c]}}
    const own=this.own??=new Float32Array(6*N),like=this.like??=new Float32Array(54),said=this.said??=new Float32Array(4*N);for(let c=0;c<6*N;c++)own[c]=flat[c]-this.calmly[c];this.likeness(own,like)
    if(given)fixed.set(given)
    else{if(fix)fix.say(like,said);else said.fill(0);for(let k=0;k<4*N;k++)fixed[k]=clamp(1e-3*said[k],-MOST,MOST)}
    const brim=this.brimSaid??=new Float32Array(2*N);if(this.thick)this.thick.say(like,brim);else brim.fill(0);for(let i=0;i<N;i++)this.brim[i].set(clamp(1e-3*brim[i],-THICK,THICK),clamp(1e-3*brim[N+i],-THICK,THICK))
    let open=0,wide=0
    const pre=this.pre??=Array.from({length:N},()=>new Float64Array(8))
    for(let i=0;i<N;i++){
      const U=now[0][i],L=now[1][i],side=Math.abs(i-16)/16
      // Lips of an open mouth that nobody is using: the upper one stays or is drawn up a little, the lower one hangs, as this person's picture showed.
      const loose=want.loose*(1-Math.max(peel[i],bite))*(drop?1:1-smooth(.45,1,side)),let_=1-Math.exp(-loose/SOON),o=2*i,q=2*(N+i),far=drop?Math.min(1,loose/drop.w):0
      const up0=(drop?let_*(drop.add[o+1]+drop.w*this.dragged[i]):0)-loose*this.dragged[i],low0=let_*(drop?drop.add[q+1]:-SAG),up1=fixed[o]+far*(drop?.add[o]??0),low1=fixed[q]+far*(drop?.add[q]??0)
      pre[i].set([U.x,U.y,U.z,L.x,L.y,L.z,up0])
      U.x+=up1;U.y+=up0+fixed[o+1];L.x+=low1;L.y+=low0+fixed[q+1];pre[i][7]=U.y-L.y-gap0[i]
    }
    // A mouth opens from the middle. Out towards a corner the lips are never further apart than somewhere on the way there, or a hole stays open in a closed mouth.
    for(const s of [-1,1])for(let k=0,most=0;k<=16;k++){const i=16+s*k,g=pre[i][7];if(k>7&&g>most){const d=.5*(g-most);now[0][i].y-=d;now[1][i].y+=d}else most=Math.max(most,g)}
    const meet=this.meet??=new Float32Array(N),before=this.before??=new Float32Array(N),web=this.web??=new Float32Array(N)
    for(let i=0;i<N;i++){
      const side=Math.abs(i-16)/16,gap=before[i]=now[0][i].y-now[1][i].y-gap0[i]
      // Closing is quick; opening peels from the middle outward, because wet lips cling.
      const rate=seal>peel[i]?90:70-48*side*side
      peel[i]+=(seal-peel[i])*(1-Math.exp(-dt*rate))
      // A slit thinner than this is not an open mouth, it is two lips that touch. The dark one sees there is part of the line (red.js).
      meet[i]=Math.max(peel[i],1-smooth(TOUCH,2.4*TOUCH,gap));this.touch[i]=meet[i]*(1-bite)
    }
    // Where lips touch they lie as deep as each other, and next to that nearly so: from there on they come apart slowly, not at once.
    for(let i=0;i<N;i++){let w=0;for(let j=Math.max(0,i-WEB+1);j<Math.min(N,i+WEB);j++)w=Math.max(w,(j===0||j===N-1?1:meet[j])*(1-smooth(0,WEB,Math.abs(i-j))));web[i]=w}
    for(let i=0;i<N;i++){
      const U=now[0][i],L=now[1][i],u=move[0][i].set(0,0,0),l=move[1][i].set(0,0,0),side=Math.abs(i-16)/16,[Ux,Uy,Uz,Lx,Ly,Lz,up0]=pre[i]
      const gap=before[i],a=meet[i],w=web[i]
      if(a>0){const over=.0003*press,low=clamp(gap+over,-.02,.014);u.y=-a*(1-LOW_SHARE)*low;l.y=a*LOW_SHARE*low}
      if(w>0){
        const dx=(U.x-rest[0][i].x)-(L.x-rest[1][i].x),dz=(U.z-rest[0][i].z)-(L.z-rest[1][i].z)
        u.x=-w*.5*dx;l.x=w*.5*dx;u.z=-w*.35*dz;l.z=w*.65*dz
      }
      if(press>0){ // rolled in: both edges back towards the teeth, more in the middle
        const x=U.x-axis[0],z=U.z-axis[1],r=Math.hypot(x,z),k=.0022*press*peel[i]*(1-.6*side*side)/r
        u.x-=k*x;u.z-=k*z;l.x-=k*x;l.z-=k*z
      }
      const b=bite*(1-smooth(.42,.8,side))
      if(b>0){ // the inside of the lower lip against the edge of the upper front teeth, its rim just above; the upper lip out of the way
        this.edge(L.x,L.z,e)
        const x=L.x-axis[0],z=L.z-axis[1],r=Math.hypot(x,z),k=(e[1]+.0008)/r,up=clamp(e[0]+RIM-L.y,-.004,.014)
        l.x+=b*(axis[0]+k*x-L.x-l.x);l.z+=b*(axis[1]+k*z-L.z-l.z);l.y+=b*(up-l.y)
        const clear=e[0]+.0022-(U.y+u.y)
        if(clear>0)u.y+=b*Math.min(clear,.006)
      }
      const c=bite*smooth(.30,.75,side)
      if(c>0){ // towards the corners, f and v keep the lips shut on the line the upper one would have without the jaw, and a little higher
        const A=rest[0][i],B=rest[1][i],y=U.y+u.y-want.open*this.dragged[i]-up0+.0006*side,z=.5*(U.z+u.z+L.z+l.z)
        u.y+=c*(y+.5*gap0[i]-U.y-u.y);l.y+=c*(y-.5*gap0[i]-L.y-l.y);u.z+=.7*c*(z+.5*(A.z-B.z)-U.z-u.z);l.z+=.7*c*(z-.5*(A.z-B.z)-L.z-l.z)
      }
      U.add(u);L.add(l)
      if(i===0||i===N-1){const g=gap0[i]/2;v.addVectors(U,L).multiplyScalar(.5);U.copy(v);L.copy(v);U.y+=g;L.y-=g} // there both lips are one
      u.set(U.x-Ux,U.y-Uy,U.z-Uz);l.set(L.x-Lx,L.y-Ly,L.z-Lz)
      this.gone[0][i].subVectors(U,rest[0][i]);this.gone[1][i].subVectors(L,rest[1][i])
      const d=Math.max(0,U.y-L.y-gap0[i])
      open=Math.max(open,d);if(i)wide+=.5*(d+this.last)*Math.abs(U.x-now[0][i-1].x);this.last=d
    }
    this.open=open     // metres between the lips where they are furthest apart
    this.hole=wide     // square metres of opening
  }

  passes(){
    const {face,renderer}=this,kind=face.move.texture.type
    this.target=new T.WebGLRenderTarget(WIDE,this.high,{type:kind,format:T.RGBAFormat,minFilter:T.NearestFilter,magFilter:T.NearestFilter,depthBuffer:false,generateMipmaps:false})
    this.u={moved:{value:face.move.texture},rest:{value:face.restMap},follow:{value:this.followMap},shift:{value:this.shiftMap},reach:{value:this.reachMap},carry:{value:this.carryMap},calm:{value:this.calmMap},twin:{value:this.twinMap},low:{value:new Float32Array(this.motion.n)},jawTurn:{value:new T.Matrix3()},jawMove:{value:new T.Vector3()},
      moreTurn:{value:new T.Matrix3()},moreMove:{value:new T.Vector3()},upper:{value:this.move[0]},lower:{value:this.move[1]},brimAt:{value:this.brimMap},brim:{value:this.brim},goneU:{value:this.gone[0]},goneL:{value:this.gone[1]},restU:{value:this.rest[0].map(p=>p.clone())},restL:{value:this.rest[1].map(p=>p.clone())},touch:{value:this.touch},line:{value:null},lined:{value:0},axis:{value:new T.Vector2(...this.axis)},base:{value:new T.Vector2(...this.base)},bite:{value:0},still:{value:1}}
    this.material=new T.RawShaderMaterial({glslVersion:T.GLSL3,uniforms:this.u,vertexShader:FULL,depthTest:false,depthWrite:false,fragmentShader:`precision highp float;precision highp int;precision highp sampler2D;out vec4 result;
uniform sampler2D moved,rest,follow,shift,reach,carry,calm,twin,brimAt;uniform highp sampler2DArray line;uniform vec2 brim[${N}];uniform float low[${this.motion.n}];uniform float touch[${N}],lined;uniform mat3 jawTurn,moreTurn;uniform vec3 jawMove,moreMove,upper[${N}],lower[${N}],goneU[${N}],goneL[${N}],restU[${N}],restL[${N}];uniform vec2 axis,base;uniform float bite,still;
float reachAt(vec3 p,float row){
  float a=degrees(atan(p.x-axis.x,p.z-axis.y)),h=(p.y-(row<.5?base.x:base.y))/${(this.stepY*this.heights).toFixed(6)};
  if(h<0.||h>1.)return 0.;
  h=clamp(h,${(.5/this.heights).toFixed(6)},${(1-.5/this.heights).toFixed(6)});
  return .01*texture(reach,vec2((a+${this.span.toFixed(1)})/${(2*this.span).toFixed(1)},.5*(h+row))).r;
}
// Where a point that hangs from a lip's edge goes: along with its place on the edge, and round it as the edge itself turns. A corner that is pulled back and up turns a good
// deal, and lining that only went along with it stuck out of the lip there as a pale roll.
${['U','L'].map(l=>`vec3 hung${l}(vec3 p,int i,float t){
  int a=max(i-${ROUND},0),b=min(i+${ROUND},${N-1}),c=max(i+1-${ROUND},0),e=min(i+1+${ROUND},${N-1});
  vec3 run=mix(rest${l}[b]-rest${l}[a],rest${l}[e]-rest${l}[c],t),was=normalize(run),is=normalize(run+mix(gone${l}[b]-gone${l}[a],gone${l}[e]-gone${l}[c],t)),at=mix(rest${l}[i],rest${l}[i+1],t),o=p-at,x=cross(was,is);float k=max(dot(was,is),-.5);
  return at+mix(gone${l}[i],gone${l}[i+1],t)+o*k+cross(x,o)+x*dot(x,o)/(1.+k);
}`).join('\n')}
void main(){
  ivec2 here=ivec2(gl_FragCoord.xy);vec4 r=texelFetch(rest,here,0);
  vec4 own=texelFetch(carry,here,0);int row=int(own.b*255.+.5)+256*int(own.a*255.+.5);float bone=r.w;
  if(row>32767){int k=row-32768,v=int(texelFetch(twin,ivec2(k%256,k/256),0).r+.5);here=ivec2(v%${WIDE},v/${WIDE});r=texelFetch(rest,here,0);own=texelFetch(carry,here,0);row=int(own.b*255.+.5)+256*int(own.a*255.+.5);} // the lining's edge is the skin's edge, point for point
  vec4 d=texelFetch(moved,here,0),f=texelFetch(follow,here,0);bool ours=f.w>-.5;float along=own.r-(d.w<.5?r.w:0.); // skin the face does not move hangs on the bone already
  if(!ours&&(still>.5||abs(along)<.003)){result=d;return;}
  vec4 s=ours?texelFetch(shift,here,0):vec4(0.);
  vec3 e=vec3(0.);if(row>0)for(int j=0;j<${this.motion.n};j++)e+=low[j]*texelFetch(calm,ivec2(j,row-1),0).xyz;
  mat3 A=mat3(1.-r.w)+r.w*jawTurn;
  vec3 p=A*(r.xyz+d.xyz)+r.w*jawMove+s.xyz+.01*e; // where the face and the jaw put it, in the resting body's axes
  p+=along*(moreTurn*p+moreMove-p);                // what the jaw does beyond that
  if(!ours){result=vec4(inverse(A)*(p-r.w*jawMove)-r.xyz,d.w);return;}
  float c=clamp(f.x,0.,${(N-1).toFixed(1)});int i=int(min(c,${(N-2).toFixed(1)}));float t=c-float(i);
  p+=f.y*mix(upper[i],upper[i+1],t)+f.z*mix(lower[i],lower[i+1],t);
  p.y+=dot(mix(brim[i],brim[i+1],t),texelFetch(brimAt,here,0).rg);
  float hang=own.g; // lining goes where its lip goes, and so does the skin beside the line while the lips touch: two soft rolls stay pressed together
  if(lined>.5){vec4 q=texelFetch(line,ivec3(here,0),0);if(q.w>.35)hang=max(hang,mix(touch[i],touch[i+1],t)*(1.-smoothstep(.0010,.0032,abs(q.z/q.w))));}
  if(hang>0.)p=mix(p,mix(hungL(r.xyz+s.xyz,i,t),hungU(r.xyz+s.xyz,i,t),clamp(f.y/max(.001,f.y+f.z),0.,1.)),hang);
  float thick=f.w>0.?f.w*(1.-.9*bite*f.z):f.w;     // a lower lip that rests on the teeth gives way (found by the speech study)
  for(int k=0;k<2;k++){                            // out of the teeth
    vec2 out_=p.xz-axis;float far=length(out_);vec3 q=transpose(jawTurn)*(p-jawMove);
    float inU=reachAt(p,0.)+thick-far,inL=reachAt(q,1.)+thick-length(q.xz-axis),o=max(inU,inL);
    float e=clamp(.8*(thick-.0009),.0003,.0035);o=o<-e?0.:o>e?o:(o+e)*(o+e)/(4.*e); // thick skin gives way gradually
    if(far>.004)p.xz+=out_/far*min(o*s.w,.02);   // s.w: how firmly teeth push here
  }
  result=vec4(inverse(mat3(1.-bone)+bone*jawTurn)*(p-bone*jawMove)-r.xyz,s.w);
}`})
    this.scene=new T.Scene();this.camera=new T.Camera()
    this.quad=new T.Mesh(new T.BufferGeometry().setAttribute('position',new T.BufferAttribute(new Float32Array(9),3)),this.material)
    this.quad.frustumCulled=false
    this.scene.add(this.quad)
  }

  // After the face has been added up: lips, then the normals of the skin as it now lies.
  draw(extra){
    const {renderer,face,u,jaw}=this,old=renderer.getRenderTarget(),shadows=renderer.shadowMap.autoUpdate
    u.jawTurn.value.copy(jaw.turn);u.jawMove.value.copy(jaw.move);u.moreTurn.value.copy(extra.turn);u.moreMove.value.copy(extra.move);u.still.value=extra.still?1:0
    renderer.shadowMap.autoUpdate=false
    renderer.setRenderTarget(this.target);renderer.render(this.scene,this.camera)
    const moved=face.turner.uniforms.moved,was=moved.value
    moved.value=this.target.texture
    face.quad.material=face.turner
    renderer.setRenderTarget(face.turn);renderer.render(face.scene,face.camera)
    moved.value=was
    renderer.setRenderTarget(old)
    renderer.shadowMap.autoUpdate=shadows
  }

  // The same on the processor for one body vertex, given how far the face has moved it.
  at(v,d,extra){
    const bone=this.face.rest[4*v+3];v=this.twin.get(v)??v
    const o=4*v,{follow:F,face,jaw}=this
    const ours=F[o+3]>-.5,H=face.where,along=this.carry[4*v]/255-(H[o]<0&&H[o+1]<0&&H[o+2]<0?face.rest[o+3]:0)
    if(!ours&&(extra.still||Math.abs(along)<.003))return d
    const R=face.rest,w=R[o+3],A=this.A??=new T.Matrix3(),p=this.p??=new T.Vector3(),e=jaw.turn.elements
    for(let c=0;c<9;c++)A.elements[c]=w*e[c]+(c%4?0:1-w)
    p.set(R[o]+d[0],R[o+1]+d[1],R[o+2]+d[2]).applyMatrix3(A).addScaledVector(jaw.move,w);if(this.psi)this.ease(v,this.psi,this.motion.row,p)
    this.put(v,p,extra).addScaledVector(jaw.move,-bone);for(let c=0;c<9;c++)A.elements[c]=bone*e[c]+(c%4?0:1-bone)
    p.applyMatrix3(A.invert())
    d[0]=p.x-R[o];d[1]=p.y-R[o+1];d[2]=p.z-R[o+2]
    return d
  }
  // `hung` of the shader below.
  hung(p,l,i,t,out){
    const {rest:{[l]:A},gone:{[l]:G}}=this,[was,is,o,x]=this.h3??=[0,0,0,0].map(()=>new T.Vector3()),a=Math.max(i-ROUND,0),b=Math.min(i+ROUND,N-1),c=Math.max(i+1-ROUND,0),e=Math.min(i+1+ROUND,N-1)
    for(const k of ['x','y','z']){was[k]=(A[b][k]-A[a][k])*(1-t)+(A[e][k]-A[c][k])*t;is[k]=was[k]+(G[b][k]-G[a][k])*(1-t)+(G[e][k]-G[c][k])*t;out[k]=A[i][k]*(1-t)+A[i+1][k]*t}
    was.normalize();is.normalize();o.subVectors(p,out);x.crossVectors(was,is);const k=Math.max(was.dot(is),-.5),g=x.dot(o)/(1+k),X=x.y*o.z-x.z*o.y,Y=x.z*o.x-x.x*o.z,Z=x.x*o.y-x.y*o.x
    out.x+=G[i].x*(1-t)+G[i+1].x*t+o.x*k+X+x.x*g;out.y+=G[i].y*(1-t)+G[i+1].y*t+o.y*k+Y+x.y*g;out.z+=G[i].z*(1-t)+G[i+1].z*t+o.z*k+Z+x.z*g
    return out
  }
  // From where the face and the jaw have put a point to where it is once lips and teeth had their say.
  put(v,p,extra){
    v=this.twin?.get(v)??v
    const o=4*v,{follow:F,shift:S,face,jaw,axis}=this,R=face.rest,q=this.q2??=new T.Vector3(),ours=F[o+3]>-.5,H=face.where,along=this.carry[4*v]/255-(H[o]<0&&H[o+1]<0&&H[o+2]<0?R[o+3]:0)
    p.x+=S[o];p.y+=S[o+1];p.z+=S[o+2]
    if(!extra.still)p.addScaledVector(q.copy(p).applyMatrix3(extra.turn).add(extra.move).sub(p),along)
    if(!ours)return p
    const c=clamp(F[o],0,N-1),i=Math.min(c|0,N-2),t=c-i
    for(const [l,k] of [[0,F[o+1]],[1,F[o+2]]])if(k){const a=this.move[l][i],b=this.move[l][i+1];p.x+=k*(a.x+(b.x-a.x)*t);p.y+=k*(a.y+(b.y-a.y)*t);p.z+=k*(a.z+(b.z-a.z)*t)}
    p.y+=this.brimAt[2*v]*(this.brim[i].x*(1-t)+this.brim[i+1].x*t)+this.brimAt[2*v+1]*(this.brim[i].y*(1-t)+this.brim[i+1].y*t)
    const Q=this.lineAt,far0=Q&&Q[o+3]>.35?Math.abs(Q[o+2]/Q[o+3]):1,hang=Math.max(this.carry[4*v+1]/255,(this.touch[i]*(1-t)+this.touch[i+1]*t)*(1-smooth(.0010,.0032,far0)))
    if(hang>0){
      const y=clamp(F[o+1]/Math.max(.001,F[o+1]+F[o+2])),at=(this.h0??=new T.Vector3()).set(R[o]+S[o],R[o+1]+S[o+1],R[o+2]+S[o+2]),low=this.hung(at,1,i,t,this.h1??=new T.Vector3()),up=this.hung(at,0,i,t,this.h2??=new T.Vector3())
      p.lerp(low.lerp(up,y),hang)
    }
    const thick=F[o+3]>0?F[o+3]*(1-.9*this.u.bite.value*F[o+2]):F[o+3]
    for(let k=0;k<2;k++){
      const x=p.x-axis[0],z=p.z-axis[1],far=Math.hypot(x,z)
      q.copy(p).sub(jaw.move).applyMatrix3((this.B??=new T.Matrix3()).copy(jaw.turn).transpose())
      const g=clamp(.8*(thick-.0009),.0003,.0035),firm=S[o+3],inside=Math.max(this.reach(p.x,p.y,p.z,0)+thick-far,this.reach(q.x,q.y,q.z,1)+thick-Math.hypot(q.x-axis[0],q.z-axis[1])),out=Math.min(.02,firm*(inside<-g?0:inside>g?inside:(inside+g)**2/(4*g)))
      if(far>.004){p.x+=x/far*out;p.z+=z/far*out}
    }
    return p
  }

  dispose(){for(const t of [this.followMap,this.shiftMap,this.inkMap,this.carryMap,this.calmMap,this.twinMap,this.reachMap,this.brimMap,this.target,this.material,this.quad.geometry])t.dispose()}
}
