// The red of the lips where the two meet. Lips are two soft rolls that press together, so light finds its way into the crease between them less and less.
// A sculpt's lips cut through each other instead and meet at an open angle, which no shadow fills. How dark that crease is, how far it fades into either
// lip and how much of the red is left in it was read from this person's portrait, place by place (mouth_lips.py). With the mouth open, the lips shade
// each other as the round shapes they are, measured on their own points. Colour comes from the skin study's own lips, carried up to the line and round it.

import * as T from 'three'
import {outline} from './outline.js'
import {LAYER,LINES,SIDE} from '../lines.js'
import {shown,unfilm} from '../skin/film.js'

const N=33,WIDE=512,clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x))
const FAR=.022 // metres from the line where the other lip no longer matters
const SEAM=[2,.8,2.4,.9],SEAM_RGB=[.8,1.29,1.28] // the crease between closed lips where no portrait says: how dark against the upper lip as a natural logarithm, over how many millimetres it fades, the same two for the lower lip, and how much of that each colour takes
const TIGHT=2.2 // how much shallower creases get by how much a lip is stretched, and deeper where it is gathered, as a power. In films a smile leaves her six tenths of them, an "oo" makes them more than twice as strong
const CORNER=[10,8,5.5,4,24,2.4] // as in mouth_lips.py: how wide and high each corner's own picture is, where its middle lies, texels a millimetre, and the darkness of full blue
const HIGH=384/SIDE // share of its layer that lips.png takes up
const LIGHT=[[.3,.13,.12],[.45,.2,.19]] // how bright a picture shows an upper and a lower lip, where no portrait has been read
const FOLD=.52 // millimetres of height for each step of e in the person's own relief
const BRINK=[1,.5] // millimetres before a parted lip's edge from where on its light is that of the lip above, and how much of it is left where it turns under
const INK=1.1,INK_RGB=[.66,1.27,1.3] // how dark a crease is laid on: with 1 as dark as light from inside has it, but in a picture there are its glints and its own shade as well; and how much of that each colour takes where no portrait says
export const SECTION=8,WIDTHS=[0,.0035,.012] // places across a lip, from its outer edge to its inner one, for which a portrait and films say how far it faces up or down, in the middle of the mouth and at its sides; and how far open the mouth is, in metres, for each of the tables
const GLOW=[.34,.01,0] // however deep the fold between closed lips is, so much of each colour still comes out of it: red light goes round through the lips themselves. In portraits and films of her red
// stops falling at a third while green falls to a twentieth, so the line is dark red-brown; with a fixed share for each colour it came out violet
const SATIN=.9 // how much more a moist lip shines than the skin beside it
const MOIST=[.45,.25] // share of that shine which is sharp, and which is broad. In portraits a lip's light sits in a small place and lines break it up; mostly broad, it lies over the whole lip as on wax
const ROUND=.4 // how much of the light from all around a lip mirrors. With all of it a soft room lay on the lower lip as a grey sheen; in ten of her pictures, from the front and from both sides, there is less than half of it
const SMOOTH=[.12,.28] // how rough the film on a moist lip is, the sharp and the broad share, from the same ten
const CHIN=.65 // share of the light from below that a lip does not mirror, because the other lip, the chin and the chest are there
const POCKET=[3.2,2,3.4] // beside an open mouth's corner the lips fold into each other: how far nothing bright is mirrored, in millimetres, how far it is dark, and how dark at the corner itself as a natural logarithm, as talking films have it
const GATHER=[[.8,.3,2.5],[1.1,.35,5]] // while the lips speak their creases get deeper in the middle and shallower everywhere, as films have it: upper lip, lower lip, and over how many places
const FLUSH=[.35,4] // seconds in which lips that speak take on their deeper red, and in which they lose it again. Films show it from half a second after the first word on, through every closing in between
const MISSING=.5 // share of the line's darkness that our lips do not give by themselves, where no portrait has been compared with the page
const FADE=[.3,3,-.3,2] // where the red has faded half way into the skin, in millimetres past its edge, and over how many it does so: upper lip, lower lip. Where no portrait has been read (mouth_edge.py)
const TINT=[-1.4,.4] // natural logarithms that the darkest and the lightest number of a tint stand for
export const HOLLOW={out:5,into:6,half:3.5,cell:.25} // the hollow of a corner as the portrait has it (portrait.js): millimetres outward from the line's end, along the line, up and down, and the size of a cell
const SHADE=[-2.8,.9],GRAIN=10 // natural logarithms that the darkest and the lightest number of it stand for, and texels a millimetre
const TONES=HIGH*SIDE+8,DEEP=32 // where in its layer the colours of the lips start, and how many texels each lip has there from the line to the edge of the red

// Puts something into the skin study's shader. Should a line there read differently one day, it says so instead of quietly leaving the lips without it.
// The film makes darks darker, each colour as much as its curve is steep where the lips lie on it, and the pictures that creases and folds were read from are film already.
const steep=light=>[0,1,2].map(k=>light.reduce((s,q)=>s+Math.log(shown(unfilm(q).map(v=>v*1.05))[k]/q[k])/Math.log(1.05)/light.length,0))

const into=(text,from,to)=>{const out=text.replace(from,to);if(out===text)console.warn('The mouth looks for a line of the skin that is gone:',String(from));return out}

export class Red{
  hollows=globalThis.location?.search.includes('hollows')??false // the corners' own pictures are still on trial
  constructor(lips,geometry,drawn){ // drawn: where pictures of fine lines go, from ../lines.js
    const {data,face,rest,high}=lips,R=face.rest,f=data.follow,S=lips.shift
    this.lips=lips;this.drawn=drawn
    // All that the shader looks up for a point lies in one picture of five layers, because a card reads no more than sixteen pictures for the points of a body, and others need theirs. First
    // this one, then what `seam` finds; the lining's colour; how far a portrait has moved the point, how much of it hangs on the jaw and how thick it lies on the teeth; and how far teeth reach out.
    // For each point: place across the mouth, share of the upper lip and distance from the line, all times how much of this applies, and that itself.
    const n=4*WIDE*high,maps=this.maps=new Float32Array(5*n),map=this.map=maps.subarray(0,n),at=(l,c,o)=>{const i=Math.min(N-2,Math.max(0,c|0)),t=clamp(c-i);return o.lerpVectors(rest[l][i],rest[l][i+1],t)}
    const a=new T.Vector3(),b=new T.Vector3(),p=new T.Vector3(),near=[[],[]]
    data.vertex.forEach((v,i)=>{
      const c=f[4*i],u=f[4*i+1],l=f[4*i+2]
      if(f[4*i+3]<=-.5||u+l<.02)return
      p.set(R[4*v]+S[4*v],R[4*v+1]+S[4*v+1],R[4*v+2]+S[4*v+2])
      const share=u/(u+l),d=share>.5?at(0,c,a).distanceTo(p):at(1,c,b).distanceTo(p),inside=data.ink[4*i]>0
      const w=inside?1:clamp((FAR-d)/.006);map.set([c*w,share*w,(inside?-d:d)*w,w],4*v)
      if(!inside&&d>.0004&&d<.006)near[share>.5?0:1].push([c,p.clone().sub(at(share>.5?0:1,c,a))])
    })
    for(let v=0;v<n/4;v++){for(let k=0;k<4;k++)maps[2*n+4*v+k]=lips.ink[4*v+k]/255;maps.set([S[4*v],S[4*v+1],R[4*v+3],lips.follow[4*v+3]],3*n+4*v)}
    for(let j=0;j<2*lips.heights;j++)for(let i=0;i<lips.angles;i++)maps[4*n+4*(j*WIDE+i)]=(j<lips.heights?data.reach_upper:data.reach_lower)[(j%lips.heights)*lips.angles+i]
    this.texture=this.clearTexture=new T.DataArrayTexture(maps,WIDE,high,5)
    Object.assign(this.texture,{format:T.RGBAFormat,type:T.FloatType,minFilter:T.NearestFilter,magFilter:T.NearestFilter,needsUpdate:true})
    this.seam(geometry)
    this.rolls=Array.from({length:2*N},()=>new T.Vector3())
    for(const l of [0,1])this.round(l,near[l])
    this.uniforms={mouthMaps:{value:this.texture},mouthSection:{value:new Float32Array(4*SECTION)},mouthHues:{value:new Float32Array(12*SECTION)},mouthHollow:{value:0},mouthStrong:{value:new T.Vector2(1,1)},mouthMeets:{value:1},mouthPit:{value:new T.Vector2(1,1)},mouthEnds:{value:new T.Vector4()},mouthCrest:{value:new T.Vector2(...lips.crest.map(v=>1e3*v))},mouthRound:{value:this.rolls},mouthShut:{value:lips.gap0},mouthSeam:{value:Array.from({length:N},()=>new T.Vector4(...SEAM))},mouthContact:{value:Array.from({length:N},()=>new T.Vector4())},mouthClosure:{value:0},mouthSeamRgb:{value:new T.Vector3()},mouthInkRgb:{value:new T.Vector3()},mouthPigment:{value:new T.Vector4(0,0,0,0)},faceLines:drawn.uniform,mouthLined:{value:new T.Vector4(0,1,1.2,0)},mouthSlack:{value:new Float32Array(2*N).fill(1)},mouthRegistered:{value:0},mouthToned:{value:0},mouthFade:{value:new T.Vector4(...FADE)},mouthSkin:{value:Array.from({length:2*N},()=>new T.Vector4(1,1,128/255,128/255))},mouthHue:{value:[new T.Vector3(),new T.Vector3()]},mouthFlush:{value:new T.Vector3()},mouthWide:{value:1e3*rest[0].reduce((s,q,i)=>i?s+q.distanceTo(rest[0][i-1]):0,0)/(N-1)}}
    this.exposed()
  }

  // Where the lips meet, seen from the front with the mouth at rest. Sculpted lips run into each other, so the line one sees is where the two surfaces
  // cross. It is looked for once, in a small picture of each lip's depth, and every point keeps its distance to it: above zero in sight, below zero
  // hidden behind the other lip. The last place on each side where they cross is where the corner's pit lies.
  seam(geometry){
    const {lips:{high,face:{rest:R},shift:S},map}=this,index=this.index=geometry.index.array,cell=.00015
    const lies=v=>map[4*v+3]>.35&&map[4*v+2]>=0,part=v=>map[4*v+1]/map[4*v+3],P=v=>[R[4*v]+S[4*v],R[4*v+1]+S[4*v+1],R[4*v+2]+S[4*v+2]]
    const ring=this.ring=[[],[]],lo=[9,9],hi=[-9,-9]
    for(let i=0;i<index.length;i+=3){
      const f=[index[i],index[i+1],index[i+2]]
      if(!f.every(lies))continue
      ring[(part(f[0])+part(f[1])+part(f[2]))/3>.5?0:1].push(f)
      for(const v of f)if(map[4*v+2]/map[4*v+3]<.008)for(const k of [0,1]){const x=R[4*v+k]+S[4*v+k];lo[k]=Math.min(lo[k],x);hi[k]=Math.max(hi[k],x)}
    }
    const w=Math.ceil((hi[0]-lo[0])/cell),h=Math.ceil((hi[1]-lo[1])/cell),lip=ring.map(faces=>{
      const z=new Float32Array(w*h).fill(-9)
      for(const f of faces){
        const [A,B,C]=f.map(P),q=p=>[(p[0]-lo[0])/cell-.5,(p[1]-lo[1])/cell-.5],[a,b,e]=[q(A),q(B),q(C)],area=(b[0]-a[0])*(e[1]-a[1])-(e[0]-a[0])*(b[1]-a[1])
        if(area<1e-6)continue // turned away
        for(let y=Math.max(0,Math.ceil(Math.min(a[1],b[1],e[1])));y<=Math.min(h-1,Math.max(a[1],b[1],e[1]));y++)for(let x=Math.max(0,Math.ceil(Math.min(a[0],b[0],e[0])));x<=Math.min(w-1,Math.max(a[0],b[0],e[0]));x++){
          const s=((x-a[0])*(e[1]-a[1])-(e[0]-a[0])*(y-a[1]))/area,t=((b[0]-a[0])*(y-a[1])-(x-a[0])*(b[1]-a[1]))/area,r=1-s-t
          if(s<0||t<0||r<0)continue
          z[y*w+x]=Math.max(z[y*w+x],r*A[2]+s*B[2]+t*C[2])
        }
      }
      return z
    })
    const [U,L]=lip,raw=[]
    for(let x=0;x<w;x++){
      let best=-1,front=-9,low=-1,top=-1
      for(let y=0;y<h;y++){
        const n=y*w+x,m=n-w
        if(U[n]>-1&&low<0)low=n
        if(L[n]>-1)top=n
        if(y&&U[n]>=L[n]&&U[n]>-1&&U[m]<L[m]&&Math.max(U[n],L[m])>front){best=n;front=Math.max(U[n],L[m])} // below it one sees the lower lip, above it the upper one
      }
      if(best<0&&low>=0&&top>=0&&low>top&&(low-top)/w<8)raw.push([lo[0]+(x+.5)*cell,lo[1]+((low/w|0)+(top/w|0)+1)/2*cell,(U[low]+L[top])/2]) // a slit between them
      if(best<0)continue
      const on=U[best]-L[best],under=U[best-w]-L[best-w],both=on<1&&under>-1,t=both?on/(on-under):.5 // how far below this row they are level; or the upper one ends here in front of the lower
      raw.push([lo[0]+(x+.5)*cell,lo[1]+((best/w|0)+.5-t)*cell,both?U[best]+t*(U[best-w]-U[best]):(U[best]+L[best-w])/2])
    }
    // Past the last place where there are lips the surfaces still cross, in the fold of the corner. That is no part of the line.
    const ends=[this.lips.rest[0][1].x,this.lips.rest[0][N-2].x],crossed=raw.slice();for(let i=raw.length-1;i>=0;i--)if(raw[i][0]<ends[0]||raw[i][0]>ends[1])raw.splice(i,1)
    // One stretch without gaps, the longest, and no steps in it.
    let a=0,run=[0,0];for(let i=1;i<=raw.length;i++)if(i===raw.length||raw[i][0]-raw[i-1][0]>4*cell){if(i-a>run[1]-run[0])run=[a,i];a=i}
    const even=(all,n)=>all.map((q,i)=>{const r=Math.min(n,i,all.length-1-i),o=[0,0,0];let t=0;for(let k=-r;k<=r;k++){const f=1-Math.abs(k)/(n+1);t+=f;for(const c of [0,1,2])o[c]+=f*all[i+k][c]}return o.map(x=>x/t)})
    const some=raw.slice(...run),line=this.line=even(some,2),{rest}=this.lips
    // The dark of the line goes on into the fold as far as the corner itself, where the crossing often turns up or down once more. A line that a portrait shows does not: there it runs straight to its end.
    const fold=line.length?even(crossed,4):[],way=this.way=[...fold.filter(q=>q[0]>=rest[0][0].x&&q[0]<line[0][0]),...line,...fold.filter(q=>q[0]>line.at(-1)[0]&&q[0]<=rest[0][N-1].x)]
    const ends_=this.lips.data.portrait?.ends,some_=ends_?line.filter(q=>q[0]>ends_[0][0]+.002&&q[0]<ends_[1][0]-.002):[]
    if(some_.length>9){
      const last=(e,q)=>[...e,q[2]],on=(p,q)=>Array.from({length:14},(_,i)=>p.map((v,k)=>v+i/14*(q[k]-v))),[p,q]=[last(ends_[0],some_[0]),last(ends_[1],some_.at(-1))]
      way.splice(0,way.length,...even([...on(p,some_[0]),...some_,...on(some_.at(-1),q).slice(1),q],7))
    }
    this.pits=[0,1].map(k=>{ // measured from the lips' own last place, so that it goes where the corner goes
      const p=new T.Vector3(),some=k?line.slice(-4):line.slice(0,4)
      return some.length?p.set(...[0,1,2].map(c=>some.reduce((s,q)=>s+q[c],0)/some.length)).sub(this.lips.rest[0][k?N-1:0]):p
    })
    this.from=geometry.attributes
    const all=this.clear=this.maps.subarray(map.length,2*map.length).fill(.02)
    for(let v=0;v<map.length/4;v++){
      if(!map[4*v+3])continue
      const p=P(v),x=Math.floor((p[0]-lo[0])/cell),y=Math.floor((p[1]-lo[1])/cell),other=part(v)>.5?L:U
      let best=.02**2
      for(let i=1;i<way.length;i++){
        const [q,r]=[way[i-1],way[i]],e=[r[0]-q[0],r[1]-q[1]],f=[p[0]-q[0],p[1]-q[1]],t=clamp((e[0]*f[0]+e[1]*f[1])/(e[0]*e[0]+e[1]*e[1]+1e-14)) // as seen from the front, like the portrait it is compared with
        best=Math.min(best,(f[0]-t*e[0])**2+(f[1]-t*e[1])**2)
      }
      const hidden=map[4*v+2]<0||(line.length&&p[0]>line[0][0]&&p[0]<line.at(-1)[0]&&y>=0&&y<h&&other[y*w+x]>p[2]+3e-5)
      all[4*v]=(hidden?-1:1)*Math.sqrt(best)
      // Towards the corner the line opens into a low dark fold a few millimetres long, and the skin past it lies in a shallow dimple.
      const k=p[0]<(line[0]?.[0]+line.at(-1)?.[0])/2?0:1,end=some.length?this.lips.rest[0][k?N-1:0].clone().add(this.pits[k]).toArray():p,q=this.lips.rest[0][k?N-2:1],r=this.lips.rest[0][k?N-5:4],wx=q.x-r.x,wz=q.z-r.z,l=Math.hypot(wx,wz)||1
      const x1=1e3*(p[0]-end[0]),z1=1e3*(p[2]-end[2]),on=(x1*wx+z1*wz)/l,low=1e3*(p[1]-end[1])+.12*Math.max(on,0)
      all[4*v+3]=.46*Math.exp(-((on-.2)**2)/(on<.2?7.5:1.9)-(low-.05)**2/(low<.05?.85:.55))+.17*Math.exp(-((on-2.1)**2)/9-(low+.3)**2/5)
    }
  }
  // This person's own creases, flattened by mouth_lips.py: along the lip from corner to corner, and from the line to a little past the edge of the red.
  lines(image,about,portrait){
    this.about=about;this.portrait=portrait;this.exposed(about)
    this.contactRest=null
    if(this.uniforms.mouthClosure)this.uniforms.mouthClosure.value=0
    this.uniforms.mouthRegistered.value=this.lips.data.about.registration?.master&&portrait?.red&&portrait?.shape?1:0
    if(portrait?.fade)this.uniforms.mouthFade.value.set(...portrait.fade)
    this.uniforms.mouthStrong.value.set(...(portrait?.lined??[1,1])) // how strongly the creases show on the upper and the lower lip: fitted to the sharpest portrait (section.js)
    if(!image||this.line.length<2)return
    const e=this.lips.rest[0],a=e[0].x,b=e[N-1].x
    this.image=image;this.tone(portrait);this.uniforms.mouthLined.value.set(a,1/(b-a),about.past,FOLD)
    if(this.uniforms.mouthRegistered.value&&portrait.contact){
      const [left,right]=portrait.ends.map(p=>p[0])
      if(!(right>left))throw new Error('Invalid contact endpoints')
      this.contact(portrait.contact,e.map(p=>clamp((p.x-left)/(right-left))*(N-1)))
    }else if(about.seam){
      const own=e.map(q=>{const u=(q.x-a)/(b-a)*(N-1),i=Math.min(N-2,u|0);return about.seam[i].map((v,k)=>(v+(u-i)*(about.seam[i+1][k]-v))*(k%2?1:MISSING))})
      this.seams(portrait?.seam??own)
    }
    const high=x=>{const w=this.way;let i=1;while(i<w.length-1&&w[i][0]<x)i++;const [q,r]=[w[i-1],w[i]];return q[1]+clamp((x-q[0])/(r[0]-q[0]))*(r[1]-q[1])}
    if(about.corners)this.uniforms.mouthEnds.value.set(...(portrait?.ends??[[a,high(a)],[b,high(b)]]).flatMap(q=>this.unmoved(q)))
  }
  // The same place on the skin as it was sculpted, before the portraits moved it: the shader only knows that one.
  unmoved([x,y]){
    const {map,lips:{face:{rest:R},shift:S}}=this;let best=1,at=[0,0]
    for(let v=0;v<map.length/4;v++)if(map[4*v+3]>.5&&map[4*v+2]>=0){const d=(R[4*v]+S[4*v]-x)**2+(R[4*v+1]+S[4*v+1]-y)**2;if(d<best){best=d;at=[S[4*v],S[4*v+1]]}}
    return [x-at[0],y-at[1]]
  }
  // How dark the line between closed lips is against the upper lip at each place, over how many millimetres that fades, and the same for the lower lip.
  seams(table){table.forEach((q,i)=>this.uniforms.mouthSeam.value[i].set(...q))}
  // Widths are measured in mm perpendicular to the closed line. The depths
  // are per-channel log losses in scene light from the original master.
  contact(table,stations){
    if(table.length!==N||table.some(row=>row.length!==2||row.some(q=>
      q.length!==4||!q.every(v=>Number.isFinite(v)&&v>=0)||q[3]===0))||
      stations.length!==N||!stations.every(s=>Number.isFinite(s)&&s>=0&&s<=N-1))
      throw new Error('Invalid measured lip contact')
    this.uniforms.mouthClosure.value=1
    this.contactRest=stations.map((f,j)=>{
      const i=Math.min(N-2,Math.floor(f))
      const [u,l]=table[i].map((q,k)=>q.map((v,c)=>v+(f-i)*(table[i+1][k][c]-v)))
      this.uniforms.mouthSeam.value[j].set(u[1],u[3],l[1],l[3])
      this.uniforms.mouthContact.value[j].set(u[0],u[2],l[0],l[2])
      return {i,t:f-i,u,l}
    })
  }
  // Changes in optical depth only apply where the two lips still touch.
  compression(weights){
    if(!this.contactRest)return
    const {mouthSeam:seam,mouthContact:colour}=this.uniforms
    for(let j=0;j<N;j++){
      const {i,t,u,l}=this.contactRest[j],k=2*i
      const a=weights?weights[k]+t*(weights[k+2]-weights[k]):1
      const b=weights?weights[k+1]+t*(weights[k+3]-weights[k+1]):1
      seam.value[j].set(a*u[1],u[3],b*l[1],l[3])
      colour.value[j].set(a*u[0],a*u[2],b*l[0],b*l[2])
    }
  }
  // How much of a crease's dark each colour takes, as light and no longer as film.
  exposed(about){
    const by=steep(about?.light??LIGHT),each=(at,rgb)=>this.uniforms[at].value.fromArray(rgb.map((v,k)=>v/by[k]))
    each('mouthSeamRgb',about?.seam_rgb??SEAM_RGB);each('mouthInkRgb',about?.crease_rgb??INK_RGB)
    if(this.portrait?.seam_rgb)this.uniforms.mouthSeamRgb.value.fromArray(this.portrait.seam_rgb)
  }
  // The colour of this person's lips as their portrait shows it (portrait.js): how much of red, green and blue is left of what the skin model gives, as
  // natural logarithms, in places along the mouth and from the line to the edge of the red, upper lip first. Lips carry more blood nearer to the surface
  // than the model reaches. It goes into the same picture as the creases, below them.
  tone(tones){
    this.tones=tones
    const hollow=this.hollows?tones?.hollow:null,tall=2*HOLLOW.half*GRAIN,far=(HOLLOW.out+HOLLOW.into)*GRAIN,row=TONES+2*DEEP+8,none=Math.round(255*-SHADE[0]/(SHADE[1]-SHADE[0]))
    this.uniforms.mouthHollow.value=hollow?1:0
    const {image}=this,c=document.createElement('canvas'),g=c.getContext('2d',{willReadFrequently:true})
    c.width=SIDE;c.height=row+tall+8;g.drawImage(image,0,0)
    if(hollow){
      g.fillStyle=`rgb(${none},${none},${none})`;g.fillRect(0,row-8,SIDE,tall+16)
      const {wide,high,shade}=hollow,px=g.createImageData(far,tall),bend=(q,t)=>q[1]+.5*t*(q[2]-q[0]+t*(2*q[0]-5*q[1]+4*q[2]-q[3]+t*(3*(q[1]-q[2])+q[3]-q[0])))
      for(const k of [0,1]){
        for(let y=0;y<tall;y++)for(let x=0;x<far;x++){
          const u=(x+.5)/far*wide-.5,v=(y+.5)/tall*high-.5,i=Math.floor(u),j=Math.floor(v),o=4*(y*far+x);px.data[o+3]=255
          for(const z of [0,1,2]){const at=(a,b)=>.01*shade[k][3*(clamp(b,0,high-1)*wide+clamp(a,0,wide-1))+z];px.data[o+z]=Math.round(255*clamp((bend([-1,0,1,2].map(b=>bend([-1,0,1,2].map(a=>at(i+a,j+b)),u-i)),v-j)-SHADE[0])/(SHADE[1]-SHADE[0])))}
        }
        g.putImageData(px,k*SIDE/2,row)
      }
    }
    this.uniforms.mouthToned.value=tones?.lips?1:0;
    if(tones?.lips){
      const {across,deep,lips}=tones,px=g.createImageData(SIDE,2*DEEP),ease=t=>t*t*(3-2*t)
      for(let l=0;l<2;l++)for(let y=0;y<DEEP;y++)for(let x=0;x<SIDE;x++){
        const u=clamp((x+.5)/SIDE*across-.5,0,across-1),v=clamp((y+.5)/DEEP*deep-.5,0,deep-1),i=Math.min(across-2,u|0),j=Math.min(deep-2,v|0),s=ease(u-i),t=ease(v-j),o=4*((l*DEEP+y)*SIDE+x)
        for(const k of [0,1,2]){const q=(a,b)=>(lips[l][b*across+a][k]-TINT[0])/(TINT[1]-TINT[0]);px.data[o+k]=Math.round(255*clamp((1-t)*((1-s)*q(i,j)+s*q(i+1,j))+t*((1-s)*q(i,j+1)+s*q(i+1,j+1))))}
        px.data[o+3]=255
      }
      g.putImageData(px,0,TONES)
    }
    this.drawn.put('mouth',c)
  }
  // Where the red ends by this person's own portrait: how far past that edge a point of the skin lies as seen from the front, in metres.
  bordered(){
    const {red}=this.about??{},{line,way:whole,lips:{rest}}=this
    if(!red||line.length<2)return null
    const a=rest[0][0].x,b=rest[0][N-1].x,W=b-a,n=red[0].length,corner=[whole[0][1],whole.at(-1)[1]] // where the line itself ends: the sculpt's lips part a little higher
    const y=x=>{
      if(this.portrait?.ends)return this.runs(x)
      if(x<=line[0][0]){const t=clamp((x-a)/(line[0][0]-a+1e-9));return corner[0]+t*(line[0][1]-corner[0])}
      const z=line.at(-1);if(x>=z[0]){const t=clamp((x-z[0])/(b-z[0]+1e-9));return z[1]+t*(corner[1]-z[1])}
      let i=1;while(line[i][0]<x)i++;const p=line[i-1],q=line[i];return p[1]+(x-p[0])/(q[0]-p[0])*(q[1]-p[1])
    }
    // Heights over the line, from the finished page beside all portraits (mouth_edge.py) or, before that has run, from the one picture mouth_lips.py read. Either way a
    // lip runs out in a point, where the height comes to nothing.
    const own=this.portrait?.red,high=(l,x)=>{
      if(own&&(x<a||x>b))return own[l][x<a?0:n-1]-(x<a?a-x:x-b)
      const s=(x-a)/W*(n-1),i=clamp(Math.floor(s),0,n-2),t=clamp(s-i),near=clamp(Math.min(x-a,b-x)/.0065)
      return own?own[l][i]+t*(own[l][i+1]-own[l][i]):(red[l][i]+t*(red[l][i+1]-red[l][i]))*W*(.3+.7*near*near*(3-2*near))
    }
    this.high=[0,1].map(l=>rest[0].map(q=>high(l,q.x)))
    const FINE=144,over=own?.004:0,at=(l,x)=>l?y(x)-high(l,x):y(x)+high(l,x),way=[0,1].map(l=>Array.from({length:FINE+1},(_,k)=>a-over+k/FINE*(W+2*over)).filter(x=>high(l,x)>=0).map(x=>[x,at(l,x)]))
    return (x,h,l)=>{ // the nearest place of the whole border, not the one right above: near the corners it runs steeply. l: the lip, upper 0, lower 1
      let best=1;const q=way[l];for(let k=1;k<q.length;k++){const [p,r]=[q[k-1],q[k]],e=[r[0]-p[0],r[1]-p[1]],f=[x-p[0],h-p[1]],t=clamp((e[0]*f[0]+e[1]*f[1])/(e[0]*e[0]+e[1]*e[1]+1e-14));best=Math.min(best,(f[0]-t*e[0])**2+(f[1]-t*e[1])**2)}
      const inside=x>a-over&&x<b+over&&high(l,x)>0&&(l?h>at(l,x):h<at(l,x))
      return (inside?-1:1)*Math.sqrt(best)
    }
  }
  // How high the line runs here, on past its ends as well.
  runs(x){const w=this.way;if(!w.length)return 0;let i=1;while(i<w.length-1&&w[i][0]<x)i++;const [q,r]=[w[i-1]??w[0],w[i]??w[0]];return q[1]+clamp((x-q[0])/(r[0]-q[0]||1))*(r[1]-q[1])}
  // A value kept for every column of both lips, at column c and with this share of the upper one: through the columns' own values without corners.
  along(f,k,n,c,up){
    c=clamp(c,0,N-1)
    const i=Math.min(N-2,c|0),t=c-i,on=o=>{const g=j=>f[n*(o+clamp(j,0,N-1))+k],[a,b,d,e]=[g(i-1),g(i),g(i+1),g(i+2)];return b+.5*t*(d-a+t*(2*a-5*b+4*d-e+t*(3*(b-d)+e-a)))}
    return up*on(0)+(1-up)*on(N)
  }

  // This person's own lips as the skin study read them: melanin and blood on its table's scale, and the blood of the skin beside them.
  own(renderer,part){
    const to=this.uniforms.mouthPigment.value,skin=part?.person,{map,clear}=this
    to.set(0,0,0,0)
    this.stale=!!(this.portrait?.tint_of&&skin?.baked_as&&skin.baked_as!==this.portrait.tint_of)
    if(this.stale)console.warn(`The colour across these lips was worked out on another skin (${this.portrait.tint_of}, now ${skin.baked_as}) and is left out. Run mouth_section again.`)
    if(!skin?.lip_blood_pct||!part.uniforms?.skinPigment)return
    const {edge,inside,beside,residual}=this.seen=outline(renderer,part.uniforms,this,this.from.uv,this.from.normal),past=this.bordered(),{face:{rest:R},shift:S}=this.lips
    for(let v=0;v<map.length/4;v++){
      const w=map[4*v+3];if(!w)continue
      const c=map[4*v]/w,x=R[4*v]+S[4*v],h=R[4*v+1]+S[4*v+1],over=h-this.runs(x)
      const up=map[4*v+2]>0&&Math.abs(over)>.0006?(over>0?1:0):clamp(map[4*v+1]/w) // round the corners the movements' share of either lip says little about on which side of the line a point lies
      const own=past&&map[4*v+2]>-.004*w?past(x,h,up>.5?0:1):null
      clear[4*v+1]=own??map[4*v+2]/w-this.along(edge,0,1,c,up);clear[4*v+2]=Math.floor(clamp(this.along(inside,0,2,c,up))*1023)+.999*clamp(this.along(inside,1,2,c,up)) // two in one number
    }
    this.clearTexture.needsUpdate=true
    for(let i=0;i<2*N;i++)this.uniforms.mouthSkin.value[i].set(beside[2*i],beside[2*i+1],residual[2*i],residual[2*i+1])
    const [m0,m1]=skin.melanin_log_range,[b0,b1]=skin.blood_log_range,b=v=>(Math.log(v/100)-b0)/(b1-b0)
    to.set((Math.log((skin.lip_melanin_pct??skin.melanin_pct)/100)-m0)/(m1-m0),b(skin.lip_blood_pct),b(skin.blood_pct),1)
  }
  // Where the skin study has worked out its own relief and shine, the red gets the lips' instead. px is how many millimetres a pixel shows.
  // The turn is for the light that goes into a lip. What lies on it as shine follows the lip's own roundness: turned with it, the glints ran together into a white sheet.
  // The last of a parted lip turns under within a third of a millimetre. No lamp shines on it, and in the map of the light under the skin it has texels on one side of the
  // face and none on the other, so it was a black line there and a dark red one here. What glows in it is the light of the lip right above: it is read from there.
  static relief=text=>!text.includes('skinRead(')?text:into(into(into(into(into(into(into(into(into(text.replaceAll('vec3 nt=normalize(skinN1-skinG-skinP),ns=normalize(skinN1-.5*skinG-2.*skinP);','vec3 n1_=mouthRound_(skinN1),nt=normalize(n1_-skinG-skinP),ns=normalize(n1_-.5*skinG-2.*skinP);').replace('reflect(-V,skinN1),viewMatrix)','reflect(-V,mouthRound_(skinN1)),viewMatrix)'),'float lip=skinS1.g*near*skinDial.z;','how.xy*=1.-mouthRed;float lip=skinS1.g*(1.-mouthRed)*near*skinDial.z;'),
    // It darkens what lies between closed lips, and finds that in a map with a texel a millimetre, so the dark came out beside the corners, orange from the
    // red light that still wanders in there. What lies outside is known here for every point.
    'float shut=1.-.93*skinShut*clamp(thin.z-16.,0.,1.);','float shut=1.-.93*skinShut*(1.-mouthOutside())*clamp(thin.z-16.,0.,1.);'),
    /(skinFilm=mix\(skinLobes,[^;]*;)/,`$1skinFilm=mix(skinFilm,vec4(MOUTH_MOIST,MOUTH_MOIST),mouthMoist_);`),
    'skinAlbedo=skinPaint(',`if(mouthRed>.01){
    vec2 at_=vec2(lipAt().x*mouthWide,max(0.,lipAt().z)*1000.),ax=dFdx(at_),ay=dFdy(at_),show=mouthRed*skinDial.z*(1.-smoothstep(vec2(.35,.14),vec2(.9,.4),vec2(skinPx)));
    if(show.x>.001){
      float kx=max(1.,.05/max(length(ax),1e-5)),ky=max(1.,.05/max(length(ay),1e-5)),h0,hx,hy;
      if(mouthLined.w>0.){
        vec2 q=mouthPlace(),gx=vec2(dFdx(vAcross)*mouthLined.y,.5*dFdx(vClear.x)/.009),gy=vec2(dFdy(vAcross)*mouthLined.y,.5*dFdy(vClear.x)/.009);
        float deep_=mouthLined.w*show.x;
        float slack=mouthLoose(),fine_=show.y*.35;deep_*=slack*mix(1.,.6,lipAt().y);vec2 l_=mouthLines(q,gx,gy).rg-.502;mouthInk_=exp(MOUTH_INK*mouthRed*skinDial.z*slack*l_.r);
        h0=deep_*l_.g+fine_*mouthGrain(at_);hx=(deep_*(mouthLines(q+gx*kx,gx,gy).g-.502)+fine_*mouthGrain(at_+ax*kx)-h0)/kx;hy=(deep_*(mouthLines(q+gy*ky,gx,gy).g-.502)+fine_*mouthGrain(at_+ay*ky)-h0)/ky;
      }else{h0=mouthHeight(at_,show);hx=(mouthHeight(at_+ax*kx,show)-h0)/kx;hy=(mouthHeight(at_+ay*ky,show)-h0)/ky;}
      vec3 n=normalize(vNormal),sx=-dFdx(vViewPosition)*1000.,sy=-dFdy(vViewPosition)*1000.,r1=cross(sy,n),r2=cross(n,sx);float det=dot(sx,r1);
      vec3 g=sign(det)*(hx*r1+hy*r2)/max(abs(det),1e-9);skinG+=g*min(1.,.9/max(length(g),1e-4))*smoothstep(0.,.25,dot(n,normalize(vViewPosition)));
      mouthDeep=h0;
    }
  }
  skinAlbedo=mouthTint_*skinPaint(`),
    /(float hide=mix\(1\.,pow\(clear,[^;]*;)/,`$1
    hide=mix(hide,.45,mouthRed*smoothstep(.75,.3,nv)*smoothstep(-.5,-.05,mirrored.y)); // seen edge on, a lip mirrors what is behind it, and there nothing but the other lip stands in the way`),
    /(skinGloss=skinS0\.g[^;]*;)/,`$1
  if(!mouthDrawn())skinGloss*=1.-1.7*min(vPit,.5); // no lamp glints down in a corner
  if(mouthRed>.01){ // moist, more so towards the line; the creases stay dry
    float moist=mouthRed*(1.-.45*smoothstep(4.,11.,lipAt().z*1000.))*(1.-.7*smoothstep(11.,15.,abs(lipAt().x-16.)));
    moist*=mix(1.,smoothstep(.8,2.6,vClear.x*1000.)*mix(.25,.65,smoothstep(3.,7.,vClear.x*1000.)),lipAt().y); // the upper lip's bottom edge is out of sight in life, and would mirror every lamp as a thread
    skinTight=mix(skinTight,MOUTH_SMOOTH.x,moist);skinBroad=mix(skinBroad,MOUTH_SMOOTH.y,moist);skinGloss*=mix(1.,smoothstep(.2,1.6,vClear.x*1000.),mouthRed*lipAt().y);mouthMoist_=moist;skinGloss*=1.+4.*min(0.,mouthDeep)*mouthRed;
    skinGloss*=1.-.6*smoothstep(.35,.65,lipAt().y)*smoothstep(-3.5,-.8,vClear.y*1000.); // the upper lip is dry where its red begins; shine there washes the edge out
  }`),
    'vec4 skinS0=texture(skinShared,vec3(vSkinUv,0.))',`float mouthZ_=lipAt().z*1000.;vec2 mouthDz_=vec2(dFdx(mouthZ_),dFdy(mouthZ_)),mouthIn_=(dFdx(vSkinUv)*mouthDz_.x+dFdy(vSkinUv)*mouthDz_.y)/max(dot(mouthDz_,mouthDz_),1e-9); // which way the lip goes on, in the layout, for each millimetre
vec4 skinS0=texture(skinShared,vec3(vSkinUv,0.))`),
    'vec4 c=skinAround(vSkinUv,.7,thin.w),d=skinAround(vSkinUv,1.4,thin.w),e=skinAround(vSkinUv,3.,thin.w);',`float rim_=vLip.w*(1.-mouthClosed())*smoothstep(MOUTH_BRINK.x,0.,mouthZ_);vec2 from_=vSkinUv+mouthIn_*max(0.,MOUTH_BRINK.x+.3-mouthZ_)*step(.004,rim_);
    vec4 c=skinAround(from_,.7,thin.w),d=skinAround(from_,1.4,thin.w),e=skinAround(from_,3.,thin.w);`),
    'near=mix(near,(skinA+skinB)*c.rgb/max(root,vec3(.05)),odd);','odd=max(odd,rim_*sure);near=mix(near,(skinA+skinB)*c.rgb/max(root,vec3(.05)),odd);{float less_=mix(1.,MOUTH_BRINK.y,rim_*smoothstep(.7,-.1,mouthZ_));near*=less_;far*=less_;}')
  static colour=text=>text.replace('vec4 p4=skinRead();',`vec4 p4=skinRead();
  if(vLip.w>.01){
    p4.xy=mouthOwn(p4.xy);p4.z*=1.-mouthRed;
    ${text.includes('skinFairRange')&&text.includes('skinRosyRange')?`
    // The closed contact in the portrait includes light and shadow.
    // Carry all of the sampled lip colour around the rim, including
    // both residuals. The rest-pose UV is hidden when the lips meet.
    vec2 colour_=mouthBeside().zw-128./255.;
    skinFair=mix(skinFair,colour_.x*skinFairRange,mouthCarry);
    skinRosy=mix(skinRosy,colour_.y*(255./127.)*skinRosyRange,mouthCarry);`:''}
  }`)
    .replace('sqrt(skinPaint(q,skinRed))','sqrt(mouthTint_*skinPaint(q,skinRed))')
    .replace('(1.-skinShut*clamp(skinThick(vSkinUv).z-16.,0.,1.))','(1.-skinShut*(1.-mouthOutside())*clamp(skinThick(vSkinUv).z-16.,0.,1.))')

  // A circle through the lip's edge that follows its outside: how big, and how far its middle lies above (below) and behind the edge.
  round(l,points){
    const {rest}=this.lips,raw=[]
    for(let i=0;i<N;i++){
      const a=rest[l][Math.max(0,i-1)],b=rest[l][Math.min(N-1,i+1)],n=Math.hypot(b.x-a.x,b.z-a.z),ox=-(b.z-a.z)/n,oz=(b.x-a.x)/n
      const q=points.filter(p=>Math.abs(p[0]-i)<1.3).map(p=>[p[1].x*ox+p[1].z*oz,p[1].y*(l?-1:1)])
      let best=null
      if(q.length>=8)for(let r=.0015;r<=.0065;r+=.00025)for(let g=0;g<=48;g+=4){
        const h=-r*Math.sin(g*Math.PI/180),y=r*Math.cos(g*Math.PI/180);let s=0
        for(const [u,v] of q)s+=(Math.hypot(u-h,v-y)-r)**2
        if(!best||s<best[3])best=[r,y,-h,s]
      }
      raw.push(best)
    }
    // Towards the corners, where a lip has no roundness of its own any more, it thins out.
    const some=raw.filter(Boolean),mean=k=>some.reduce((s,q)=>s+q[k],0)/Math.max(1,some.length)
    for(let i=0;i<N;i++){
      const side=Math.abs(i-16)/16,thin=1-.72*Math.max(0,(side-.55)/.45)**1.5,s=[0,0,0]
      for(const [d,w] of [[-2,1],[-1,2],[0,3],[1,2],[2,1]]){const q=raw[clamp(i+d,0,N-1)];for(let k=0;k<3;k++)s[k]+=w/9*(q?q[k]:mean(k))}
      this.rolls[l*N+i].set(...s).multiplyScalar(thin)
    }
  }

  step(dt=0){ // how far the corners are pulled open, and how much each part of a lip is stretched: a tight lip has no creases, a gathered one deeper ones
    this.compression(this.lips.recordedContact)
    const {now,rest,gap0}=this.lips,[U,L]=now,f=i=>1-.88*clamp((U[i].y-L[i].y-gap0[i]-.0003)/.0014),slack=this.uniforms.mouthSlack.value
    this.uniforms.mouthPit.value.set(f(2),f(N-3))
    let wide=0;for(let i=0;i<N;i++)wide=Math.max(wide,U[i].y-L[i].y-gap0[i])
    this.uniforms.mouthMeets.value=1-clamp((wide-.0003)/.0011)
    const open=clamp((wide-.0005)/.0035);this.flush??=0;this.flush+=(open-this.flush)*(1-Math.exp(-dt/FLUSH[open>this.flush?0:1]));if(this.flush<.002)this.flush=0
    this.uniforms.mouthFlush.value.fromArray(this.deepen??[0,0,0]).multiplyScalar(this.flush)
    let k=0;while(k<WIDTHS.length-2&&wide>WIDTHS[k+1])k++;const t=clamp((wide-WIDTHS[k])/(WIDTHS[k+1]-WIDTHS[k]))
    for(const [some,to] of [[this.sections??this.portrait?.sections,this.uniforms.mouthSection.value],[this.hues??(this.stale?null:this.portrait?.hues),this.uniforms.mouthHues.value]])if(!some)to.fill(0);else for(let i=0;i<to.length;i++)to[i]=some[k][i]+t*(some[k+1][i]-some[k][i])
    for(let l=0;l<2;l++)for(let i=0;i<N;i++){
      const a=Math.max(0,i-3),b=Math.min(N-1,i+3),s=now[l][a].distanceTo(now[l][b])/rest[l][a].distanceTo(rest[l][b])
      slack[l*N+i]=clamp(s**-TIGHT,.35,2.2)*(1+this.flush*(GATHER[l][0]*Math.exp(-(((i-16)/GATHER[l][2])**2))-GATHER[l][1]))
    }
  }

  dispose(){this.texture.dispose();this.drawn.drop('mouth')}

  // Sculpted lips are rounder than a person's, and the more they move the rounder they get. mouthFlat turns the surface up or down, place by place across each lip, by what
  // the portraits and films of this person ask for (mouth_section.py): the light then runs over them as it does over hers.
  static vertex=`uniform highp sampler2DArray mouthMaps;varying vec4 vLip,vClear;varying float vPit,vAcross,vHigh,vTurn;uniform float mouthSection[${4*SECTION}];
float mouthTurned(int i,float t,float up){return mix(mix(mouthSection[${SECTION}+i],mouthSection[${SECTION+1}+i],t),mix(mouthSection[i],mouthSection[i+1],t),up);}
void mouthFlat(inout vec3 n){
  vTurn=0.;if(vLip.w<.05)return;
  float up=smoothstep(.35,.65,vLip.y/vLip.w),d=vLip.z/vLip.w*1000.,past=vClear.y*1000.,c=abs(vLip.x/vLip.w-16.),v=clamp(1.-d/max(d-past,1.5),0.,1.)*${SECTION.toFixed(1)}-.5;
  int i=int(clamp(v,0.,${(SECTION-2).toFixed(1)}));float t=clamp(v-float(i),0.,1.);t=t*t*(3.-2.*t);
  float turn=mix(mouthTurned(i,t,up),mouthTurned(i+${2*SECTION},t,up),smoothstep(4.,10.5,c))*vLip.w*(1.-smoothstep(0.,2.5,past))*smoothstep(-6.,-2.5,d)*(1.-smoothstep(12.5,16.,c));
  float r=max(length(n.xz),1e-3),was=atan(n.y,r),a=clamp(was+turn,-1.4,1.4);vTurn=a-was;n=vec3(n.x/r*cos(a),sin(a),n.z/r*cos(a));
}
`
  static fetch=at=>`vAcross=position.x;vHigh=position.y;vLip=texelFetch(mouthMaps,ivec3(${at},0),0);vClear=texelFetch(mouthMaps,ivec3(${at},1),0);vPit=vClear.w;vClear.zw=vec2(floor(vClear.z)/1023.,fract(vClear.z)/.999);mouthFlat(objectNormal);`
  // sky: share of the light from all around that reaches this point past the other lip. lamp: the same for the lamps. key: how much of its light is theirs.
  static first=`${LINES}
#define MOUTH_SATIN ${SATIN.toFixed(2)}
#define MOUTH_ROUND ${ROUND.toFixed(2)}
#define MOUTH_BRINK vec2(${BRINK.map(v=>v.toFixed(2)).join()})
#define MOUTH_GLOW vec3(${GLOW.map(v=>v.toFixed(2)).join()})
#define MOUTH_SMOOTH vec2(${SMOOTH.join()})
#define MOUTH_MOIST ${MOIST.map(v=>v.toFixed(3)).join()}
#define MOUTH_INK ${INK.toFixed(3)}
#define MOUTH_CHIN ${CHIN.toFixed(2)}
#define MOUTH_POCKET_MM ${POCKET[0].toFixed(2)}
#define MOUTH_POCKET_DARK vec2(${POCKET[1].toFixed(2)},${POCKET[2].toFixed(2)})
vec3 mouthLines(vec2 q){return texture(faceLines,vec3(q.x,q.y*${HIGH.toFixed(4)},${LAYER.mouth.toFixed(1)})).rgb;}
vec3 mouthLines(vec2 q,vec2 dx,vec2 dy){const vec2 k=.7*vec2(1.,${HIGH.toFixed(4)});return textureGrad(faceLines,vec3(q*vec2(1.,${HIGH.toFixed(4)}),${LAYER.mouth.toFixed(1)}),dx*k,dy*k).rgb;} // this person's own lines, along the lip and up from the line
varying vec4 vLip,vClear;varying float vPit,vAcross,vHigh,vTurn;uniform vec4 mouthPigment;uniform float mouthWide;float mouthDeep=0.,mouthInk_=1.,mouthMoist_=0.;vec3 lipAt(){return vLip.xyz/max(vLip.w,1e-4);}
uniform vec2 mouthCrest,mouthPit;float lipDeep(){return -lipAt().z*1000.-mix(mouthCrest.y,mouthCrest.x,lipAt().y)-2.4*smoothstep(13.6,15.4,abs(lipAt().x-16.))*(lipAt().x<16.?mouthPit.x:mouthPit.y);} // millimetres inside the last part of the lip one sees from the front; at closed corners the skin goes on round it for longer
uniform vec2 mouthStrong;uniform float mouthSlack[${2*N}];float mouthLoose(){float c=clamp(lipAt().x,0.,${N-1}.);int i=int(min(c,${N-2}.));float t=c-float(i);return mix(mouthStrong.y,mouthStrong.x,clamp(lipAt().y,0.,1.))*mix(mix(mouthSlack[${N}+i],mouthSlack[${N+1}+i],t),mix(mouthSlack[i],mouthSlack[i+1],t),clamp(lipAt().y,0.,1.));}
uniform vec4 mouthFade;uniform vec4 mouthSkin[${2*N}];vec4 mouthBeside(){float c=clamp(lipAt().x,0.,${N-1}.);int i=int(min(c,${N-2}.));float t=c-float(i);return mix(mix(mouthSkin[${N}+i],mouthSkin[${N+1}+i],t),mix(mouthSkin[i],mouthSkin[i+1],t),smoothstep(.35,.65,lipAt().y));}
uniform float mouthRegistered,mouthToned;uniform vec3 mouthHue[2],mouthFlush;vec3 mouthTint_=vec3(1.);vec3 mouthDeeper(){return exp(mix(mouthHue[1],mouthHue[0],smoothstep(.35,.65,lipAt().y))+mouthFlush);} // what films and portrait say of this person's own red, at rest and while speaking
uniform float mouthHues[${12*SECTION}];
vec3 mouthHueAt(int i){return vec3(mouthHues[3*i],mouthHues[3*i+1],mouthHues[3*i+2]);}
vec3 mouthHueBy(int i,float t){return mix(mix(mouthHueAt(${SECTION}+i),mouthHueAt(${SECTION+1}+i),t),mix(mouthHueAt(i),mouthHueAt(i+1),t),smoothstep(.35,.65,lipAt().y));}
vec3 mouthAcross(){ // redder or browner from a lip's outer edge to its inner one, by the portraits and films of this person (mouth_section.py)
  float d=lipAt().z*1000.,v=clamp(1.-d/max(d-vClear.y*1000.,1.5),0.,1.)*${SECTION.toFixed(1)}-.5;int i=int(clamp(v,0.,${(SECTION-2).toFixed(1)}));float t=clamp(v-float(i),0.,1.);t=t*t*(3.-2.*t);
  return exp(mix(mouthHueBy(i,t),mouthHueBy(i+${2*SECTION},t),smoothstep(4.,10.5,abs(lipAt().x-16.))));
}
vec3 mouthTone(vec2 at){ // what sets this person's lips apart from the skin model's: along the mouth, and from the line, 0, to the edge of the red, 1
  float v=(clamp(at.y,.0,1.)*${(DEEP-1).toFixed(1)}+.5);vec2 k=vec2(clamp(at.x,.002,.998),${TONES.toFixed(1)}+v);
  if(mouthToned<.5)return vec3(1.);
  return exp(mix(textureLod(faceLines,vec3(k.x,(k.y+${DEEP.toFixed(1)})/${SIDE.toFixed(1)},${LAYER.mouth.toFixed(1)}),0.).rgb,textureLod(faceLines,vec3(k.x,k.y/${SIDE.toFixed(1)},${LAYER.mouth.toFixed(1)}),0.).rgb,smoothstep(.35,.65,lipAt().y))*${(TINT[1]-TINT[0]).toFixed(2)}${TINT[0]<0?'-':'+'}${Math.abs(TINT[0]).toFixed(2)});
}
uniform vec4 mouthLined; // this person's creases; where the left corner lies, one over the width of the mouth, how far past the red they go, how deep they are, 0 without a picture of them
uniform float mouthMeets; // 1 while the lips lie on each other all along, 0 as soon as they part anywhere
uniform vec4 mouthEnds; // where this person's corners lie at rest, nowhere without a picture of them; how closed each is
bool mouthDrawn(){return mouthEnds.x!=mouthEnds.z;}
float mouthFold(){ // how dark the fold at the corner is, as a natural logarithm, read from the person's own picture
  float k=step(mouthEnds.x+mouthEnds.z,2.*vAcross);vec2 e=k<.5?mouthEnds.xy:mouthEnds.zw;
  vec2 q=vec2(((vAcross-e.x)*1000.+mix(${CORNER[2].toFixed(1)},${(CORNER[0]-CORNER[2]).toFixed(1)},k))/${CORNER[0].toFixed(1)},(${CORNER[3].toFixed(1)}-(vHigh-e.y)*1000.)/${CORNER[1].toFixed(1)}),c=clamp(q,.002,.998);
  float d=mouthLines(vec2(k*.5,0.)+c*vec2(${(CORNER[0]*CORNER[4]/1024).toFixed(5)},.5)).b,shut=mix(mouthPit.x,mouthPit.y,k);
  return mouthDrawn()&&c==q?${CORNER[5].toFixed(3)}*d*shut*mouthMeets:0.; // the fold is there while the lips meet. In films of people talking, the skin beside open lips is clean
}
uniform float mouthHollow; // 1 where the finished page has been laid beside the portrait
vec3 mouthDented(){ // what the hollow of a closed corner takes from the light, and in places gives back, as natural logarithms for each colour
  float k=step(mouthEnds.x+mouthEnds.z,2.*vAcross);vec2 e=k<.5?mouthEnds.xy:mouthEnds.zw;
  vec2 q=vec2((vAcross-e.x)*1000.+mix(${HOLLOW.out.toFixed(2)},${HOLLOW.into.toFixed(2)},k),${HOLLOW.half.toFixed(2)}-(vHigh-e.y)*1000.),c=clamp(q,vec2(.05),vec2(${(HOLLOW.out+HOLLOW.into-.05).toFixed(2)},${(2*HOLLOW.half-.05).toFixed(2)}));
  const float t=${(GRAIN/SIDE).toFixed(8)};vec2 dx=dFdx(vec2(vAcross,-vHigh))*1000.*t,dy=dFdy(vec2(vAcross,-vHigh))*1000.*t;
  vec3 shade=textureGrad(faceLines,vec3(c.x*t+.5*k,c.y*t+${((TONES+2*DEEP+8)/SIDE).toFixed(8)},${LAYER.mouth.toFixed(1)}),dx,dy).rgb*${(SHADE[1]-SHADE[0]).toFixed(3)}${SHADE[0].toFixed(3)};
  vec2 rim=smoothstep(vec2(0.),vec2(.7),min(q,vec2(${(HOLLOW.out+HOLLOW.into).toFixed(2)},${(2*HOLLOW.half).toFixed(2)})-q)); // no branch here: with one, pixels at its edge would read the whole picture's mean
  return shade*rim.x*rim.y*mix(mouthPit.x,mouthPit.y,k)*mouthMeets;
}
vec2 mouthPlace(){float d=lipAt().z;return vec2((vAcross-mouthLined.x)*mouthLined.y,(clamp(d/max(d-vClear.y,.0008)/mouthLined.z,.004,.996)+1.-step(.5,lipAt().y))*.5);}
// The skin study's map holds this person's lips as their photographs show them, and that is their colour. Only along the line it holds the shadow the lips
// throw on each other as well, and our line may run half a millimetre beside the photograph's. There the lip's own colour from further out takes over.
float mouthOutside(){return smoothstep(-.6,0.,lipAt().z*1000.)*smoothstep(0.,.4,vLip.w);} // on the side of a lip one sees
float mouthCarry=0.;
float mouthRed=0.; // how surely this is the red: it has no pores but creases, and it is moist
float mouthRand(float n){return fract(sin(n*91.345+7.1)*47453.5453);}
float mouthCloud(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);float n=i.x+i.y*57.;return mix(mix(mouthRand(n),mouthRand(n+1.),f.x),mix(mouthRand(n+57.),mouthRand(n+58.),f.x),f.y)*2.-1.;} // -1 to 1
float mouthGrain(vec2 q){return .011*mouthCloud(q*vec2(2.7,1.8)+5.)+.006*mouthCloud(q*vec2(5.6,4.1)+17.);} // millimetres; small swellings no picture is sharp enough for
vec2 mouthOwn(vec2 p){
  if(mouthPigment.w<.5||vLip.w<.01)return p;
  float past=vClear.y*1000.,d=lipAt().z*1000.,on=smoothstep(.0,.5,vLip.w);
  mouthRed=(1.-smoothstep(-.7,.7,past))*on;
  // How much of the lip's own red there is. It fades into the skin, over several millimetres on an upper lip and over two on a lower one, less where a lip runs out.
  vec2 fade=mix(mouthFade.zw,mouthFade.xy,smoothstep(.35,.65,lipAt().y));fade*=min(1.,(.8*max(d-past,0.)+.6)/fade.y);
  float red=(1.-smoothstep(fade.x-.5*fade.y,fade.x+.5*fade.y,past))*on;
  if(mouthToned>.5)mouthTint_=mix(vec3(1.),mouthTone(vec2((vAcross-mouthLined.x)*mouthLined.y,max(d,0.)/max(d-past,.8))),red);
  mouthTint_*=mix(vec3(1.),mouthDeeper()*mouthAcross(),red);
  mouthCarry=(1.-smoothstep(1.,2.4,max(0.,vClear.x*1000.)))*smoothstep(-.3,-1.3,past)*on;
  p=mix(p,vClear.zw,mouthCarry);
  // These vertices already follow the measured pigment boundary. Sampling the cheek
  // a second time here would widen the upper border as the lip rolls.
  if(mouthRegistered>.5)return p;
  // The skin's map has a texel a millimetre and its red ends where its maker saw it, up to two millimetres beside the portraits' edge and past the corners. So
  // across the edge both are laid on anew: the lip's own colour from further in, and the skin's from beside it.
  p=mix(p,mix(vec2(mix(p.x,mouthBeside().x,.7),min(p.y,mouthBeside().y)),mix(p,vClear.zw,smoothstep(-fade.y-.6,-.3*fade.y,past)),red),on*(1.-smoothstep(3.,5.,past)));
  return p;
}
// Lips have no pores and no plates. They have creases that run from the line outward and fan out a little, some deep and far apart, many fine ones
// between, and the skin bulges between them. x along the lip, y away from the line, both in millimetres.
float mouthCrease(float x,float y,float apart,float wide,float seed){
  float at=x/apart,i=floor(at),h=0.;
  for(int k=-1;k<2;k++){
    float n=i+float(k),r=mouthRand(n+seed),bend=(mouthRand(n+seed+31.)-.5)*.5*sin(y*(.5+r)+r*6.);
    float from=.4+1.4*mouthRand(n+seed+57.),to=3.+5.5*mouthRand(n+seed+83.),d=(at-n-.5-.38*(r-.5)*2.)*apart-bend;
    h-=(.45+.55*r)*exp(-d*d/(wide*wide))*smoothstep(from-.5,from+.6,y)*(1.-smoothstep(to-2.,to,y));
  }
  return h;
}
float mouthHeight(vec2 q,vec2 show){
  float x=q.x*(1.-.012*q.y),y=q.y; // fan
  float calm=1.-.45*smoothstep(.4,.6,lipAt().y)-.35*smoothstep(8.,14.,abs(lipAt().x-16.)); // the upper lip and the ends have flatter ones
  return calm*(.080*show.x*mouthCrease(x,y,2.1,.24,3.)+.058*show.x*mouthCrease(x+.9,y,1.05,.16,19.)+.026*show.y*mouthCrease(x,y+1.,.5,.10,41.));
}`
  static after=`vec3 mouthRound_(vec3 n){ // which way the sculpted lip itself faces, without mouthFlat's turn
  if(abs(vTurn)<.002)return n;
  vec3 q=mouthSide*n;float r=max(length(q.xz),1e-3),a=clamp(atan(q.y,r)-vTurn,-1.5,1.5);return normalize(vec3(q.x/r*cos(a),sin(a),q.z/r*cos(a))*mouthSide);
}`
  static pars=`uniform vec3 mouthRound[${2*N}];uniform float mouthShut[${N}];uniform vec4 mouthSeam[${N}];uniform float mouthClosure;uniform vec4 mouthContact[${N}];uniform vec3 mouthSeamRgb,mouthInkRgb;
float mouthClosed(){ // whether the lips touch here
  if(vLip.w<.01)return 0.;
  int j=int(clamp(lipAt().x,0.,${N-2}.));float t=clamp(lipAt().x-float(j),0.,1.);
  return vLip.w*(1.-smoothstep(.0004,.0016,mix(mouthUpper[j].y-mouthLower[j].y,mouthUpper[j+1].y-mouthLower[j+1].y,t)-mix(mouthShut[j],mouthShut[j+1],t)));
}
vec2 mouthPocket(){ // in the fold beside an open mouth's corner lips turn into each other: nothing bright is mirrored, 0 to 1, and little light gets in, as a natural logarithm
  vec3 l=(vMouth-mouthUpper[0])*vec3(-1.,1.,1.),r=vMouth-mouthUpper[${N-1}],q=(dot(l,l)<dot(r,r)?l:r)*1000.;float a=length(q)/MOUTH_POCKET_MM;q.x*=q.x>0.?2.6:1.;float b=length(q)/MOUTH_POCKET_DARK.x; // the dark is the lips', not the cheek's
  float beside=max(0.,lipAt().z*1000.)/1.1; // the dark is in the fold, not on the lip beside it
  return mouthAjar*vec2(exp(-.5*a*a),MOUTH_POCKET_DARK.y*exp(-.5*b*b)*exp(-beside*beside)*(1.-.85*smoothstep(-.2,1.2,vClear.y*1000.)));
}
float mouthBlocked(float h,float a){
  // The illuminated half-plane ends at the tangent on either side.
  // Clip BOTH ends before integrating cosine. Beyond pi/2 sine falls
  // again and a hidden lip would shade the skin above the mouth.
  const float horizon=1.57079632679;
  float start=clamp(h-a,-horizon,horizon),stop=clamp(h+a,-horizon,horizon);
  return .5*(sin(stop)-sin(start));
}
void mouthMeet(vec3 p,vec3 n,vec3 seen,out float sky,out vec3 lamp,out float key,out float glass){
  vec3 place=lipAt();float c=clamp(place.x,0.,${N-1}.),part=clamp(place.y,0.,1.);int i=int(min(c,${N-2}.));float f=c-float(i);
  vec3 t=normalize(mix(mouthUpper[min(i+1,${N-1})]-mouthUpper[max(i-1,0)],mouthUpper[min(i+2,${N-1})]-mouthUpper[i],f)),outward=normalize(cross(t,vec3(0.,1.,0.)));
  vec3 nn=normalize(n-t*dot(n,t)+vec3(0.,0.,1e-5));
  float ends=1.-.92*smoothstep(14.2,15.8,abs(c-16.)); // at the corners a lip has no roundness left that could hide anything
  float hid=0.;vec3 e[2];float wide[2],much[2];
  for(int k=0;k<2;k++){
    vec3 r=k<1?mix(mouthRound[i],mouthRound[i+1],f):mix(mouthRound[${N}+i],mouthRound[${N+1}+i],f),E=k<1?mix(mouthUpper[i],mouthUpper[i+1],f):mix(mouthLower[i],mouthLower[i+1],f);
    vec3 D=E+vec3(0.,k<1?r.y:-r.y,0.)-outward*r.z-p;float along=dot(D,t);D-=t*along;
    float d=length(D),a=asin(min(r.x/max(d,1e-5),.9998)),past=max(abs(along)-.0012,0.)/.003;
    e[k]=D/max(d,1e-5);wide[k]=a;much[k]=(k<1?1.-part:part)*exp(-past*past)*ends;
    float h=acos(clamp(dot(nn,e[k]),-1.,1.));
    hid+=much[k]*mouthBlocked(h,a);
  }
  sky=clamp(1.-hid*(1.-.4*mouthAjar*(1.-part)),0.,1.); // an open lower lip turns its rim up to the light
  // What this point mirrors: the other lip where that is in the way, and the dark of the mouth where the line of sight goes on in there.
  vec3 to=seen-t*dot(seen,t);float across_=length(to);to/=max(across_,1e-4);glass=smoothstep(-.35,.2,dot(to,outward));
  for(int k=0;k<2;k++)glass*=1.-much[k]*(1.-smoothstep(wide[k]-.3,wide[k]+.15,acos(clamp(dot(to,e[k]),-1.,1.))));
  glass=mix(1.,glass,smoothstep(.1,.45,across_)); // a line of sight that runs along the lips meets neither the other one nor the dark between them
  glass*=1.-MOUTH_CHIN*smoothstep(.05,.65,-seen.y)*mouthRed; // the lip only: on all the skin around, a patch with an edge came out
  float corner=mouthDrawn()?1.:1.-vPit*(c<16.?mouthPit.x:mouthPit.y); // an open mouth pulls the pits at its corners flat
  sky*=corner;glass*=corner;
  float all=1e-5;vec3 left=vec3(0.);
  #if NUM_DIR_LIGHTS > 0
    for(int j=0;j<NUM_DIR_LIGHTS;j++){
      vec3 l=mouthSide*directionalLights[j].direction,q=l-t*dot(l,t);float w=dot(directionalLights[j].color,vec3(.33))*max(dot(n,l)+.12,0.),s=1.,len=length(q);
      q/=max(len,1e-4);
      for(int k=0;k<2;k++)s*=1.-much[k]*(1.-smoothstep(wide[k]-.2,wide[k]+.2,acos(clamp(dot(q,e[k]),-1.,1.))));
      left+=w*s*corner;
      all+=w;
    }
  #endif
  lamp=left/all;key=all;
}
`
  // Goes after everything else has lit the point. round: the light from all around, as far as the shader at hand knows it.
  static light=round=>`if(vLip.w>.003&&(lined<.5||mouthIn<1.6)){
  float sky,key,glass;vec3 lamp,mn_=normalize(vMouthNormal);mouthMeet(vMouth,mn_,normalize(reflect(normalize(vMouth-mouthEye),normalize(mouthSide*mouthRound_(normal)))),sky,lamp,key,glass);
  float share=key/(key+${round}),gleam_=1.;vec3 skies=vec3(sky);
  float in_=vInk.r>.01&&lined<.5?smoothstep(.1,1.6,lipDeep()):0.,kept_=vLip.w*(1.-smoothstep(.2,.45,lined)*smoothstep(-.2,1.6,mouthIn)); // where the light of the mouth has taken over there is nothing left to do
  if(in_>.003){ // round the edge and in: skin still, but in the light of the mouth
    vec3 through_=vec3(0.),all_=vec3(1e-5);
    #if NUM_DIR_LIGHTS > 0
      for(int j=0;j<NUM_DIR_LIGHTS;j++){vec3 l=mouthSide*directionalLights[j].direction;vec3 w=directionalLights[j].color*max(dot(mn_,l)+.12,0.);through_+=w*mouthThrough(vMouth,l,mouthLamp);all_+=w;}
    #endif
    skies=mix(skies,vec3(mouthView(vMouth,mn_))+mouthBounce,in_);lamp=mix(lamp,through_/all_+mouthBounce,in_);
    gleam_=mix(1.,mouthThrough(vMouth,normalize(reflect(normalize(vMouth-mouthEye),mn_)+vec3(0.,0.,.02)),.045),in_);
  }
  // What bounces between two red lips, and what comes through them, both favour red.
  vec3 own=clamp(MOUTH_OWN,0.,.8),lit=mix(skies,lamp,share);const vec3 deep=vec3(.17,.085,.080);
  lit=deep+(1.-deep)*pow(max(lit,vec3(0.))/(1.-own*(1.-lit)),mix(vec3(.9,.98,1.02),vec3(.72,.98,1.04),mouthRed));
  // Lips that touch: as dark as this person's portrait has it at this distance from the line, and as brown.
  int j_=int(clamp(lipAt().x,0.,${N-2}.));float at_=clamp(lipAt().x-float(j_),0.,1.),shut_=mouthClosed()/max(vLip.w,.01);
  vec4 fade_=mix(mouthSeam[j_],mouthSeam[j_+1],at_);vec2 deep_=mix(fade_.zw,fade_.xy,smoothstep(.35,.65,lipAt().y));
  // Where the portrait's line ends it runs out into the fold, though the two surfaces may cross a little further; and down there nothing glints.
  vec2 end_=vec2(9.);if(mouthDrawn()){end_=vAcross*2.<mouthEnds.x+mouthEnds.z?vec2(vAcross-mouthEnds.x,vHigh-mouthEnds.y):vec2(mouthEnds.z-vAcross,vHigh-mouthEnds.w);end_*=1000.;}
  float still_=1.-shut_*exp(-dot(end_,end_)/4.8);
  float profile_=smoothstep(-.9,1.9,end_.x)*exp(-pow(max(0.,vClear.x*1000.)/deep_.y,1.5));
  vec3 crease_;
  if(mouthClosure>.5){
    vec4 rb_=mix(mouthContact[j_],mouthContact[j_+1],at_);
    vec2 colour_=mix(rb_.zw,rb_.xy,smoothstep(.35,.65,lipAt().y));
    vec3 loss_=vec3(colour_.x,deep_.x,colour_.y);
    crease_=exp(-loss_*profile_);
  }else{
    crease_=MOUTH_GLOW+(1.-MOUTH_GLOW)*exp(-mouthSeamRgb*deep_.x*profile_);
  }
  lit=mix(vec3(1.),mix(lit,crease_,shut_),kept_);lamp=mix(lamp,crease_,shut_);glass*=mix(1.,crease_.g,shut_);
  vec3 dent_=mouthHollow>.5?mouthDented():-mouthFold()*mouthSeamRgb;float fold_=max(0.,-dent_.g);vec2 pocket_=mouthPocket();lit*=exp(dent_-pocket_.y*vec3(.86,1.04,1.08))*pow(vec3(mouthInk_),mouthInkRgb);
  reflectedLight.directDiffuse*=lit;reflectedLight.indirectDiffuse*=lit;
  vec2 gleam=mix(vec2(1.),vec2(min(1.,lamp.g)*mix(1.,gleam_,in_*.7),mix(glass,gleam_,in_)),lined<.5?vLip.w:0.)*exp(-1.5*fold_-3.*pocket_.x-pocket_.y)*still_;
  reflectedLight.directSpecular*=gleam.x*(1.+MOUTH_SATIN*mouthMoist_);reflectedLight.indirectSpecular*=gleam.y*mix(1.,MOUTH_ROUND,mouthRed);
  #ifdef USE_CLEARCOAT
    clearcoatSpecularDirect*=gleam.x;clearcoatSpecularIndirect*=gleam.y;
  #endif
}
`
}
