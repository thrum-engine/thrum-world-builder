// How far each part of a body swings against its bone, in the filmed movements, and what the bones do to it.
//   node web/lab/softbody/swing.mjs [actor] [Hop Jog Run Walk ...] [--blow] [--ring] [--wear=sport]
//   node web/lab/softbody/swing.mjs [actor] --spots       the parts by their points, how deep each can swing, in metres, and how much of it is breast, for film.py
// The parts are found by rule on any body: the foremost point of each breast, the rearmost of each buttock, half way down a thigh, and so on.
// Published numbers to hold them against are in workspace/studies/softbody/PLAN.md.

import {existsSync,readFileSync} from 'node:fs'
import {loosen,unpack} from '../clothing/solver.js'
import {reviewActor} from '../review-actors.mjs'
import {open} from './check.mjs'
import {film} from './film.js'
import {dressed} from './play.js'

const G=9.81,studio=new URL('../../public/lab/',import.meta.url)
export function clips(id,head,lab=studio){
  const file=f=>new URL(`motion/${id}/${f}`,lab),bytes=f=>{const b=readFileSync(f);return b.buffer.slice(b.byteOffset,b.byteOffset+b.length)}
  return existsSync(file('clips.json'))?JSON.parse(readFileSync(file('clips.json'))).map(r=>film(r,bytes(file(r.file)),head)):[]
}

/// Puts clothes on: they hold the flesh as firmly as the clothing study has worked out for them, or, where it has not, by the numbers of the set. Says which of the two it was.
export async function wear(id,{head,solver:S},set,lab=studio){
  const file=f=>new URL(`clothing/${id}/${f}`,lab),read=f=>existsSync(file(f))?JSON.parse(readFileSync(file(f))):null
  dressed(head,S,set)
  const row=read('wardrobe.json')?.sets.find(s=>s.id===set)
  for(const f of [row?.under,row?.file]){ // clothes that hang have what holds beneath them
    const made=f&&read(f+'.json');if(!made?.arrays.support)continue
    const raw=readFileSync(file(f+'.bin')),{support}=unpack(made,await loosen(made,raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.length)))
    if(support.length===S.count&&support.some(Boolean)){for(let i=0;i<S.count;i++)S.held[i]=support[i]/255;return 'as the clothes hold her'}
  }
  return 'by the numbers of the set'
}

/// One point for each part, found on the resting body.
export function parts({solver:S,head}){
  const X=S.rest,F=S.flesh,at=n=>head.given[head.names.indexOf(n)],mix=(a,b,t)=>a.map((v,d)=>v+(b[d]-v)*t),out={},tall=head.size.tall
  const best=(near,score)=>{let k=-1,s=-1e9;for(let i=0;i<S.count;i++){if(!(F[8*i+7]>0))continue;const p=[X[4*i],X[4*i+1],X[4*i+2]];if(!near(p))continue;const v=score(p,i);if(v>s){s=v;k=i}}return k}
  // On a ring around a limb, the point that lies furthest in one direction.
  const ring=(a,b,t,way,far=.13,o=0,wide=.012)=>{const m=mix(a,b,t),u=b.map((v,d)=>v-a[d]),l=Math.hypot(...u),e=u.map(v=>v/l);return best(p=>{const q=p.map((v,d)=>v-m[d]),s=q[0]*e[0]+q[1]*e[1]+q[2]*e[2];return p[0]*o>=0&&Math.abs(s)<wide*tall/1.64&&Math.hypot(...q.map((v,d)=>v-s*e[d]))<far*tall/1.64},p=>p.reduce((s,v,d)=>s+(v-m[d])*way[d],0))}
  const waist=at('Spine')[1],top=at('Neck')[1],hip=at('LeftUpLeg'),eye=head.names.includes('EyeLeft')?at('EyeLeft'):null
  for(const [s,o] of [['Left',1],['Right',-1]]){
    const L=s[0]
    out['chest '+L]=best(p=>o*p[0]>.03*tall&&o*p[0]<.085*tall&&p[1]>waist+.35*(top-waist)&&p[1]<waist+.75*(top-waist),p=>p[2])
    out['seat '+L]=best(p=>o*p[0]>.02*tall&&o*p[0]<.09*tall&&p[1]>hip[1]-.09*tall&&p[1]<hip[1]+.06*tall,p=>-p[2])
    out['waist '+L]=best(p=>o*p[0]<.13*tall&&Math.abs(p[1]-waist)<.02*tall&&p[2]>-.05*tall,p=>o*p[0])
    const a=at(s+'UpLeg'),k=at(s+'Leg'),f=at(s+'Foot')
    out['thigh front '+L]=ring(a,k,.45,[0,0,1],.13,o);out['thigh inner '+L]=ring(a,k,.3,[-o,0,0],.13,o);out['thigh back '+L]=ring(a,k,.4,[0,0,-1],.13,o)
    out['calf '+L]=ring(k,f,.3,[0,0,-1],.1,o)
    out['upper arm '+L]=ring(at(s+'Arm'),at(s+'ForeArm'),.5,[0,-.3,-1],.07,o)
    if(eye){const e=at('Eye'+s);let c=-1,d=1e9;for(let i=0;i<S.count;i++){if(!(F[8*i+7]>0))continue;const l=Math.hypot(X[4*i]-e[0]-o*.018,X[4*i+1]-e[1]+.055,X[4*i+2]-e[2]-.01);if(l<d){d=l;c=i}}out['cheek '+L]=c}
  }
  out.belly=best(p=>Math.abs(p[0])<.03*tall&&p[1]>hip[1]+.05*tall&&p[1]<waist+.02*tall,p=>p[2])
  if(eye)out.chin=best(p=>Math.abs(p[0])<.02&&p[1]<eye[1]-.1&&p[1]>eye[1]-.15&&p[2]>eye[2]-.07,p=>-p[1])
  return out
}

export const range=a=>a.length?Math.max(...a)-Math.min(...a):NaN
const turned=(S,i,v)=>{const q=S.spin,o=4*i,x=-q[o],y=-q[o+1],z=-q[o+2],w=q[o+3],a=2*(y*v[2]-z*v[1]),b=2*(z*v[0]-x*v[2]),c=2*(x*v[1]-y*v[0]);return [v[0]+w*a+y*c-z*b,v[1]+w*b+z*a-x*c,v[2]+w*c+x*b-y*a]}

/// Plays a clip and keeps, for each part, how far it is from where its bones have it, in the frame of the resting body.
export function swing(b,clip,spots,{rounds=3,work=1}={}){
  const {solver:S,effort}=b,track=Object.fromEntries(Object.keys(spots).map(k=>[k,[]])),hips=[],chest=[],feet=[],mass=[],all=new Float32Array(6*S.count).fill(0),N=clip.frames,from=clip.loop?-(rounds-1)*N:-60
  for(let i=0;i<S.count;i++){all.set([1e9,1e9,1e9,-1e9,-1e9,-1e9],6*i)}
  const J=(n,o=0)=>S.place[4*b.head.names.indexOf(n)+o]
  S.settle();effort.reset()
  for(let k=from;k<N;k++){
    const p=clip.at(clip.loop?((k%N)+N)%N:Math.max(0,k));b.bones(p);b.step(1/60,work)
    if(k<0)continue
    for(const n in spots){const i=spots[n];track[n].push(turned(S,i,[0,1,2].map(d=>1000*(S.point[4*i+d]-S.goal[4*i+d]))))}
    for(let i=0;i<S.count;i++)for(let d=0;d<3;d++){const v=S.point[4*i+d]-S.goal[4*i+d];if(v<all[6*i+d])all[6*i+d]=v;if(v>all[6*i+3+d])all[6*i+3+d]=v}
    hips.push(J('Hips',1));chest.push(J('Spine2',1));let m=0;for(const q of effort.parts)m+=q.c[1]*q.m/effort.kg;mass.push(m);feet.push(p.plant??[1,1])
  }
  const far=[];for(let i=0;i<S.count;i++)far.push(1000*Math.hypot(...[0,1,2].map(d=>all[6*i+3+d]-all[6*i+d])));far.sort((a,b)=>a-b)
  return {track,hips,chest,mass,feet,loop:clip.loop,typical:far[S.count>>1],high:far[Math.floor(.99*S.count)],most:far.at(-1)}
}

/// What each breast loses and gains at most while it swings, as shares of what it holds at rest: the body with that breast's skin where the flesh has it, against the body as its bones have it.
export function kept(b,clip){
  const {solver:S,head,links:{quad:q},effort}=b,P=S.point,G=S.goal,N=clip.frames,o=[0,0]
  const sides=[1,-1].map((s,k)=>{const mine=i=>S.hang[4*i+3]>.02&&s*S.rest[4*i]>0,at=[];for(let i=0;i<q.length;i+=4)if([0,1,2,3].some(e=>mine(q[i+e])))at.push(i);return {mine,at,size:head.breast?.[k]??0}}).filter(s=>s.size&&s.at.length)
  const holds=(at,X)=>{const c=q[at[0]];let v=0;for(const i of at){const [A,B,C,D]=[0,1,2,3].map(e=>X(q[i+e]).map((x,d)=>x-G[4*c+d]));for(const [a,b,c] of [[A,B,C],[A,C,D]])v+=a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])+a[2]*(b[0]*c[1]-b[1]*c[0])}return 1e6*v/6}
  const of=(F,i)=>[F[4*i],F[4*i+1],F[4*i+2]]
  S.settle();effort.reset()
  for(let i=-N;i<N;i++){b.bones(clip.at(((i%N)+N)%N));b.step();if(i>=0&&i%2===0)for(const {mine,at,size} of sides){const m=(holds(at,i=>of(mine(i)?P:G,i))-holds(at,i=>of(G,i)))/size;o[0]=Math.min(o[0],m);o[1]=Math.max(o[1],m)}}
  return o
}

/// What people see of a movement: how hard the clip stops the hips when they come down, in g, and for each part how far it goes up and down and how deep
/// it is there, in mm, left and right taken together. `still` names the parts nobody would see move: those that keep within a sixth of their depth.
export const LANDINGS=/^(Hops?|Jacks|Jump|Jog|Run)$/,SEEN=['chest','seat','belly','thigh back','calf'],LANDS=.8,LEAST=1/6
export function seen(b,clip,spots=parts(b)){
  const {hang}=b.solver,{hips,track}=swing(b,clip,spots),v=hips.map((y,i)=>i?(y-hips[i-1])*60:0),mean=a=>a.reduce((s,x)=>s+x/a.length,0)
  const blow=Math.max(...v.map((x,i)=>i>=5&&v[i-5]<0?(x-v[i-5])*12/G:0))
  const list=SEEN.map(name=>[name,Object.keys(spots).filter(n=>n.startsWith(name)&&(name!=='chest'||hang[4*spots[n]+3]>.3))]).filter(([,all])=>all.length) // no breast, no swing to ask for
    .map(([name,all])=>({name,far:mean(all.map(n=>range(track[n].map(p=>p[1])))),deep:1000*mean(all.map(n=>hang[4*spots[n]+2]))}))
  return {blow,lands:blow>LANDS,parts:list,still:list.filter(p=>!(p.deep&&p.far>LEAST*p.deep)).map(p=>p.name),far:list.filter(p=>p.far>p.deep).map(p=>p.name)}
}

/// What the body's middle does: how hard it is thrown upward, how it falls while no foot is down, and how it lands.
export function blows(y,feet,loop){
  const n=y.length,g=y.map((_,i)=>{if(!loop&&(i<1||i>n-2))return 0;return (y[(i+1)%n]-2*y[i]+y[(i-1+n)%n])*3600/G}),v=y.map((_,i)=>loop||i?(y[i]-y[(i-1+n)%n])*60:0)
  const up=feet.map(f=>!f[0]&&!f[1]),fly=g.filter((_,i)=>up[i]&&up[(i+1)%n]&&up[(i-1+n)%n]),land=[]
  for(let i=1;i<n;i++)if(up[i-1]&&!up[i]){let low=i;while(low<n-1&&y[low+1]<y[low])low++;const w=g.slice(Math.max(0,i-1),low+4);land.push({at:i,fall:-Math.min(...v.slice(Math.max(0,i-2),i+2)),time:(low-i)/60,peak:Math.max(...w)})}
  return {peak:Math.max(...g),least:Math.min(...g),air:up.filter(Boolean).length/60,falls:fly.length?fly.reduce((a,b)=>a+b)/fly.length:NaN,land}
}

/// Comes down at `speed`, stops dead within `stop` seconds: size, beat and dying away of what follows.
export function ring(b,spots,{speed=.5,stop=.03,work=0}={}){
  const S=b.solver,dt=1/120,still=b.still,pose=y=>b.bones({hips:[still.hips[0],still.hips[1]+y,still.hips[2]],turns:still.turns}),track=Object.fromEntries(Object.keys(spots).map(k=>[k,[]]))
  const floor=S.get('floor')
  S.settle();b.effort.reset();S.set({floor:-1000});let y=.5;for(let i=0;i<60;i++){pose(y);b.step(1/60,work)}
  const v=t=>t<.6?speed*(t/.6)**2*(3-2*t/.6):t<1.2?speed:t<1.2+stop?speed*(1-(t-1.2)/stop):0
  for(let t=0;t<3.4;t+=dt){y-=v(t)*dt;pose(y);b.step(dt,work);if(t>=1.2)for(const k in spots){const i=spots[k];track[k].push([0,1,2].map(d=>1000*(S.point[4*i+d]-S.goal[4*i+d])))}}
  S.set({floor})
  const out={}
  for(const k in track){
    const a=track[k],base=a.at(-1),up=a.map(p=>p[1]-base[1]),size=a.map(p=>Math.hypot(...p.map((q,d)=>q-base[d]))),peak=Math.max(...size)
    // turning points of the up and down movement: every second one is a whole swing
    const turns=[];for(let i=1;i<up.length-1;i++)if((up[i]-up[i-1])*(up[i+1]-up[i])<0&&Math.abs(up[i])>.02*peak)turns.push(i+.5*(up[i-1]-up[i+1])/(up[i-1]-2*up[i]+up[i+1])) // between two pictures
    let last=0;size.forEach((s,i)=>{if(s>.1*peak)last=i})
    const beat=turns.length>1?1/((turns.at(Math.min(4,turns.length-1))-turns[0])/Math.min(4,turns.length-1)*2*dt):NaN
    out[k]={peak,down:-Math.min(...up),rise:Math.max(...up),beat,dies:last*dt,swings:last*dt*beat}
  }
  return out
}

/// How fast a breast follows is what the eye takes for weight. Bare, those of 300 cm³ and more beat 2 to 4 times a second, and one of 312 cm³ was measured at 5 (sources in rig.py and PLAN.md).
/// `sure`: whether they are large enough for anybody to have measured such; `right`: whether they do.
export function beats(b,chest){
  const [L=0,R=0]=b.head.breast??[],all=Object.entries(ring(b,chest)).map(([k,e])=>({...e,size:k.endsWith('L')?L:R}))
  return {all,sure:all.every(e=>e.size>=300),right:all.every(e=>e.beat>2&&e.beat<4)}
}

const f=(v,k=0,w=6)=>(Number.isFinite(v)?v.toFixed(k):'-').padStart(w)
if(import.meta.main){
  const args=process.argv.slice(2),flags=args.filter(a=>a.startsWith('--')),[actor,...names]=args.filter(a=>!a.startsWith('--'))
  const {id,lab}=reviewActor(actor)
  const b=await open(id,lab),spots=parts(b),list=clips(id,b.head,lab),{solver:S}=b,worn=flags.find(f=>f.startsWith('--wear='))?.slice(7)
  const how=worn?await wear(id,b,worn,lab):''
  if(flags.includes('--spots')){console.log(JSON.stringify(Object.fromEntries(Object.entries(spots).map(([k,i])=>[k,[i,S.hang[4*i+2],S.hang[4*i+3]]]))));process.exit()}
  const wanted=names.length?names:['Hop','Jog','Run','Walk']
  console.log(`${id}${worn?` in ${worn}, ${how}`:', nothing held'}: swing against the bone, from end to end, in mm (sideways, up and down, fore and aft)`)
  const plays=wanted.map(n=>[n,list.find(c=>c.name===n)]).filter(([,c])=>c),done=plays.map(([n,c])=>[n,swing(b,c,spots)])
  console.log(''.padEnd(15)+done.map(([n])=>n.padStart(18)).join('')+'    at 1 g sags, thick')
  for(const k in spots){const i=spots[k],q=8*i,F=S.flesh;console.log(k.padEnd(15)+done.map(([,r])=>[0,1,2].map(d=>f(range(r.track[k].map(p=>p[d])))).join('')).join('')+f(1000*G*F[q]/F[q+1]*(F[q+2]+F[q+3]),1,12)+f(1000*F[q+4],0,6)+`   (${[0,1,2].map(d=>(1000*S.rest[4*i+d]).toFixed(0)).join(' ')})`)}
  console.log('all points'.padEnd(15)+done.map(([,r])=>`${f(r.typical,0,6)}${f(r.high,0,6)}${f(r.most,0,6)}`).join('')+'    typical, 1 in 100, most')
  if(flags.includes('--blow')){
    console.log('\nWhat the bones do, up and down, in g; in the air it has to be -1')
    for(const [n,r] of done)for(const [what,y] of [['hips',r.hips],['chest',r.chest],['whole body',r.mass]]){const q=blows(y,r.feet,r.loop);console.log(`  ${n.padEnd(6)}${what.padEnd(11)} most ${f(q.peak,2)}  least ${f(q.least,2)}  in the air ${q.air.toFixed(2)} s at ${f(q.falls,2)} g | landings: ${q.land.map(l=>`${l.fall.toFixed(2)} m/s stopped in ${(1000*l.time).toFixed(0)} ms, ${l.peak.toFixed(2)} g`).join('; ')||'none'}`)}
  }
  if(flags.includes('--ring')){
    console.log('\nAfter coming down at 0.5 m/s and stopping within 0.03 s: down and up from rest in mm, beats a second, swings until a tenth is left')
    const r=ring(b,spots);for(const k in r){const q=r[k];console.log(`  ${k.padEnd(15)}${f(q.down,1,7)}${f(q.rise,1,7)}${f(q.beat,1,7)} Hz${f(q.swings,1,7)}  in ${f(q.dies,2,5)} s`)}
  }
}
