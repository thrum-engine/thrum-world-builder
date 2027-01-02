// Plays every movement, and every clip from film that the body has, through the flesh without a browser and checks what was promised. Works on any body that has been built.
//   node web/lab/softbody/check.mjs ciara henrik

import {existsSync,readFileSync} from 'node:fs'
import {Effort} from './effort.js'
import {film} from './film.js'
import {insideOut,measure} from './measure.js'
import {MOVES,Mover,quat} from './moves.js'
import {board,dressed,parts as members} from './play.js'
import {LANDINGS,beats,kept,parts,range,seen,swing,wear} from './swing.mjs'
import {Bones,ENDS,Solver,forBones,unpack} from './solver.js'

const here=f=>new URL(f,import.meta.url)
const bytes=u=>{const b=readFileSync(u);return b.buffer.slice(b.byteOffset,b.byteOffset+b.length)}
const wasm=bytes(process.env.FLESH??here('./flesh.wasm')),DT=1/60
let failed=0
const say=(ok,text)=>{if(!ok)failed++;console.log(`  ${ok?'pass':'FAIL'}  ${text}`)}
const turn=([x,y,z,w],v)=>{const a=2*(y*v[2]-z*v[1]),b=2*(z*v[0]-x*v[2]),c=2*(x*v[1]-y*v[0]);return [v[0]+w*a+y*c-z*b,v[1]+w*b+z*a-x*c,v[2]+w*c+x*b-y*a]}

export async function open(id,lab=here('../../public/lab/')){
  const data=f=>process.env.FLESH_DATA?`${process.env.FLESH_DATA}/${f}`:new URL('softbody/'+f,lab)
  const json=f=>JSON.parse(readFileSync(data(f)))
  // The generated atlas belongs to a build. Importing the checks must
  // also work in a clean checkout before any actors have been built.
  const shared=json('body.json')
  const head=json(`${id}/flesh.json`),tables=unpack(head,bytes(data(`${id}/flesh.bin`))),links=unpack(shared,bytes(data('body.bin')))
  tables.parent=Int32Array.from(head.parent)
  if(process.env.FLESH_TRY){const raw=f=>new Float32Array(bytes(process.env.FLESH_TRY+'/'+f+'.f32'));tables.flesh=raw('flesh');tables.hang=raw('hang')}
  const solver=await Solver.make(wasm,tables,links);solver.part.set(members(head,solver));solver.ready() // as on the page: arms press on ribs, thighs on each other
  const effort=new Effort(head),muscle=(head.shapes??[]).filter(s=>s.muscle!=null)
  const mover=new Mover({names:head.names,parent:head.parent,pivot:head.given,hinge:head.hinge,front:head.front}),floor=0
  let plant,rests=null,clip={turns:[],now:[]}
  /// The clip's skeleton in this pose, as the stage would hand it over.
  const bones=({hips,turns,plant:p,seat})=>{
    plant=p
    if(seat!==rests){rests=seat;solver.bench.fill(0);if(seat)solver.bench.set(board(seat))}
    const {given,pivot,parent,names}=head,now=[]
    clip={turns,now}
    names.forEach((_,j)=>{const p=parent[j];now[j]=p<0?hips:turn(turns[p],given[j].map((v,d)=>v-given[p][d])).map((v,d)=>v+now[p][d])})
    turns.forEach((q,j)=>solver.turn.set(q,4*j))
    const put=(j,out,o)=>turn(turns[j],pivot[j].map((v,d)=>v-given[j][d])).forEach((v,d)=>out[o+d]=v+now[j][d])
    put(0,solver.root,0)
    ENDS.forEach((n,i)=>{const j=names.indexOf(n);put(j,solver.feet,4*i);solver.feet[4*i+3]=j})
  }
  const step=(dt=DT,work=1)=>{
    effort.step(solver.place,solver.turn,dt,floor,plant,solver.borne)
    for(let i=0;i<solver.work.length;i++)solver.work[i]=effort.work[i]*work
    for(const s of muscle)solver.amount[s.at]=effort.swell(s.muscle)*work
    solver.pose();solver.live(dt);solver.finish()
  }
  const still={hips:head.given[0],turns:head.names.map(()=>[0,0,0,1])}
  /// Where bone j of the clip carries something that lies at x on the resting body.
  const carried=(j,x)=>turn(clip.turns[j],x.map((v,d)=>v-head.given[j][d])).map((v,d)=>v+clip.now[j][d])
  return {id,head,tables,links,solver,effort,mover,bones,step,still,carried}
}
/// Skin of hands and feet that hangs on one bone alone: [point, bone]. There is hardly anything in there that could lag.
function firm({solver:S,head}){
  const out=[]
  for(let i=0;i<S.count;i++){const k=S.bind_start[i],j=S.bind_joint[k];if(S.bind_start[i+1]-k===1&&/(Hand|Foot)$/.test(head.names[j]))out.push([i,j])}
  return out
}
/// The skin under each nail of the character's file, and the bone its nail hangs on.
function nailed(id,{solver:S,head}){
  const file=here(`../../public/actors/${id}/character.glb`)
  if(!existsSync(file))return []
  const b=readFileSync(file),l=b.readUInt32LE(12),g=JSON.parse(b.subarray(20,20+l)),node=g.nodes.find(n=>n.mesh!=null&&g.meshes[n.mesh].name==='Nails')
  if(!node)return []
  const column=(i,k)=>{const a=g.accessors[i],v=g.bufferViews[a.bufferView],[size,get]={5121:[1,'readUInt8'],5123:[2,'readUInt16LE'],5126:[4,'readFloatLE']}[a.componentType],wide={VEC3:3,VEC4:4}[a.type];return b[get](28+l+(v.byteOffset??0)+(a.byteOffset??0)+Math.floor(k/wide)*(v.byteStride??size*wide)+k%wide*size)}
  const p=g.meshes[node.mesh].primitives[0].attributes,joints=g.skins[node.skin].joints.map(j=>head.names.indexOf(g.nodes[j].name)),X=S.rest,out=new Map()
  for(let v=0;v<g.accessors[p.POSITION].count;v+=11){
    const x=[0,1,2].map(d=>column(p.POSITION,3*v+d)),w=[0,1,2,3].map(d=>column(p.WEIGHTS_0,4*v+d)),j=joints[column(p.JOINTS_0,4*v+w.indexOf(Math.max(...w)))]
    let best=1,near=0;for(let i=0;i<S.count;i++){const f=Math.hypot(X[4*i]-x[0],X[4*i+1]-x[1],X[4*i+2]-x[2]);if(f<best){best=f;near=i}}
    out.set(near,j)
  }
  return [...out]
}
const median=a=>a.sort((x,y)=>x-y)[a.length>>1],apart=(a,b)=>{let m=0;for(let i=0;i<a.length;i+=4)m=Math.max(m,Math.hypot(a[i]-b[i],a[i+1]-b[i+1],a[i+2]-b[i+2]));return 1000*m}

/// Every clip the motion study has made for this body.
function filmed(id,head){
  const file=f=>here(`../../public/lab/motion/${id}/${f}`),list=file('clips.json')
  return existsSync(list)?JSON.parse(readFileSync(list)).map(row=>film(row,bytes(file(row.file)),head)):[]
}
/// The steepest step in how far neighbours lag, as a share of the distance between them. Where soft flesh meets skin that stays with its bone, a landing would tear one.
/// That distance is the one their bones give them now, or the one at rest where that is more: a hollow that lies crumpled under a hanging arm unfolds when it goes up.
function steepest({solver:S,links}){
  let worst=0;const {point:P,goal:G,rest:R}=S,q=links.quad
  for(let i=0;i<q.length;i++){const a=4*q[i],c=4*q[i%4===3?i-3:i+1];let d=0,l=0,g=0;for(let k=0;k<3;k++){d+=(P[a+k]-G[a+k]-P[c+k]+G[c+k])**2;l+=(R[a+k]-R[c+k])**2;g+=(G[a+k]-G[c+k])**2}if(l>4e-6)worst=Math.max(worst,d/Math.max(l,g))}
  return Math.sqrt(worst)
}
/// How somebody sits: the share of their weight that the seat bears once they sit still, how far skin sinks into its board on the way there and back, in mm, but for the rounded rim, and how many mm
/// higher the clip has to hold the hips for the board to bear what it should.
const SITS=.78
export function sits(b,films){
  const {solver:S,head}=b,borne=[],bears=()=>{let up=0;for(let k=1;k<S.borne.length;k+=8)up+=S.borne[k];return up/(9.81*head.size.kg)};let sunk=0,where=''
  for(const c of films.filter(c=>c.seat)){
    const {x,high,front,wide,deep}=c.seat,w=Math.min(wide,.44)/2-.012,back=front-Math.min(deep,.35)+.012,P=S.point
    S.settle();b.effort.reset()
    for(let i=-30;i<c.frames;i++){
      b.bones(c.at(Math.max(0,i)));b.step();if(i<0)continue
      for(let k=0;k<4*S.count;k+=4){const in_=1000*(high-P[k+1]);if(in_>sunk&&in_<50&&Math.abs(P[k]-x)<w&&P[k+2]<front-.012&&P[k+2]>back){sunk=in_;where=c.name}}
      if(c.loop)borne.push(bears())
    }
  }
  if(!borne.length)return null
  // A millimetre is a tenth of the weight and more, so nobody finds the height by eye.
  const c=films.find(c=>c.seat&&c.loop),p=c.at(c.frames>>1),[x,y,z]=p.hips;let low=-.04,up=.04
  for(let i=0;i<8;i++){const m=(low+up)/2;S.settle();b.effort.reset();for(let k=0;k<40;k++){b.bones({...p,hips:[x,y+m,z]});b.step()}if(bears()>SITS)low=m;else up=m}
  return {share:borne.reduce((a,v)=>a+v,0)/borne.length,sunk,where,higher:500*(low+up)}
}
/// A leg that goes straight and five degrees beyond, as filmed ones do, in even steps of a quarter degree. How unevenly the knee moves, in mm.
function snap({solver:S,head,bones,still}){
  let worst=0
  for(const side of ['Left','Right']){
    const at=n=>head.names.indexOf(side+n),h=head.hinge[side+'Leg'],path=[]
    for(let k=-20;k<=80;k++){
      const f=k*Math.PI/720,turns=still.turns.slice(),shin=quat.about(h,.6*f);turns[at('UpLeg')]=quat.about(h,-.4*f);turns[at('Leg')]=turns[at('Foot')]=turns[at('ToeBase')]=shin
      bones({hips:still.hips,turns});S.pose();path.push([0,1,2].map(d=>S.place[4*at('Leg')+d]))
    }
    for(let i=2;i<path.length;i++)worst=Math.max(worst,Math.hypot(...path[i].map((v,d)=>v-2*path[i-1][d]+path[i-2][d])))
  }
  return 1000*worst
}
async function check(id){
  const b=await open(id);dressed(b.head,b.solver) // in plain underwear, as she is at the least
  const {solver:S,head,mover}=b,kind=Object.fromEntries(head.muscles.map((m,i)=>[m,i])),both=(w,k)=>Math.max(w[kind[k]],w[kind[k]+head.muscles.length])
  console.log(`${id}: ${head.size.tall.toFixed(2)} m, ${head.size.kg.toFixed(0)} kg, ${(100*head.size.fat).toFixed(0)}% fat, ${head.shapes?.length??0} shapes`)
  b.bones(b.still);for(let i=0;i<60;i++)b.step(DT,0)
  const still=apart(S.point,S.rest),quiet=measure(b),page=await Bones.make(wasm,forBones(S),S.amount.length)
  let half=0
  S.settle();b.effort.reset();for(let i=0;i<150;i++)b.step()
  const alive=apart(S.point,S.rest)
  say(still<.01&&alive<.1,`standing still leaves the sculpt alone: largest change ${still.toExponential(1)} mm, ${alive.toFixed(3)} with the muscles at work, stretch ${quiet.least.toFixed(4)} to ${quiet.most.toFixed(4)}`)
  // Movements
  const [hands,feet]=['Hand','Foot'].map(k=>firm(b).filter(([,j])=>head.names[j].endsWith(k))),nails=nailed(id,b),off=(P,list)=>{let m=0;for(const [i,j] of list){const x=b.carried(j,[S.rest[4*i],S.rest[4*i+1],S.rest[4*i+2]]);m=Math.max(m,Math.hypot(x[0]-P[4*i],x[1]-P[4*i+1],x[2]-P[4*i+2]))}return 1000*m},still_=()=>({hands:0,feet:0,nails:0}),seat=still_(),far=still_()
  const used={},ms=[],none=()=>({low:9,high:0,least:9,most:0,up:0,down:0,folded:0,lag:0,inner:0,steep:0}),worst=none(),where={},ends=none() // `Range` takes every joint to its end, further than people go when they move
  let finite=true
  const films=filmed(id,head),own=Object.entries(MOVES).map(([name,m])=>({name,frames:m.seconds*60,at:i=>mover.solve(m.pose(mover,i/60))}))
  for(const {name,frames,at} of [...own,...films]){
    const peak={},one=none(),all=name==='Range'?ends:worst
    S.settle();b.effort.reset()
    for(let i=-30;i<frames;i++){
      b.bones(at(Math.max(0,i)));const t=performance.now();b.step();ms.push(performance.now()-t)
      if(i<0)continue
      one.steep=Math.max(one.steep,steepest(b))
      if(i%3)continue
      const n=measure(b)
      for(const [k,list] of Object.entries({hands,feet,nails})){const o=all===ends?far:seat;o[k]=Math.max(o[k],off(S.point,list))}
      if(i%30===0){S.tell();for(const k of ['turn','root','feet','moves','dents'])page[k].set(S[k]);page.pose();page.lay(DT);half=Math.max(half,apart(page.point,S.point));one.inner=Math.max(one.inner,insideOut(S.point,b.links.quad).area)}
      finite&&=Number.isFinite(n.volume)&&Number.isFinite(n.most)
      one.low=Math.min(one.low,n.low);one.high=Math.max(one.high,n.high);one.least=Math.min(one.least,n.least);one.most=Math.max(one.most,n.most);one.up=Math.max(one.up,n.volume);one.down=Math.min(one.down,n.volume);one.folded=Math.max(one.folded,n.inverted-quiet.inverted);one.lag=Math.max(one.lag,n.lag)
      for(const k of head.muscles)peak[k]=Math.max(peak[k]??0,both(b.effort.work,k))
    }
    used[name]??=peak // the test's own Stand and Hop, before the clips of those names
    if(all===worst)for(const k of ['down','up','steep'])if(k==='down'?one.down<worst.down:one[k]>worst[k])where[k]=name
    for(const k of Object.keys(all))all[k]=['low','least','down'].includes(k)?Math.min(all[k],one[k]):Math.max(all[k],one[k])
    console.log(`        ${name.padEnd(6)} volume ${one.down.toFixed(2)} to ${one.up>0?'+':''}${one.up.toFixed(2)}%, stretch ${one.low.toFixed(2)} to ${one.high.toFixed(2)} (all but 1 in 100), folded ${one.folded} of ${quiet.pieces}, inner side seen ${one.inner} mm², lag ${one.lag.toFixed(0)} mm, steepest ${one.steep.toFixed(2)}, hardest ${Object.entries(peak).sort((a,b)=>b[1]-a[1]).slice(0,3).map(([k,v])=>`${k} ${v.toFixed(2)}`).join(', ')}`)
  }
  say(finite,'every number stays finite')
  say(half<.01,`the page's half puts the skin where the solver has it: ${half.toExponential(1)} mm apart at most`)
  say(seat.hands<2.5&&seat.feet<7,`hands and feet stay on the bones of the clip: skin of a hand ${seat.hands.toFixed(1)}, of a foot ${seat.feet.toFixed(1)} mm away at most, beside bent wrists and ankles`)
  if(nails.length)say(seat.nails<.5,`nails stay on their fingers and toes: ${seat.nails.toFixed(2)} mm at most between ${nails.length} points of skin and the bone their nail hangs on`)
  say(worst.up<3&&worst.down>-3,`volume stays within 3%: ${worst.down.toFixed(2)} (${where.down}) to +${worst.up.toFixed(2)}% (${where.up})`)
  say(worst.low>.5&&worst.high<1.65,`skin stretch stays between 0.5 and 1.65 for 98 in 100: ${worst.low.toFixed(2)} to ${worst.high.toFixed(2)}`)
  // Skin at the bottom of a closed crease does lie folded over. What must never happen is that somebody sees its inner side.
  worst.inner=Math.max(worst.inner,ends.inner)
  say(worst.inner<100,`no skin shows its inner side: ${worst.inner} mm² at most, from any of twelve directions`)
  if(ends.high)say(ends.up<5&&ends.down>-5&&ends.low>.5&&ends.high<1.8,`with every joint at its end: volume within 5%, ${ends.down.toFixed(2)} to +${ends.up.toFixed(2)}%, stretch within 0.5 and 1.8, ${ends.low.toFixed(2)} to ${ends.high.toFixed(2)}; skin of a hand ${far.hands.toFixed(1)}, of a foot ${far.feet.toFixed(1)} mm from its bone`)
  say(worst.steep<.8,`no movement tears soft flesh from what holds still beside it: neighbours part by ${worst.steep.toFixed(2)} of their distance at most, in ${where.steep} (breasts in running: below 0.6 for most women, 0.93 for some, doi 10.1136/bmjsem-2020-000770)`)
  const seat_=sits(b,films)
  if(seat_){
    const {share,sunk,where,higher}=seat_
    say(share>.6&&share<.96,`sits with her weight on the stool: it bears ${share.toFixed(2)} of it (${SITS} +- 0.06, Moes 2007); right with the hips ${Math.abs(higher).toFixed(1)} mm ${higher>0?'higher':'lower'}`)
    say(sunk<8,`and lies on the board, not in it: skin sinks in by ${sunk.toFixed(1)} mm at most, in ${where}`)
  }
  const knee=snap(b)
  say(knee<.5,`a leg that goes through straight takes its knee along evenly: ${knee.toFixed(3)} mm from an even step at most`)
  // Muscles answer the movement that needs them
  const stands=used.Stand
  for(const [move,k,least] of [['Leg','Quadriceps',.2],['Leg','Gluteus',.12],['Arm','Biceps',.05],['Arm','Deltoid',.12],['Hop','Calf',.4],['Hop','Quadriceps',.3]])say(used[move][k]>least&&used[move][k]>1.5*stands[k],`${k} work in ${move}: ${used[move][k].toFixed(2)} of full effort, ${stands[k].toFixed(2)} standing`)
  // Electrodes on ten walkers read 42% of full effort at the calf, 27 at the shin and 5 to 15 at thigh, seat and hip (pubmed 3810082). Mine go by the turning force at each joint and come out higher.
  const walk=films.find(f=>f.name==='Walk')
  if(walk){
    const text=['Quadriceps','Hamstrings','Gluteus','Shin'].map(k=>`${k} ${used.Walk[k].toFixed(2)}`).join(', ')
    if(walk.kick<.8)say(['Quadriceps','Hamstrings','Gluteus','Shin'].every(k=>used.Walk[k]<.6),`a walk is easy: ${text} of full effort at most`)
    else console.log(`  left out: whether a walk is easy, because this clip kicks the hips with ${walk.kick} g (${text})`)
  }
  // Weight that can be seen. Once the flesh stood still and nothing here had noticed: the clips had lost their landings, and flesh was as firm in a
  // swing as under a hand. So both are measured, in the clothes that hold most, and the line that fails says which of them it is.
  const spots=parts(b),chest=Object.fromEntries(Object.entries(spots).filter(([k,i])=>k.startsWith('chest')&&S.hang[4*i+3]>.3)),jog=films.find(c=>c.name==='Jog')
  const travel=()=>Object.values(swing(b,jog,chest).track).reduce((s,t)=>s+range(t.map(p=>p[1])),0)/Object.keys(chest).length
  if(Object.keys(chest).length){
    S.held.fill(0)
    const {all,sure,right}=beats(b,chest),text=`${all.map(e=>`${e.beat.toFixed(2)} times a second at ${e.size.toFixed(0)} cm³`).join(' and ')}, ${all.map(e=>e.swings.toFixed(1)).join(' and ')} swings until a tenth is left`
    if(sure)say(right,`a breast follows with weight, 2 to 4 times a second: ${text}`)
    else console.log(`        a chest this small has not been measured by anybody: it beats ${text}`)
    if(jog){const [less,more]=kept(b,jog);say(less>-.12&&more<.12,`and keeps what it holds while it swings: ${(100*less).toFixed(0)} to +${(100*more).toFixed(0)} in 100 in Jog, with nothing on`)}
    dressed(head,S)
  }
  let bare=0;if(jog&&Object.keys(chest).length){S.held.fill(0);bare=travel()}
  const how=await wear(id,b,'sport')
  if(bare){const share=travel()/bare;say(share>.35&&share<.75,`a sports set takes from a chest what such tops take, 25 to 65 in 100: ${(100-100*share).toFixed(0)} of the ${bare.toFixed(0)} mm it goes in Jog with nothing on, ${how}`)}
  for(const c of films.filter(c=>LANDINGS.test(c.name))){
    const {blow,lands,parts:all,still,far}=seen(b,c,spots)
    say(lands,`${c.name} lands: it stops the hips with ${blow.toFixed(1)} g`)
    say(!still.length&&!far.length,`${c.name} shows in the flesh, up and down by a sixth of its depth at least and never by all of it: ${all.map(p=>`${p.name} ${p.far.toFixed(0)} of ${p.deep.toFixed(0)}`).join(', ')} mm in a sports set, ${how}`)
  }
  dressed(head,S)
  // Hands: one kilopascal over five centimetres, as a clinician would lean on it
  const give={}
  b.bones(b.still);for(const [spot,i] of Object.entries(head.spots??{})){
    S.settle();S.load.fill(0);for(let k=0;k<30;k++)b.step(DT,0)
    const p=[0,1,2].map(d=>S.rest[4*i+d]),n=[0,1,2].map(d=>S.normal[4*i+d])
    for(let j=0;j<S.count;j++){const far=Math.hypot(S.rest[4*j]-p[0],S.rest[4*j+1]-p[1],S.rest[4*j+2]-p[2]);if(far<.025)for(let d=0;d<3;d++)S.load[4*j+d]=-1000*n[d]}
    for(let k=0;k<60;k++)b.step(DT,0)
    give[spot]=1000*-[0,1,2].reduce((s,d)=>s+(S.point[4*i+d]-p[d])*n[d],0)
    S.load.fill(0);for(let k=0;k<90;k++)b.step(DT,0)
    give.back=Math.max(give.back??0,apart(S.point,S.rest))
  }
  if(give.belly!=null){say(give.belly>5*give.shin,`soft where it should be: 1 kPa sinks ${Object.entries(give).filter(([k])=>k!=='back').map(([k,v])=>`${k} ${v.toFixed(1)}`).join(', ')} mm`);say(give.back<.05,`and it comes back: ${give.back.toFixed(3)} mm left after a second and a half`)}
  // Clocks and skeletons that misbehave: two pictures of one moment, time running backwards, no number at all, a broken bone for one frame
  const moving=k=>b.bones(mover.solve(MOVES.Hop.pose(mover,.9+k/60)))
  S.settle();b.effort.reset();for(let k=0;k<20;k++){moving(k);b.step()}
  const lag=measure(b).lag
  let odd=0
  for(const dt of [0,-1,NaN,0]){b.step(dt);odd=Math.max(odd,Math.abs(measure(b).lag-lag))}
  moving(24);b.step(0);odd=Math.max(odd,Math.abs(measure(b).lag-lag))
  say(odd<.5,`a frame with no time in it changes nothing: the lag of ${lag.toFixed(1)} mm stays within ${odd.toFixed(3)} mm`)
  S.turn[8]=NaN;S.load[40]=NaN;b.step();S.load[40]=0
  for(let k=0;k<120;k++){b.bones(b.still);b.step(DT,0)}
  say(apart(S.point,S.rest)<.05&&b.effort.work.every(Number.isFinite),`one frame of a broken skeleton is forgotten: ${apart(S.point,S.rest).toFixed(4)} mm from rest two seconds later`)
  console.log(`        a step takes ${median(ms).toFixed(2)} ms here, one thread (budget 3.5 on a quiet machine)`)
}
if(process.argv[1]&&import.meta.url.endsWith(process.argv[1].split('/').pop())){
  for(const id of process.argv.slice(2).length?process.argv.slice(2):['ciara','henrik'])await check(id)
  console.log(failed?`${failed} failed`:'all passed')
  process.exitCode=failed?1:0
}
