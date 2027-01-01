// Wears an outfit through long movements and says whether it stays on and stays whole, for thrum_pipeline/sculpt/joint/clothing/trial.py:
//   node trial.mjs <outfit.json> job.json job.bin [cloth.wasm]
// job.bin: joint matrices, 60 poses a second. job.moves: {name, from, count, seconds, flesh}. Each begins with a second of standing and ends with two.
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {Dresser,Outfit} from './outfit.js'
import {ruler,openingsOf} from './measure.js'
import {openFlesh} from './soft.mjs'
import {loosen} from './solver.js'

const [headFile,jobFile,poseFile,wasmFile]=process.argv.slice(2),head=JSON.parse(readFileSync(headFile)),job=JSON.parse(readFileSync(jobFile)),raw=readFileSync(poseFile)
const poses=new Float32Array(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength)),W=16*head.joints,wasm=readFileSync(wasmFile??fileURLToPath(new URL('./cloth.wasm',import.meta.url))),file=readFileSync(headFile.replace(/json$/,'bin'))
const pace=head.steps??(/light\.json$/.test(headFile)?6:14) // as many small steps a frame as the page gives it
const still=job.moves.find(m=>m.name==='stand'),row=k=>poses.subarray(W*k,W*k+W)
const mix=(a,b,u)=>{const J=new Float32Array(W);for(let i=0;i<W;i++)J[i]=a[i]*(1-u)+b[i]*u;return J}

for(const m of job.moves){
  const o=await Outfit.open(wasm,head,await loosen(head,file)),s=o.solver,A=o.arrays,flesh=m.flesh?await openFlesh(job.flesh):null,at=A.skinPoint
  // A third of a second to go over into the movement, then round and round, and a third to come out of it.
  const N=60+Math.round(60*m.seconds)
  // The page puts the clothes on in the resting pose, arms away from the body, and fades into standing. So does the first of these.
  const rest=m===still?Float32Array.from({length:W},(_,i)=>+(i%16%5===0)):null
  const pose=f=>{const a=row(still.from+f%still.count);if(rest&&f<21)return mix(rest,a,f/21);if(f<60||f>=N+20)return a;const b=row(m.from+(f-60)%m.count);return f<80?mix(a,b,(f-59)/21):f>=N?mix(b,a,(f-N+1)/21):b}
  const moved=flesh?new Float32Array(4*o.ns):null,feel=()=>{for(let i=0;i<o.ns;i++){const k=4*at[i];for(let d=0;d<3;d++)moved[4*i+d]=flesh.point[k+d];moved[4*i+3]=1}}
  if(flesh){s.skinSoft.fill(0);flesh.step(pose(0),1/60,null);feel();s.skinMoved.set(moved)}
  o.start(pose(0))
  const page=await Dresser.open(wasm,head,A) // the other half: the same cloth as the page draws it, on the arms where the skeleton has them
  const rule=ruler(head,A),top=head.garments.at(-1),hem=[],sewn=new Set();for(let r=0;r<(A.pin?.length??0);r+=8)sewn.add(A.pin[r]) // the top of a skirt is no hem
  for(let i=top.points[0];i<top.points[1];i++)if(A.clothDeep[i]<1e-6&&!sewn.has(i)&&A.ownAt[4*i+1]<head.measures.waist_y&&Math.abs(A.ownAt[4*i])<.3)hem.push(i)
  // How high the hem is over the skin of the hips, which goes with the pelvis alone.
  const hips=[],pelvis=o.hips/16
  for(let i=0;i<o.ns;i++)for(let k=4*i;k<4*i+4;k++)if(A.skinBone[k]===pelvis&&A.skinWeight[k]>.8)hips.push(i)
  const height=()=>hem.reduce((a,i)=>a+s.at[4*i+1],0)/hem.length-hips.reduce((a,i)=>a+s.skinAt[4*i+1],0)/hips.length
  // How much further than in standing the front of the uppermost garment stands off the skin: a twentieth of it by more than this. Air that gets under a shirt
  // keeps it there, a hem that swings is back within a fifth of a second. So `bulge` is what lasts, the worst mean of six tenths, and `flick` the worst moment.
  const loose=[],off=new Float32Array(o.n),stood=new Float32Array(o.n)
  {const snug=new Set();for(let r=0;r<A.taut.length;r+=16)for(let k=0;k<3;k++)snug.add(A.taut[r+k]);const g=head.garments.at(-1).points;for(let i=g[0];i<g[1];i++)if(!snug.has(i)&&s.ownFaces[4*i+2]>.6)loose.push(i)}
  const away=out=>{const t=s.touch,X=s.at,S=s.skinAt;out.fill(9);for(let r=0;r<t.length;r+=4){const i=t[r],k=t[r+1];out[i]=Math.min(out[i],Math.hypot(X[4*i]-S[4*k],X[4*i+1]-S[4*k+1],X[4*i+2]-S[4*k+2]))}}
  let bulge=0,flick=0;const stands=[]
  // An opening an arm or a leg has come out of, for how long and where first. `drawn`: on the page's side of the solver, with the arms where the skeleton has them.
  const opens=openingsOf(head,A),off_=new Map(),slips=(kind,names,f)=>{for(const n of names){const k=`${n} (${kind})`,r=off_.get(k)??{from:+(f/60).toFixed(2),frames:0};r.frames++;off_.set(k,r)}}
  let begun=null,low=9,high=-9,end=0,longest=[0],most=0,late=0,fast=0,ms=0,turned=[],drawn=0,torn=0,shown=null
  // Films that repeat have the floor go by at one speed. Those that set off or stop say it for each frame, and everything loose is left behind a little.
  const floor=f=>{
    if(!m.floor)return {meet:m.meet&&f>=60&&f<N?[0,-m.meet]:null}
    const at=k=>m.floor[Math.max(0,Math.min(m.floor.length-1,k-60))],a=at(f),b=at(f-1)
    return {meet:a,push:[0,1].map(i=>Math.max(-6,Math.min(6,60*(a[i]-b[i]))))}
  }
  for(let f=0;f<N+140;f++){
    const J=pose(f)
    if(flesh){flesh.step(J,1/60,s.skinLoad,at);feel()}
    const t0=performance.now()
    o.step(1/60,J,{moved,most:pace,seat:f>=60&&f<N?m.seat:null,...floor(f)})
    ms+=performance.now()-t0
    const x=s.at,h=height()
    if(f===59){begun=h;away(stood)}
    if(f>=100&&f<N&&f%4===0){away(off);const d=loose.map(i=>off[i]-stood[i]).sort((a,b)=>a-b);stands.push(d[Math.floor(.95*d.length)]);flick=Math.max(flick,stands.at(-1));if(stands.length>=9)bulge=Math.max(bulge,stands.slice(-9).reduce((a,v)=>a+v,0)/9)}
    if(f>=59){low=Math.min(low,h);high=Math.max(high,h);end=h}
    const now=rule.look(x)
    if(!(now.longest<=longest[0]))longest=[now.longest,f/60,now.at,[...x.subarray(4*now.at,4*now.at+3)].map(v=>Math.round(1000*v))]
    if(now.over){late=f/60;most=Math.max(most,now.over)}
    turned=now.turned
    page.solver.ownAt.set(s.ownAt);page.dress(pose(f+2)) // the page is a frame ahead of the solver, or two
    if(f%3===0){slips('met',opens.round(x,s.joints),f);slips('drawn',opens.round(page.solver.at,pose(f+2)),f)}
    const seen=rule.look(page.solver.at)
    if(seen.longest>drawn){drawn=seen.longest;shown=[+(f/60).toFixed(2),...[...A.ownAt.subarray(4*seen.at,4*seen.at+3)].map(v=>Math.round(1000*v))]}
    torn=Math.max(torn,seen.over)
    for(let i=0;i<4*o.n;i+=4)fast=Math.max(fast,Math.hypot(s.speed[i],s.speed[i+1],s.speed[i+2]))
  }
  const mm=v=>Math.round(1000*v),garment=i=>head.garments.find(g=>i>=g.points[0]&&i<g.points[1])?.name
  console.log(JSON.stringify({move:m.name,seconds:m.seconds,skirt:sewn.size>0,soft_body:!!flesh,hem_moved_mm:mm(end-begun),hem_most_mm:[mm(low-begun),mm(high-begun)],stands_off_mm:mm(bulge),flicks_mm:mm(flick),meets_air_m_s:m.meet||0,hem_turned_up_mm:mm(turned.reduce((a,h)=>a+h.wide,0)),hem_turned_in:[...new Set(turned.map(h=>h.part))],overlong_threads:most,longest:+longest[0].toFixed(2),longest_at_s:longest[1]&&+longest[1].toFixed(1),longest_in:longest[2]!=null?garment(longest[2]):null,longest_where:longest[3],last_overlong_at_s:+late.toFixed(1),overlong_drawn:torn,longest_drawn:+drawn.toFixed(2),drawn_at:shown,fastest_m_s:+fast.toFixed(1),slipped:Object.fromEntries([...off_].map(([k,r])=>[k,[r.from,+(r.frames/20).toFixed(2)]])),ms:+(ms/(N+140)).toFixed(1)}))
}
