// One movement drawn moment by moment, for one half of a film by thrum_pipeline/sculpt/joint/softbody/film.py. The page's clock is held, so both halves show the same moments.
//   OUT=<folder> node web/lab/softbody/shoot.mjs '{"c":"ciara-v8","clip":"Hop","wear":"sport","live":0,"side":"left","chooses":1,"spots":[2635]}'      and beside it, in a page of its own, the "right" one
// instead: a folder with an earlier state of the flesh and the clothes, for this page only (look.mjs).
// chooses: this page looks for the moments, the others wait for its word. draws: 0 for a page that only notes where the body is, for the others to be measured against.
import {existsSync,readFileSync,renameSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {OUT,open} from './look.mjs'
// views: from where she is seen; slows: from where while it is slowed down; stills: from where at a few moments only, in seconds from the landing; behind: 0 leaves out the run in a lamp from the side.
// before, slow, long: seconds shown before the hardest landing, slowed down, and in all. Every step is drawn while it is slowed down, and one for each sixtieth of a second at normal speed.
const o={c:'ciara-v8',clip:'Hop',wear:'sport',live:0,side:'left',chooses:0,draws:1,spots:[],tall:1.75,light:'Daylight',lamp:[95,25],instead:'',w:720,h:960,step:1/120,before:.55,slow:1.3,long:4,views:['near','whole'],slows:null,stills:[],at:[-.3,-.04,.05,.12,.25],behind:1,only:'motion,skin,eyes,mouth,softbody,clothing,hair,expressions',...JSON.parse(process.argv[2])}
const VIEWS={near:[[3.2,1,.25],[0,.93,.03],20.5],behind:[[2.05,1.05,-2.5],[0,.93,0],20.5],whole:[[3,1.25,3.5],[0,.86,0],24],three:[[2.3,1.2,2.75],[0,1,0],16],front:[[.3,1.15,3.6],[0,1,0],16],chest:[[2.6,.03,.3],[0,-.02,.07],12],bust:[[.25,.03,2.7],[0,-.02,0],12]} // camera, what it looks at, angle; for somebody 1.75 m tall. chest and bust: from the side and from the front, going up and down with her breastbone
/// The same camera, higher and wider where the movement needs it, so that from `bottom` to `top` nothing leaves the picture.
const fit=(name,bottom,top)=>{const [eye,look,fov]=VIEWS[name],far=Math.hypot(...eye.map((v,k)=>v-look[k])),tall=Math.max(2*far*Math.tan(fov*Math.PI/360),top-bottom),mid=(top+bottom)/2;return [[eye[0],eye[1]+mid-look[1],eye[2]],[look[0],mid,look[2]],2*Math.atan(tall/2/far)*180/Math.PI]}
const {side}=o,size=o.tall/1.75,chosen=join(OUT,'moments.json'),CLIP=JSON.stringify(o.clip)
let p
for(let go=1;;go++){ // a card that has just been rented builds its shaders the first time, and a part may give up waiting for them
  p=await open({c:o.c,light:o.light,w:o.w,h:o.h,instead:o.instead,only:o.only,extra:`&clip=Stand&wear=${o.wear}&lens=0&fine=2`}).catch(e=>{if(go>4)throw e;console.log('again:',e.message.slice(0,200));return null})
  const state=p&&await p.state()
  if(p&&!/broken|:off/.test(state)){console.log(state);break}
  if(p){console.log(`try ${go}:`,state,p.errors.slice(0,2).join(' | ').slice(0,400));await p.close()}
  if(go>4)throw new Error('a part of the page stays broken: no pictures')
}
try{
  await p.run(`{const css=document.createElement('style');css.textContent='canvas{transition:none!important;opacity:1!important}#tools,#hint,#who,#corner,#caption,#lost,#panel{display:none!important}';document.head.append(css)
    const s=play.stage,c=s.camera,T=play.T,L=s.light,hips=s.skeleton.bones.find(b=>b.name==='Hips')
    const breathe=()=>new Promise(r=>{const m=new MessageChannel();m.port1.onmessage=()=>{m.port1.close();r()};m.port2.postMessage(0)})
    // Flesh and cloth are worked out beside the page: every step waits until both have answered; a tight set works nothing out and never does. One tick for each step; without its second number, advance ticks in sixtieths.
    window.goOn=async(time,most=1/60)=>{const n=Math.max(1,Math.ceil(time/most-1e-6));for(let i=0;i<n;i++){const f=s.others.softbody?.cost,k=s.others.clothing,had=f?.worker,was=k?.cost?.worker;play.advance(time/n,n/time);if(f)for(let t=performance.now();f.worker===had&&performance.now()-t<400;)await breathe();if(k?.cost&&silent<9){for(let t=performance.now();k.cost.worker===was&&performance.now()-t<200;)await breathe();silent=k.cost.worker===was?silent+1:0}await breathe();await breathe()
      const m=s.motion;if(m?.clip!==${CLIP}){clock=null;turns=phase=0}else{if(m.phase<phase-.5)turns++;phase=m.phase;clock=turns+phase}}}
    // How often she has been through the movement since it began, with its fraction. She begins it when her weight is off the foot that leaves first, so time alone names no moment.
    let turns=0,phase=0,silent=0;window.clock=null
    window.reach=async(when,pace)=>{for(let i=0;i<3600&&!(clock!=null&&clock+pace/60>=when);i++)await goOn(1/60);const t=(when-clock)/pace;if(t>1e-5)await goOn(t)}
    // Each time from the same beginning: she has come to a stand, and has stood for more than a second.
    window.begin=async()=>{s.others.softbody.set({knobs:{live:${o.live}},settle:true});s.play('Stand');for(let i=0,k=0;i<1500&&k<72;i++){await goOn(1/60);k=/^(Stand|Still|Idle)$/.test(s.motion?.clip??'Still')?k+1:0}luck();s.others.eyes?.blink?.();s.play(${CLIP})}
    window.high=()=>hips.matrixWorld.elements[13]
    const chest=s.skeleton.bones.find(b=>b.name==='Spine2');window.follow=(eye,look,fov)=>{const y=chest.matrixWorld.elements[13];aim([eye[0],eye[1]+y,eye[2]],[look[0],look[1]+y,look[2]],fov)}
    window.highest=()=>{const x=s.others.softbody.point;let y=0;for(let i=1;i<x.length;i+=4)y=Math.max(y,x[i]);return y}
    window.lamp=(angle,height)=>{L.angle=angle;L.height=height;L.place()}
    window.aim=(eye,at,fov)=>{c.position.set(...eye);c.up.set(0,1,0);c.lookAt(new T.Vector3(...at));c.fov=fov;c.aspect=${o.w/o.h};c.near=.05;c.clearViewOffset();c.updateProjectionMatrix();c.updateMatrixWorld()}
    s.look.on=false}`)
  // Once through without pictures: which landing is the hardest, among those with more of them around? Only where she does nothing but this movement, and not in the first two
  // seconds, until cloth, hair and flesh follow it. At normal speed the film shows the stretch around that landing with most others in it. One page looks, the others take its word.
  if(o.chooses){
    const seen=await p.run(`{await begin();const y=[];for(let i=0;i<${60*(o.long+9)};i++){await goOn(1/60);y.push([high(),clock,highest()])}return y}`)
    const v=seen.map(([h],i)=>i?(h-seen[i-1][0])*60:0),stop=v.map((x,i)=>i>=5&&v[i-5]<0?Math.max(0,(x-v[i-5])/5*60/9.81):0),sum=(a,b)=>{let s=0;for(let i=a;i<b;i++)s+=seen[i]?.[1]!=null?stop[i]:-9;return s}
    const [before,slow,long]=[o.before,o.slow,o.long].map(t=>Math.round(60*t))
    let best=-1e9,at=0;for(let i=120;i<seen.length-slow;i++){const s=stop[i]+sum(i-before,i-before+slow)/20;if(stop[i]>0&&s>best){best=s;at=i}}
    const pace=60*(seen[at][1]-seen[at-1][1]),runs=seen.findIndex(([,c],i)=>c!=null&&Math.abs(60*(seen[i+1]?.[1]-c)-pace)<.01*pace) // turns a second, and from when on
    const first=Math.max(runs,at-5-before);let from=0;best=-1e9
    for(let a=Math.min(first,Math.max(runs,first+slow-long));a<=first;a++){const s=sum(a,a+long);if(s>best+.01){best=s;from=a}}
    if(!at||best<0)throw new Error(`${o.clip} has no landing, or is over too soon`)
    const shown=seen.slice(from,from+long+1),of=(k,f)=>f(...shown.map(q=>q[k]))/size
    writeFileSync(chosen+'.part',JSON.stringify({from,first,hit:at-5,pace,begins:seen[from][1],slows:seen[first][1],blow:stop[at],hips:[of(0,Math.min),of(0,Math.max)],top:of(2,Math.max)}));renameSync(chosen+'.part',chosen)
  }
  for(let i=0;!existsSync(chosen);i++){if(i>1200)throw new Error('the page that chooses has named no moments');await new Promise(r=>setTimeout(r,250))}
  const {from,first,hit,pace,begins,slows,blow,hips:[low,up],top}=JSON.parse(readFileSync(chosen)),each=Math.round(1/60/o.step),n=Math.round(o.long*60)*each,a=(first-from)*each,z=a+Math.round(o.slow*60)*each,points=[],hips=[],again=[]
  console.log(`${o.clip}: ${o.long} s from ${(from/60).toFixed(2)} s on, slowed down from ${(first/60).toFixed(2)} s; the hardest landing stops the hips with ${blow.toFixed(1)} g`)
  const shoot=async(name,k)=>{
    const own=/^(chest|bust)$/.test(name),[eye,look,fov]=own?VIEWS[name]:name==='whole'?fit(name,-.12,Math.max(1.84,top+.07)):/^(three|front)$/.test(name)?fit(name,low-.2,top+.05):fit(name,low-.42,up+.6),big=v=>JSON.stringify(v.map(q=>q*size))
    await p.run(`{${own?'follow':'aim'}(${big(eye)},${big(look)},${fov});play.features.draw(()=>play.stage.render())}`)
    if(k!=null)await p.shot(`${side}_${name}_${String(k).padStart(4,'0')}.jpg`,93)
  }
  const moments=new Set(o.at.map(t=>(hit-from)*each+Math.round(t/o.step)))
  await p.run(`{await begin();await reach(${begins},${pace})}`)
  for(let k=0;k<=n;k++){
    if(k)await p.run(`{await goOn(${o.step})}`)
    const [h,...x]=await p.run(`(()=>{const x=play.stage.others.softbody.point;return [high(),...${JSON.stringify(o.spots)}.flatMap(i=>[x[4*i],x[4*i+1],x[4*i+2]])]})()`);hips.push(h);points.push(x)
    if(o.draws){
      const slow=k>=a&&k<=z;for(const name of new Set([...(k%each===0?o.views:[]),...(slow?o.slows??o.views:[]),...(moments.has(k)?o.stills:[])]))await shoot(name,k)
    }
  }
  // From behind she is seen in a lamp from the side, which shows what moves under plain cloth. That is a run of its own: skin remembers the light of the pictures before.
  if(o.behind)await p.run(`{lamp(${o.lamp});await begin();await reach(${slows-10*o.step*pace},${pace})}`)
  if(o.behind)for(let k=a-10;k<=z;k++){if(k>a-10)await p.run(`{await goOn(${o.step})}`);if(o.draws)await shoot('behind',k<a?null:k);if(k>=a)again.push(await p.run('high()'))}
  const said=await p.run('JSON.stringify([...play.features.said??[]])'),state=await p.state()
  writeFileSync(join(OUT,side+'.json'),JSON.stringify({clip:o.clip,wear:o.wear,from:from/60,step:o.step,each,slow:[a,z],hit:(hit-from)*each,stills:[...moments],moments:n+1,blow,said:JSON.parse(said),hips,again,points}))
  console.log(side,n+1,'moments; faults:',said,p.errors.slice(0,3).join('\n'));if(/broken/.test(state)||said!=='[]'){console.log(state);process.exitCode=1}
}finally{await p.close()}
