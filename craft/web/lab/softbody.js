// Flesh for a character: joints that keep their shape, muscles that tighten, fat that lags, skin that slides over it all.
// The solver (softbody/flesh.rs) runs in a worker. It says how far each point of skin is from where its bones alone would have it; that changes
// slowly, so what it said a frame ago is put on the bones as they stand now, and the body never trails behind its eyes, hair and clothes.
// What presses on the flesh and what it offers in return: workspace/studies/CONTACT.md. The plan: workspace/studies/softbody/PLAN.md

import {GRIP,forceOf} from './finger.js'
import {CORD_CODE,CORD_LIGHT,CORD_PARS,Cords} from './softbody/cords.js'
import {HELD,MOVES,bake} from './softbody/moves.js'
import {Play,VIEWS,board} from './softbody/play.js'
import {Bones,loosen,readBones,reads} from './softbody/solver.js'

export {VIEWS}
import {animationRoot} from './animation.js'
const json=async url=>{const r=await fetch(url,{cache:'no-cache'});return r.ok&&!/text\/html/.test(r.headers.get('content-type')??'')?r.json():null}
const bytes=async url=>{const r=await fetch(url,{cache:'no-cache'});if(!r.ok)throw new Error(`Part of the soft body is missing (${r.status}).`);return r.arrayBuffer()}
const AHEAD=2,FAR_AHEAD=600 // frames the worker may owe: in the ordinary run of the page, and when a test runs the clock by hand

const pars=side=>`
attribute vec4 softNear; // in each: the point of skin it hangs on, counted from 1, and above that, by 32768s, a byte about the tendon under it
uniform highp sampler2D softCarry,softTurn;uniform float softOn,softView;uniform vec2 softHead;
#ifdef STAGE_LIT
varying vec2 vSoft; // skin area against rest, pressure in kPa. For the skin study too
#endif
vec3 softSpin(vec4 q,vec3 v){return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);}
ivec2 softCell(float f){int i=int(f+.5);return ivec2(i%${side},i/${side});}${CORD_PARS}`

// The stage has already moved the vertex with its bones. Take that out, put the flesh in, and leave everybody else's change as it is.
// The face moves all skin that goes with the jaw, so to flesh and skin alike the jaw is part of the head here.
const code=`
vec4 softByte=floor(softNear/32768.),softPoint=softNear-32768.*softByte-1.;
if(softOn>.5&&softPoint.x>=0.){ // below 0: head and face, which only follow the skull
#ifdef USE_SKINNING
  mat4 skull=getBoneMatrix(softHead.x);
  mat4 M=(skinIndex.x==softHead.y?skull:boneMatX)*skinWeight.x+(skinIndex.y==softHead.y?skull:boneMatY)*skinWeight.y+(skinIndex.z==softHead.y?skull:boneMatZ)*skinWeight.z+(skinIndex.w==softHead.y?skull:boneMatW)*skinWeight.w;
  vec3 plain=(bindMatrixInverse*(M*(bindMatrix*vec4(position,1.)))).xyz;
#else
  mat4 M=mat4(1.);
  vec3 plain=position;
#endif
  vec3 to=vec3(0.);vec4 q=vec4(0.);vec2 feel=vec2(0.);float n=0.;
  for(int i=0;i<4;i++){
    if(softPoint[i]<0.)break;
    ivec2 c=softCell(softPoint[i]);vec4 t=texelFetch(softTurn,c,0),k=texelFetch(softCarry,c,0);
    to+=k.xyz+softSpin(t,position);
    if(dot(q,t)<0.)t=-t;
    q+=t;n+=1.;
#ifdef STAGE_LIT
    feel+=softView>.5?vec2(k.w>500.?.5:k.w,0.):vec2(floor(k.w)/1024.,fract(k.w)*40.);
#endif
  }
  q/=max(length(q),1e-6);
  transformed+=to/n-plain;
  bend+=normalize(mat3(M)*normal)-softSpin(q,normal);
#ifdef STAGE_LIT
  vSoft=feel/n;
#ifdef USE_TANGENT
  vTangent=normalize(vTangent+(viewMatrix*vec4(softSpin(q,tangent.xyz)-normalize(mat3(M)*tangent.xyz),0.)).xyz);
  vBitangent=normalize(cross(normalize(vNormal-(viewMatrix*vec4(bend,0.)).xyz),vTangent)*tangent.w);
#endif
#endif
}
#ifdef STAGE_LIT
else vSoft=vec2(softView>.5?.5:1.,0.);
#endif${CORD_CODE}`

// Colours that show what the flesh is doing: blue is short or little, red is long or much.
const paint=uniforms=>s=>{
  Object.assign(s.uniforms,uniforms)
  s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>${CORD_LIGHT}
varying vec2 vSoft;uniform float softView;
vec3 softHeat(float t){t=clamp(t,0.,1.)*4.;vec3 a=vec3(.01,.02,.22),b=vec3(.01,.13,.42),c=vec3(.23,.23,.22),d=vec3(.52,.19,.004),e=vec3(.34,.006,.006);
  return t<1.?mix(a,b,t):t<2.?mix(b,c,t-1.):t<3.?mix(c,d,t-2.):mix(d,e,t-3.);}`)
    .replace('#include <normal_fragment_maps>','#include <normal_fragment_maps>\nnormal=softCords(normal,-vViewPosition);')
    .replace('#include <color_fragment>',`#include <color_fragment>
if(softView>.5)diffuseColor.rgb=softHeat(vSoft.x)${s.fragmentShader.includes('float cloth=')?'*mix(1.,.45,cloth)':''};`) // the suit stays a suit, only coloured
}

// here: solve on the page itself, in step with it. For tests and for looking at one moment; also ?softbody=here
export async function attach(stage,{here=new URLSearchParams(location.search).get('softbody')==='here'}={}){
  const {T,id,name,body,tier}=stage,geo=body.geometry,DATA=animationRoot(id)+'/lab/softbody/',place=`${DATA}${id}/flesh`
  const [head,shared]=await Promise.all([json(place+'.json'),json(DATA+'body.json')])
  if(!head||!shared)throw new Error(`No flesh has been built for ${name} yet.`)
  if(!reads(head.version)||!reads(shared.version))throw new Error(`${name}'s flesh was built by another version of this page. Build it once more, or load the page again.`)
  if(!stage.madeFor(head.sha256))throw new Error(`${name} was sculpted again after this flesh was built. Build it once more.`)
  if(head.vertices!==geo.attributes.position.count)throw new Error(`This flesh was made for another body than ${name}'s.`)
  const [buffer,links,wasm]=await Promise.all([bytes(place+'.bin').then(loosen),bytes(DATA+'body.bin').then(loosen),bytes(new URL('./softbody/flesh.wasm',import.meta.url))])

  // ---- the solver, and the page's own half of it
  const parts={wasm,head,buffer,shared,links,light:tier==='phone'}
  let worker=null,play_=null,still=null
  if(!here)try{
    worker=new Worker(new URL('./softbody/worker.js',import.meta.url),{type:'module'})
    still=await new Promise((yes,no)=>{worker.onmessage=e=>e.data.kind==='open'?yes(e.data.still):no(new Error(e.data.text));worker.onerror=e=>no(new Error(e.message||'worker'));worker.postMessage({kind:'open',...parts})})
  }catch(e){console.warn('the soft body runs on the page itself',e);worker?.terminate();worker=null}
  if(!worker){play_=await Play.open(parts);still=play_.still}
  const B=await Bones.make(wasm,still.bones,still.shapes),{near,hang}=still,n=B.count

  // ---- to the graphics card, straight from the solver's memory
  const store=a=>{const t=new T.DataTexture(a,B.side,B.side,T.RGBAFormat,T.FloatType);t.needsUpdate=true;return t}
  const carry=store(B.carry),turn=store(B.spin)
  const cords=new Cords(head,still.cords,head.vertices,B)
  if(!geo.attributes.softNear)geo.setAttribute('softNear',new T.BufferAttribute(hang.map((k,i)=>k+1+32768*cords.near[i]),4))
  const skull=stage.skeleton.bones.findIndex(b=>b.name==='Head'),jaw=stage.skeleton.bones.findIndex(b=>b.name==='Jaw'),bones=new Float32Array(stage.joints.length)
  const uniforms={softCarry:{value:carry},softTurn:{value:turn},softOn:{value:0},softView:{value:0},softHead:{value:new T.Vector2(skull,jaw)},softPull:{value:cords.pull}}
  /// The skeleton's matrices with the jaw closed.
  function closed(){bones.set(stage.joints);if(jaw>=0)bones.copyWithin(16*jaw,16*skull,16*skull+16);return bones}
  const undo=[stage.deform('softbody',{uniforms,pars:pars(B.side),code}),stage.patch(body,'softbody',paint(uniforms))]
  // The stage stops its own flesh but leaves the last of its lag on the body, several millimetres of it, unless it is told to leave it out.
  const {fleshOn}=stage.uniforms,flesh=fleshOn.value
  fleshOn.value=0

  // ---- where the skin is, for the pointer, water, hair
  const {surface}=stage,before=surface.extra,G=surface.position,P=B.point,Q=B.spin,X=B.rest
  const own_=surface.extra=(v,p,o)=>{ // the shader's sum again: what the flesh adds to the bones, on top of whatever is there
    if(uniforms.softOn.value&&hang[4*v]>=0){
      const J=surface.skinIndex,W=surface.skinWeight,gx=G[o],gy=G[o+1],gz=G[o+2]
      let x=0,y=0,z=0,c=0
      for(let k=4*v;k<4*v+4&&hang[k]>=0;k++,c++){
        const i=4*hang[k],a=gx-X[i],b=gy-X[i+1],d=gz-X[i+2],qx=Q[i],qy=Q[i+1],qz=Q[i+2],w=Q[i+3]
        const tx=2*(qy*d-qz*b),ty=2*(qz*a-qx*d),tz=2*(qx*b-qy*a)
        x+=P[i]+a+w*tx+qy*tz-qz*ty;y+=P[i+1]+b+w*ty+qz*tx-qx*tz;z+=P[i+2]+d+w*tz+qx*ty-qy*tx
      }
      x/=c;y/=c;z/=c
      for(let k=4*v;k<4*v+4;k++){
        const w=W[k],m=16*J[k]
        if(w===0)continue
        x-=w*(bones[m]*gx+bones[m+4]*gy+bones[m+8]*gz+bones[m+12]);y-=w*(bones[m+1]*gx+bones[m+5]*gy+bones[m+9]*gz+bones[m+13]);z-=w*(bones[m+2]*gx+bones[m+6]*gy+bones[m+10]*gz+bones[m+14])
      }
      p[o]+=x;p[o+1]+=y;p[o+2]+=z
    }
    before?.(v,p,o)
  }

  // ---- movements that show it off, played like the clips a character comes with
  const clips={},rig={names:head.names,parent:head.parent,pivot:head.given,hinge:head.hinge,front:head.front}
  let playing=null
  const played=stage.play,plays=n=>{playing?.fadeOut(.3);playing=null;played(n)} // whoever plays something else ends mine
  stage.play=plays
  function play(k){
    const m=stage.mixer
    if(!k||!(MOVES[k]??HELD[k])){stage.play(stage.clips.includes(k)?k:'Idle');return}
    if(!clips[k]){
      const b=bake(rig,k),J=rig.names.length,tracks=[new T.VectorKeyframeTrack('Hips.position',b.times,b.root)]
      for(let j=0;j<J;j++){const q=new Float32Array(4*b.frames);for(let f=0;f<b.frames;f++)q.set(b.q.subarray(4*(f*J+j),4*(f*J+j)+4),4*f);tracks.push(new T.QuaternionKeyframeTrack(rig.names[j]+'.quaternion',b.times,q))}
      clips[k]=m.clipAction(new T.AnimationClip(k,b.seconds,tracks))
    }
    stage.play('')
    playing=clips[k].reset().fadeIn(.3).play()
  }

  // The solver takes the broad pressure only where there is live tissue.
  // Choose by the area of contact, not the first vertex of the triangle.
  const solved=h=>{
    if(!h.on||h.topic!=='body'||!h.hit||uniforms.softOn.value<=0)return false
    const {tri,b1,b2}=h.hit
    let weight=0
    for(let i=0;i<3;i++){
      const v=surface.index[3*tri+i],k=near[4*v]
      if(k>=0&&still.live[k]>0)weight+=i===0?1-b1-b2:i===1?b1:b2
    }
    return weight>=.5
  }
  if(stage.touch)stage.touch.solved=solved
  const H=new Float32Array(24)
  function fingers(){
    for(let i=0;i<2;i++){
      const h=stage.hands[i],o=12*i
      if(!solved(h)){H[o+3]=0;continue}
      const press=forceOf(h)
      H[o]=h.from.x;H[o+1]=h.from.y;H[o+2]=h.from.z;H[o+3]=1
      H[o+4]=-h.normal.x;H[o+5]=-h.normal.y;H[o+6]=-h.normal.z;H[o+7]=press
      H[o+8]=h.point.x;H[o+9]=h.point.y;H[o+10]=h.point.z;H[o+11]=h.kind==='press'?0:GRIP
    }
    return H[3]||H[15]?H.slice():null
  }

  // ---- frames there and answers back
  const cost={page:0,worker:0,late:0},pulse=new MessageChannel(),spare={},was={},J=4*B.joints
  let owed=0,waiting=0,turned=true,fault=null,taut=true,work=new Float32Array(2*head.muscles.length),heard=null
  pulse.port1.onmessage=()=>{turned=true}
  const lend=(k,a)=>{const b=spare[k]??new Float32Array(a.length);delete spare[k];b.set(a);return b}
  function frame(dt){
    const m={kind:'frame',dt,bones:new Float32Array(J+4+B.feet.length),hand:fingers(),ease:stage.effort<.75?1:0,plant:playing?undefined:stage.motion?.plant?.slice(),bench:!playing&&stage.motion?.seat?board(stage.motion.seat):null},asks=B.raw.asks()
    m.bones.set(B.turn);m.bones.set(B.root,J);m.bones.set(B.feet,J+4)
    // Nobody can have changed what they ask while the page never drew breath, so it need not be sent again.
    if(turned||play_)for(const [k,on] of [['load',asks&1],['push',asks&2],['grip',asks&2]]){if(on||was[k])m[k]=on?lend(k,B[k]):null;was[k]=on}
    return m
  }
  function take(r){
    const m=B.moves.length
    B.moves.set(r.out.subarray(0,m));B.dents.set(r.out.subarray(m))
    spare.out=r.out;work=r.work;feelOld=true
    if(r.load)spare.load=r.load
  }
  /// Knobs of flesh.rs, `work` 0 or 1, `view` a number of VIEWS, `settle` to forget all lag.
  function set(m){
    if(m.knobs)B.set(m.knobs)
    if(m.view!=null)uniforms.softView.value=m.view
    play_?play_.set(m):worker.postMessage({kind:'set',...m})
  }
  function send(m){
    const pass=[m.bones.buffer]
    for(const k of ['load','push','grip'])if(m[k])pass.push(m[k].buffer)
    if(spare.out){m.back=spare.out;delete spare.out;pass.push(m.back.buffer)}
    waiting++
    worker.postMessage(m,pass)
    turned=false;pulse.port2.postMessage(0)
  }
  if(worker){
    worker.onmessage=({data:m})=>{
      if(m.kind==='fault'){fault=m.text;heard?.();return}
      waiting=Math.max(0,waiting-m.done)
      cost.worker+=(m.ms-cost.worker)*.06
      take(m)
      heard?.()
    }
    worker.onerror=e=>{fault=e.message||'the worker stopped'}
  }
  // Clothes that say how firmly they hold are believed; for others there are numbers for each set. A new set, or new numbers, count within a quarter of a second.
  let wears=null,sum=0,look=0
  function dressed(){
    const now=stage.others.clothing?.wears??'none'
    if(now===wears&&look++%15)return
    let s=0;for(let i=0;i<n;i++)s+=hold[i]*(1+i%7)
    if(now===wears&&s===sum)return
    wears=now;sum=s
    set({wears:s>0?hold.slice():now})
  }
  function step(dt,t){
    const began=performance.now()
    dt=dt>0?Math.min(dt,.25):0 // two pictures of one moment, a clock that jumped, a tab that slept
    if(fault)throw new Error(`The soft body stopped: ${fault}`)
    dressed()
    readBones(closed(),head,B)
    owed+=dt
    if(play_){const s=performance.now(),m=frame(owed);play_.frame(m);take({...play_.tell(spare.out),load:m.load});cost.worker+=(performance.now()-s-cost.worker)*.06;owed=0}
    else if(waiting<(turned?AHEAD:FAR_AHEAD)){send(frame(Math.min(owed,.05)));owed=0}
    else cost.late++
    B.pose();B.lay(dt)
    taut?cords.step(work):cords.pull.fill(0)
    carry.needsUpdate=turn.needsUpdate=true
    surface.moved()
    cost.page+=(performance.now()-began-(play_?cost.worker:0)-cost.page)*.06
  }

  // Stretch, pressure and effort at each point, worked out only when somebody looks.
  const E=new Float32Array(4*n),hold=new Float32Array(n)
  let feelOld=true
  for(let i=0;i<n;i++)E[4*i]=E[4*i+1]=1
  function feel(){
    if(!feelOld)return E
    feelOld=false
    const {moves:M,dents:D,bends}=B,{muscle}=still,plain=!uniforms.softView.value
    for(let b=0;b<bends.length;b++){
      const o=4*bends[b],d=D[4*b+3],l=Math.floor(d)
      E[o]=l/1024;E[o+1]=(d-l)*8
      if(plain)E[o+2]=(M[4*b+3]%1)*40
      E[o+3]=Math.min(1,muscle[o+1]*work[muscle[o]]+muscle[o+3]*work[muscle[o+2]])
    }
    return E
  }

  // The first picture already has its flesh.
  readBones(closed(),head,B)
  if(play_){play_.frame(frame(1/60));take(play_.tell())}
  else await new Promise((yes,no)=>{heard=()=>{heard=null;fault?no(new Error(`The soft body stopped: ${fault}`)):yes()};send(frame(1/60))})
  // Not before now: the page goes on drawing while it waits, and turns that are all nought have no direction (not a number on most cards).
  B.pose();B.lay(0);carry.needsUpdate=turn.needsUpdate=true;uniforms.softOn.value=1

  const loud=+new URLSearchParams(location.search).get('softbody')||1
  if(loud!==1)set({knobs:{loud}})
  const toggle=(label,k,hint,main)=>({name:label,kind:'switch',value:true,main,hint,set:on=>set({knobs:{[k]:on?1:0},settle:true})})
  const controls=[
    {name:'Movement',kind:'choice',main:true,options:[...stage.clips??[],...Object.keys(MOVES)],value:stage.motion?.clip??stage.clip??'Idle',set:play},
    toggle('Soft flesh','live','Fat and slack muscle lag behind the bones and settle.',true),
    toggle('Joint shapes','shapes','Folds, bulges and bony points of bent joints, solved beforehand from fat, muscle and bone.'),
    // The flesh shares out a limb's turn itself, from the main bones alone. Where the skeleton has helper bones for it there is nothing to compare.
    ...stage.skeleton.bones.some(b=>b.userData.twist)?[]:[toggle('Shared twist','roll','A turned hand turns the forearm little by little, not only at the wrist.')],
    {name:'Swing',kind:'range',min:0,max:3,step:.05,value:loud,hint:'How strongly the flesh feels its bones. 1 is natural; more only shows where it moves. Also ?softbody=2',set:v=>set({knobs:{loud:v}})},
    {name:'Muscles',kind:'switch',value:true,hint:'Muscles tighten and swell as much as the movement needs.',set:on=>set({work:on?1:0})},
    toggle('Kept volume','keep','What is pushed in comes out beside it.'),
    {...toggle('Contact','meet','Arms, thighs and hands press into what they touch instead of passing through it. Off to begin with on phones.'),value:tier!=='phone'},
    {name:'Tendons',kind:'switch',value:true,hint:'Cords at neck, wrist, elbow, knee and heel stand out when their muscle pulls.',set:on=>{taut=on}},
    {name:'Show',kind:'choice',options:VIEWS,value:'Skin',hint:'Colours for stretch, muscle effort, lag and pressure.',set:v=>set({view:VIEWS.indexOf(v)})}
  ]

  return {
    step,controls,replaces:['flesh'],
    // ---- for the other features, see CONTACT.md
    swell:B.swell,bends:B.bends,get work(){return work},get cordTension(){return cords.pull},muscles:head.muscles, // breath and the like from others; muscle effort, left ones first, then right
    count:n,first:still.first,near,point:B.point,speed:B.speed,normal:B.normal,get feel(){return feel()},soft:still.soft,load:B.load,push:B.push,grip:B.grip,hold,sway:still.sway,
    // ---- for the test page
    bones:B,solver:play_?.solver??null,links:play_?.links,about:head,cost,uniforms,play,set,cords,tendons:on=>{taut=on},
    dispose(){
      if(playing){playing.stop();playing=null;stage.play('Idle')}
      if(stage.play===plays)stage.play=played
      if(surface.extra===own_)surface.extra=before
      if(stage.touch?.solved===solved)delete stage.touch.solved
      undo.forEach(f=>f())
      fleshOn.value=flesh
      worker?.terminate();pulse.port1.close()
      carry.dispose();turn.dispose()
      surface.moved()
    }
  }
}
