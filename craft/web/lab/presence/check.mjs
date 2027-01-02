// Lets a character stand and talk for some minutes without a browser, and measures what a viewer would notice: sliding feet, arms in the body, joints bent too
// far, jerks, stiffness, movements that come again, how long the eyes rest on the visitor.
//   node web/lab/presence/check.mjs [actor ...] [minutes] [--talk] [--from .28,.03,1.6] [--top] [--written]     ends with 1 if something is beyond LIMITS

import * as T from 'three'
import {reviewActor} from '../review-actors.mjs'
import {folders} from '../speech/recordings.js'
import {existsSync,readFileSync} from 'node:fs'
import {Sampler} from '../motion/blend.js'
import {SAID} from './arms.js'
import {Body} from './body.js'
import {Breath} from './breath.js'
import {Blinks,Gaze,directionTo} from './gaze.js'
import {Mind} from './mind.js'
import {Reel} from './film.js'
import {habits} from './motion.js'
import {FINGERS,SIDES} from './rig.js'

const DEG=180/Math.PI

export function character(id,{model}=reviewActor(id)){
  const b=readFileSync(new URL('character.glb',model)),n=b.readUInt32LE(12),j=JSON.parse(b.subarray(20,20+n)),bin=b.subarray(28+n)
  const get=i=>{const a=j.accessors[i],v=j.bufferViews[a.bufferView],K={5126:Float32Array,5123:Uint16Array,5121:Uint8Array}[a.componentType],size=a.count*{SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT4:16}[a.type],o=bin.byteOffset+(v.byteOffset??0)+(a.byteOffset??0);return new K(bin.buffer.slice(o,o+size*K.BYTES_PER_ELEMENT))}
  const s=j.skins[0],f=get(s.inverseBindMatrices),pivots=s.joints.map((_,i)=>new T.Vector3().setFromMatrixPosition(new T.Matrix4().fromArray(f,16*i).invert()).toArray()),up=new Map();j.nodes.forEach((q,i)=>q.children?.forEach(c=>up.set(c,i)))
  const bones=s.joints.map(q=>Object.assign(new T.Bone(),{name:j.nodes[q].name})),actor=new T.Group();s.joints.forEach((q,i)=>{const p=s.joints.indexOf(up.get(q));(p<0?actor:bones[p]).add(bones[i]);bones[i].position.set(...pivots[i].map((c,k)=>c-(p<0?0:pivots[p][k])))})
  const m=j.meshes[j.nodes.find(q=>q.name==='Body').mesh].primitives[0].attributes,W=get(m.WEIGHTS_0),k=W instanceof Uint8Array?255:W instanceof Uint16Array?65535:1
  const about=JSON.parse(readFileSync(new URL('actor.json',model),'utf8'))
  return {bones,pivots,actor,about,surface:{position:get(m.POSITION),normal:get(m.NORMAL),skinIndex:get(m.JOINTS_0),skinWeight:k===1?W:Float32Array.from(W,x=>x/k)}}
}
export function lines(requested,{id,lab}=reviewActor(requested)){
  for(const folder of folders(id)){
    const file=new URL('speech/'+folder+'/speech.json',lab)
    if(existsSync(file))return JSON.parse(readFileSync(file)).takes
  }
  return []
}
// The clips of this person talking, if the motion study has made any.
export function talks(requested,{id,lab}=reviewActor(requested)){
  const file=name=>new URL('motion/'+id+'/'+name,lab)
  if(!existsSync(file('clips.json')))return []
  const rows=JSON.parse(readFileSync(file('clips.json')))
  return rows.filter(r=>/^Talk/.test(r.name)).map(row=>{const b=readFileSync(file(row.file));return {row,sampler:new Sampler(row,b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength)),long:(row.samples-1)/row.fps}})
}

// One character, living by the same parts as on the page.
export function person(requested,seed=1){
  const source=reviewActor(requested),{id}=source
  const c=character(id,source),random=habits('run '+seed),habit=habits(id.replace(/-v\d+$/,'')),{stance={}}=c.about,body=new Body(T,c,random,habit,{feet:stance.feet_out,room:stance.arms_out}),gaze=new Gaze(random),breath=new Breath(random,habit),blinks=[]
  const mind=new Mind({gaze,blinks:new Blinks(random,()=>blinks.push(mind.time)),breath,stance:body.stance,arms:body.arms},random,habit)
  const camera=new T.PerspectiveCamera(),ctx={viewer:camera.position,right:new T.Vector3(1,0,0),upward:new T.Vector3(0,1,0),eye:body.eyeAt,look:{on:false,target:new T.Vector3()},touch:null,lamp:[-52,24],speech:null,other:null,mood:{},wish:null,arms:body.ctx,cut:false}
  camera.position.set(.4,1.55,2.2)
  const film=talks(id,source);if(film.length&&!process.argv.includes('--written'))mind.film=new Reel(body.rig,film,SAID)
  body.ctx.top=process.argv.includes('--top');body.adopt(c.actor,gaze)
  const step=dt=>{
    const o=mind.step(dt,ctx),level=breath.step(dt,{hear:mind.now.listening})
    body.stance.live(dt,{busy:Math.max(mind.now.listening*.7,mind.now.talking*.3)});if(!mind.line)body.arms.live(body.ctx,{calm:mind.now.listening})
    const all={still:0,breath:level,shrug:o.shrug,chin:0,chest:{yaw:gaze.chest.x+.22*o.side+o.turn,pitch:o.lean,roll:.18*o.roll+o.bend},head:{side:gaze.head[0].x+o.side,up:gaze.head[1].x+o.up,roll:o.roll}}
    body.pose(dt,all);body.write(1,1,gaze,all)
    return o
  }
  return {...c,source,body,gaze,mind,breath,blinks,ctx,camera,step}
}

// What nobody does who stands there and talks. Set by eye, well outside what Ciara does (in brackets, five minutes with talk on 30 December).
export const LIMITS={
  deep:30,        // mm an arm is inside the body (23 to 31, for a moment on its way) …
  long:.5,        // … for longer than this many seconds in five minutes (.2), or twice as deep even once
  miss:8,         // mm a hand stays away from the place it reaches for (0)
  slide:8,        // mm a foot travels between two steps while it stands (2)
  knee:[-1,65],   // degrees (2 to 45)
  still:2,        // mm: whoever moves less than this in five seconds is a statue (9)
  again:.5,       // cm between two stretches of five seconds: nearer than this is the same movement again (1.7)
  meet:[.4,.96],  // share of the time that the eyes rest on the visitor (.80)
  blinks:[5,45],  // a minute (13)
}

export function measure(id,minutes,talk,from,film,log=console.log){
  const p=person(id,3);if(film)p.mind.film=film(p)
  const {body,gaze,mind,ctx,bones,actor}=p,dt=1/60,N=Math.round(minutes*3600),B=Object.fromEntries(bones.map(b=>[b.name,b])),at=n=>new T.Vector3().setFromMatrixPosition(B[n].matrixWorld)
  if(from)p.camera.position.set(...from)
  const takes=talk?lines(id,p.source):[],keep=['Hips','Head','LeftHand','RightHand','LeftFoot','RightFoot','Spine2','LeftLeg','RightLeg'],P=Object.fromEntries(keep.map(k=>[k,[]])),head=[],load=[],kinds={},eyes=[],toes=[[],[]],stats={knee:[],arm:[],inside:0,worst:0,miss:0},flank=new T.Vector3()
  let next=4,take=null,t0=0,ms=0
  for(let i=0;i<N;i++){
    const t=i*dt
    if(takes.length&&!take&&t>next){take=takes[Math.floor(t)%takes.length];t0=t+.42}
    ctx.speech=take?{take,t:t-t0}:null;if(take&&t-t0>take.seconds){take=null;next=t+5;ctx.speech=null}
    const s=performance.now();p.step(dt);ms+=performance.now()-s
    actor.updateMatrixWorld(true)
    if(!p.broken)for(const b of bones)if(!b.matrixWorld.elements.every(Number.isFinite)){p.broken=`${b.name} at ${t.toFixed(2)} s`;break} // one number that is none, and a finger is gone
    for(const k of keep)P[k].push(at(k))
    ;['LeftToeBase','RightToeBase'].forEach((n,k)=>B[n]&&toes[k].push(at(n)))
    const h=new T.Vector3(0,0,1).applyQuaternion(new T.Quaternion().setFromRotationMatrix(B.Head.matrixWorld));head.push([Math.atan2(h.x,h.z)*DEG,Math.asin(h.y)*DEG]);load.push(body.stance.out.load);eyes.push([...body.eyes])
    const a=body.arms.arm.map(a=>a.do);kinds[a.join('+')]=(kinds[a.join('+')]??0)+dt
    stats.knee.push(...body.stance.out.knee);for(const a of body.arms.arm){const d=1000*body.arms.dips(a.i,body.ctx);if(a.do!=='hang'&&d>LIMITS.deep)stats.inside+=dt;if(a.do!=='hang'&&d>stats.worst){stats.worst=d;stats.at=`${a.do} at ${t.toFixed(1)} s, ${a.f.t<a.turn.T?'on the way':'at rest'}`}}stats.miss=Math.max(stats.miss,...body.arms.arm.filter(a=>a.do!=='hang'&&a.do!=='free'&&a.f.t>1.4*a.f.T[0]).map(a=>a.miss))
  }
  const speed=k=>P[k].slice(1).map((v,i)=>v.distanceTo(P[k][i])/dt),pct=(l,q)=>[...l].sort((a,b)=>a-b)[Math.floor(q*(l.length-1))],f=(x,d=1)=>+x.toFixed(d)
  const jerk=k=>{const v=P[k];let w=0;for(let i=3;i<v.length;i++)w=Math.max(w,v[i].clone().addScaledVector(v[i-1],-3).addScaledVector(v[i-2],3).sub(v[i-3]).length()/dt**3);return w}
  // How alike are any two stretches of five seconds, more than ten seconds apart: hands, head and hips, in centimetres
  const every=10,L=30,F=[];for(let i=0;i<N;i+=every)F.push(['LeftHand','RightHand','Head','Hips'].flatMap(k=>P[k][i].toArray()))
  let near=9,which=null;for(let i=0;i+L<F.length;i+=5)for(let j=i+60;j+L<F.length;j+=5){let s=0;for(let k=0;k<L;k++)for(let q=0;q<12;q++)s+=(F[i+k][q]-F[j+k][q])**2;const d=Math.sqrt(s/L/4);if(d<near){near=d;which=[i*every*dt,j*every*dt]}}
  const moving=F.slice(0,-L).map((_,i)=>{let s=0;for(let q=0;q<12;q++){let lo=9,hi=-9;for(let k=0;k<L;k++){lo=Math.min(lo,F[i+k][q]);hi=Math.max(hi,F[i+k][q])}s=Math.max(s,hi-lo)}return s})
  // How far the ball of a foot travels while it is on the floor, from one lift to the next.
  let slid=0;for(const f of toes){const low=Math.min(...f.map(v=>v.y));let from=null;for(const v of f){if(v.y-low>.002)from=null;else slid=Math.max(slid,1000*Math.hypot(v.x-(from??=v).x,v.z-from.z))}}
  log(`${id}: ${minutes} min${talk?' with talk':''}, ${f(ms/N,3)} ms a step`)
  if(mind.film)log(`  ${mind.film.cuts.length} movements out of the film, used ${mind.film.used??0} times: `+mind.film.cuts.map(c=>`${(c.from/60).toFixed(1)} s ${c.names[0]}`).join(', '))
  log('  weight on the left foot: '+[.05,.25,.5,.75,.95].map(q=>f(pct(load,q),2)).join(' ')+` · knee ${f(pct(stats.knee,.02))} to ${f(pct(stats.knee,.98))}, most ${f(Math.max(...stats.knee))} deg`)
  log('  hips move '+['x','y','z'].map(k=>k+' '+f(100*(Math.max(...P.Hips.map(v=>v[k]))-Math.min(...P.Hips.map(v=>v[k])))))+' cm'+` · head turns ${f(pct(head.map(h=>h[0]),.02))} to ${f(pct(head.map(h=>h[0]),.98))}, nods ${f(pct(head.map(h=>h[1]),.02))} to ${f(pct(head.map(h=>h[1]),.98))}`)
  log('  fastest cm/s: '+['Hips','Head','LeftHand','RightHand','LeftFoot','RightFoot'].map(k=>k+' '+f(100*Math.max(...speed(k)),0)).join(', ')+` · a standing foot slides ${f(slid)} mm · jerk m/s3: `+['Head','LeftHand','Hips'].map(k=>k+' '+f(jerk(k),0)).join(', '))
  log('  hands: '+Object.entries(kinds).sort((a,b)=>b[1]-a[1]).map(([k,v])=>k+' '+f(v,0)+' s').join(', ')+` · farthest from its goal ${f(stats.miss)} mm · deepest in the body ${f(stats.worst,0)} mm (${stats.at})`)
  const m=mind.stat,meet=m.meet/(m.meet+m.away),shut=p.blinks.length/minutes,still=1000*Math.min(...moving),L_=LIMITS,out=(x,[a,b])=>x<a||x>b
  log(`  eyes on the visitor ${f(100*meet,0)}% · ${f(gaze.jumps/minutes,0)} jumps and ${f(shut,0)} blinks a minute`)
  log(`  most alike five seconds: ${f(100*near)} cm apart, at ${which?.map(x=>f(x,0)).join(' and ')} s · stillest five seconds: ${f(still)} mm`)
  p.wrong=[
    p.broken&&`${p.broken} has no place any more`,
    (stats.inside>L_.long*Math.max(1,minutes/5)||stats.worst>2*L_.deep)&&`an arm is up to ${f(stats.worst,0)} mm deep in the body (${stats.at}), ${f(stats.inside)} s in all deeper than ${L_.deep}`,
    stats.miss>L_.miss&&`a hand misses its place by ${f(stats.miss)} mm`,
    slid>L_.slide&&`a foot slides ${f(slid)} mm while it stands`,
    (Math.min(...stats.knee)<L_.knee[0]||Math.max(...stats.knee)>L_.knee[1])&&`a knee goes from ${f(Math.min(...stats.knee))} to ${f(Math.max(...stats.knee))} degrees`,
    still<L_.still&&`like a statue for five seconds, ${f(still)} mm`,
    100*near<L_.again&&`the same movement twice, at ${which?.map(x=>f(x,0)).join(' and ')} s`,
    minutes>=1&&out(meet,L_.meet)&&`the eyes are on the visitor for ${f(100*meet,0)}% of the time`,
    minutes>=1&&out(shut,L_.blinks)&&`${f(shut,0)} blinks a minute`,
  ].filter(Boolean)
  for(const w of p.wrong)log('  BROKEN: '+w)
  return p
}
if(import.meta.main){
  const args=process.argv.slice(2),flag=k=>args.includes(k),at=args.indexOf('--from'),from=at>=0?args[at+1].split(',').map(Number):null
  const ids=args.filter((a,i)=>!a.startsWith('--')&&!/^\d+(\.\d+)?$/.test(a)&&args[i-1]!=='--from'),minutes=+(args.find(a=>/^\d+(\.\d+)?$/.test(a))??2)
  for(const id of ids.length?ids:[undefined])if(measure(reviewActor(id).id,minutes,flag('--talk'),from).wrong.length)process.exitCode=1
}
