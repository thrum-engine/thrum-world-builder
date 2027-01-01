// Checks a character's face without a browser, with the page's own code: may an eye come through a lid, in any mix of mood, gaze and blink?
// Run it after every build:  node web/lab/expressions/check.mjs ciara henrik
// Ends with 1 if an eye shows. Set FACES to another folder than web/public/lab/expressions to try a build before it goes live.

import fs from 'node:fs'
import * as T from 'three'

const site=new URL('../../public/',import.meta.url),faces=process.env.FACES
globalThis.fetch=async u=>{
  const f=faces&&u.startsWith('/lab/expressions/')?`${faces}/${u.slice(17)}`:new URL('.'+u,site)
  return fs.existsSync(f)?new Response(fs.readFileSync(f)):new Response('',{status:404})
}
const {attach}=await import('../expressions.js')

// ---- just enough of the stage: the skin, the bones, the lower teeth and the small parts that hang on the lids
function open(id){
  const raw=fs.readFileSync(new URL(`actors/${id}/character.glb`,site)),n=raw.readUInt32LE(12),g=JSON.parse(raw.subarray(20,20+n)),bin=28+n
  const KIND={5121:Uint8Array,5123:Uint16Array,5125:Uint32Array,5126:Float32Array},SIZE={SCALAR:1,VEC2:2,VEC3:3,VEC4:4}
  const numbers=i=>{
    const a=g.accessors[i],v=g.bufferViews[a.bufferView],K=KIND[a.componentType],start=bin+(v.byteOffset??0)+(a.byteOffset??0),bytes=a.count*SIZE[a.type]*K.BYTES_PER_ELEMENT
    if(v.byteStride&&v.byteStride!==SIZE[a.type]*K.BYTES_PER_ELEMENT)throw new Error('This check does not read interleaved files')
    return new T.BufferAttribute(new K(raw.buffer.slice(raw.byteOffset+start,raw.byteOffset+start+bytes)),SIZE[a.type])
  }
  const meshes=Object.fromEntries(g.meshes.map(m=>{
    const p=m.primitives[0],geo=new T.BufferGeometry()
    for(const [name,key] of [['position','POSITION'],['skinIndex','JOINTS_0'],['skinWeight','WEIGHTS_0']])geo.setAttribute(name,numbers(p.attributes[key]))
    geo.setIndex(numbers(p.indices))
    return [m.name,new T.Mesh(geo,new T.MeshBasicMaterial())]
  }))
  const bones=g.skins[0].joints.map(i=>{const q=g.nodes[i],b=new T.Bone();b.name=q.name;b.position.fromArray(q.translation??[0,0,0]);b.quaternion.fromArray(q.rotation??[0,0,0,1]);return b})
  const renderer={extensions:{has:()=>true},shadowMap:{},getRenderTarget:()=>null,setRenderTarget(){},render(){}}
  return {T,id,renderer,body:meshes.Body,meshes,skeleton:{bones},weights:{},others:{},replaced:new Set(),time:0,patch:()=>()=>{},pose(){},blink(){}}
}

// A character ready to pose: moods {name: 0..1}, eyes turned up by p and sideways by y (radians), shut 0..1. at(vertex) is where that puts the skin, before the bones.
export async function bench(id){
  const stage=open(id),part=await attach(stage),{face}=part,eyes=['EyeLeft','EyeRight'].map(n=>stage.skeleton.bones.find(b=>b.name===n)),turn=new T.Euler(0,0,0,'YXZ')
  const P=stage.body.geometry.attributes.position.array,I=stage.body.geometry.index.array
  const pose=({moods={},p=0,y=0,shut=0})=>{
    part.frozen=true;part.life.level=0
    Object.assign(part.life,{shut:[shut,shut],extra:{},shake:0,ha:1,head:{yaw:0,pitch:0,roll:0}});part.life.breath.rise=0
    for(const m in part.moods.level){const v=moods[m]??0;part.moods.level[m]=[v,v,v,v,v]}
    for(const e of eyes)e.quaternion.setFromEuler(turn.set(-p,y,0,'YXZ'))
    stage.time+=1/60;part.step(1/60,stage.time);stage.pose()
  }
  return {stage,part,face,pose,P,I,at:v=>face.at(v,[P[3*v],P[3*v+1],P[3*v+2]])}
}

export async function check(id){
  const {part,face,pose,P,I,at:place}=await bench(id),V=new T.Vector3(),ahead=new T.Vector3(0,0,1)
  // The lid triangles that lie in front of an eye at rest.
  const side=new Map(),lids=[[],[]]
  face.own.lid_vertex.forEach((v,i)=>side.set(v,face.own.lid_slot[i]&1))
  for(let t=0;t<I.length;t+=3){
    const three=[I[t],I[t+1],I[t+2]],e=side.get(three[0])
    if(e===undefined||three.some(v=>side.get(v)!==e))continue
    const eye=face.eyes[e]
    if(three.every(v=>{V.set(P[3*v],P[3*v+1],P[3*v+2]).sub(eye.C);const r=V.length();return V.z>.2*r&&r>face.height(eye,V.divideScalar(r),ahead)-.0001}))lids[e].push(three)
  }
  // Least distance in mm between these triangles and the eye behind them. extra: metres by which the eye is made larger, to see that the check notices.
  const SPOTS=[[1/3,1/3,1/3],[.5,.5,0],[0,.5,.5],[.5,0,.5],[1,0,0],[0,1,0],[0,0,1]]
  const clearance=(extra=0)=>{
    const seen=new Map(),at=v=>{let q=seen.get(v);if(!q){q=place(v);seen.set(v,q)}return q}
    let least=9,deep=0,count=0
    lids.forEach((list,e)=>{const eye=face.eyes[e];for(const three of list){const [A,B,C]=three.map(at);for(const [u,v,w] of SPOTS){
      V.set(u*A[0]+v*B[0]+w*C[0],u*A[1]+v*B[1]+w*C[1],u*A[2]+v*B[2]+w*C[2]).sub(eye.C);const r=V.length()
      if(V.z<.25*r)continue
      const gap=(r-face.height(eye,V.divideScalar(r),face.gaze[e])-extra)*1e3
      count++;if(gap<0)deep++;if(gap<least)least=gap
    }}})
    return {least,deep,count}
  }
  let mixes=0,spots=0,showing=0,tight={least:9}
  const MIXES=[{},{SmileTeeth:1},{Surprise:1},{Laugh:1},{SmileTeeth:1,Surprise:1},{Sad:1,Smile:1},{Anger:1,Disgust:1},{Scrunch:1}]
  for(const [p,y] of [[0,0],[-.25,-.3],[-.35,0],[.2,.3],[-.2,.4],[.15,-.4]])for(const shut of [0,.15,.3,.45,.6,.8,1])for(const moods of MIXES){
    pose({p,y,shut,moods});const c=clearance();mixes++;spots+=c.count;if(c.deep)showing++
    if(c.least<tight.least)tight={least:c.least,when:`${Object.keys(moods).join(' + ')||'calm'}, ${Math.round(100*shut)}% shut, eyes ${p} up and ${y} to the side`}
  }
  pose({shut:1})
  const control=clearance(.0002)
  part.dispose()
  return {id,own:part.own.length,mixes,spots,showing,tightest_mm:+tight.least.toFixed(3),when:tight.when,control_notices:control.deep}
}

if(process.argv[1]&&import.meta.url===new URL(process.argv[1],'file://').href){
  let bad=0
  for(const id of process.argv.slice(2)){
    const r=await check(id)
    console.log(`${id}: ${r.own} own expressions. An eye shows through a lid in ${r.showing} of ${r.mixes} mixes; the closest is ${r.tightest_mm} mm (${r.when}). With eyes 0.2 mm larger the check finds ${r.control_notices} spots.`)
    if(r.showing||!r.control_notices)bad=1
  }
  process.exitCode=bad
}
