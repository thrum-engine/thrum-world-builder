// Fetch a character with an honest progress bar: the small copy when there is a fresh one, the published file otherwise.
// thrum_pipeline.sculpt.joint.playground makes the small copies.

import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {selectAnimation} from './animation.js'
import {tissueFor} from './tissue.js'
import {inflate,openShared,unpack} from './unpack.js'

// Counts bytes as they arrive. Several files share one bar.
export class Meter{
  constructor(report){this.report=report;this.parts=[]}
  async fetch(url,guess=1e6){
    const part={have:0,all:guess}
    this.parts.push(part)
    const r=await fetch(url,{cache:'no-cache'})
    if(!r.ok||/text\/html/.test(r.headers.get('content-type')??''))throw new Error(`${url} is missing`)
    if(!r.headers.get('content-encoding'))part.all=+r.headers.get('content-length')||guess
    const chunks=[],reader=r.body.getReader()
    for(;;){
      const {done,value}=await reader.read()
      if(done)break
      chunks.push(value);part.have+=value.length;part.all=Math.max(part.all,part.have)
      this.tell()
    }
    part.all=part.have
    this.tell()
    const out=new Uint8Array(part.have)
    let o=0
    for(const c of chunks){out.set(c,o);o+=c.length}
    return out
  }
  tell(){const have=this.parts.reduce((s,p)=>s+p.have,0),all=this.parts.reduce((s,p)=>s+p.all,0);this.report(have/all,have)}
}

const json=url=>fetch(url,{cache:'no-cache'}).then(r=>r.ok&&!/text\/html/.test(r.headers.get('content-type')??'')?r.json():null).catch(()=>null)
const HOME='/lab/playground/'

// The full actor has the same response as a packed one. Sculpting a different
// person changes positions and weights, while ordered texture corners stay fixed.
export async function responseFor(uv,request=fetch){
  const a=uv?.array
  if(!globalThis.crypto?.subtle||!uv?.count||uv.itemSize!==2||uv.isInterleavedBufferAttribute||!(a instanceof Float32Array))return null
  try{
    const hash=new Uint8Array(await crypto.subtle.digest('SHA-256',a))
    const key=Array.from(hash,v=>v.toString(16).padStart(2,'0')).join('')
    const r=await request(HOME+'touch-'+key+'.bin',{cache:'no-cache'})
    if(!r.ok||/html/.test(r.headers.get('content-type')??''))return null
    const mm=await inflate(new Uint8Array(await r.arrayBuffer()))
    if(mm.length===uv.count&&mm.every(x=>x===255||x>=1&&x<=60)&&mm.some(x=>x!==255))return mm
  }catch(e){console.warn('The touch response could not be opened',e)}
  return null
}

// One worker keeps what all characters share, so the second one opens faster.
let worker=null,turns=0
const known=new Set(),shared=new Map() // by name: characters packed at different times can lean on different files
const waiting=new Map()
function hire(){
  if(worker!==null)return worker
  try{
    worker=new Worker(new URL('./unpack-worker.js',import.meta.url),{type:'module'})
    worker.onmessage=({data})=>{
      const w=waiting.get(data.turn)
      if(data.error){waiting.delete(data.turn);w?.no(new Error(data.error));w?.table(null)}
      else if(data.tables){waiting.delete(data.turn);w?.table(data.tables)}
      else w?.yes(data)
    }
    worker.onerror=e=>{worker=false;known.clear();for(const w of waiting.values()){w.no(new Error(e.message||'the unpacking worker stopped'));w.table(null)}waiting.clear()}
  }catch{worker=false}
  return worker
}
async function open(info,bin,common){
  const name=info.shared??'shared'
  if(hire()){
    const turn=++turns
    let table
    const tables=new Promise(r=>{table=r})
    try{const out=await new Promise((yes,no)=>{waiting.set(turn,{yes,no,table});worker.postMessage({turn,info,bin,common,name})});known.add(name);return {...out,tables}}
    catch(e){console.warn('unpacking on the page instead',e)}
  }
  if(!shared.has(name)){const c=common??{info:await json(HOME+name+'.json'),bin:new Uint8Array(await (await fetch(HOME+name+'.bin')).arrayBuffer())};shared.set(name,openShared(c.info,await inflate(c.bin)))}
  const extra={},all=shared.get(name)
  return {glb:unpack(info,await inflate(bin),all,extra),give:all.GIVE??null,...extra}
}

async function light({id,tier,meter,info}){
  const path=`${HOME}${id}/`,names=info.gltf.images.map(i=>i.uri),size=f=>Object.values(info.pictures).flat().length&&(info.pictures[f.replace(/-\d+\.webp$/,'')]?.[0].bytes??1e5)
  const name=info.shared??'shared',need=!known.has(name)&&!shared.has(name)
  const [bin,common,...pictures]=await Promise.all([meter.fetch(path+'pack.bin',info.bytes),need?Promise.all([json(HOME+name+'.json'),meter.fetch(HOME+name+'.bin',6e5)]).then(([info,bin])=>({info,bin})):null,...names.map(n=>meter.fetch(path+n,size(n)))])
  const t0=performance.now(),{glb,give,suit,tables}=await open(info,bin,common),t1=performance.now()
  const manager=new T.LoadingManager(),urls=new Map(names.map((n,i)=>[path+n,URL.createObjectURL(new Blob([pictures[i]],{type:'image/webp'}))]))
  manager.setURLModifier(u=>urls.get(u)??u)
  const gltf=await new GLTFLoader(manager).parseAsync(glb,path)
  for(const u of urls.values())URL.revokeObjectURL(u)
  const spent={unpack:t1-t0,build:performance.now()-t1}
  // Large pictures come once the character is on screen. Each entry: a texture's name and where its larger self is.
  const larger=tier==='phone'?[]:names.map(n=>n.match(/^(.*)-(\d+)\.webp$/)).filter(Boolean).map(([,stem,s])=>({stem,big:info.pictures[stem]?.at(-1).size,s:+s})).filter(x=>x.big>x.s).map(x=>({name:x.stem,url:`${path}${x.stem}-${x.big}.webp`}))
  return {gltf,give:give?new Uint8Array(give):null,suit,larger,spent,tables}
}

// MiniMax draws a shaved head rounder than the same person with their hair, and form.py gives the face the form it has with hair. Beside a picture of the shaved head that is taken back, or
// every step that compares the two would paint the difference onto the skin. The file is written with the character, actor.py; without it there is nothing to take back.
export async function shaved(scene,path){
  const r=await fetch(path+'shaved.bin',{cache:'no-cache'}).catch(()=>null);if(!r?.ok||/html/.test(r.headers.get('content-type')??''))return 0
  const b=await r.arrayBuffer(),n=new Uint32Array(b,0,1)[0];if(b.byteLength!==4+28*n)throw new Error(`${path}shaved.bin is damaged. Run thrum_pipeline.sculpt.joint.actor again`)
  const at=new Uint32Array(b,4,n),by=new Float32Array(b,4+4*n,3*n),lean=new Float32Array(b,4+16*n,3*n);let body=null
  scene.traverse(m=>{if(m.isMesh&&m.name==='Body')body??=m})
  const P=body?.geometry.attributes.position,N=body?.geometry.attributes.normal;if(!P||at.at(-1)>=P.count)throw new Error(`${path}shaved.bin belongs to another body`)
  for(let i=0;i<n;i++){
    const v=at[i],q=[0,1,2].map(c=>N.getComponent(v,c)+lean[3*i+c]),l=Math.hypot(...q)||1
    for(let c=0;c<3;c++){P.setComponent(v,c,P.getComponent(v,c)+by[3*i+c]);N.setComponent(v,c,q[c]/l)}
  }
  P.needsUpdate=N.needsUpdate=true;return n
}

export async function loadCharacter({id,path,tier,progress}){
  const selected=await selectAnimation(id,location.hostname),root=selected?.root??''
  path=root+path
  const full=!!selected||new URLSearchParams(location.search).has('full'),meter=new Meter(progress),start=performance.now(),flesh=Promise.all([json(path+'flesh.json'),meter.fetch(path+'flesh.bin',4e5).catch(()=>null)])
  const [about,info]=await Promise.all([json(path+'actor.json').then(a=>a??{}),full?null:json(`${HOME}${id}/pack.json`)])
  let got=null,note='',source=about.sha256
  if(info?.format===1&&(!about.sha256||info.source===about.sha256)){
    try{got={...await light({id,tier,meter,info}),source:'light'}}catch(e){console.error(e);note='The small copy could not be opened, so the full file was loaded.'}
  }else if(info)note='The character has changed since its small copy was made, so the full file was loaded.'
  else if(!full)note='There is no small copy of this character yet, so the full file was loaded.'
  if(note)console.warn(`${id}: ${note} Run thrum_pipeline.sculpt.joint.playground ${id}`)
  if(!got){
    const bytes=await meter.fetch(path+'character.glb',68e6),gltf=await new GLTFLoader().parseAsync(bytes.buffer,path)
    if(globalThis.crypto?.subtle&&source){
      const hash=await crypto.subtle.digest('SHA-256',bytes)
      source=Array.from(new Uint8Array(hash),v=>v.toString(16).padStart(2,'0')).join('')
    }
    if(selected&&(source!==selected.body||source!==about.sha256))throw Error('Fitted model differs from its animation build')
    const give=await responseFor(gltf.scene.getObjectByName('Body')?.geometry?.attributes.uv,(url,opts)=>fetch(root+url,opts))
    if(!give)console.warn(`${id}: no response for this surface, using joint estimates. Run thrum_pipeline.sculpt.joint.playground --touch-only`)
    got={gltf,give,larger:[],source:'full'}
  }
  if(new URLSearchParams(location.search).get('head')==='shaved')await shaved(got.gltf.scene,path)
  const skin=got.gltf.scene.getObjectByName('Body')
  if(skin){
    if(selected)skin.userData.lidSource=root+'/lab/eyes/'+id+'/lids'
    const material=await tissueFor(root+HOME+'tissue-'+id+'.bin',source??info?.source,skin.geometry.attributes.position.count)
    if(selected&&!material)throw Error('Missing tissue for the fitted skeleton')
    if(material)skin.userData.tissue=material
  }
  const [head,bin]=await flesh
  const all=performance.now()-start,spent={fetch:all-(got.spent?.unpack??0)-(got.spent?.build??0),...got.spent}
  return {...got,spent,note,about,flesh:head&&bin?{head,bin:bin.buffer}:null}
}

// Swap a texture for its larger version without a gap.
export async function enlarge(texture,url){
  const blob=await (await fetch(url)).blob(),image=await createImageBitmap(blob,{imageOrientation:'none',premultiplyAlpha:'none',colorSpaceConversion:'none'})
  texture.dispose() // the old one has a fixed size on the graphics card
  texture.image=image
  texture.needsUpdate=true
}
