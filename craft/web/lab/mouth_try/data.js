// One character's mouth as thrum_pipeline/sculpt/joint/mouth_data.py wrote it.
import {mark,unpack} from './jaw.js'

const KINDS={uint8:Uint8Array,uint16:Uint16Array,uint32:Uint32Array,float32:Float32Array}

export async function loadMouth(id,teeth){
  const trial=/^[a-z]+$/.exec(new URLSearchParams(globalThis.location?.search??'').get('mouth')??'')?.[0],has=u=>fetch(u,{method:'HEAD',cache:'no-cache'}).then(r=>r.ok&&!/html/.test(r.headers.get('content-type')??'')).catch(()=>false)
  const base=`/lab/mouth/${id}/${trial&&await has(`/lab/mouth/${id}/${trial}/${teeth}.json`)?trial+'/':''}${teeth}`, // teeth of a trial's own, if it has any
    say=()=>new Error(`The mouth of “${id}” has not been built (${teeth} teeth). Run thrum_pipeline.sculpt.joint.mouth_data.`)
  const [a,b]=await Promise.all([fetch(base+'.json',{cache:'no-cache'}),fetch(base+'.bin',{cache:'no-cache'})]).catch(()=>{throw say()})
  if(!a.ok||!b.ok||/html/.test(a.headers.get('content-type')??''))throw say()
  const about=await a.json(),raw=await b.arrayBuffer(),out={about}
  for(const [k,{type,shape,at}] of Object.entries(about.arrays))out[k]=new KINDS[type](raw,at,shape.reduce((p,n)=>p*n,1))
  if(about.lips)out.lips=await fetch(`/lab/mouth/${id}/lips.png`,{cache:'no-cache'}).then(r=>r.ok&&/image/.test(r.headers.get('content-type')??'')?r.blob():null).then(b=>b&&createImageBitmap(b,{premultiplyAlpha:'none',colorSpaceConversion:'none'})).catch(()=>null)
  const own=async name=>{for(const at of trial?[trial+'/','']:['']){const r=await fetch(`/lab/mouth/${id}/${at}${name}.json`,{cache:'no-cache'}).then(r=>r.ok&&/json/.test(r.headers.get('content-type')??'')?r.json():null).catch(()=>null);if(r)return r}return null}
  if(out.lips)out.portrait=await own('portrait')
  out.shade=await own('shade') // this person's enamel, and gum if somebody measured it, in a film of a held smile (workspace/studies/teeth/tools/shade.py)
  out.turned=await own('turned') // moments of films in which the head turns: how far the jaw is open in a mood that is held (workspace/studies/teeth/tools/turned.py)
  // What was learned from this person's films, or else the films to learn from.
  if(!/[?&]learn\b/.test(globalThis.location?.search??'')){for(const at of trial?[trial+'/','']:['']){out.learned=await fetch(`/lab/mouth/${id}/${at}learned.bin`,{cache:'no-cache'}).then(r=>r.ok&&/octet|binary/.test(r.headers.get('content-type')??'octet')?r.arrayBuffer():null).then(b=>b&&unpack(b)).catch(()=>null);if(out.learned)break}}
  if(out.learned&&out.learned.of!==mark(out)){console.warn(`What the lips of “${id}” learned belongs to another mouth and is worked out again, which takes a while. Run thrum_pipeline.sculpt.joint.mouth_learn.`);out.learned=null}
  if(!out.learned)out.films=await own('films')
  return out
}
