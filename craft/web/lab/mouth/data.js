import {animationRoot} from '../animation.js'
// One character's mouth as thrum_pipeline/sculpt/joint/mouth_data.py wrote it.

const KINDS={uint8:Uint8Array,uint16:Uint16Array,uint32:Uint32Array,float32:Float32Array}

export async function loadMouth(id,teeth){
  const folder=`${animationRoot(id)}/lab/mouth/${id}/`,base=folder+teeth,
    say=()=>new Error(`The mouth of “${id}” has not been built (${teeth} teeth). Run thrum_pipeline.sculpt.joint.mouth_data.`)
  const [a,b]=await Promise.all([fetch(base+'.json',{cache:'no-cache'}),fetch(base+'.bin',{cache:'no-cache'})]).catch(()=>{throw say()})
  if(!a.ok||!b.ok||/html/.test(a.headers.get('content-type')??''))throw say()
  const about=await a.json(),raw=await b.arrayBuffer(),out={about}
  for(const [k,{type,shape,at}] of Object.entries(about.arrays))out[k]=new KINDS[type](raw,at,shape.reduce((p,n)=>p*n,1))
  if(about.lips)out.lips=await fetch(folder+'lips.png',{cache:'no-cache'}).then(r=>r.ok&&/image/.test(r.headers.get('content-type')??'')?r.blob():null).then(b=>b&&createImageBitmap(b,{premultiplyAlpha:'none',colorSpaceConversion:'none'})).catch(()=>null)
  const own=name=>fetch(folder+name+'.json',{cache:'no-cache'}).then(r=>r.ok&&/json/.test(r.headers.get('content-type')??'')?r.json():null).catch(()=>null)
  if(out.lips)out.portrait=await own('portrait')
  // The local animation package includes the registered portrait. The
  // following optional studio studies are outside that measured set.
  if(animationRoot(id))return out
  out.films=await own('films')
  out.shade=await own('shade') // this person's enamel, and gum if somebody measured it, in a film of a held smile (workspace/studies/teeth/tools/shade.py)
  out.turned=await own('turned') // moments of films in which the head turns: how far the jaw is open in a mood that is held (workspace/studies/teeth/tools/turned.py)
  return out
}
