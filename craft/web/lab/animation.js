// Select one immutable build before opening a stage. All the delayed
// requests for clothing, movement, dialogue and films use that version.
// Studio portraits and rendering keep their usual paths.
const local='/.local-reference/showcase/'
const sha=value=>typeof value==='string'&&/^[a-f0-9]{64}$/.test(value)
const active=new Map()
export const animationRoot=id=>active.get(id)?.root??''
export const films=id=>animationRoot(id)?animationRoot(id)+'/films/':'/.local-reference/'

function member(doc,id){
  if(doc?.version!==1||!sha(doc.release)||!Array.isArray(doc.members))throw Error('Invalid local animation catalogue')
  const rows=doc.members.filter(row=>row?.id===id)
  if(!rows.length)return null
  const actor=rows[0],recordings=actor.recordings
  if(rows.length!==1||!sha(actor.body)||!sha(actor.studio)||typeof actor.speech!=='boolean'||
    !recordings||typeof recordings!=='object'||Array.isArray(recordings)||!Object.keys(recordings).length||
    Object.entries(recordings).some(([name,track])=>!name||!sha(track)))throw Error('Invalid animation binding for '+id)
  return actor
}

export function entry(doc,id,studio){
  const actor=member(doc,id)
  if(!actor)return null
  if(actor.studio!==studio?.sha256)throw Error('The studio model has changed. Rebuild the animation library for '+id+'.')
  const partners=doc.members.filter(row=>row?.speech===true&&typeof row.id==='string'&&row.id!==id).map(row=>row.id)
  return Object.freeze({...actor,recordings:Object.freeze({...actor.recordings}),partners:Object.freeze(partners),
    root:local+doc.release,release:doc.release})
}

export async function selectAnimation(id,host,request=fetch){
  if(!['localhost','127.0.0.1','[::1]'].includes(host))return null
  if(active.has(id))return active.get(id)
  const get=path=>request(path,{cache:'no-store'})
  const reply=await get(local+'index.json')
  if(reply.status===404||reply.ok&&/text\/html/.test(reply.headers.get('content-type')??''))return null
  if(!reply.ok)throw Error('Cannot read the local animation catalogue')
  const doc=await reply.json()
  if(!member(doc,id))return null
  const model=await get('/actors/'+encodeURIComponent(id)+'/actor.json')
  if(!model.ok)throw Error('Missing studio model for '+id)
  const choice=entry(doc,id,await model.json())
  active.set(id,choice)
  return choice
}

export function checkAnimation(selected,stage){
  if(!selected)return
  const {motion,eyes,softbody,clothing,expressions,mouth,speech}=stage.others
  if(stage.id!==selected.id||stage.about?.sha256!==selected.body||!eyes||!softbody||!clothing||!expressions||!mouth||
     selected.speech&&!speech?.lines?.length)throw Error('The fitted character did not load completely')
  // An embedded clip can have the same name as a film. Check the
  // actual source track on the rig before the visitor sees it.
  for(const [name,track] of Object.entries(selected.recordings)){
    const row=motion?.clips?.get(name)?.row
    if(row?.body!==selected.body||row.source?.track_sha256!==track)throw Error('Missing measured motion '+name)
  }
}
