// A speaker may have multiple rig versions in the same studio. Earlier
// releases kept only a single unversioned recording for the speaker.
export const speaker=id=>id.replace(/-v\d+$/,'')
export const folders=id=>[...new Set([id,speaker(id)])]
export const absent=r=>r.status===404||r.status===410||r.ok&&/text\/html/i.test(r.headers.get('content-type')??'')

export async function recording(id,request=fetch){
  const person=speaker(id)
  for(const folder of folders(id)){
    const r=await request('/lab/speech/'+encodeURIComponent(folder)+'/speech.json',{cache:'no-cache'})
    if(absent(r))continue
    if(!r.ok)throw Error('Could not load speech for '+id+' ('+r.status+')')
    const script=await r.json()
    if(!Array.isArray(script.takes)||script.character!=null&&script.character!==person)
      throw Error('Wrong recording for '+id)
    const b=script.binding
    if(folder!==person||b){
      if(script.character!==person||b?.actor!==id||!/^[a-f0-9]{64}$/.test(b?.rest_sha256??''))
        throw Error('The performance was fitted to a different rig than '+id)
    }
    return {folder,script}
  }
  return null
}

