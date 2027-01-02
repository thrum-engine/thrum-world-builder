import {folders,absent} from '../speech/recordings.js'

import {family} from '../cast.js'
export {displayName,family,selectActor} from '../cast.js'

// Only camera-matched head photographs. Studio exports prefix the front portrait with the actor key.
// A face is compared with the picture it was built from, the one somebody was cast with. Pictures of the hair were drawn again from that one, and each time the face came out a little different:
// where there is a casting picture they are there for the hair alone, and say so.
export function portraits(id,book){
  const usable=k=>book[k]?.lamp&&book[k].picture&&book[k].camera
  const of=key=>[key,family(id)+'_'+key,id+'_'+key].find(usable)
  const cast=of('cast'),side=family(id)+'_side'
  // Only the paired profile published by the face fit belongs here.
  // A generic side view can refer to an unrelated turnaround.
  const profile=cast&&usable(side)&&book[side].view==='side'&&book[side].picture==='targets/'+side+'.jpg'
  return [
    [cast,'Casting picture'],[profile&&side,'Profile'],
    [of('hair_front'),cast?'Hair, front':'Front'],[of('face'),'Close'],[of('head'),'In a room'],
    [of('hair_front_west'),cast?'Hair, left':'Her left'],[of('hair_front_east'),cast?'Hair, right':'Her right']
  ].flatMap(([id,name])=>id?[{id,name}]:[])
}

// A target can be indexed before its picture arrives. Never give the
// viewer a framing until the matching image has actually decoded.
export async function openingPortrait(choices,put){
  for(const [i,{id}] of choices.entries()){
    try{
      await put(id)
      return choices.slice(i)
    }catch(error){
      console.warn('Could not open the portrait '+id,error)
    }
  }
  return []
}

// Some builds have a rig and a base layer before they have a voice, clothes or a facial performance.
// Skip only a known absence. A network fault, a refused HEAD or a corrupt file must still reach Features.
export async function available(id,topics,request=fetch){
  const files={
    mouth:['average.json'],softbody:['flesh.json'],clothing:['wardrobe.json','outfit.json'],
    expressions:['face.json'],speech:['speech.json']
  }
  async function check(topic,file){
    try{
      for(const key of topic==='speech'?folders(id):[id]){
        const r=await request('/lab/'+topic+'/'+encodeURIComponent(key)+'/'+file,{method:'HEAD',cache:'no-cache'})
        if(!absent(r))return true
      }
      return false
    }catch{return true}
  }
  const found=await Promise.all(topics.map(async topic=>{
    if(!files[topic])return true
    for(const file of files[topic])if(await check(topic,file))return true
    return false
  }))
  return topics.filter((_,i)=>found[i])
}

export function readyChapters(all,p){
  const loaded=topic=>!!p.part(topic)
  const enabled={
    photo:!!p.portraits.length,pose:!!p.part('expressions')?.own?.length,feel:loaded('expressions')||loaded('living'),
    voice:!!p.part('speech')?.lines?.length,move:!!p.stage.clips?.length,
    wear:!!p.part('clothing')?.sets?.length,hair:!!p.part('hair')?.fingers,inside:!!p.layers.list.length
  }
  return all.filter(c=>enabled[c.id]!==false)
}

export function optionsFor(c,p){
  const choices=typeof c.options==='function'?c.options(p):c.options
  if(c.id==='close')return choices.filter(o=>!['skin','eyes','mouth','hair'].includes(o.id)||p.part(o.id))
  if(c.id==='wear')return choices.filter(o=>o.id==='turn'||p.part('clothing')?.sets?.some(s=>s.id===o.id))
  if(c.id==='feel')return choices.filter(o=>{
    const blood=o.title==='Blood and breath'||o.id?.startsWith('body ')
    return blood?!!p.part('living'):!!p.part('expressions')
  })
  return choices
}
