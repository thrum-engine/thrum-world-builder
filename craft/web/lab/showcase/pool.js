// The menu is an index of the last complete local transfer test. An
// arbitrary folder or an incomplete actor export does not qualify.
import {films} from '../animation.js'

export function availablePool(doc,people,current,body){
  const list=doc?.members
  if(!Array.isArray(list)||!body)return []
  const ids=new Set(),bodies=new Set()
  for(const item of list){
    if(!item||typeof item.id!=='string'||!/^[a-z0-9_]+(?:-[a-z0-9_]+)*-v\d+$/.test(item.id)||
       typeof item.label!=='string'||!item.label.trim()||typeof item.speech!=='boolean'||
       typeof item.body!=='string'||!item.body||ids.has(item.id)||bodies.has(item.body))return []
    ids.add(item.id);bodies.add(item.body)
  }
  const actors=list.filter(a=>people.some(p=>p.id===a.id))
  return actors.length>1&&actors.some(a=>a.id===current&&a.body===body)?actors:[]
}

export function switchActor(location,actor,{clip,watching,clothes}){
  const url=new URL(location),q=url.searchParams
  q.set('c',actor.id)
  q.delete('compare')
  if(clothes)q.set('wear',clothes)
  if(q.get('open')==='move'&&clip){
    q.set('choice',clip)
    if(watching)q.set('compare','1')
  }
  if(q.get('open')==='voice'){
    q.delete('choice')
    if(!actor.speech){q.set('open','close');q.set('choice','face')}
  }
  return url
}

export async function offerPool(title,people,person,page){
  const clips=page.part('motion')?.clips
  if(!clips?.size)return
  let doc
  try{
    const response=await fetch(films(person.id)+'pool.json',{cache:'no-cache'})
    if(!response.ok||!response.headers.get('content-type')?.includes('json'))return
    doc=await response.json()
  }catch{return}
  const body=[...clips.values()].find(c=>c.row?.source?.track_sha256)?.row.body
  const group=availablePool(doc,people,person.id,body)
  if(!group.length)return
  const name=group.find(item=>item.id===person.id).label
  const select=document.createElement('select')
  select.setAttribute('aria-label','Character')
  for(const item of group){
    select.add(new Option(item.label,item.id,false,item.id===person.id))
  }
  select.addEventListener('change',()=>{
    const actor=group.find(item=>item.id===select.value)
    if(!actor||actor.id===person.id)return
    location.assign(switchActor(location,actor,{
      clip:page.stage.clip,watching:page.reference.watching,clothes:page.part('clothing')?.wears
    }))
  })
  document.title=title.textContent=name
  title.classList.toggle('long',name.length>7)
  const holder=document.createElement('div')
  holder.className='character-choice'
  title.replaceWith(holder)
  holder.append(title,select)
  // Browser history can restore form values from the page we left.
  window.addEventListener('pageshow',()=>{select.value=person.id})
}
