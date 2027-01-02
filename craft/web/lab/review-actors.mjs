// The command-line reviews must read the same skeleton, motion, wardrobe and
// speech as the viewer. An isolated build may have fixtures but no menu yet.
import {existsSync,readdirSync,readFileSync} from 'node:fs'
import {entry} from './animation.js'
import {requireActor} from './cast.js'

const here=new URL('../',import.meta.url)
const json=url=>JSON.parse(readFileSync(url))
function fixtures(web){
  const ids=new Set()
  for(const name of ['actors','lab/softbody']){
    const dir=new URL('public/'+name+'/',web)
    if(existsSync(dir))for(const item of readdirSync(dir,{withFileTypes:true}))if(item.isDirectory())ids.add(item.name)
  }
  return [...ids].map(id=>({id}))
}

export function reviewCast(web=here){
  const index=new URL('public/actors/index.json',web)
  const people=existsSync(index)?json(index):fixtures(web)
  const path=new URL('.local-reference/showcase/index.json',web)
  const catalogue=existsSync(path)?json(path):null
  return people.map(person=>{
    const {id}=person
    if(!/^[a-zA-Z0-9_-]+$/.test(id))throw Error('Invalid actor id')
    const about=new URL('public/actors/'+id+'/actor.json',web)
    const fitted=catalogue&&entry(catalogue,id,existsSync(about)?json(about):null)
    const root=new URL(fitted?fitted.root.slice(1)+'/':'public/',web)
    return {...person,model:new URL('actors/'+id+'/',root),lab:new URL('lab/',root)}
  })
}

export const reviewActor=(id,web)=>requireActor(reviewCast(web),id)
