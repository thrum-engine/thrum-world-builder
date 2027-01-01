// Measurements are display values, never a photorealism score. Route authors
// decide what must still be readable after a move, a storm or a sunset.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import Ajv from 'ajv'
import sharp from 'sharp'
import {sha} from '../files.mjs'
import {choice,hash,id,list,natural,object,range,text,tuple} from '../schema-types.mjs'

const unit=range(0,1)
export const meterSchema=object({
  area:tuple(4,unit),median:tuple(2,unit),minContrast:unit,maxClipped:unit
})
const pin=object({at:tuple(2,unit),frame:id,tick:natural,image:hash,
  decision:choice('change','keep','question'),note:{...text,maxLength:900}},
  ['at','frame','tick','image','decision','note'])
export const feedbackSchema=object({schema:{const:1},visit:id,route:hash,
  notes:{...list(pin,1),maxItems:48}},['schema','visit','route','notes'])
const valid=new Ajv({strict:true,ownProperties:true}).compile(feedbackSchema)

export function checkMeter({area:[l,t,r,b]=[0,0,1,1],median:[min,max]=[0,1]}={}) {
  assert(l<r&&t<b&&min<=max,'Choose [left,top,right,bottom] and ascending brightness limits')
}

export async function meter(image,limits={}) {
  checkMeter(limits)
  const {area=[0,0,1,1],median:[lo,hi]=[0,1],minContrast=0,maxClipped=1}=limits
  const {data,info:{width,height}}=await sharp(image).removeAlpha().toColourspace('srgb').raw().toBuffer({resolveWithObject:true})
  const [x0,y0,x1,y1]=area.map((v,i)=>(i>1?Math.ceil:Math.floor)(v*(i%2?height:width)))
  const count=(x1-x0)*(y1-y0),bins=new Uint32Array(256)
  for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++) {
    const i=3*(y*width+x)
    bins[Math.round(.2126*data[i]+.7152*data[i+1]+.0722*data[i+2])]++
  }
  function quantile(q){
    let target=Math.ceil(count*q)
    for(let i=0;i<256;i++)if((target-=bins[i])<=0)return +(i/255).toFixed(4)
    throw new Error('Empty frame')
  }
  const median=quantile(.5),dark=quantile(.05),bright=quantile(.95)
  const clipped=+(bins.slice(252).reduce((a,b)=>a+b)/count).toFixed(5)
  const issues=[]
  if(median<lo)issues.push('dark')
  if(median>hi)issues.push('bright')
  if(bright-dark<minContrast)issues.push('flat')
  if(clipped>maxClipped)issues.push('highlights')
  return {area,dark,median,bright,clipped,issues}
}

// Bind pins to the checked recipe, executable layout and the actual route.
// Picking an earlier frame is safe only when the game accepted that tick.
// The renderer can vary between submissions, so retain both image digests.
export function routeKey({name,target,plan,delivery}) {
  return sha(JSON.stringify([name,target,plan,delivery]))
}

export function aim(receipt,feedback) {
  const plan=structuredClone(receipt.plan)
  if(!feedback)return plan
  assert(valid(feedback),'Invalid review notes '+JSON.stringify(valid.errors))
  assert(feedback.visit===receipt.name&&feedback.route===routeKey(receipt),
    'The notes belong to another delivery, route or device. Revisit it before moving any marks.')
  for(const frame of plan.frames)frame.points=[]
  let last=-1
  for(const note of feedback.notes){
    const i=plan.frames.findIndex(row=>row.id===note.frame)
    assert(i!==-1,'No frame '+note.frame)
    plan.frames[i].points.push(note.at)
    last=Math.max(last,i)
  }
  plan.frames.length=last+1
  return plan
}

export function replies(frames,feedback,origins={}) {
  const used=new Map()
  return feedback.notes.map(note=>{
    const f=frames.find(row=>row.id===note.frame)
    assert(f.tick===note.tick,'The game reached a different tick at '+note.frame+'. Read the new frame before changing anything.')
    const i=used.get(f.id)??0
    used.set(f.id,i+1)
    const {pixel,identity:{at,says,things=[],known}={}}=f.picks[i]
    const thingsHere=things.map(({kind,system,asset,logical_id,material,made})=>{
      const owner=made?.file==='src/rules/world.rs'?origins[made.line]:undefined
      return {kind,system,asset,logical_id,material,made,owner}
    }).filter(row=>row.kind||row.asset||row.owner||row.logical_id||row.system)
      .sort((a,b)=>Number(!!(b.owner||b.logical_id))-Number(!!(a.owner||a.logical_id))).slice(0,6)
    return {...note,pixel,hit:at,known,things:thingsHere,says,matchedImage:f.sha256===note.image,observed:f.sha256}
  })
}

export function gallery(folder,receipt) {
  const {name,target,frames,plan}=receipt
  const data={name,target,scene:plan.scene,route:routeKey(receipt),frames:frames.map(f=>({
    id:f.id,title:f.title,file:f.file,tick:f.tick,meter:f.meter,image:f.sha256,
    notes:f.picks.map(p=>({at:p.pixel.map((v,i)=>v/(p.extent[i]-1)),title:p.identity?.says??'Unknown surface'}))
  }))}
  for(const frame of data.frames)assert(/^[a-z][a-z0-9-]*\.png$/.test(frame.file),'Invalid review image')
  const template=readFileSync(new URL('./review.html',import.meta.url),'utf8')
  const body=template.replace('/*RECORD*/null',()=>JSON.stringify(data).replaceAll('<','\\u003c'))
  const file=join(folder,'review.html')
  writeFileSync(file,body,{flag:'wx'})
  return file
}
