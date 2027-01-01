// Reuse Grove's board and support fitter. A quay differs from an inland
// crossing only at the seaward end, where a boat replaces a dry landing.
import assert from 'node:assert/strict'
import {walkway} from '../walkway.mjs'
import {makeWalkway} from '../walkway-mesh.mjs'
import {decodeProp} from '../prop.mjs'
import {symbol} from './syntax.mjs'

export async function makeDeck(recipe,stock,ground,grid,player) {
  const {id,boards,support,guard,...span} = recipe
  symbol(id)
  const [x0,z0,x1,z1]=grid.bounds
  const inside = ([x,z])=>x>=x0&&x<=x1&&z>=z0&&z<=z1
  const member = id=>symbol(id)+'.glb'
  const {kit:timber,...supports}=support
  const {kit:post,rail,...rails}=guard??{}
  const {kit:beam,...sections}=rail??{}
  const f = walkway({...span,id,kind:'walkway',asset:boards.map(member),
    support:{...supports,asset:member(timber)},
    guard:guard?{...rails,asset:member(post),rail:{...sections,asset:member(beam)}}:undefined
  },[],inside)
  const read = id=>decodeProp(stock.kit(id).mesh())
  const guards = guard?{post:await read(guard.kit),rail:await read(guard.rail.kit)}:undefined
  const {model,piles,braces,ties,maxError} = await makeWalkway(f,await Promise.all(boards.map(read)),
    await read(support.kit),Infinity,guards)
  const [x,z] = f.points[0]
  const last = f.runs.at(-1), [u,w] = f.points.at(-1)
  const top = last.level + last.rise * (last.count - 1)
  const firstStep = Math.abs(f.runs[0].level-ground(x,z))
  const lastStep = Math.abs(top-ground(u,w))
  const step = Math.max((recipe.from??'land')==='land'?firstStep:0,(recipe.landing??'land')==='land'?lastStep:0,...f.runs.map(r=>Math.abs(r.rise)))
  assert(step <= player.stepHeight, id+' step '+step+' exceeds '+player.stepHeight+' m')
  const minSeat = Math.min(...piles.map(({foot:{x,z},base})=>ground(x,z)-base))
  assert(minSeat>0,id+' has a pile above the bed by '+(-minSeat)+' m')
  return {id,bytes:model.bytes,at:[x,0,z],start:[x,f.runs[0].level,z],end:[u,top,w],
    survey:{levels:recipe.levels,runs:f.runs,points:recipe.points,width:recipe.width,tread:recipe.tread,boardGap:recipe.boardGap??0,
      from:recipe.from??'land',landing:recipe.landing??'land',piles:piles.length,braces,ties,maxError,firstStep,lastStep,minSeat,step,triangles:model.triangles}}
}
