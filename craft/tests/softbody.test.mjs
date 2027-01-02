import {entry} from '../web/lab/animation.js'
import {existsSync,readdirSync,readFileSync} from 'node:fs'
import {test} from 'node:test'
import assert from 'node:assert/strict'
import {open} from '../web/lab/softbody/check.mjs'
import {beats,clips,kept,parts,seen,wear} from '../web/lab/softbody/swing.mjs'

// On 30 December flesh stood still in every movement and no check had noticed. There were two reasons, and either was enough: the clips had lost
// their landings when they were smoothed, and flesh was as firm in a swing as under a hand. Here both are put back in, to see that it is noticed.
// Exercise what the viewer actually opens. A fitted release replaces a
// studio export of the same id, even when both sets are on this machine.
const web=new URL('../web/',import.meta.url)
const lab=new URL('public/lab/',web)
const json=url=>JSON.parse(readFileSync(url))
const cast=new Map()
if(existsSync(new URL('softbody/',lab))){
  for(const id of readdirSync(new URL('softbody/',lab))){
    if(existsSync(new URL(`softbody/${id}/flesh.json`,lab))&&existsSync(new URL(`motion/${id}/clips.json`,lab)))cast.set(id,lab)
  }
}
const actors=new URL('public/actors/index.json',web)
if(existsSync(actors))for(const item of json(actors))for(const old of item.aliases??[])cast.delete(old)
const releases=new URL('.local-reference/showcase/index.json',web)
if(existsSync(releases)){
  const doc=json(releases)
  for(const {id} of doc.members){
    const actor=entry(doc,id,json(new URL('public/actors/'+encodeURIComponent(id)+'/actor.json',web)))
    cast.set(id,new URL(actor.root.slice(1)+'/lab/',web))
  }
}

function perActor(name,run){
  test(name,{skip:!cast.size&&'nobody has been built on this machine'},async t=>{
    for(const [id,folder] of cast)await t.test(id,async part=>run(part,id,folder,await open(id,folder)))
  })
}
perActor('flesh that stands still is noticed',async(t,id,folder,b)=>{
  const jog=clips(id,b.head,folder).find(c=>c.name==='Jog')
  if(!jog||!b.solver.hang.some(Boolean)){t.diagnostic(`${id}: no jog to try it on, or built before flesh could swing`);return}
  const spots=parts(b)
  await wear(id,b,'sport',folder)
  const now=seen(b,jog,spots)
  assert.ok(now.lands,`the jog stops the hips with ${now.blow.toFixed(2)} g`)
  assert.deepEqual([now.still,now.far],[[],[]],`${id} jog ${JSON.stringify(now.parts)}`)
  const N=jog.frames,smooth={...jog,at:i=>{const p=jog.at(i);let y=0;for(let k=-7;k<=7;k++)y+=jog.at(((i+k)%N+N)%N).hips[1]/15;return {...p,hips:[p.hips[0],y,p.hips[2]]}}}
  assert.equal(seen(b,smooth,spots).lands,false,'a landing smoothed over a quarter of a second still counts as one')
  b.solver.set({loud:.25})
  assert.ok(seen(b,jog,spots).still.length>2,'flesh four times firmer still counts as moving')
})

// The same evening: it moved, but followed too fast to look like weight. A breast beat 5.2 times a second where people's beat 2 to 4.
perActor('a breast that follows too fast is noticed',async(t,id,folder,b)=>{
  const {solver:S}=b,chest=Object.fromEntries(Object.entries(parts(b)).filter(([k,i])=>k.startsWith('chest')&&S.hang[4*i+3]>.3))
  if(!Object.keys(chest).length){t.diagnostic(`${id}: no breast to try it on`);return}
  const now=beats(b,chest),text=JSON.stringify(now.all)
  if(!now.sure){t.diagnostic(`${id}: too small to have been measured on anybody, ${text}`);return}
  assert.ok(now.right,`${id} impulse ${text}`)
  for(let i=0;i<S.count;i++)if(S.hang[4*i+3]>.3)S.flesh[8*i]*=.53
  assert.equal(beats(b,chest).right,false,`as light as before it still counts as right: ${JSON.stringify(beats(b,chest).all)}`)
})

// Later that evening: at the bottom of a hop a breast went flat and lost four tenths of what it holds, at the top it blew up by as much. People see that it is not a mass that moves.
perActor('a breast that does not keep its volume is noticed',async(t,id,folder,b)=>{
  const {solver:S}=b,jog=clips(id,b.head,folder).find(c=>c.name==='Jog'),deep=Object.entries(parts(b)).some(([k,i])=>k.startsWith('chest')&&S.hang[4*i+3]>.3)
  if(!jog||!deep){t.diagnostic(`${id}: no jog, or no breast to try it on`);return}
  const [less,more]=kept(b,jog);assert.ok(less>-.12&&more<.12,`${less.toFixed(2)} to +${more.toFixed(2)}`)
  S.set({keep:0})
  const [flat,blown]=kept(b,jog);assert.ok(flat<-.12||blown>.12,`with nothing that keeps it: ${flat.toFixed(2)} to +${blown.toFixed(2)}`)
})
