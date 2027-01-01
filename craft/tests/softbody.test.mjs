import {existsSync,readdirSync} from 'node:fs'
import {test} from 'node:test'
import assert from 'node:assert/strict'
import {open} from '../web/lab/softbody/check.mjs'
import {beats,clips,kept,parts,seen,wear} from '../web/lab/softbody/swing.mjs'

// On 30 December flesh stood still in every movement and no check had noticed. There were two reasons, and either was enough: the clips had lost
// their landings when they were smoothed, and flesh was as firm in a swing as under a hand. Here both are put back in, to see that it is noticed.
const lab=new URL('../web/public/lab/',import.meta.url),there=f=>existsSync(new URL(f,lab))
const people=there('softbody')?readdirSync(new URL('softbody',lab)).filter(id=>there(`softbody/${id}/flesh.json`)&&there(`motion/${id}/clips.json`)):[]
test('flesh that stands still is noticed',{skip:!people.length&&'nobody has been built on this machine'},async t=>{
  for(const id of people){
    const b=await open(id),jog=clips(id,b.head).find(c=>c.name==='Jog')
    if(!jog||!b.solver.hang.some(Boolean)){t.diagnostic(`${id}: no jog to try it on, or built before flesh could swing`);continue}
    await t.test(id,async()=>{
      const spots=parts(b)
      await wear(id,b,'sport')
      const now=seen(b,jog,spots)
      assert.ok(now.lands,`the jog stops the hips with ${now.blow.toFixed(2)} g`)
      assert.deepEqual([now.still,now.far],[[],[]],JSON.stringify(now.parts))
      const N=jog.frames,smooth={...jog,at:i=>{const p=jog.at(i);let y=0;for(let k=-7;k<=7;k++)y+=jog.at(((i+k)%N+N)%N).hips[1]/15;return {...p,hips:[p.hips[0],y,p.hips[2]]}}}
      assert.equal(seen(b,smooth,spots).lands,false,'a landing smoothed over a quarter of a second still counts as one')
      b.solver.set({loud:.25})
      assert.ok(seen(b,jog,spots).still.length>2,'flesh four times firmer still counts as moving')
    })
  }
})

// The same evening: it moved, but followed too fast to look like weight. A breast beat 5.2 times a second where people's beat 2 to 4.
test('a breast that follows too fast is noticed',{skip:!people.length&&'nobody has been built on this machine'},async t=>{
  for(const id of people){
    const b=await open(id),{solver:S}=b,chest=Object.fromEntries(Object.entries(parts(b)).filter(([k,i])=>k.startsWith('chest')&&S.hang[4*i+3]>.3))
    if(!Object.keys(chest).length){t.diagnostic(`${id}: no breast to try it on`);continue}
    const now=beats(b,chest),text=JSON.stringify(now.all)
    if(!now.sure){t.diagnostic(`${id}: too small to have been measured on anybody, ${text}`);continue}
    assert.ok(now.right,text)
    for(let i=0;i<S.count;i++)if(S.hang[4*i+3]>.3)S.flesh[8*i]*=.53
    assert.equal(beats(b,chest).right,false,`as light as before it still counts as right: ${JSON.stringify(beats(b,chest).all)}`)
  }
})

// Later that evening: at the bottom of a hop a breast went flat and lost four tenths of what it holds, at the top it blew up by as much. People see that it is not a mass that moves.
test('a breast that does not keep its volume is noticed',{skip:!people.length&&'nobody has been built on this machine'},async t=>{
  for(const id of people){
    const b=await open(id),{solver:S}=b,jog=clips(id,b.head).find(c=>c.name==='Jog'),deep=Object.entries(parts(b)).some(([k,i])=>k.startsWith('chest')&&S.hang[4*i+3]>.3)
    if(!jog||!deep){t.diagnostic(`${id}: no jog, or no breast to try it on`);continue}
    const [less,more]=kept(b,jog);assert.ok(less>-.12&&more<.12,`${less.toFixed(2)} to +${more.toFixed(2)}`)
    S.set({keep:0})
    const [flat,blown]=kept(b,jog);assert.ok(flat<-.12||blown>.12,`with nothing that keeps it: ${flat.toFixed(2)} to +${blown.toFixed(2)}`)
  }
})
