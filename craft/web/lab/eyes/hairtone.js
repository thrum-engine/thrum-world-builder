// How dark a brow hair or a lash of a given absorption looks beside bare skin, in a photograph's own light and through the film: the table by which brow_hairs.py
// turns a colour read off a photograph into pigment. On /lab/beside.html, with the photograph shown:
//   const {tones}=await import('/lab/eyes/hairtone.js'); await tones(beside,'face_second')
import * as T from 'three'
import {closeup} from '/lab/eyes/closeup.js'
import {unfilm} from '/lab/skin/film.js'

const line=Float32Array.from({length:256},(_,i)=>(i/=255)<=.04045?i/12.92:((i+.055)/1.055)**2.4)

// The film run backwards (skin/film.js): how much light it was that a picture shows as this. A photograph's colours have to be taken back through it before they say
// what share of the light something keeps.
export {unfilm}

export async function tones(beside,name,{kind='brow',steps=[.08,.16,.32,.64,1.28,2.56,5.12,8],thick=5,wide=44,tall=16,at=[31,24,8],light='Photograph',before}={}){
  const mesh=beside.stage.scene.getObjectByName('Hair '+kind),look=mesh.geometry.attributes.look,own=look.array.slice(),half=T.DataUtils.toHalfFloat,full=T.DataUtils.fromHalfFloat,n=mesh.geometry.instanceCount
  const take=async first=>{const c=await closeup(beside,name,{wide,tall,at,width:880,match:false,same:!first,light,before,steps:first?20:0}),h=c.out??c.half;return c.getContext('2d').getImageData(0,c.half+6,880,c.half).data}
  mesh.visible=false
  await take(true);const bare=await take(false),shots=[]
  mesh.visible=true
  for(const s of steps){
    for(let i=0;i<n;i++)look.array.set([half(full(own[4*i])*thick),half(s),half(s),half(s)],4*i)
    look.needsUpdate=true
    shots.push(await take(false))
  }
  look.array.set(own);look.needsUpdate=true
  // Where hairs hide the skin altogether: what the darkest hair changes most.
  const dark=shots[shots.length-1],by=[]
  for(let i=0;i<bare.length;i+=4)by.push(line[dark[i]]/Math.max(1e-3,line[bare[i]]))
  const edge=by.slice().sort((a,b)=>a-b)[Math.floor(.15*by.length)],hit=by.map((v,i)=>v<=edge?i:-1).filter(i=>i>=0)
  const middle=a=>a.sort((x,y)=>x-y)[a.length>>1]
  return {photograph:name,kind,steps,pixels:hit.length,beside_skin:shots.map(d=>[0,1,2].map(k=>+middle(hit.map(i=>line[d[4*i+k]]/Math.max(1e-3,line[bare[4*i+k]]))).toFixed(3))),skin:[0,1,2].map(k=>+middle(hit.map(i=>line[bare[4*i+k]])).toFixed(3)),
    light:shots.map(d=>{const r=hit.map(i=>{const a=unfilm([0,1,2].map(k=>line[d[4*i+k]])),b=unfilm([0,1,2].map(k=>line[bare[4*i+k]]));return a.map((v,k)=>v/b[k])});return [0,1,2].map(k=>+middle(r.map(v=>v[k])).toFixed(3))})}
}

// The same for lashes as they stand, not made thick: what the darkest strokes look like in a picture as coarse as the photograph, read the way lashes.py reads a portrait
// (Shot.of), and that for a row of absorptions. A stroke is a few thin hairs with skin between them, so it is never as dark as one broad hair of the same stuff.
export async function strokes(beside,name,{steps=[.005,.02,.04,.08,.16,.32,.64,1.28,2.56,5.12,8],wide=30,tall=9,at=[36,6,14],per=18.9,light='Photograph',before,slope=[1,2.4,4]}={}){
  const mesh=beside.stage.scene.getObjectByName('Hair lash'),look=mesh.geometry.attributes.look,own=look.array.slice(),half=T.DataUtils.toHalfFloat,n=mesh.geometry.instanceCount,W=Math.round(wide*per)
  const take=async first=>{const c=await closeup(beside,name,{wide,tall,at,width:W,match:false,same:!first,light,before,steps:first?20:0});return c.getContext('2d').getImageData(0,c.half+6,W,c.half).data}
  mesh.visible=false;await take(true);const bare=await take(false);mesh.visible=true
  const lights=d=>{const o=[];for(let i=0;i<d.length;i+=4)o.push(unfilm([line[d[i]],line[d[i+1]],line[d[i+2]]]));return o},B=lights(bare),luma=v=>.25*v[0]+.45*v[1]+.30*v[2],out=[]
  const read=d=>{
    const A=lights(d),r=A.map((v,i)=>v.map((x,k)=>x/B[i][k])),deep=r.map(v=>-luma(v.map(x=>Math.log(Math.max(x,1e-3))))),full=deep.slice().sort((a,b)=>a-b)[Math.floor(.99*deep.length)]
    const core=r.filter((v,i)=>deep[i]>.8*full),middle=k=>core.map(v=>v[k]).sort((a,b)=>a-b)[core.length>>1]
    return [0,1,2].map(k=>+middle(k).toFixed(3))
  }
  const own_=read(await take(false))
  for(const s of steps){for(let i=0;i<n;i++)look.array.set([own[4*i],half(s),half(s),half(s)],4*i);look.needsUpdate=true;out.push(read(await take(false)))}
  look.array.set(own);look.needsUpdate=true
  return {photograph:name,as_it_is:own_,light:out,steps,skin:[0,1,2].map(k=>+B.map(v=>v[k]).sort((a,b)=>a-b)[Math.floor(.6*B.length)].toFixed(3))}
}

// What one hair of a brow, standing alone, leaves of the light of what lies beneath it, for a row of absorptions: read the way brow_hairs.py reads a stroke of a
// portrait (View.widths), by how much light it takes in all and not by how dark its middle is. So few hairs are drawn that they hardly cross. `skin`: amounts of light.
export async function single(beside,name,{kind='brow',each=9,steps=[.005,.02,.04,.08,.16,.32,.64,1.28,2.56,5.12,8],wide=44,tall=16,at=[31,24,8],per=24,light='Photograph',before}={}){
  const mesh=beside.stage.scene.getObjectByName('Hair '+kind),veil=beside.stage.scene.getObjectByName(`Hair ${kind} veil`),look=mesh.geometry.attributes.look,own=look.array.slice(),half=T.DataUtils.toHalfFloat,n=mesh.geometry.instanceCount,W=Math.round(wide*per)
  const take=async first=>{const c=await closeup(beside,name,{wide,tall,at,width:W,match:false,same:!first,light,before,steps:first?20:0}),d=c.getContext('2d').getImageData(0,c.half+6,W,c.half).data,o=[];for(let i=0;i<d.length;i+=4)o.push(unfilm([line[d[i]],line[d[i+1]],line[d[i+2]]]));return o}
  const show=s=>{for(let i=0;i<n;i++)look.array.set([i%each?0:own[4*i],half(s),half(s),half(s)],4*i);look.needsUpdate=true}
  mesh.visible=false;if(veil)veil.visible=false;await take(true);const bare=await take(false);mesh.visible=true;if(veil)veil.visible=true
  const taken=[];let hit=null
  for(const s of [steps.at(-1),...steps]){show(s);const a=await take(false);hit??=a.map((v,i)=>v[2]<.9*bare[i][2]?i:-1).filter(i=>i>=0);taken.push([0,1,2].map(k=>hit.reduce((t,i)=>t+1-a[i][k]/bare[i][k],0)))}
  look.array.set(own);look.needsUpdate=true
  const [all,...rest]=taken,middle=k=>hit.map(i=>bare[i][k]).sort((a,b)=>a-b)[hit.length>>1]
  return {photograph:name,kind,steps,pixels:hit.length,leaves:rest.map(t=>t.map(v=>+(1-v/all[2]).toFixed(3))),skin:[0,1,2].map(k=>+middle(k).toFixed(3))} // beside the darkest hair, which this takes to leave nothing
}
