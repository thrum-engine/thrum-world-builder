// The open mouth beside the photographs of her moods: every mood held in front of its own photograph's camera (moods.json), our mouth from near by, and where that piece
// lies in the photograph. For the study of the inside.
//   const S=await (await import('/lab/mouth/moods.js')).study(beside);await S.shots('tag',['Laugh','Surprise'])

import {shoot,mouth} from './beside.js'
import {send} from './close.js'

export const moods=(beside,cameras,lamp='ciara_neutral')=>async(mood,{wide=1.35,tall=1.25,w=900,at=[0,.12],seconds=1.2,weights}={})=>{
  const {stage,book}=beside,x=stage.others.expressions
  book.mood={...book[lamp in book?lamp:Object.keys(book)[0]],camera:cameras[mood],pupils:null,bald:true}
  beside.hold(true);if(x){x.life.level=0;x.hold(mood==='calm'?null:{[mood]:1})}
  const l=stage.layer('probe');for(const k in l)delete l[k];Object.assign(l,weights??{})
  await beside.show('mood');beside.hold(true);beside.settle(seconds)
  return shoot(beside,{wide,tall,w,at})
}

export async function study(beside){
  const wait=ms=>new Promise(r=>setTimeout(r,ms)),{stage}=beside
  for(let i=0;i<900&&!(stage.others.mouth?.lips&&stage.others.expressions&&stage.others.skin);i++)await wait(300)
  await wait(3000)
  const hold=moods(beside,await fetch(`/lab/mouth/${stage.id}/moods.json`).then(r=>r.json())),cave=()=>stage.others.mouth.cave
  const S={
    hold,send,near:mouth(beside),
    async shots(tag,names,o){const boxes={};for(const n of names){const q=await hold(n,o);await send(q.ours,`${tag}_${n.toLowerCase()}`);boxes[n]=q.box.map(v=>+v.toFixed(5))}return boxes},
    // Numbers of the light in the mouth, changed while the page runs.
    light({loss,bend,last,...o}){const c=cave(),u=c.uniforms;loss?.forEach((v,i)=>v&&u.mouthLoss.value[i].fromArray(v));if(bend)u.mouthBend.value.fromArray(bend);if(last)u.mouthLast.value.fromArray(last);for(const k in o)if(u[k])(u[k].value?.fromArray?u[k].value.fromArray(o[k]):u[k].value=o[k]);else c[k]=o[k]},
    // Teeth and tongue as a number of their shader: look('outgoingLight=vec3(mouthView(vMouth,normalize(vMouthNormal)));')
    async look(tag,names,code,o){
      for(const n of names){
        await hold(n,o);const off=['UpperTeethGums','LowerTeethGums','Tongue'].map(m=>stage.patch(stage.meshes[m].material,'zlook',q=>{q.fragmentShader=q.fragmentShader.replace('#include <opaque_fragment>',`{${code}}\n#include <opaque_fragment>`)}))
        beside.settle(.05);const q=shoot(beside,{wide:1.35,tall:1.25,w:900,at:[0,.12],...o});off.forEach(f=>f());await send(q.ours,`${tag}_${n.toLowerCase()}`)
      }
    }
  }
  return S
}
