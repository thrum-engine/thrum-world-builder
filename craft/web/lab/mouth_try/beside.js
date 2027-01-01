// The mouth alone out of beside.html, with the photograph's own camera and light: our picture goes to catch.py, and the answer says which part of the
// photograph it covers, so that crop.py can cut the same piece out of the original. For the study, and for tones.js.
//   const m=(await import('/lab/mouth/beside.js')).mouth(beside); await m('b_face','face',{light:'Photograph'})
// look shows a number of the skin's shader as a colour (look:'outgoingLight=vec3(skinGloss);'), swap tries another piece of code in it ([[from,by],...]).

import {send,sound} from './close.js'

// The photograph's own lamp with another place or strength: lamp:{az,el,E,wide,share}, share being how much of the light from all around stays.
export async function dimmed(stage,photo,{share=1,...key}){
  const {T}=stage,lamp=(await fetch(`/actors/${stage.id}/targets.json`).then(r=>r.json()))[photo].lamp,raw=Uint8Array.from(atob(lamp.dome.half),c=>c.charCodeAt(0)),h=new Uint16Array(raw.buffer),o=h.map(v=>T.DataUtils.toHalfFloat(share*T.DataUtils.fromHalfFloat(v)))
  let s='';for(const c of new Uint8Array(o.buffer))s+=String.fromCharCode(c)
  return {...lamp,key:{...lamp.key,...key},dome:{...lamp.dome,half:btoa(s)}}
}

// Our mouth and the same piece of the photograph, the size of both, the box in shares of the photograph, and where in them a point of the resting head lies.
export function shoot({stage,features,renderer,T},{wide=1.5,tall=1.1,w=1100,at=[0,0]}={}){
  const {lips}=stage.others.mouth,c=stage.camera,i=stage.skeleton.bones.findIndex(b=>b.name==='Head'),M=new T.Matrix4().multiplyMatrices(stage.skeleton.bones[i].matrixWorld,stage.skeleton.boneInverses[i])
  c.clearViewOffset();c.updateProjectionMatrix();c.updateMatrixWorld()
  const q=new T.Vector3(),place=p=>{q.copy(p).applyMatrix4(M).project(c);return [(q.x+1)/2,(1-q.y)/2]},P=c.projectionMatrix.clone().multiply(c.matrixWorldInverse)
  const pts=[...lips.rest[0],...lips.rest[1]].map(place),X=pts.map(p=>p[0]),Y=pts.map(p=>p[1]),x0=Math.min(...X),k=Math.max(...X)-x0,mx=x0+k/2+at[0]*k/2,my=(Math.min(...Y)+Math.max(...Y))/2+at[1]*k*c.aspect/2
  const box=[mx-wide*k/2,my-tall*k*c.aspect/2,wide*k,tall*k*c.aspect],size=renderer.getDrawingBufferSize(new T.Vector2()) // in shares of the picture
  const W=size.x/box[2],H=W/c.aspect,h=tall/wide*size.x // the crop fills the width of the canvas
  c.setViewOffset(W,H,box[0]*W,box[1]*H,size.x,size.y);c.updateProjectionMatrix()
  features.draw(()=>stage.render());sound(renderer)
  const canvas=()=>{const o=document.createElement('canvas');o.width=w;o.height=Math.round(w*tall/wide);return o},ours=canvas(),photo=canvas(),real=document.getElementById('real')
  ours.getContext('2d').drawImage(renderer.domElement,0,0,size.x,Math.min(size.y,h),0,0,w,ours.height*Math.min(1,size.y/h))
  photo.getContext('2d').drawImage(real,box[0]*real.naturalWidth,box[1]*real.naturalHeight,box[2]*real.naturalWidth,box[3]*real.naturalHeight,0,0,w,photo.height)
  c.clearViewOffset();c.updateProjectionMatrix()
  return {ours,photo,box,w,h:ours.height,place:p=>{q.copy(p).applyMatrix4(M).applyMatrix4(P);return [((q.x+1)/2-box[0])/box[2]*w,((1-q.y)/2-box[1])/box[3]*ours.height]}}
}

export const mouth=(beside,to)=>async(name,photo,{light='Photograph',weights,look,swap,lamp,...o}={})=>{
  const {show,stage,settle,hold}=beside
  hold(true)
  const l=stage.layer('probe');for(const k in l)delete l[k];Object.assign(l,weights??{})
  if(stage.others.expressions)stage.others.expressions.life.level=0
  await show(photo,{light});settle(.8)
  if(lamp){stage.light.borrow(await dimmed(stage,photo,lamp));await stage.light.ready;settle(1.2)}
  const off=look||swap?stage.patch(stage.body,'zlook',s=>{
    for(const [a,b] of swap??[]){if(!s.fragmentShader.includes(a))console.warn('not in the shader:',a.slice(0,50));s.fragmentShader=s.fragmentShader.replace(a,b)}
    if(look)s.fragmentShader=s.fragmentShader.replace('#include <opaque_fragment>',`{${look}}\n#include <opaque_fragment>`)
  }):null
  const {ours,box}=shoot(beside,o)
  off?.()
  await send(ours,name,to)
  return box.map(v=>+v.toFixed(5))
}
