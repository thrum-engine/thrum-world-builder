// Looks into the skin's shader from beside.html, for tests only.
//   const p=await import('/lab/skin/probe.js'); await p.ready(); await p.panels('d',['sky0*.4','lamp0*.4'])
import {limb,send} from './match.js'
import {unfilm} from '/lab/skin/film.js'

export {limb,send}
// Parts of the body that may be looked at, as `limb` asks for them. Never the trunk.
export const PLACES={
  arm:{at:['LeftArm','LeftForeArm',.42],from:[1,.05,.35],tall:.262,aspect:.8},
  'arm front':{at:['LeftArm','LeftForeArm',.45],from:[.45,.05,1],tall:.262,aspect:.8},
  forearm:{at:['LeftForeArm','LeftHand',.5],from:[.6,.1,1],tall:.24,aspect:.8},
  hand:{at:['LeftHand','LeftHandMiddle1',.9],from:[1,.1,.3],tall:.2,aspect:.8},
  shin:{at:['LeftLeg','LeftFoot',.45],from:[.3,.05,1],tall:.3,aspect:.8},
  foot:{at:['LeftFoot','LeftToeBase',.6],from:[.4,.7,1],tall:.26,aspect:1},
}
export async function ready(want=['skin','hair','eyes']){
  for(let i=0;i<4000&&!(window.beside?.stage?.others&&want.every(n=>beside.stage.others[n]));i++)await new Promise(r=>setTimeout(r,100))
  beside.hold(true);await beside.stage.light?.ready
  if(!(beside.stage.uniforms.suitKept?.value>0))throw Error('nobody is pictured unclothed')
  return beside
}
// One value of the shader in place of the picture; returns what takes it off again.
export function show(expression){
  const s=beside.stage
  return s.patch(s.body,'debug',q=>{q.fragmentShader=q.fragmentShader
    .replace('vec3 skinAlbedo;','vec3 skinAlbedo,far0=vec3(0.),near0=vec3(0.),soft0=vec3(0.),lamp0=vec3(0.),sky0=vec3(0.),plain0=vec3(0.),here0=vec3(0.),shine0=vec3(0.),mirror0=vec3(0.);float have0=0.,odd0=0.,sure0=0.,cover0=0.,open0=0.,clear0=0.;')
    .replace('  float nv=saturate(dot(skinN0,V)),out1=','  far0=far*root;near0=near*root*root;soft0=soft;have0=have;cover0=sky.a;sky0=sky.rgb/max(sky.a,1e-3);plain0=plain;here0=skinHere;\n  float nv=saturate(dot(skinN0,V)),out1=')
    .replace('    near=mix(near,(skinA+skinB)','    odd0=odd;sure0=sure;lamp0=c.rgb/max(root,vec3(.05));\n    near=mix(near,(skinA+skinB)')
    .replace('  reflectedLight.indirectSpecular=mirror+halo*down;','  reflectedLight.indirectSpecular=mirror+halo*down;shine0=shine;mirror0=mirror;open0=open;clear0=clear;')
    .replace('#include <opaque_fragment>','#include <opaque_fragment>\ngl_FragColor=vec4('+expression+',1.);')})
}
export async function panels(file,list,{wide=3,cell=700,high=1100,box=[0,0,1,1]}={}){
  const first=beside.pair(high).ours,h=Math.round(cell*first.height*box[3]/(first.width*box[2])),sheet=document.createElement('canvas')
  sheet.width=cell*wide;sheet.height=(h+4)*Math.ceil((list.length+1)/wide)
  const g=sheet.getContext('2d');let i=0
  const add=()=>{const c=beside.pair(high).ours;g.drawImage(c,c.width*box[0],c.height*box[1],c.width*box[2],c.height*box[3],cell*(i%wide),(h+4)*Math.floor(i/wide),cell-4,h);i++}
  add()
  for(const e of list){const off=show(e);beside.settle(.4);add();off()}
  beside.settle(.4)
  return await send(sheet,file)+JSON.stringify(beside.features.shaderFaults)
}
// Values of the shader in one box of the picture, as they are before the film: {expression: [red, green, blue]}, middle of all pixels in the box.
export function values(list,box,high=1200){
  const e=beside.stage.renderer.toneMappingExposure,out={}
  const back=c=>unfilm(c.map(linear)).map(v=>+(v/e).toFixed(4))
  const read=()=>{const c=copy(beside.pair(high).ours),w=c.width,h=c.height,x=Math.round(box[0]*w),y=Math.round(box[1]*h),d=c.getContext('2d').getImageData(x,y,Math.round(box[2]*w),Math.round(box[3]*h)).data
    return back([0,1,2].map(k=>{const l=[];for(let i=k;i<d.length;i+=4)l.push(d[i]);l.sort((a,b)=>a-b);return l[l.length>>1]}))}
  out.picture=read()
  for(const q of list){const off=show(q);beside.settle(.4);out[q]=read();off()}
  beside.settle(.4)
  return out
}
const linear=v=>{v/=255;return v<=.04045?v/12.92:((v+.055)/1.055)**2.4},LUT=Float32Array.from({length:256},(_,i)=>Math.log(Math.max(linear(i),5e-4)))
const pixels=c=>c.getContext('2d').getImageData(0,0,c.width,c.height)
const copy=c=>{const o=document.createElement('canvas');o.width=c.width;o.height=c.height;o.getContext('2d',{willReadFrequently:true}).drawImage(c,0,0);return o}
// What a change does to the picture: before and after it, as light lost in log units for red, green and blue.
export function difference(change,back,high=1792,least=.04){
  const a=pixels(copy(beside.pair(high).ours));change();beside.settle(.4)
  const b=pixels(copy(beside.pair(high).ours));back();beside.settle(.4)
  const s=[0,0,0],all=[];let n=0,seen=0
  for(let i=0;i<a.data.length;i+=4){
    const d=[0,1,2].map(k=>LUT[b.data[i+k]]-LUT[a.data[i+k]]);seen++
    if(d[2]<least)continue
    n++;for(let k=0;k<3;k++)s[k]+=d[k]*d[2];all.push(d[2])
  }
  all.sort((x,y)=>x-y)
  return {ratio:s.map(v=>+(v/s[2]).toFixed(3)),covers:+(n/seen).toFixed(4),blue_10_50_90_99:[.1,.5,.9,.99].map(q=>+(all[Math.floor(q*(all.length-1))]??0).toFixed(3))}
}
// Photograph and picture side by side, one row for each shot: [name, {light,angle}, [left, top, width, height] as shares of the picture].
export async function pairs(b,file,rows,{cell=800,high=2000}={}){
  const parts=[]
  for(const [name,o,box=[0,0,1,1]] of rows){
    await b.show(name,o)
    for(let i=0;i<12&&blinking(b);i++)b.settle(.15) // nobody is judged with their eyes shut
    const q=b.pair(high),h=Math.round(cell*q.high*box[3]/(q.w*box[2]))
    const cut=s=>{const c=document.createElement('canvas');c.width=cell;c.height=h;const g=c.getContext('2d');g.imageSmoothingQuality='high';g.drawImage(s,box[0]*q.w,box[1]*q.high,box[2]*q.w,box[3]*q.high,0,0,cell,h);return c}
    parts.push([cut(q.photo),cut(q.ours),h])
  }
  const c=document.createElement('canvas');c.width=2*cell+6;c.height=parts.reduce((n,p)=>n+p[2]+6,-6)
  const g=c.getContext('2d');g.fillStyle='#191816';g.fillRect(0,0,c.width,c.height)
  let y=0;for(const [a,o,h] of parts){g.drawImage(a,0,y);g.drawImage(o,cell+6,y);y+=h+6}
  return send(c,file)
}
export function blinking(b){
  const d=b.stage.body.morphTargetDictionary??{},w=b.stage.body.morphTargetInfluences??[]
  return Object.entries(d).some(([k,i])=>/blink|lid.*(close|shut)|eye.*close/i.test(k)&&w[i]>.15)
}
// Photograph and picture as two files of their own, <file>_photo and <file>_ours, for measuring. `tries` renders again after a change: {suffix: change()}, whose return value undoes it.
export async function both(b,file,name,o,{high=2400,tries={}}={}){
  await b.show(name,o)
  for(let i=0;i<12&&blinking(b);i++)b.settle(.15)
  const q=b.pair(high),out=[await send(copy(q.photo),file+'_photo'),await send(copy(q.ours),file+'_ours')]
  for(const [k,change] of Object.entries(tries)){const undo=change();b.settle(.5);out.push(await send(copy(b.pair(high).ours),file+'_'+k));undo?.()}
  b.settle(.3)
  return out
}
