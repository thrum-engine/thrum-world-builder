import {Vector3} from 'three'
import {hash} from '../world/terrain.mjs'

export const TAU=Math.PI*2, clamp=(n,lo=0,hi=1)=>Math.max(lo,Math.min(hi,n))
export const mix=(a,b,t)=>a+(b-a)*t
export function ramp(a,b,x){
  const t=clamp((x-a)/(b-a))
  return t*t*(3-2*t)
}
// Separate random streams by feature and parent. Adding a twig should never move a tree.
export function seed(...names){
  let h=2166136261
  for(const s of names){
    const t=String(s)
    for(let i=0;i<t.length;i++)h=Math.imul(h^t.charCodeAt(i),16777619)
    h=Math.imul(h^255,16777619)
  }
  return h>>>0
}
export function random(...keys){
  const n=seed(...keys)
  let i=0
  return (a=0,b=1)=>mix(a,b,hash(++i,17,n))
}
export function noise(x,z,seed){
  const i=Math.floor(x),j=Math.floor(z),u=ramp(0,1,x-i),v=ramp(0,1,z-j)
  const row=k=>mix(hash(i,k,seed),hash(i+1,k,seed),u)
  return mix(row(j),row(j+1),v)
}

export const point=(...args)=>new Vector3(...args)
export const UP=point(0,1,0), polar=(a,l=1,y=0)=>point(Math.cos(a)*l,y,Math.sin(a)*l)
export const plus=(p,d,s=1)=>p.clone().addScaledVector(d,s)
export const line=(p,q,t)=>p.clone().lerp(q,t)
export const scale=(rgb,k)=>[rgb[0]*k,rgb[1]*k,rgb[2]*k]
export const blend=(a,b,t)=>[mix(a[0],b[0],t),mix(a[1],b[1],t),mix(a[2],b[2],t)]
export const rounded=(n,d=5)=>+n.toFixed(d)
export const arr=(n,fn)=>Array.from({length:n},(_,i)=>fn(i))
export const walkPath=(path,t)=>{
  const segment=clamp(t)*(path.length-1)
  const i=Math.min(Math.floor(segment),path.length-2)
  return line(path[i],path[i+1],segment-i)
}
export const white=[1,1,1],still=[0,0,0,0]

