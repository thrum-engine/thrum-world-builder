// The footprint of a fractured bed belongs to the terrain. A game adapter
// can bevel, displace or omit hidden faces. It cannot invent new bed plates
// under an established tree. One bit addresses a cell of the fracture field.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {sha} from './files.mjs'
import {fracture,contact,exposed} from './bedrock.mjs'

const grid=({seed,pitch,strike})=>fracture(seed,pitch,strike*Math.PI/180)

function table(def){
  const {pitch,strike,nx,nz,first:[l,t]}=def
  assert(Number.isFinite(pitch)&&pitch>=.51&&pitch<=2&&Number.isFinite(strike),'Invalid fracture spacing or strike')
  const field=grid(def),n=nx*nz
  const U=new Float64Array(n),V=new Float64Array(n)
  for(let k=0;k<n;k++){
    const [u,v]=field.origin(l+k%nx,t+Math.floor(k/nx))
    U[k]=u;V[k]=v
  }
  return {U,V,field}
}

function bind(meta,bits,{field,U,V}){
  const {nx,nz,first:[l,t]}=meta
  const test=k=>(bits[k>>3]&(1<<(k&7)))!==0
  function has(i,j){
    return i>=l&&i<l+nx&&j>=t&&j<t+nz&&test(i-l+(j-t)*nx)
  }
  // Recover the owner in contracted joint space. A jittered centre
  // is within .44 of its lattice point on both axes. The 5x5 window
  // includes every possible owner, including at a four-way corner.
  function owner(x,z){
    const [u,v]=field.toGrid(x,z)
    const a=Math.round(u)-l,b=Math.round(v)-t
    let best=Infinity,at=-1
    for(let j=Math.max(b-2,0);j<=b+2&&j<nz;j++){
      const end=j*nx+Math.min(a+2,nx-1)
      for(let k=j*nx+Math.max(a-2,0);k<=end;k++){
        const d=(U[k]-u)**2+(V[k]-v)**2
        if(d<best){best=d;at=k}
      }
    }
    return at
  }
  function hard(x,z){
    const k=owner(x,z)
    return k>=0&&test(k)
  }
  function id(x,z){
    const k=owner(x,z)
    return k>=0&&test(k)?'plate/'+(l+k%nx)+'/'+(t+Math.floor(k/nx)):undefined
  }
  return {meta,bits,has,hard,id}
}

export function readPlates(area,land){
  const p=land?.plates
  if(!p)return
  const bits=readFileSync(join(area,'plates.bits'))
  assert(Number.isSafeInteger(p.nx)&&p.nx>0&&Number.isSafeInteger(p.nz)&&p.nz>0&&
    bits.length===Math.ceil(p.nx*p.nz/8)&&sha(bits)===p.hash,'Changed mineral plates')
  return bind(p,bits,table(p))
}

export function planPlates(options,world,ground,sites){
  if(!options)return
  const {pitch=.81,strike=18}=options
  assert(typeof options==='object'&&Object.keys(options).every(k=>['pitch','strike'].includes(k))&&
    Number.isFinite(pitch)&&pitch>=.51&&pitch<=2&&Number.isFinite(strike),'Use a plate pitch of 0.51 to 2 m and strike in degrees')
  const {origin:[x0,z0],width,length}=world.grid
  const seed=world.seed??1
  const {toGrid}=grid({seed,pitch,strike})
  const corners=[toGrid(x0,z0),toGrid(x0,z0+length),toGrid(x0+width,z0),toGrid(x0+width,z0+length)]
  const X=corners.map(v=>v[0]),Z=corners.map(v=>v[1])
  const l=Math.floor(Math.min(...X))-3,t=Math.floor(Math.min(...Z))-3
  const nx=Math.ceil(Math.max(...X))+4-l,nz=Math.ceil(Math.max(...Z))+4-t
  const meta={seed,pitch,strike,first:[l,t],nx,nz,count:0}
  const stamps=[]
  for(const p of sites){
    if(!p.asset.startsWith('column-'))continue
    const {x,z}=p
    const dx=ground(x+.49,z)-ground(x-.49,z),dz=ground(x,z+.49)-ground(x,z-.49)
    const yaw=Math.hypot(dx,dz)<.051*.98?p.yaw:Math.atan2(-dz,-dx)
    stamps.push({x,z,radius:.89*p.scale[0],u:Math.cos(yaw),v:Math.sin(yaw)})
  }
  const support=contact(stamps),nodes=table(meta)
  const {U,V,field}=nodes,bits=Buffer.alloc(Math.ceil(nx*nz/8))
  for(let k=0;k<U.length;k++){
    const {x,z}=field.toWorld(U[k],V[k])
    if(x<x0||z<z0||x>=x0+width||z>=z0+length)continue
    if(world.river?.enabled!==false&&world.river&&ground(x,z)<(world.river.datum??0)-z*world.river.fall+.128)continue
    if(!exposed(seed,l+k%nx,t+Math.floor(k/nx),x,z,ground,support))continue
    bits[k>>3]|=1<<(k&7)
    meta.count++
  }
  meta.hash=sha(bits)
  return bind(meta,bits,nodes)
}
