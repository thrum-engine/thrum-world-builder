// Test contact on the rounded, triangulated grid that actually ships. A
// root, trestle or splayed leg can miss the slope even when its centre fits.
import assert from 'node:assert/strict'
import {sample} from '../../world/terrain.mjs'

const fixed=n=>Math.round(n*1e4)/1e4
const turn=Math.PI/180
const cover=.012 // small allowance for public SDK transform quantisation

export function delivered(grid,heights) {
  const {x,z,cell,width:n}=grid
  const h=new Float32Array(n*n)
  for(let i=0;i<h.length;i++)h[i]=heights.readInt32LE(i*4)/1e4
  const span=fixed(cell)*(n-1)
  const data={nx:n,nz:n,h},world={grid:{step:fixed(cell),origin:[x-span/2,z-span/2]}}
  return (east,south)=>sample(data,world,east,south)
}

export function burial(p,feet,ground,grid,valid) {
  const a=fixed(p.yaw/turn)*turn
  const s=fixed(p.scale[1]),c=Math.cos(a),r=Math.sin(a)
  const x=fixed(p.x-grid.x)+grid.x,z=fixed(p.z-grid.z)+grid.z
  const y=fixed(p.y)
  let min=Infinity
  for(const [u,v,w] of feet) {
    const east=x+s*(c*u+r*w),south=z+s*(c*w-r*u)
    if(valid&&!valid(east,south))return -Infinity
    const bed=ground(east,south)
    if(valid&&!Number.isFinite(bed))return -Infinity
    min=Math.min(min,bed-(y+s*v))
  }
  assert(Number.isFinite(min),'Invalid support geometry '+p.id)
  return min
}

// Pick a heading before asking for a deeper hole. A scatter candidate
// can fail and leave the site free. A committed or held placement cannot.
export function fitSupports(p,feet,ground,grid,locked=false,valid) {
  const initial=burial(p,feet,ground,grid,valid)
  if(locked){
    assert(initial>=0,'Held placement '+p.id+' has unsupported feet. Check the survey or release it.')
    return {pose:p,depth:initial}
  }
  if(initial>=cover)return {pose:p,depth:initial}
  let q=p,depth=initial
  for(let j=1;j<=48&&depth<cover;j++) {
    const yaw=p.yaw+Math.ceil(j/2)*(j%2?1:-1)*turn*7.5
    const candidate={...p,yaw}
    const fit=burial(candidate,feet,ground,grid,valid)
    if(fit>depth) { depth=fit; q=candidate }
  }
  // A later pass checks all committed rows again. Round a new seat
  // down on the shipping grid so a second fit cannot turn a root back
  // onto a rejected site to recover a fraction of a millimetre.
  const sink=Math.ceil(Math.max(0,cover-depth)*1e4)/1e4
  const limit=Math.max(...feet.map(f=>-f[1]))*p.scale[1]*.5
  if(sink>limit)return {sink}
  const pose=sink?{...q,y:fixed(q.y)-sink}:q
  depth=burial(pose,feet,ground,grid,valid)
  assert(depth>=0,'Ground contact failed for '+p.id)
  return {pose,depth,change:{id:p.id,initial,depth,yaw:(q.yaw-p.yaw)/turn,sink}}
}

export function seat(rows,feet,ground,grid,locked) {
  const changed=[]
  let shallowest=Infinity
  for(const [i,p] of rows.entries()) {
    const result=fitSupports(p,feet,ground,grid,locked.has(p.id))
    if(!result.pose)assert.fail('Supports too short for '+p.id+' by '+result.sink.toFixed(3)+' m. Move it or select deeper stock.')
    rows[i]=result.pose
    if(result.change)changed.push(result.change)
    shallowest=Math.min(shallowest,result.depth)
  }
  return {feet:feet.length*rows.length,shallowest,changed}
}
