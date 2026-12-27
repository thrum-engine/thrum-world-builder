// The close mesh of a fallen spray has twelve curved, independently seated
// needles. Retain all twelve by fitting each to a shared four-station strip.
// One ground-cover record owns its chord, cross slope, curve and colour.
// The resident floor material carries the distant mat.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {writeFileSync} from 'node:fs'
import {clamp} from './math.mjs'
import {conform} from './drape.mjs'
import {sha} from './files.mjs'

const stride=28
const row=[0,.31,.78,1],shape=[.37,1,.8,.099]
const i16=v=>Math.round(clamp(v,-1,1)*32767)
const u8=v=>Math.round(clamp(v)*255)
const file='needles.bin'

// Decode the same centres and margins as close_needle in scatter.wgsl.
// Use the rounded world coordinates for the contact test, even at build.
export function needlePoints(bytes,i,fade=1){
  const at=j=>bytes.readFloatLE(i+4*j),s=j=>bytes.readInt16LE(i+16+2*j)/32767
  const x=at(0),y=at(1),z=at(2),l=at(3)
  const angle=s(0)*Math.PI,c=Math.cos(angle),d=Math.sin(angle)
  const heights=[0,s(1)*.125,s(2)*.125,s(3)*.125]
  const width=bytes[i+24]/255*.004,slope=(bytes[i+25]/255-.5)*3
  const bend=(bytes[i+27]/255-.5)*.4
  const positions=[]
  for(let j=0;j<4;j++)for(const f of [-.5,.5]){
    const t=row[j],margin=f*shape[j]*width*fade
    const u=l*t,v=l*bend*4*t*(1-t)+margin
    positions.push([Math.fround(x+c*u-d*v),Math.fround(y+heights[j]+slope*margin),Math.fround(z+d*u+c*v)])
  }
  return positions
}
function seat(record,v,offset,colour,ground){
  const mid=(j,axis)=>.5*(v[offset+6*j+axis]+v[offset+6*j+3+axis])
  const x=mid(0,0),y=mid(0,1),z=mid(0,2)
  const dx=mid(3,0)-x,dz=mid(3,2)-z
  const length=Math.hypot(dx,dz)
  const side=(u,w)=>(w*dx-u*dz)/length
  const width=side(v[offset+9]-v[offset+6],v[offset+11]-v[offset+8])
  const slope=(v[offset+10]-v[offset+7])/width
  const bend=side(mid(1,0)-x,mid(1,2)-z)/(length*4*row[1]*(1-row[1]))
  assert(length>=.001&&length<.14&&width>.00005&&width<.004,'Unsupported fallen blade size')
  for(const [j,lane] of [x,y,z,length].entries())record.writeFloatLE(lane,4*j)
  record.writeInt16LE(i16(Math.atan2(dz,dx)/Math.PI),16)
  for(const j of [1,2,3]){
    const h=mid(j,1)-y
    assert(Math.abs(h)<.125,'Fallen blade crosses a vertical drop')
    record.writeInt16LE(i16(h/.125),16+2*j)
  }
  record[24]=u8(width/.004)
  record[25]=u8(slope/3+.5)
  record[26]=colour
  record[27]=u8(bend/.4+.5)
  const points=needlePoints(record,0)
  const soil=points.map(([a,,b])=>ground(a,b))
  const gap=Math.min(...points.map(([,h],j)=>h-soil[j]))
  record.writeFloatLE(record.readFloatLE(4)-gap,4)
  const placed=needlePoints(record,0)
  const err=Math.min(...placed.map(([,h],j)=>h-soil[j]))
  const deviation=Math.max(...placed.map(([a,b,c],j)=>Math.hypot(a-v[offset+j*3],b-v[offset+j*3+1],c-v[offset+j*3+2])))
  return [Math.abs(err),deviation]
}
export function fallenNeedles(groups,models,ground,dir){
  const stats={catches:groups.length,needles:0,triangles:0,vertices:0,groups:0,maxContactError:0,maxDeviation:0,streamed:true}
  const buffers=[]
  for(const {p,name} of groups.slice().sort((a,b)=>a.p.key<b.p.key?-1:a.p.key>b.p.key?1:0)){
    const [part]=models[name].parts
    const {COLOR_0:colour,POSITION:v}=part.attributes
    assert(part.material==='straw'&&v.length%24===0&&part.indices.length===v.length/24*18)
    const q={positions:[],indices:[],normals:[],uv:[]}
    conform(part,p,0,ground,q)
    const raw=Buffer.alloc(v.length/24*stride)
    for(let i=0;i<raw.length/stride;i++){
      const record=raw.subarray(i*stride,(i+1)*stride)
      const r=colour[i*32],g=colour[i*32+1],b=colour[i*32+2]
      const tint=g>r?27:r+b>2*g?26:r>97?25:24
      const [error,deviation]=seat(record,q.positions,i*24,tint,ground)
      stats.maxContactError=Math.max(stats.maxContactError,error)
      stats.maxDeviation=Math.max(stats.maxDeviation,deviation)
      stats.needles++
    }
    buffers.push(raw)
  }
  const bytes=Buffer.concat(buffers)
  stats.layoutBytes=bytes.length
  stats.sha256=sha(bytes)
  writeFileSync(join(dir,file),bytes)
  return {draws:[],stats}
}

