// Certify the full root of every grass clump against the close terrain.
// The model constrains its base radius in scatter_gpu.rs. Wind and skew
// vanish at u=0, so a square enclosing that radius covers every blade
// during every phase of its width fade. The difference of two planes
// reaches its extrema at vertices of the clipped triangles.
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {floorAt} from '../reach.mjs'
import {json,sha} from '../files.mjs'

export function rootGap(spec,floor,x,y,z,gx,gz,radius){
  const [l,t]=spec.origin,[w,h]=spec.size,s=spec.step
  const p=(x-l)/s,q=(z-t)/s,r=radius/s
  if(p-r<0||q-r<0||p+r>w-1||q+r>h-1)return null
  let high=-Infinity
  function visit(u,v){
    const a=l+u*s,b=t+v*s
    high=Math.max(high,y+(a-x)*gx+(b-z)*gz-floorAt(spec,floor,a,b))
  }
  for(let i=Math.floor(p-r);i<p+r;i++)for(let j=Math.floor(q-r);j<q+r;j++){
    const a=Math.max(i,p-r),b=Math.max(j,q-r),c=Math.min(i+1,p+r),d=Math.min(j+1,q+r)
    visit(a,b);visit(c,b);visit(c,d);visit(a,d)
    const lo=Math.max(a-i,b-j),hi=Math.min(c-i,d-j)
    if(lo<=hi){visit(i+lo,j+lo);visit(i+hi,j+hi)}
  }
  return high
}

export function tillerContact(dir){
  const spec=json(join(dir,'walk.json')),raw=readFileSync(join(dir,'floor.f32'))
  assert.equal(sha(raw),spec.sha256,'Ground does not match the placement pass')
  const floor=new Float32Array(raw.buffer,raw.byteOffset,raw.length/4)
  assert.equal(floor.length,spec.size[0]*spec.size[1])
  const version=json(join(dir,'projection.json')).stats.scatter.version
  assert(/^[a-f0-9]{20}$/.test(version))
  const root=join(dir,'../../scatter',version)
  const {layer}=json(join(root,'product.json'))
  const report={version,clumps:0,uncovered:0,uncertain:0,maximumMetres:null,worst:null}
  for(const page of layer.pages){
    assert(/^[a-f0-9]{64}$/.test(page.hash))
    const b=readFileSync(join(root,page.hash+'.bin'))
    assert.equal(sha(b),page.hash)
    assert.equal(b.length,28*page.counts.reduce((a,v)=>a+v,0))
    const [pebbles,count=0]=page.counts
    for(let i=28*pebbles;i<28*(pebbles+count);i+=28){
      const f=j=>b.readFloatLE(i+4*j),s=j=>b.readInt16LE(i+16+2*j)/32767
      const x=f(0),y=f(1),z=f(2),r=f(3)
      const spread=.816+.495*b[i+25]/255
      const radius=.021*spread*r*Math.hypot(s(0),s(1))
      assert(radius>0&&radius<.014&&b[i+26]>=12&&b[i+26]<24)
      const error=rootGap(spec,floor,x,y,z,.87*s(2),.87*s(3),radius)
      report.clumps++
      if(error==null){report.uncovered++;continue}
      if(error>-.0002)report.uncertain++
      if(report.maximumMetres===null||error>report.maximumMetres){
        report.maximumMetres=error
        report.worst=[x,y,z,r]
      }
    }
  }
  return report
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  assert(process.argv.length>=3,'Supply a Thrum projection directory')
  for(const dir of process.argv.slice(2))console.log(JSON.stringify(tillerContact(dir)))
}
