import {join,resolve} from 'node:path'
import {readFileSync,readdirSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {point} from './math.mjs'
import {checkBasis} from './basis.mjs'
import {json,fileHash,save} from './files.mjs'
import {read} from './read.mjs'

// Inspect the actual proposed bytes independently of the generator's arrays.
function primitive(file){
  const bytes=readFileSync(file),end=20+bytes.readUInt32LE(12)
  assert.equal(bytes.readUInt32LE(8),bytes.length)
  const g=JSON.parse(bytes.subarray(20,end)),p=g.meshes[0].primitives[0]
  const read=(id,dimension)=>{
    const a=g.accessors[id],v=g.bufferViews[a.bufferView]
    assert.equal(a.componentType,5126)
    assert.equal(a.type,'VEC'+dimension)
    assert(!a.normalized&&!v.byteStride)
    return new Float32Array(bytes.buffer,bytes.byteOffset+end+8+v.byteOffset,a.count*dimension)
  }
  const attributes=p.attributes
  const get=(k,w)=>read(attributes[k],w)
  return {p:get('POSITION',3),n:get('NORMAL',3),w:get('_WIND',2),t:attributes.TANGENT==null?null:get('TANGENT',4)}
}
export function checkSeams(source,dir){
  const bindings=json(join(dir,'bindings.json'))
  assert.deepEqual(bindings.descriptor,source.descriptor)
  const report={basis:checkBasis(),parts:0,vertices:0,rootVertices:0,pairs:0,maxSeamError:0,maxHeightError:0,tangents:0}
  const a=point(),b=point()
  for(const [type,entry] of Object.entries(source.registry)){
    for(const level of entry.levels){
      const sites=new Map()
      for(const binding of bindings.entries[level.name]){
        if(!binding.proposedWind)continue
        const file=join(dir,binding.proposedWind)
        assert.equal(fileHash(file),bindings.proposedHashes[binding.file])
        const {p,n,t,w}=primitive(file)
        report.parts++
        assert.equal(w.length*3,p.length*2)
        for(let i=0;i<w.length/2;i++){
          report.vertices++
          const u=w[2*i],v=w[2*i+1],height=p[i*3+1]
          assert(u>=0&&u<=1&&v>=0&&v<=1)
          if(height<=0){assert(u===0&&v===0);report.rootVertices++}
          if(t){
            a.fromArray(n,3*i);b.fromArray(t,4*i)
            assert(Math.abs(a.dot(b))<.00015&&Math.abs(b.length()-1)<.00015&&Math.abs(t[4*i+3])===1)
            report.tangents++
          }
          if(!entry.canopy)continue
          report.maxHeightError=Math.max(report.maxHeightError,Math.abs(u-Math.max(0,Math.min(1,height/entry.height))))
          const key=p[3*i]+','+height+','+p[3*i+2]
          if(sites.has(key)){
            report.pairs++
            const [bend,tip]=sites.get(key)
            report.maxSeamError=Math.max(report.maxSeamError,Math.abs(bend-u),Math.abs(tip-v))
          }else sites.set(key,[u,v])
        }
      }
    }
  }
  assert(report.rootVertices>0&&report.pairs>0&&report.maxHeightError<1e-6&&report.tangents>0)
  assert(report.maxSeamError<1e-6,JSON.stringify(report))
  assert.equal(report.parts,Object.keys(bindings.proposedHashes).length)
  save(join(dir,'seams.json'),report)
  return report
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  console.log(checkSeams(read(process.argv[2],process.argv[3]),resolve(process.argv[4])))
}

