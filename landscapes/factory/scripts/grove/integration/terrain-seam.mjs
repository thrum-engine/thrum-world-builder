// Match triangle edges from the files sent to the cooker. Shared positions
// alone would miss a T-junction where GPU clipping can show distant sky.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {readdirSync,existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {arrays} from './root-clearance.mjs'
import {fileHash,json,sha} from '../files.mjs'
export function sameBoundary(a,b){
  if(a.length!==b.length)return false
  const keys=edges=>edges.map(({j,a,c,h,y})=>[j,a,c,h,y].join('/')).sort()
  const x=keys(a),z=keys(b)
  return x.every((v,i)=>v===z[i])
}
export function inspectSeam(dir){
  const [l,t,r,b]=json(join(dir,'projection.json')).settings.bounds
  const {step}=json(join(dir,'walk.json'))
  const src=join(dir,'source'),pairs=[],left=[],right=[]
  const sides=[[0,l,2,t,b],[2,t,0,l,r],[0,r,2,t,b],[2,b,0,l,r]]
  const probe=join(dir,'probe.json')
  const alternates=existsSync(probe)?new Map(json(probe).draws.map(d=>[d.mesh,d.alternatives?.levels??[]])):new Map()
  function boundary(name){
    const target=[]
    const f=join(src,name)
    const [p,index]=arrays(f)
    pairs.push([name,fileHash(f)])
    for(let i=0;i<index.length;i+=3)for(let k=0;k<3;k++){
      const u=index[i+k]*3,v=index[i+(k+1)%3]*3
      for(let j=0;j<4;j++){
        const [axis,value,other,lo,hi]=sides[j]
        if(p[u+axis]!==value||p[v+axis]!==value)continue
        const a=p[u+other],c=p[v+other]
        if(a===c||Math.max(a,c)<=lo||Math.min(a,c)>=hi)continue
        target.push({j,a,c,h:p[u+1],y:p[v+1],name})
      }
    }
    return target
  }
  // A tile and a neighbour need not change detail on the same frame.
  // Compare each alternative with its own rim. If it is identical,
  // every possible combination has the same join, including at a corner.
  const failed=[],alternatives={floor:0,survey:0}
  for(const name of readdirSync(src).sort()){
    const inner=/^bed-\d+-floor\.glb$/.test(name)
    if(!inner&&!/^far-(?:survey(?:-\d+)?|\d+)\.glb$/.test(name))continue
    const base=boundary(name)
    const target=inner?left:right
    target.push(...base)
    for(const [mesh] of alternates.get(name.slice(0,-4))??[]){
      assert(/^[a-z0-9-]+$/.test(mesh),'Expected a local terrain mesh')
      const tier=boundary(mesh+'.glb')
      if(!base.length&&!tier.length)continue
      alternatives[inner?'floor':'survey']++
      if(!sameBoundary(base,tier))failed.push({name,mesh,original:base.length,alternative:tier.length})
    }
  }
  assert(left.length&&right.length,'Expected an interior play area and its outer survey')
  const other=new Map()
  for(const e of right){
    const key=[e.j,e.c,e.a].join('/')
    assert(!other.has(key),'Duplicate survey edge')
    other.set(key,e)
  }
  const expected=2*(r-l+b-t)/step
  assert(left.length===expected,'Missing or overlapping floor edges')
  let matched=0,gap=0,via,missing=0
  for(const e of left){
    assert(Math.abs(e.c-e.a)===step)
    const f=other.get([e.j,e.a,e.c].join('/'))
    if(f&&f.y===e.h&&f.h===e.y){matched++;continue}
    const q=f??right.find(s=>s.j===e.j&&(s.a-e.a)*(s.c-e.a)<=0&&(s.a-e.c)*(s.c-e.c)<=0)
    if(!q){missing++;continue}
    for(const [x,y] of [[e.a,e.h],[e.c,e.y]]){
      const difference=Math.abs(y-q.h-(q.y-q.h)*(x-q.a)/(q.c-q.a))
      if(difference>gap){
        gap=difference
        via={side:['left','top','right','bottom'][e.j],at:x,inner:e.name,outer:q.name}
      }
    }
  }
  const valid=matched===expected&&matched===right.length&&!failed.length
  return {valid,expected,matched,outer:right.length,missing,gap,via,alternatives,failed,meshDigest:sha(JSON.stringify(pairs))}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const result=inspectSeam(resolve(process.argv[2]))
  console.log(JSON.stringify(result))
  if(!result.valid)process.exitCode=1
}
