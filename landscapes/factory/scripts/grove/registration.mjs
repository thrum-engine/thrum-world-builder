// A matching extent alone misses transposed, reflected or half-texel grids.
// Compare the game-owned survey, the published refinement and the actual
// sampled terrain before handing an appearance to a native game.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {existsSync,readFileSync,mkdirSync} from 'node:fs'
import {fileHash,json,save,verify} from './files.mjs'
import {checkAppearance} from './appearance.mjs'

export function registerEndpoints(r,grid){
  assert(r.units==='metres'&&r.fast==='+X'&&r.rows==='+Z'&&r.samples==='endpoints','Unregistered terrain map axes')
  assert.deepEqual(r.origin,grid.origin,'Origin must match the terrain')
  const span=[grid.width,grid.length],shape=[r.width,r.height]
  assert.deepEqual(r.extent,span,'Size must match the terrain')
  assert([...span,...shape].every(n=>Number.isFinite(n)&&n>0))
  assert(shape.every(n=>Number.isSafeInteger(n)&&n>1))
  const last=span.map((v,k)=>v+grid.origin[k])
  const step=span.map((v,k)=>v/(shape[k]-1))
  for(let i=0;i<2;i++){
    const u=shape[i]-1
    assert(Math.abs(grid.origin[i]+step[i]*u-last[i])<1e-8)
  }
  return {first:r.origin,last,dimensions:shape,step}
}

export function pairedPublication(source,appearance,base){
  const {scene,descriptor,data,siteReport}=source
  const {grid}=scene.world
  const report=verify(appearance)
  const {key,registration}=checkAppearance(appearance)
  const maps=registerEndpoints(registration,grid)
  const path=join(base,'thrum',descriptor.id+'.json')
  if(!existsSync(path))return {maps,paired:false}
  const published=json(path)
  if(published.descriptor.site!==descriptor.site)return {maps,paired:false}
  const dir=join(published.dir,'world'),terrain=json(join(dir,'terrain.json')),index=json(join(dir,'index.json'))
  assert.deepEqual(index.descriptor,descriptor)
  assert.deepEqual(index.grid,grid)
  assert.equal(terrain.order,'x-fastest then +Z')
  assert.equal(terrain.diagonal,scene.ground.triangles)
  assert.equal(terrain.patches.length,1)
  const patch=terrain.patches[0]
  assert.deepEqual(patch.minCell,[0,0])
  assert.deepEqual(patch.cellCount,[data.nx-1,data.nz-1])
  assert.equal(patch.factor*scene.ground.step,grid.step)
  assert.equal(terrain.base.sha256,siteReport.heights)
  function check(item,file,step,nx,nz,sample){
    const path=join(dir,file)
    assert.equal(item.file,file)
    assert.equal(fileHash(path),item.sha256)
    const raw=readFileSync(path)
    assert.equal(raw.length,nx*nz*4)
    const extent=[(nx-1)*step,(nz-1)*step]
    const match=registerEndpoints({...registration,origin:index.origin,extent,width:nx,height:nz},grid)
    // Four corners and asymmetric inner positions detect row reordering.
    let probes=0,maximumError=0
    for(const j of [0,1,Math.floor(.39*nz),nz-2,nz-1]){
      for(const i of [0,1,Math.floor(.67*nx),nx-2,nx-1]){
        const v=raw.readFloatLE((i+j*nx)*4)
        const error=Math.abs(sample(i,j)-v)
        assert(error<1e-5,'Height-grid mismatch at '+[i,j])
        maximumError=Math.max(error,maximumError)
        probes++
      }
    }
    return {...match,probes,maximumError,sha256:item.sha256}
  }
  const survey=check(terrain.base,'heights.f32',grid.step,data.nx,data.nz,(i,j)=>data.h[i+j*data.nx])
  const refined=check(patch,'patch.f32',index.step,patch.nx,patch.nz,
    (i,j)=>source.ground(grid.origin[0]+i*index.step,grid.origin[1]+j*index.step))
  const result={paired:true,key,appearance:report.key,descriptor,survey,refined,maps}
  mkdirSync(join(base,'checks'),{recursive:true})
  const file=join(base,'checks',descriptor.id+'-registration.json')
  save(file,result)
  return {...result,file}
}
