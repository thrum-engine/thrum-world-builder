import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {Surface} from './mesh.mjs'
import {point} from './math.mjs'
import {topology,textureStretch} from './topology.mjs'
import {boxBake} from './box-bake.mjs'
import {alignNormals,temperNormals} from './normal-fit.mjs'
import {makeFamily} from './family.mjs'
import {json} from './files.mjs'
import {catalogFiles} from './components.mjs'

function box(){
  const m=new Surface('snag')
  for(let k=0;k<3;k++)for(let j=0;j<2;j++){
    const n=point().setComponent(k,j?-1:1)
    const f=m.count
    for(const [x,y] of [[-1,-1],[1,-1],[1,1],[-1,1]]){
      const p=n.clone().setComponent((k+1)%3,x).setComponent((k+2)%3,y)
      m.vertex(p,n,(k+.5)/3,(j+.5)/2)
    }
    if(j)m.quad(f,f+3,f+2,f+1)
    else m.quad(f,f+1,f+2,f+3)
  }
  return m
}
test('opposite charts sample opposite surfaces, including their gutters',()=>{
  const shell=box(),data=Buffer.from([1,3,7,9,38,86,99,211,0,45,34,11,190,108,5,45,255,255])
  const bake=boxBake(shell,shell,{data,width:3,height:2},'snag',{side:20,aa:2})
  assert.equal(bake.surface.count,24)
  for(let j=0;j<bake.height;j++)for(let i=0;i<bake.width;i++){
    const a=3*(Math.floor(j/20)*3+Math.floor(i/20)),b=3*(j*bake.width+i)
    assert(bake.data.subarray(b,b+3).equals(data.subarray(a,a+3)))
  }
  const part=bake.surface.buffers()
  assert(textureStretch(part,bake.width,bake.height).peak<1.001)
  assert.equal(topology({parts:[part]}).uvZero,0)
})
test('relighting fit follows the reference, preserves hard edges and leaves all other attributes alone',()=>{
  const target=box(),trial=box(),expected=structuredClone(target)
  for(let i=0;i<trial.count;i++){
    const k=3*i
    const n=point().fromArray(trial.n,k).add(point(.3,-.17,.23)).normalize()
    n.toArray(trial.n,k)
  }
  const fit=alignNormals(target,trial)
  assert(fit.samples>0)
  assert.equal(fit.splits,0)
  assert.deepEqual({...target},expected)
  const {n,...body}=expected
  assert.deepEqual({...trial,n:undefined},{...body,n:undefined})
  for(const [k,v] of n.entries())assert(Math.abs(trial.n[k]-v)<.05)
})
test('the offline procedural and Blender family keeps a sealed shell with clean distant UVs',async t=>{
  const cache=mkdtempSync(join(tmpdir(),'grove-snag-'))
  t.after(()=>rmSync(cache,{recursive:true,force:true}))
  const {kit}=await makeFamily(cache,'stump')
  const {levels,choice}=json(join(kit.dir,'production.json')).assets['stump-0']
  assert(choice.chosen&&choice.stats.min>.95&&choice.stats.saving>.82)
  const far=levels.at(-1),q=far.topology
  assert(far.triangles<=600&&far.vertices<800)
  assert(far.normals.jump<.19)
  assert(far.stretch[0].peak<1.734)
  assert.equal(q.components,1)
  assert.equal(q.boundary+q.nonManifold+q.misoriented+q.degenerate+q.uvZero,0)
  assert(catalogFiles(['stump']).includes('box-bake.mjs'))
  for(const fam of ['glass','column','rock','stump'])assert(catalogFiles([fam]).includes('normal-fit.mjs'))
})


test('soft shading protects UV seams, keeps authored corners and does not change the mesh',()=>{
  const shell=box(),frozen=structuredClone({...shell})
  assert.equal(temperNormals(shell,.6).splits,0)
  assert.deepEqual({...shell},frozen)
  assert.throws(()=>temperNormals(shell,1.2))
  const m=new Surface('windbreak'),n=point(.45,0,1).normalize()
  for(const [i,p] of [[0,0,0],[1,0,0],[0,1,0],[0,0,0],[0,1,0],[-1,0,.7]].entries())
    m.vertex(point(...p),n,i/6,0)
  m.i=[0,1,2,3,4,5]
  const {n:before,...body}=structuredClone({...m})
  const {splits}=temperNormals(m,.6)
  assert.equal(splits,0)
  assert.deepEqual({...m,n:undefined},{...body,n:undefined})
  assert(m.n[3]<before[3])
  assert.deepEqual(m.n.slice(0,3),m.n.slice(9,12))
  assert.deepEqual(m.n.slice(6,9),m.n.slice(12,15))
})
