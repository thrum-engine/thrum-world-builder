import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {bladeAtlas} from './leaves.mjs'
import {sward} from './verge.mjs'
import {vista,maskRows,crownFit} from './atlas.mjs'
import {point} from './math.mjs'

test('every far grass clump covers ground from above on one sheet with face-consistent normals',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-sward-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  await bladeAtlas(dir)
  const models=[3,4,5,6,7,8].map(id=>sward(id,0))
  const far=await vista(dir,models,512,'sward',2)
  for(const model of far){
    const [part]=model.parts()
    const {p,n,i,uv}=part
    assert.equal(i.length/3,6)
    assert.equal(p.length/3,12)
    assert(uv.every(x=>x>=0&&x<=1))
    let cover=0
    const read=(k,a=p)=>point(...a.slice(k*3,k*3+3))
    for(let k=0;k<i.length;k+=3){
      const ids=i.slice(k,k+3)
      const [a,b,c]=ids.map(j=>read(j))
      const face=b.sub(a).cross(c.sub(a))
      if(face.y>0)cover+=face.y*.5
      face.normalize()
      for(const j of ids)assert(face.dot(read(j,n))>.99999)
    }
    assert(cover>.005)
  }
})


test('each trimmed overhead face still encloses all dilated texels on its side',()=>{
  const width=72,height=44
  const pixels=new Float32Array(width*height).fill(-Infinity)
  for(let i=11;i<63;i++)pixels[i+Math.round(.28*i+10)*width]=.139
  pixels[34+16*width]=0
  const rows=maskRows(pixels,width,height)
  let sum=0
  for(let k=0;k<4;k++){
    const [a,b]=crownFit(rows,k)
    assert(a>0&&a<=1&&b>0&&b<=1)
    sum+=a*b
    for(const [z,l,r] of rows)for(const x of [l,r]){
      const i=2*x-1,j=2*z-1
      const spokes=[[-1,-1],[-1,1],[1,1],[1,-1]]
      const along=([u,v])=>(i*u+j*v)*.5
      const s=along(spokes[k]),t=along(spokes[(k+1)%4])
      assert(s/a+t/b<1.000001)
    }
  }
  assert(sum<3.6)
  assert.deepEqual(crownFit([],0),[1,1])
})

