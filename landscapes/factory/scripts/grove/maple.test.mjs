import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,rmSync,mkdirSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import sharp from 'sharp'
import {mapleFrame,maple,mapleAtlas,maplePattern} from './maple.mjs'
import {walkPath} from './math.mjs'
import {fitCrease} from './blade-transfer.mjs'
import {relax} from './posture.mjs'
import {crossings} from './crossings.mjs'
import {motionMasks} from './wind.mjs'
import {caneMap} from './willow.mjs'
import {mesh} from './exhibit.mjs'
import {arrays} from './integration/root-clearance.mjs'

test('young leaders rise from living forks, inherit the parent wind phase and taper',()=>{
  for(let id=0;id<4;id++){
    const frame=mapleFrame(id)
    const forks=frame.filter(q=>q.parent!=null)
    assert(forks.length>=2)
    for(const {parent,birth,stem,phase,radius,radii} of forks){
      const main=frame[parent]
      assert(stem[0].distanceTo(walkPath(main.stem,birth))<1e-8)
      assert.equal(phase,main.phase)
      assert(radius<main.radius&&radii.at(-1)<radius*.2)
      assert(stem.at(-1).y>stem[0].y)
    }
  }
})

test('maple pairs keep the same attachment after settling and clear the wood',async()=>{
  const dir=mkdtempSync(join(tmpdir(),'vine-'))
  try{
    await mapleAtlas(dir)
    const alpha=await sharp(join(dir,'maple.cutout.png')).extractChannel(3).raw().toBuffer({resolveWithObject:true})
    for(let id=0;id<4;id++){
      const pattern=maplePattern(alpha),high=maple(id,0,pattern),mid=maple(id,1,pattern)
      const root=(m,n,j)=>m.surfaces.maple.p.filter((_,k)=>Math.floor(k/3)%n===j)
      const first=root(high,15,4)
      const q=relax([high,mid],'maple',alpha)
      assert(q.total>300&&q.turns<=q.touched)
      assert.deepEqual(root(high,15,4),first)
      const motion=mid.surfaces.maple.wind.slice()
      const m=fitCrease(high.surfaces.maple,mid.surfaces.maple,alpha,new Map(),{columns:3,rows:5,pin:4})
      assert.equal(m.leaves,q.total)
      assert.equal(m.unchanged,0)
      assert.deepEqual(mid.surfaces.maple.wind,motion)
      assert.deepEqual(root(mid,9,4),first)
      const contacts=crossings(high.parts().map(p=>p.buffers()),new Map([['maple',alpha]]))
      assert.equal(contacts.pierced,0,'Maple '+id)
      assert.equal(contacts.total,q.total)
    }
  }finally{rmSync(dir,{recursive:true,force:true})}
})

test('the Thrum projection keeps woody and petiole pigments in one draw',async()=>{
  const dir=mkdtempSync(join(tmpdir(),'vine-'))
  try{
    const out=join(dir,'out')
    mkdirSync(out)
    await caneMap(dir)
    const model=maple(3,0)
    const name=model.name,part=model.surfaces.cane.buffers()
    const registry={'maple-3':{levels:[{name}]}},models={[name]:{name,parts:[part]}}
    const file=name+'.glb',entry={key:name,file,material:'cane',color:'cane'}
    const report=await motionMasks({registry,models,kit:dir},{[name]:[entry]},out,mesh)
    assert(entry.pigmented)
    assert.equal(entry.windTexture,undefined)
    assert(report.cane.atlas.swatches>=3&&report.cane.atlas.swatches<=8)
    assert(report.cane.atlas.worst<.075)
    const [positions,indices,uv]=arrays(join(out,file),true)
    assert.deepEqual(positions,part.attributes.POSITION)
    assert.equal(indices.length,part.indices.length)
    // Preserve the full tiling rate along the centreline of the old wood.
    const near=9*12
    assert(Math.abs((uv[1]-uv[2*near+1])-(part.attributes.TEXCOORD_0[1]-part.attributes.TEXCOORD_0[2*near+1]))<.0001)
    const {data,info:{width,height}}=await sharp(join(out,entry.color+'.png')).removeAlpha().raw().toBuffer({resolveWithObject:true})
    const pigment=i=>{
      const x=Math.floor(uv[i*2]*width),y=Math.floor((uv[i*2+1]-Math.floor(uv[i*2+1]))*height)
      assert(x>0&&x<width&&y>=0&&y<height)
      return data.slice(3*(x+y*width),3*(x+y*width)+3)
    }
    const bark=pigment(0),red=pigment(uv.length/2-1)
    assert(bark[0]<bark[1]*1.3&&bark[0]>25)
    assert(red[0]>red[1]*1.48&&red[0]>red[2]*1.7)
  }finally{rmSync(dir,{recursive:true,force:true})}
})
