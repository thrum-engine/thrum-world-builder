import test from 'node:test'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {growSpecies} from './archetypes.mjs'
import {Document} from './gltf.mjs'
import {ATLAS_GROUPS,SPECIES,listSpecies,planPalette,suitability} from './species-registry.mjs'
import {topology} from './topology.mjs'
import {burial,fitSupports} from './sdk/seat.mjs'

const plants=['palmetto','sawgrass','leatherfern']

test('the palm skirt clears the bank and every coastal base stays in the soil across levels',()=>{
  const grid={x:0,z:0}
  for(const id of plants){
    const sp=SPECIES[id],grade=sp.niche.slope[1]
    const ground=x=>grade*x
    for(const v of sp.variants){
      let supports
      for(const lod of [0,1,2]){
        const m=growSpecies(id,v,lod)
        const feet=m.tags.supports
        assert(feet?.length>1,m.name+' needs more than a centre sample')
        supports??=feet
        assert.deepEqual(feet,supports,m.name+' changed its bearings')
        const rim=[]
        for(const part of m.parts()){
          const p=part.buffers().attributes.POSITION
          for(let i=0;i<p.length;i+=3){
            const x=p[i],y=p[i+1],z=p[i+2]
            if(id==='palmetto'&&part.material===sp.foliageMat){
              assert(y>.07+.25*Math.hypot(x,z),m.name+' fan touches a gentle bank')
            }else if(y<-.035){
              rim.push([x,y,z])
              if(id==='palmetto')assert(feet.some(([a,b,c])=>Math.hypot(x-a,y-b,z-c)<1e-6))
            }
          }
        }
        assert(rim.length>0)
        const radius=m.tags.growth?.radius??sp.stemRadius
        for(const s of [.82,1,1.15])for(let i=0;i<24;i++){
          const y=-Math.min(.09,Math.max(.018,radius*s*.42))
          const p={id:m.name,x:0,y,z:0,yaw:i*Math.PI/12,scale:[s,s,s]}
          const {pose}=fitSupports(p,feet,ground,grid)
          assert(pose&&burial(pose,rim,ground,grid)>=0,m.name+' emerged on grade '+grade)
        }
      }
    }
  }
})

test('coastal habitat selects distinct inundation bands from a shared affordable palette',()=>{
  const palette=['mangrove',...plants]
  for(const biome of ['wetland','tropical']){
    const species=listSpecies({biome}).map(sp=>sp.id)
    for(const id of palette)assert(species.includes(id),biome+' should expose '+id)
  }
  assert.equal(new Set(palette.map(id=>ATLAS_GROUPS[SPECIES[id].atlas[0]].file)).size,palette.length)
  const estimate=planPalette(palette)
  assert.deepEqual(estimate.dropped,[])
  const edge={dy:-.21,slope:.07,moisture:.92,sun:.8,shade:.19,clearance:2}
  const bank={...edge,dy:.44,moisture:.85,sun:.4,shade:.61}
  const terrace={...edge,dy:3,moisture:.48}
  assert(suitability(SPECIES.sawgrass,edge)>.5)
  assert.equal(suitability(SPECIES.palmetto,edge),0)
  assert(suitability(SPECIES.leatherfern,bank)>.8)
  assert(suitability(SPECIES.palmetto,terrace)>.8)
  assert.equal(suitability(SPECIES.leatherfern,terrace),0)
  assert.equal(suitability(SPECIES.sawgrass,terrace),0)
})

// Check the bytes handed to the public SDK. A normalized flag on a
// different accessor or a missing wood channel also fails these tests.
function checkWind(doc,id){
  const payload=Buffer.concat(doc.chunks)
  const {accessors,bufferViews,meshes,materials}=doc.g
  const phasesByVariant=new Map()
  const read=(acc,Type,n)=>{
    const view=bufferViews[acc.bufferView]
    const offset=payload.byteOffset+view.byteOffset+(acc.byteOffset??0)
    return new Type(payload.buffer,offset,acc.count*n)
  }
  for(const mesh of meshes){
    let anchored=0
    const phases=new Set()
    for(const {attributes,material} of mesh.primitives){
      const w=accessors[attributes._WIND],p=accessors[attributes.POSITION]
      assert.deepEqual([w.componentType,w.type,w.normalized,w.count],[5121,'VEC4',true,p.count])
      const wind=read(w,Uint8Array,4),position=read(p,Float32Array,3)
      const maxima=[0,0,0]
      for(let j=0;j<w.count;j++){
        const i=j*4
        if(position[j*3+1]<=.0001){
          assert.equal(wind[i]+wind[i+1]+wind[i+2],0,mesh.name+' root moved')
          anchored++
        }
        for(let k=0;k<3;k++)maxima[k]=Math.max(maxima[k],wind[i+k])
      }
      assert(maxima[0]>50&&maxima[1]>50,mesh.name+' missing stem or limb wind')
      if(materials[material].name===SPECIES[id].foliageMat){
        assert(maxima[2]>85,mesh.name+' missing tip flutter')
        for(let i=0;i<wind.length;i+=4)if(wind[i+2]>=maxima[2]-3)phases.add(wind[i+3])
      }
    }
    assert(anchored>0&&phases.size>=4,mesh.name+' needs fixed roots and independent shoot phases')
    const {variant,lod}=mesh.extras
    if(!lod)phasesByVariant.set(variant,phases)
    else assert.deepEqual(phases,phasesByVariant.get(variant),mesh.name+' tip phases changed across LOD')
  }
}

function digest(doc){
  const hash=createHash('sha256').update(JSON.stringify(doc.g))
  for(const chunk of doc.chunks)hash.update(chunk)
  return hash.digest('hex')
}

for(const id of plants)test(id+' preserves footprint, phase and authored motion at all distances',()=>{
  const sp=SPECIES[id]
  const doc=new Document(),replay=new Document()
  const regenerate=[]
  let near=0
  for(const v of sp.variants){
    let previous,extent
    for(const lod of [0,1,2]){
      const model=growSpecies(id,v,lod)
      const stats=doc.add(model)
      if(!lod)near+=stats.bytes
      const t=topology({name:model.name,parts:model.parts().map(p=>p.buffers())})
      assert.equal(t.degenerate+t.uvZero+t.shading.opposing+t.inconsistentWind,0,model.name)
      assert.equal(model.tags.junctions?.unverified??0,0)
      const span=stats.bounds[1].map((x,i)=>x-stats.bounds[0][i])
      if(previous){
        assert(stats.triangles<previous.triangles&&stats.bytes<previous.bytes)
        for(let k=0;k<3;k++)assert(Math.abs(span[k]/extent[k]-1)<.09,model.name+' drift on axis '+k)
      }else extent=span
      previous=stats
      regenerate.push([id,v,lod])
    }
  }
  assert(near<=sp.estMeshKiB*1024,id+' exceeds its near mesh reservation')
  assert(doc.size<=sp.libraryMeshKiB*1024,id+' exceeds its total mesh reservation')
  checkWind(doc,id)
  // Re-run after growing every other form so shared mutable RNG fails.
  for(const args of regenerate)replay.add(growSpecies(...args))
  assert.equal(digest(doc),digest(replay))
})
