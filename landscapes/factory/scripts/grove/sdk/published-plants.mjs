// Expose the selected scenes of a published species to the patch fitter.
// The game needs no generator, source textures or unrelated levels of detail.
import assert from 'node:assert/strict'
import {sha} from '../files.mjs'
import {levelDocument} from '../prop-level.mjs'
import {plantGlb} from './plant-maps.mjs'
import {readLibrary} from '../read.mjs'
import {symbol} from './syntax.mjs'
import {windAllowance} from './bend.mjs'
import {fitsPlant,usefulMesh} from '../plant-lod.mjs'

function dimensions({name,parts,tags},manifest) {
  const {footprint,growth,supports:feet}=tags
  const mat=footprint?.kind==='mat'
  const root=mat?footprint.radius:growth?.radius??manifest.stemRadius
  if(mat)assert(manifest.layer==='ground'&&manifest.stemRadius===0&&
    Number.isFinite(footprint.skirt)&&footprint.skirt>0,'Invalid mat footprint for '+name)
  else assert(manifest.stemRadius>0,'Missing positive stem radius for '+name)
  // Use exported vertices. A stem's wind lever can be much shorter than a
  // spread of tillers or a leaning canopy, especially on the old stock.
  let height=0,low=Infinity,r2=0,stem=0,flutter=0
  const rim=[]
  for(const {attributes:{POSITION:p,_WIND:w,COLOR_0:c}} of parts) {
    assert(w instanceof Uint8Array&&c instanceof Uint8Array&&w.length===4*p.length/3&&c.length===w.length,
      'Missing wind paint for '+name)
    for(let i=0,k=0;i<p.length;i+=3,k+=4) {
      const x=p[i],y=p[i+1],z=p[i+2]
      height=Math.max(height,y)
      low=Math.min(low,y)
      r2=Math.max(r2,x*x+z*z)
      stem=Math.max(stem,w[k])
      flutter=Math.max(flutter,w[k+2])
      if(mat&&Math.abs(y+footprint.skirt)<1e-6) {
        assert(!(w[k]||w[k+1]||w[k+2]),'Unpinned mat rim in '+name)
        rim.push([x,z])
      }
    }
  }
  const crown=Math.sqrt(r2)
  assert(root>0&&height>0&&crown+1e-3>=root&&Number.isFinite(root+height+crown),'Missing measurements for '+name)
  if(mat) {
    const radius=rim.reduce((r,[x,z])=>Math.max(r,Math.hypot(x,z)),0)
    assert(rim.length>=3&&radius>0&&root>=radius-1e-6&&root<=radius+.00101,'Invalid mat radius for '+name)
  }
  const touchRadius=tags.animation?.touchRadius??manifest.wind?.touchRadius??0
  return {root,crown,height,low,feet,touchRadius:stem?touchRadius:0,mat:mat?{...footprint,rim}:undefined,
    sway:(speed,brush)=>windAllowance(speed,height,stem/255,flutter/255,brush)}
}

// Scope decoded metadata and the lazy, self-contained GLBs to a single
// delivery. Solid and passable stands of a variant share one model file.
export function publishedPlants(kit) {
  const {manifest:m}=kit,{id,entry,niche,soilDepth}=m
  const species={id,niche,soilDepth}
  assert(['tree','shrub','ground'].includes(m.layer),'Choose a grounded plant. '+id+' requires a host.')
  const src=JSON.parse(kit.file(entry))
  assert.equal(src.buffers[0].uri,id+'.bin')
  const bin=kit.file(src.buffers[0].uri),models=new Map()
  function level(member,lod) {
    const v=m.variants.find(n=>member==='v'+n)
    const stats=m.stats[v]?.find(level=>level.lod===lod)
    const name=[id,v,lod].join('-')
    if(models.has(name))return models.get(name)
    const scene=src.scenes.findIndex(s=>s.name===name)
    assert(stats?.triangles&&scene>=0,'Missing published '+id+' variant '+member+' at LOD '+lod)
    const mesh=src.meshes[src.nodes[src.scenes[scene].nodes[0]].mesh]
    const {species:owner,variant,lod:detail}=mesh.extras
    assert.deepEqual([mesh.name,owner,variant,detail],[name,id,v,lod])
    const data=readLibrary({...src,meshes:[mesh]},bin)[name]
    assert.equal(data.parts.reduce((n,p)=>n+p.indices.length,0),3*stats.triangles,'Incorrect triangle count for '+name)
    const file=name+'.glb'
    let payload
    const glb=cache=>payload??=plantGlb(levelDocument(src,bin,{name,scene,bytes:stats.bytes}),kit.file,cache)
    const model={kit:id,member,level:lod,file,species,canopy:m.layer==='tree',triangles:stats.triangles,
      model:async cache=>{kit.use(file,await glb(cache));return kit.art+symbol(name).toUpperCase()},
      glb,bytes:async()=>(await glb()).length,...dimensions(data,m)}
    models.set(name,model)
    return model
  }
  return ({members=m.variants.map(n=>'v'+n),lod='auto',solid=m.layer==='tree',bendAway=false})=>{
    assert(members.length,'Choose one or more variants from '+id)
    return members.map(member=>{
      const plant=level(member,lod==='auto'?1:lod)
      const far=lod==='auto'&&m.stats[Number(member.slice(1))].find(row=>row.lod===2)
      const next=far&&usefulMesh(plant.triangles,far.triangles)&&level(member,2)
      const distant=next&&fitsPlant(plant,next)?[next]:[]
      assert(!solid||!plant.mat,'A ground mat has no solid trunk')
      const brush=bendAway?plant.touchRadius:0
      assert(!bendAway||Number.isFinite(brush)&&brush>0,'Missing brush reach or stem wind for '+id+'/'+member)
      // Different behaviours are separate plantings of one shared GLB.
      const key=[id,member,lod,solid]
      if(brush)key.push(brush)
      const asset='grove-'+sha(JSON.stringify(key)).slice(0,12)
      return {...plant,asset,brush,radius:solid?plant.root:0,distant}
    })
  }
}
