// A single grain sheet shared by all live cells. Each patch comes from
// the parent rock. Keep branch and grass pages at the small size when
// the biome has no pebbles.
import {join} from 'node:path'
import {sources,sourceIndex,fileHash,sha} from './files.mjs'
import sharp from 'sharp'
import assert from 'node:assert/strict'
import {clamp} from './math.mjs'
import {pebbleChart} from './clast.mjs'

function sheetBytes(side){
  assert([64,128,256].includes(side),'Unsupported ground cover chart')
  // Mineral and vegetation layers plus the shared white fallback.
  return 4+8*(4*side*side-1)/3
}

export function coverTextureBytes(layer){
  return layer?sheetBytes(Math.sqrt(layer.grain.length)):0
}

function grainSide(cover,settings){
  const stones=cover.product.layer.pages.some(row=>row.counts[0]>0)
  const dim=stones?settings?.grainSize??256:64
  assert([64,128,256].includes(dim),'Choose a grain sheet of 64, 128 or 256 pixels')
  return dim
}

// These two runtime textures do not enter the cooker's manifest. Reserve
// them before sizing the ground plates, using the actual admitted pages.
export function plannedCoverBytes(cover,settings){
  return cover?sheetBytes(grainSide(cover,settings)):0
}

// Isolate a fine octave independently for each mineral so that veins
// from a bright seam don't turn adjacent chips into pure white flecks.
export function gradeGrain(data,edge){
  assert(data.length===edge*edge&&Number.isInteger(edge)&&edge>=4)
  const mean=data.reduce((s,n)=>s+n,0)/data.length
  const dev=Math.max(2,Math.sqrt(data.reduce((s,n)=>s+(n-mean)**2,0)/data.length))
  const result=Buffer.alloc(data.length)
  const at=(x,y)=>data[clamp(x,0,edge-1)+edge*clamp(y,0,edge-1)]
  for(let i=0;i<data.length;i++){
    const x=i%edge,y=Math.floor(i/edge),v=data[i]
    const nearby=(at(x-1,y)+at(x+1,y)+at(x,y+1)+at(x,y-1))*.25
    const relative=(v-mean+.62*(v-nearby))/dev
    result[i]=Math.round(168+85*Math.tanh(relative*.43))
  }
  return result
}

export async function scatterLayer(cover,scene,settings){
  const name=settings?.mineral??(scene.canopy==='parasol'?'basalt':'riverstone')
  assert(['riverstone','gneiss','basalt'].includes(name),'Choose a retained stone source')
  const meta=sourceIndex([name])[name],file=join(sources,meta.file)
  assert.equal(fileHash(file),meta.sha256)
  const {width:w,height:h}=await sharp(file).metadata()
  const dim=grainSide(cover,settings)
  const edge=dim/2,material=Buffer.alloc(dim*dim)
  const centres=[[.218,.29],[.732,.186],[.252,.74],[.763,.722]]
  const patch=Math.min(w,h)
  for(const [index,[u,v]] of centres.entries()){
    const width=Math.round([.334,.231,.153,.279][index]*patch)
    const left=Math.round(u*w-width/2),top=Math.round(v*h-width/2)
    const raw=await sharp(file).extract({left,top,width,height:width})
      .resize(edge,edge).removeAlpha().greyscale().raw().toBuffer()
    const sample=gradeGrain(raw,edge)
    const start=(index%2)*edge+(index>>1)*edge*dim
    for(let y=0;y<edge;y++)sample.copy(material,start+y*dim,y*edge,y*edge+edge)
  }
  return {...cover.product.layer,chart:pebbleChart(),grain:[...material],mineral:{id:name,source:meta.sha256,pixels:sha(material)}}
}
