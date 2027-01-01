// The last row of the signed terrain is also the first row of the
// backdrop. Do not resample the source, enlarge physics or extend roads.
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {BufferGeometry,Float32BufferAttribute} from 'three'
import {clamp,mix,noise,ramp,seed} from '../math.mjs'
import {Document} from '../gltf.mjs'
import {asModel} from '../read.mjs'
import {treeline} from './horizon-forest.mjs'

const soils={
  grass:[.105,.122,.043],sand:[.34,.265,.162],rock:[.139,.125,.095],
  mud:[.098,.080,.047],gravel:[.285,.235,.20],snow:[.78,.818,.85]
}

// Clockwise around a square. The duplicated north-west endpoint is
// the only UV seam, including on a rectangular site with padded sides.
function side(face,t,r){
  const a=(2*t-1)*r
  return face===0?[a,-r]:face===1?[r,a]:face===2?[-a,r]:[-r,-a]
}

function edge(grid,height){
  const n=grid.width-1,cell=Math.fround(+grid.cell.toFixed(6))
  const span=n*cell
  const get=(i,j)=>height.readInt32LE(4*(i+j*(n+1)))/1e4
  function border(face,t,inset=0){
    const steps=Math.min(n>>2,Math.round(inset/cell))
    const [x,z]=side(face,clamp(t),n/2-steps)
    const a=clamp(x+n/2,0,n),b=clamp(z+n/2,0,n)
    const i=Math.floor(a),j=Math.floor(b)
    return mix(get(i,j),get(Math.ceil(a),Math.ceil(b)),Math.max(a-i,b-j))
  }
  return {span,n,cell,border}
}

export function datum(source,design){
  const controls=source.physical?.spec.hydrology
  const sea=design.water?.find(w=>w.kind==='sea')
  if(!controls&&!sea)return null
  const river=controls?.kind==='river'?source.physical.world.river:null
  const offset=(river?.datum??0)+(controls?.mean??sea.height)
  return {coast:!river,low:controls?.low??sea.height,offset,fall:river?.fall??0}
}

function continuation(edge,settings,water,grid,s){
  const {span,border}=edge
  const rise=settings.relief??Math.min(74,.23*span)
  const belt=Math.min(100,settings.distance*.55)
  return (face,t,d)=>{
    const [x,z]=side(face,t,span/2+d)
    const h=border(face,t)
    if(d===0)return [x,h,z]
    const horizon=water?water.offset-(grid.z+z)*water.fall:null
    const shore=water?horizon+(z-side(face,t,span/2)[1])*water.fall:null
    // Open coast stays open at every tide. Let an existing intertidal
    // edge fade into the shelf, with no isolated specks beyond the bar.
    const blend=ramp(0,8,d)
    if(water?.coast&&h<=shore){
      return [x,mix(h,Math.min(water.low-2,h-.8),blend),z]
    }
    const spread=Math.min(.092,d*.104/span)
    const avg=(border(face,t-spread)+2*h+border(face,t+spread))/4
    const grade=clamp((avg-border(face,t,5))/5,-.33,.68)
    const r=noise(x/34,z/34,s),f=noise(x/12,z/12,s+7)
    const rugged=.14+.46*noise(x/80,z/80,s+3)+.36*r+.22*f
    const slope=grade*Math.min(d,8)*(1-ramp(12,65,d))
    const roll=rise*rugged*ramp(0,belt*(.66+.8*r),d)
    const wrinkled=Math.min(2.7,rise*.10)*ramp(0,23,d)*(r+f-1)
    const land=mix(h,avg,blend)+slope+roll+wrinkled
    if(!water)return [x,land,z]
    if(water.coast){
      const inland=ramp(0,1.15,h-shore)
      const shelf=mix(h,water.low-1.6,blend)
      return [x,mix(shelf,land,inland),z]
    }
    // Continue the longitudinal grade through each valley mouth. Stagger
    // the flanking ridges so the upstream gap closes behind a bend.
    const gorge=ramp(0,5,h-shore)
    const toe=mix(h-shore,-.28,blend)+horizon
    return [x,mix(toe,land,Math.max(gorge,ramp(7+7*r,30+20*f,d))),z]
  }
}

function zipper(inner,outer,triangles){
  const a=inner.first,b=outer.first,n=inner.steps,m=outer.steps
  for(let i=0,j=0;i<n||j<m;){
    if(j===m||(i<n&&(i+1)*m<=(j+1)*n)){
      triangles.push(a+i,a+i+1,b+j)
      i++
    }else{
      triangles.push(a+i,b+j+1,b+j)
      j++
    }
  }
}

export function horizonMesh(grid,heights,options={},water=null,s=0){
  const settings={distance:174,...options}
  const edgeData=edge(grid,heights)
  const {span,n}=edgeData
  const where=continuation(edgeData,settings,water,grid,s)
  const rings=[],p=[],uv=[],triangles=[]
  const distances=[0,1.25,3,6,10,16,24,34,47,63,83,109,141,180,228,288,364,458]
    .filter(x=>x<settings.distance*.94).concat(settings.distance)
  for(const [j,d] of distances.entries()){
    // The full resolution inner row can be over eight thousand samples.
    // Every subsequent strip has a bounded cost even on a 2 km world.
    const steps=j===0?4*n:4*Math.min(Math.ceil(350/(1+.38*j)),
      Math.max(12,Math.ceil((span+d*2)/(1.1+d*.14))))
    const ring={first:p.length/3,steps,d}
    for(let i=0;i<=steps;i++){
      const u=i/steps*4,face=Math.floor(u)%4
      p.push(...where(face,u%1,d))
      uv.push(i/steps,.012+.976*j/(distances.length-1))
    }
    if(j)zipper(rings[j-1],ring,triangles)
    rings.push(ring)
  }
  const geo=new BufferGeometry()
  geo.setAttribute('position',new Float32BufferAttribute(p,3))
  geo.setIndex(triangles)
  geo.computeVertexNormals()
  for(const {first,steps} of rings){
    const normal=geo.attributes.normal.array
    const a=first*3,b=(first+steps)*3
    for(let i=0;i<3;i++)normal[a+i]=normal[b+i]=normal[a+i]+normal[b+i]
  }
  geo.normalizeNormals()
  const attributes={
    POSITION:geo.attributes.position.array,NORMAL:geo.attributes.normal.array,TEXCOORD_0:new Float32Array(uv)
  }
  return {surface:{material:'horizon',attributes,indices:geo.index.array},rings,span}
}

function row(values,ring,t,axis){
  const k=t*ring.steps,i=Math.floor(k),j=3*(ring.first+i)+axis
  return mix(values[j],values[j+3],k-i)
}

// A small continuous strip around all four sides. Bake colour alone.
// Shadows and sky irradiance still come from the engine at runtime.
async function paint(mesh,design,water,grid,s){
  const {rings,surface:{attributes:{POSITION:p,NORMAL:n}}}=mesh
  const colour=design.horizon.colour??soils[design.soils?.base??'grass']??soils.grass
  const shelf=soils[design.soils?.layers?.find(a=>a.below)?.soil]??soils.mud
  const width=1024,height=128,data=Buffer.alloc(width*height*3)
  for(let j=0;j<height;j++){
    const v=clamp(((j+.5)/height-.012)/.976)*(rings.length-1)
    const index=Math.min(rings.length-2,Math.floor(v))
    const a=rings[index],b=rings[index+1]
    for(let i=0;i<width;i++){
      const t=(i+.5)/width
      const value=(field,k)=>mix(row(field,a,t,k),row(field,b,t,k),v-index)
      const x=value(p,0),y=value(p,1),z=value(p,2),slope=1-value(n,1)
      const wet=water?1-ramp(.1,1.1,y-water.offset+(grid.z+z)*water.fall):0
      const rock=ramp(.105,.29,slope)
      const tint=.40+.40*noise(x/1.6,z/1.6,s+2)+.48*noise(x/4,z/4,s)+.3*noise(x/19,z/19,s+1)
      for(let k=0;k<3;k++){
        const c=mix(mix(colour[k],shelf[k],wet),soils.rock[k],rock)
        data[(j*width+i)*3+k]=Math.round(255*clamp(c*tint)**(1/2.2))
      }
    }
  }
  return sharp(data,{raw:{width,height,channels:3}}).png().toBuffer()
}

export async function horizon(source,grid,heights,design){
  const options=design.horizon
  const s=seed('horizon',source.scene.world.seed)
  const water=datum(source,design)
  const mesh=horizonMesh(grid,heights,options,water,s)
  const parts=[mesh.surface],textures=new Map()
  textures.set('terrain.png',await paint(mesh,design,water,grid,s))
  const forest=await treeline(source,mesh,grid,options.forest??1,water,s)
  if(forest){
    parts.push(forest.part)
    textures.set('vista.cutout.png',forest.texture)
  }
  const doc=new Document({wind:false})
  doc.materials.set('horizon',doc.g.materials.push({name:'horizon',pbrMetallicRoughness:{
    baseColorTexture:doc.texture('terrain.png'),roughnessFactor:.94,metallicFactor:0
  }})-1)
  doc.add(asModel({name:'valley-edge',parts,tags:{}}))
  doc.place('valley-edge')
  const bytes=doc.binary(name=>textures.get(name))
  const report={distance:mesh.rings.at(-1).d,edge:mesh.rings[0].steps,triangles:mesh.surface.indices.length/3,
    trees:forest?.count??0,crowns:forest?.part.indices.length/3||0,species:forest?.species??[],
    primitives:parts.length,bytes:bytes.length}
  assert(report.triangles<30000&&report.crowns<=35000&&report.bytes<3*1024*1024,'Horizon exceeded its geometry or byte budget')
  return {bytes,report}
}
