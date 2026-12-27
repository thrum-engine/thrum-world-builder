// Allocate a bounded texel budget by world-space distance. One continuous
// height function supplies every edge normal. The guard texels are actual
// neighbouring samples, including the mip footprint at a page boundary.
import {join} from 'node:path'
import {readdirSync} from 'node:fs'
import sharp from 'sharp'
import {bake,exposedBed} from './portable.mjs'
import {quilt} from './materials.mjs'
import {clamp} from './math.mjs'
import assert from 'node:assert/strict'
import {requireValue} from './problems.mjs'
// Account for every mip and every 4x4 block, including small linear masks.
// The camera never reallocates the budget, so a walk cannot change the bake.
export function blockBytes(w,h){
  let bytes=0
  for(;;){
    bytes+=16*Math.ceil(w/4)*Math.ceil(h/4)
    if(w===1&&h===1)return bytes
    w=Math.max(w>>1,1);h=Math.max(h>>1,1)
  }
}
export async function allocation(dir,profile,maxPixels=21*1024*1024){
  const limit=profile.textureMiB*1024*1024
  const cover=profile.cover??0
  let reserved=blockBytes(8,8)*2+cover
  for(const name of readdirSync(dir).filter(name=>/\.(png|jpg)$/.test(name))){
    const {width,height}=await sharp(join(dir,name)).metadata()
    reserved+=blockBytes(width,height)
  }
  // With the fixed lattice, counted separately, reserve room for final
  // block rounding even when all plates are at their minimum resolution.
  const pixels=Math.min(maxPixels,Math.floor((limit-reserved-65536)*.75))
  requireValue(pixels>0,'The shared kit exhausts this device texture budget','BUDGET_TEXTURE','delivery/textureMiB',
    reserved+65536,limit,'Reserve space for ground textures by sharing or reducing asset maps.',{unit:'bytes'})
  return {limit,reserved,cover,pixels}
}
export function plates(bounds,centres,spacing=16,maxPixels=21*1024*1024){
  const [L,T,R,B]=bounds
  const tiles=[]
  for(let z=T;z<B;z+=spacing)for(let x=L;x<R;x+=spacing){
    const patch=[x,z,Math.min(x+spacing,R),Math.min(z+spacing,B)]
    const distance=Math.min(...centres.map(([a,b])=>Math.hypot(a-clamp(a,x,patch[2]),b-clamp(b,z,patch[3]))))
    const weight=Math.max(patch[2]-x,patch[3]-z)
    tiles.push({patch,distance,side:128,target:'bed-'+tiles.length,weight})
  }
  let remaining=maxPixels-tiles.length*128*128
  requireValue(remaining>=0,'Narrow the fixed study footprint or increase its surface budget',
    'BUDGET_GROUND','projection/rect',tiles.length*128*128,maxPixels,'Narrow the study bounds to reduce surface area.',{unit:'pixels'})
  // Intermediate powers of two suit block-compressed native colour plates.
  while(remaining>0){
    let best=null,priority=0
    for(const tile of tiles){
      const {distance,side,weight}=tile
      const value=weight/((distance+3.1)*side)
      if(side>=2048||value<=priority||1.25*side*side>remaining)continue
      best=tile;priority=value
    }
    if(!best)break
    const next=best.side*1.5
    const goal=Math.min(2048,2**Math.ceil(Math.log2(next)),Math.ceil(next/64)*64)
    if(goal*goal-best.side*best.side>remaining)break
    remaining-=goal*goal-best.side*best.side
    best.side=goal
  }
  return tiles
}
export const groundTint=packed=>packed?[.412,.396,.381,1]:[.83,.81,.76,1]

export async function groundTiles({source,dir,centres,relief,grid,bounds,pixels,packed=false,stone=null}){
  const tiles=plates(bounds,centres,16,pixels),draws=[],cache=new Map()
  const step=source.scene.ground.step
  let triangles=0
  for(const {patch,side,target} of tiles){
    const gutter=Math.min(side/16,12)
    const snow=await bake({...source,scene:{...source.scene,patch}},dir,side,{cache,gutter,target,colorOnly:true,packed})
    const t=grid(target+'-floor',dir,patch,step,relief,0,gutter/side)
    triangles+=t
    // Thrum's current detail normal is world-triplanar. Use a physical
    // repeat, independent of the baked colour's texture-coordinate atlas.
    const [x,z,r,b]=patch
    let gravel=0
    for(let i=0;i<5;i++)for(let j=0;j<5;j++){
      const u=x+(r-x)*(i+.5)/5,v=z+(b-z)*(j+.5)/5
      const stream=source.scene.world.river
      if(relief(u,v)<.75+(stream.datum??0)-v*stream.fall)gravel++
    }
    const normal=gravel>=6?'gravel-normal':(source.scene.canopy==='fir'?'duff-normal':'gneiss-normal')
    const material=packed?{rough:source.rockShelter ? .912 : stone ? .913 : .91,normal:'fine-soil',relief:[1.32,1.08]}
      :{rough:.91,normal,relief:[gravel>=6?.8:1.55,.91]}
    draws.push({mesh:target+'-floor',color:target,tint:snow?source.snowLight.tint:groundTint(packed),...material})
  }
  return {draws,triangles,tiles}
}

// The linear product has exactly the same footprint and mip count as a
// single detail normal. RG hold a continuous perturbation. BA are paired
// luminance residuals from the actual game materials. The halves wrap
// independently with a 1/64 guard on either end. See thrum-game/fine.wgsl.
export async function surfaceDetail(dir,kit,withNeedles=true,side=1024,options={}){
  const {soil='duff',debris=withNeedles?'needles':null}=options
  assert([soil,debris].every(k=>k===null||/^[a-z0-9-]+$/.test(k))&&soil,'Choose local soil tiles')
  assert(Number.isInteger(side/64)&&side>=128)
  const get=async name=>sharp(join(kit,name+'.jpg')).removeAlpha().resize(side,side).raw().toBuffer()
  const [duff,gravel,needles,moss,dn,gn]=await Promise.all([
    get(soil),get('gravel'),debris?get(debris):null,get('moss'),get(soil+'.normal'),get('gravel.normal')
  ])
  const size=side*side,edge=side/64,half=side/2,span=half-2*edge
  const byte=v=>Math.round(clamp(v,0,255)),data=Buffer.alloc(4*size)
  for(let i=0;i<size;i++)for(let c=0;c<2;c++)data[4*i+c]=byte(.72*dn[i*3+c]+.28*gn[i*3+c])
  const means={}
  function strip(rgb,bank,channel,gain,key){
    const w=span+side/8,cut=Buffer.alloc(w*side*3)
    const margin=Math.floor((side-w)/2)
    for(let y=0;y<side;y++)rgb.copy(cut,y*w*3,(margin+y*side)*3,(margin+y*side+w)*3)
    // Minimum-error seam on the short axis. Quilt returns the transpose.
    const band=quilt(cut,w,side,span)
    let sum=0
    const luma=i=>(.29*band[i*3]+.61*band[i*3+1]+.1*band[i*3+2])/255
    for(let i=0;i<span*side;i++)sum+=luma(i)
    const mean=means[key]=sum/(span*side)
    for(let y=0;y<half;y++)for(let x=0;x<side;x++){
      const v=x+side*((y+span-edge)%span)
      data[((y+bank*half)*side+x)*4+channel]=byte(128+gain*(luma(v)-mean))
    }
  }
  strip(duff,0,2,388,'soil')
  strip(gravel,0,3,382,'gravel')
  strip(needles??duff,1,2,341,'fall')
  strip(moss,1,3,398,'moss')
  const stone=options.stone?await stoneInsert(data,side,join(kit,'gneiss.jpg')):undefined
  await sharp(data,{raw:{width:side,height:side,channels:4}}).png().toFile(join(dir,'fine-soil.linear.png'))
  return {side,means,span,edge,soil,debris,stone,channels:['tangent-x','tangent-y','soil/fall','gravel/moss']}
}

// In a cliff biome the final quarter of the upper strip carries a stone
// tile in two halves, one per channel. A halo around each half continues
// the opposite half rather than clamping at the internal join. Scale the
// litter and moss together to preserve the same UVs and physical size.
export async function stoneInsert(data,side,file){
  assert(Number.isInteger(side/64)&&side>=128&&data.length===4*side*side)
  const edge=side/64,half=side/2,span=30*edge
  const w=46*edge,slice=14*edge,width=slice*2
  const tile=await sharp(file).removeAlpha().resize(width,span,{fit:'fill'}).raw().toBuffer()
  const tone=new Float32Array(width*span),patch=Buffer.alloc(side*2)
  let mean=0
  for(let i=0;i<tone.length;i++){
    tone[i]=.29*tile[3*i]+.61*tile[3*i+1]+.1*tile[3*i+2]
    mean+=tone[i]/tone.length
  }
  const ratio=side/w
  for(let y=0;y<half;y++){
    const row=(half+y)*side*4+2
    for(let i=0;i<side;i++)for(let c=0;c<2;c++)patch[i*2+c]=data[row+4*i+c]
    const b=width*((y+span-edge)%span)
    for(let c=0;c<2;c++){
      for(let x=0;x<48*edge;x++){
        const p=((x+w-edge)%w+.5)*ratio-.5,q=Math.floor(p),t=p-q
        const colour=patch[2*q+c]*(1-t)+patch[2*((q+1)%side)+c]*t
        data[row+4*x+c]=Math.round(colour)
      }
      for(let x=0;x<16*edge;x++){
        const p=(x+slice*c+width-edge)%width
        const i=b+p
        const lap=tone[i]-.25*(tone[b+(p+1)%width]+tone[b+(p+width-1)%width]+
          tone[(i+width)%tone.length]+tone[(i+tone.length-width)%tone.length])
        const d=tone[i]-mean+.19*lap
        data[row+4*(48*edge+x)+c]=Math.round(128+121*Math.tanh(.03*d))
      }
    }
  }
  return {mean,width,height:span}
}

// Preserve the full litter strip unless enough rock breaks through to
// merit a mineral chart. Survey the whole reach, independent of the eye.
export function exposedFace([l,t,r,b],height,stage,profile,survey){
  if(!profile?.fracture)return false
  const {above=24}=profile
  let area=0
  for(let z=t+.5;z<b;z++){
    const water=stage(z)
    for(let x=l+.5;x<r;x++){
      const level=height(x,z)-water
      if(level<=above&&(!survey||level<=.45))continue
      const dx=height(x+.5,z)-height(x-.5,z),dz=height(x,z+.5)-height(x,z-.5)
      if(level>above&&dx*dx+dz*dz>1)return true
      if(survey&&dx*dx+dz*dz>.16){
        area+=exposedBed(survey(x,z),Math.hypot(dx,dz),level,0)
        if(area>=4)return true
      }
    }
  }
  return false
}
