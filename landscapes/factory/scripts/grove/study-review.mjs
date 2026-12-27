// Inspect private photographs or generated studies offline. The width of
// each view is in source pixels because the game chooses the world scale.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {sha} from './files.mjs'
import {sheet} from './macro-sheet.mjs'
import {texturePeriod} from './texture-period.mjs'
import {extractBotanicalSheet,prepareBarkStudy} from './organ-mesh.mjs'
import {validateLayer} from './layers.mjs'
import {material,rawImage,tileSizes} from './materials.mjs'

async function preview(dir,size,id,subtitle,measurement,draw){
  const views=[],panels=[],file='preview.png'
  async function add(name,caption,image){
    const data=await image.removeAlpha().resize(size,size,{fit:'fill'}).toColourspace('srgb').raw().toBuffer()
    assert.equal(data.length,size*size*3)
    panels.push(data)
    views.push({name,caption})
  }
  await draw(add)
  assert.equal(views.length,6)
  await sheet(panels,views,join(dir,file),size,{title:id,subtitle,measurement})
  return [{file,panels:6,views}]
}

async function leaves(id,bytes,dir,size){
  const file=id+'.cutout.png',path=join(dir,file)
  const {width:w}=await extractBotanicalSheet(bytes,path)
  const data=await sharp(path).extractChannel(3).raw().toBuffer()
  const cells=[],half=w/2
  for(let i=0;i<4;i++){
    const left=i%2*half,top=(i>>1)*half
    let coverage=0,edge=0
    for(let y=0;y<half;y++)for(let x=0;x<half;x++){
      if(data[(top+y)*w+left+x]<128)continue
      coverage++
      if(Math.min(x,y,half-x-1,half-y-1)<=6)edge++
    }
    assert(coverage>half*half*.005,'Missing organ in cell '+(i+1)+' of '+id)
    assert.equal(edge,0,'Leave a white or transparent margin around organ '+(i+1))
    cells.push({left,top,width:half,height:half,coverage:coverage/(half*half)})
  }
  const sheets=await preview(dir,size,id,'Botanical study   /   Cutout atlas',w+' × '+w+' px   ·   4 cells',async add=>{
    await add('Dark surround','2 × 2',sharp(path).flatten({background:'#182829'}))
    await add('Light surround','2 × 2',sharp(path).flatten({background:'#f7f6f0'}))
    for(const [i,{coverage,...box}] of cells.entries())
      await add('Cell '+(i+1),(coverage*100).toFixed(1)+'% cover',sharp(path).extract(box).flatten({background:'#aab5ac'}))
  })
  return {atlas:{file,width:w,height:w,cells,traceGrid:2},sheets}
}

// Diffuse response under two opposed lights. Reconstruct the tangent
// normals after resampling. A flipped channel reverses the apparent relief.
function relight(rgb,normal,orm,side){
  const out=Buffer.alloc(rgb.length)
  for(let i=0;i<rgb.length;i+=3){
    const x=normal[i]-128,y=normal[i+1]-128,z=normal[i+2]-128
    const light=Math.max(0,(-.84*x*side+.26*y+.478*z)/(Math.hypot(x,y,z)||1))
    const factor=(orm[i]/255*(.24+light*1.35))**(1/2.2)
    for(let c=0;c<3;c++)out[i+c]=Math.min(255,Math.round(rgb[i+c]*factor))
  }
  return out
}

async function surfaces(dir,size,id,role,maps){
  const all={},pixels={},widths={}
  for(const [name,file] of Object.entries(maps)){
    const image=sharp(join(dir,file))
    const {width,height,channels}=await image.metadata()
    assert(width===height&&channels===3,'Expected square RGB '+name)
    widths[name]=width
    all[name]=image
    pixels[name]=await image.clone().resize(1024,1024).raw().toBuffer()
  }
  const {albedo,normal,orm}=pixels
  let back=0
  for(let i=2;i<normal.length;i+=3)if(normal[i]<112)back++
  assert(back<normal.length/300,'Normals point below the surface')
  const period=await texturePeriod(join(dir,maps.albedo))
  const sheets=await preview(dir,size,id,role+'   /   Surface study',widths.albedo+' px   ·   3 maps',async add=>{
    await add('Base colour',widths.albedo+' px',all.albedo)
    await add('Tangent normals',widths.normal+' px',all.normal)
    await add('Occlusion · rough · metal',widths.orm+' px',all.orm)
    const lit=side=>rawImage(relight(albedo,normal,orm,side),1024)
    await add('Light from left','1 × 1',lit(1))
    // Sample all four wraps. Keep the centre joint visible in the print.
    const half=Math.ceil(size/2)
    const tile=await all.albedo.clone().resize(half,half).png().toBuffer()
    const repeated=await sharp({create:{width:half*2,height:half*2,channels:3,background:'#fff'}})
      .composite([{input:tile,tile:true,gravity:'northwest'}]).png().toBuffer()
    await add('Repeat','2 × 2',sharp(repeated))
    await add('Light from right','1 × 1',lit(-1))
  })
  return {maps,widths,period,sheets}
}

export async function inspectStudy(kind,id,source,inputs,dir,size){
  if(kind==='material'){
    const layer=inputs.recipe('world/materials/'+id+'.json')
    validateLayer(source,layer)
    const ref=layer.source
    const data={}
    if(typeof ref==='string')inputs.include([ref])
    else for(const [name,r] of [['base',ref],['normal',ref.normal],['orm',ref.orm]])if(r){
      data[name]=inputs.read(r.file)
      assert.equal(sha(data[name]),r.sha256,'Material changed. Review and re-pin '+r.file)
    }
    const stats=await material(dir,source,tileSizes[source],null,layer,data.base?data:null)
    const maps={albedo:source+'.jpg',normal:source+'.normal.jpg',orm:source+'.orm.jpg'}
    return {role:source,stats,...await surfaces(dir,size,id,source,maps)}
  }
  const bytes=inputs.read(source)
  const {format,width,height,pages,orientation}=await sharp(bytes,{limitInputPixels:8192**2}).metadata()
  assert(['png','jpeg','webp'].includes(format)&&width>=64&&height>=64&&(!pages||pages===1)&&
    (!orientation||orientation===1),'Use one unrotated PNG, JPEG or WebP of at least 64 × 64 px')
  if(kind==='leaves'){
    assert.equal(width,height,'Use a square 2 × 2 botanical study')
    return leaves(id,bytes,dir,size)
  }
  const maps=await prepareBarkStudy(bytes,dir,id,{lossless:true})
  return surfaces(dir,size,id,'Bark',maps)
}
