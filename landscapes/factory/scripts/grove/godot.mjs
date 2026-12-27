// A game installs a self-contained Node3D scene, never a project settings
// override. The test game and its camera, light and controls are separate.
import {join,resolve} from 'node:path'
import {readFileSync,writeFileSync,mkdirSync,copyFileSync,constants} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {describe} from './gltf.mjs'
import {assemblyFor,finishes,structureFiles} from './structures.mjs'
import {cascades} from './viaduct.mjs'
import {woodline} from './woodline.mjs'
import {cluster} from './pack.mjs'
import {roots} from './wood.mjs'
import {basis} from './basis.mjs'
import {compress,summary} from './compress.mjs'
import {godotEmbeds} from './godot-props.mjs'
import {tools,save,json,verify,fileHash,stamp,publish} from './files.mjs'
import {hashes} from './catalog.mjs'
import {read} from './read.mjs'
import {section} from '../world/terrain.mjs'
import {surfaceField} from './wake.mjs'
import {noise,ramp,clamp,mix} from './math.mjs'
import {ridges} from '../../viewers/grove/ridges.js'

const template=join(tools,'godot')
const moduleFiles=['habitat.gd','stream.gd','habitat.tscn','roots.gdshader','flora.gdshader','terrain.gdshader','structure.gdshader','prop.gdshader']
const exampleFiles=['project.godot','run.tscn','run.gd','pilot.gd','river.gdshader','sky.gdshader','mist.gdshader','spray.gdshader']
export function meshPayload(source,embeds){
  const blocks=[],models={},materials={}
  let offset=0
  function data(a){
    const b=Buffer.from(a.buffer,a.byteOffset,a.byteLength)
    const span=[offset,b.length]
    blocks.push(b);offset+=b.length
    return span
  }
  // Two banks of instanced buttresses. The game seats each vertex on the
  // same terrain triangle used for collision, even across a page boundary.
  const sockets=[],extra={},datum=.26
  // An explicitly treeless world can ship without any bark material.
  if(source.scene.canopy!=null)for(let v=0;v<4;v++){
    const levels=[0,1].map(level=>{
      const id='rootset-'+v+'-'+level
      const {model}=roots({asset:source.scene.canopy+'-0',id:'native-'+v,x:0,y:0,z:0,radius:datum},()=>0,level)
      extra[id]={name:id,parts:model.parts().map(part=>basis(part.buffers()))}
      return id
    })
    sockets.push({asset:'rootset-'+v,levels,ranges:[7.5,20],canopy:false,datum})
  }
  const civil=assemblyFor(source),infrastructure=[]
  if(civil)for(const model of civil.models){
    extra[model.name]={name:model.name,parts:model.parts().map(part=>part.buffers())}
    infrastructure.push({id:model.name,detail:model.tags.detail,cutoff:model.tags.cutoff})
  }
  for(const [name,model] of Object.entries({...source.models,...extra,...embeds?.parts})){
    // Root attachments outside a selected patch are generated from sites.
    if(model.tags?.parent)continue
    models[name]=model.parts.map(({material,indices,attributes:a})=>{
      const idx=new Uint32Array(indices.length)
      // Native ArrayMesh faces are clockwise. Keep the tangent handedness.
      for(let i=0;i<idx.length;i+=3){idx[i]=indices[i];idx[i+1]=indices[i+2];idx[i+2]=indices[i+1]}
      const finish=finishes[material]
      materials[material]=embeds?.materials[material]??(finish?{civil:material,...finish}:describe(material))
      return {material,p:data(a.POSITION),n:data(a.NORMAL),uv:data(a.TEXCOORD_0),
        c:data(a.COLOR_0),motion:data(a._WIND),t:a.TANGENT?data(a.TANGENT):null,idx:data(idx)}
    })
  }
  return {bytes:Buffer.concat(blocks),models,materials,sockets,course:civil?.data.track,
    infrastructure:civil?infrastructure:undefined}
}
function baseRaster(source){
  const {h,nx,nz}=source.data,{world}=source.scene
  const b=new Float32Array(h.length*4)
  for(let j=0;j<nz;j++){
    const row=section(world,world.grid.origin[1]+j)
    for(let i=0;i<nx;i++){
      const k=i+j*nx
      b[4*k]=h[k]
      b[4*k+1]=h[k-(i?1:0)]-h[k+(i+1<nx?1:0)]
      b[4*k+2]=h[k-(j?nx:0)]-h[k+(j+1<nz?nx:0)]
      b[4*k+3]=row.path
    }
  }
  return Buffer.from(b.buffer)
}

export async function godot(source,base,{editor=process.env.GODOT_BIN,format=source.scene.game?.delivery.textureFormat??(editor?'bc7':'rgba8')}={}){
  const {scene,area,kit,models,registry,descriptor}=source
  assert(scene.game?.engine==='godot','Select Godot in the receiving game before building')
  const files=Object.fromEntries([...moduleFiles,...exampleFiles].map(name=>[name,fileHash(join(template,name))]))
  assert(['bc7','rgba8'].includes(format),'Use bc7 or rgba8 for Godot')
  const embeds=await godotEmbeds(source,base)
  if(embeds)files['godot-props.mjs']=fileHash(join(tools,'godot-props.mjs'))
  const pack=meshPayload(source,embeds)
  const maps=new Set()
  for(const d of Object.values(pack.materials)){
    if(d.prop)continue
    for(const path of [d.base,d.normal,d.orm])if(path)maps.add(path)
  }
  for(const k of ['duff','moss','gravel','gneiss'])for(const ext of ['.jpg','.normal.jpg'])maps.add(k+ext)
  if(source.maps.textures['needles.jpg'])for(const ext of ['.jpg','.normal.jpg'])maps.add('needles'+ext)
  const encoded=format==='bc7'?await compress(kit,base,editor,maps):null
  if(encoded&&embeds)Object.assign(encoded,await compress(embeds.dir,base,editor,embeds.maps))
  const propMaps=new Set(embeds?.maps)
  const codecs=encoded&&Object.values(encoded).map(m=>[m.key,m.files.blocks])
  const key=stamp([descriptor,files,format,codecs,...(pack.course?structureFiles.map(name=>fileHash(join(tools,name))):[]),fileHash(join(tools,'godot.mjs')),fileHash(join(tools,'woodline.mjs')),fileHash(join(tools,'cohorts.mjs')),fileHash(join(tools,'pack.mjs')),fileHash(join(tools,'stream.mjs')),fileHash(join(tools,'wake.mjs')),fileHash(join(tools,'current.mjs')),fileHash(join(tools,'../../viewers/grove/ridges.js')),fileHash(join(tools,'gltf.mjs')),fileHash(join(tools,'wood.mjs')),fileHash(join(tools,'buttress.mjs')),fileHash(join(tools,'land.mjs')),fileHash(join(tools,'read.mjs')),fileHash(join(tools,'basis.mjs'))])
  const dir=join(base,source.id+'-'+key)
  const report=await publish(dir,async root=>{
    const into=join(root,'grove',source.id)
    mkdirSync(into,{recursive:true})
    for(const name of moduleFiles)copyFileSync(join(template,name),join(into,name))
    for(const name of exampleFiles){
      const src=readFileSync(join(template,name),'utf8')
      writeFileSync(join(root,name),src.replaceAll('@WORLD@',source.id))
    }
    // The sample game's horizon ends outside the walkable map. The
    // receiving game can supply its own distant landscape instead.
    const {pos,indices}=ridges(scene.world,source.data.h,{section,noise,ramp,clamp,mix},scene.hinterland)
    const vertices=new Float32Array(pos),triangles=new Uint32Array(indices.length)
    for(let i=0;i<indices.length;i+=3){
      triangles[i]=indices[i];triangles[i+1]=indices[i+2];triangles[i+2]=indices[i+1]
    }
    const header=Buffer.alloc(4)
    header.writeUInt32LE(vertices.byteLength)
    writeFileSync(join(root,'distance.grove'),Buffer.concat([header,Buffer.from(vertices.buffer),Buffer.from(triangles.buffer)]))
    writeFileSync(join(into,'library.grove'),pack.bytes)
    if(pack.course)writeFileSync(join(into,'course.grove'),JSON.stringify(pack.course))
    const bulk={}
    const install=(path,name)=>copyFileSync(path,join(into,name),constants.COPYFILE_FICLONE)
    const atlas=[...maps,...propMaps]
    for(const path of atlas){
      if(encoded){
        const {width,height,bytes,format:codec}=encoded[path]
        bulk[path]={width,height,bytes,codec}
        install(encoded[path].path,path+'.grove')
      }else{
        install(join(propMaps.has(path)?embeds.dir:kit,path),path+'.grove')
        if(path.endsWith('.cutout.png'))install(join(kit,path+'.mips'),path+'.mips.grove')
      }
    }
    const {files:areas}=verify(area)
    const bounds={},obstacles=[]
    for(const [name,row] of Object.entries(scene.layout.index)){
      install(join(area,row.file),name+'.grove')
      assert.equal(fileHash(join(into,name+'.grove')),areas[row.file])
      let min=Infinity,max=-Infinity
      const page=source.detail.page(name)
      for(const obstruction of page.meta.solids)obstacles.push(obstruction)
      for(const h of page.heights){min=Math.min(h,min);max=Math.max(h,max)}
      bounds[name]=[min-1,max+1]
    }
    const flow=surfaceField(source.data,scene.world,obstacles)
    if(flow)writeFileSync(join(into,'river.grove'),flow.bytes)
    writeFileSync(join(into,'survey.grove'),baseRaster(source))
    install(join(area,'habitat.rgba'),'climate.grove')
    const outside=woodline(scene,registry,{pos,indices})
    if(outside.length){
      const ext=cluster(outside,scene.stream.names,registry,32)
      const base=readFileSync(join(area,'placements.bin'))
      const ids=json(join(area,'placement-ids.json'))
      assert.equal(ids.length*40,base.byteLength)
      const groups=ext.cells.map(g=>({...g,start:g.start+ids.length}))
      writeFileSync(join(into,'horizon.grove'),Buffer.concat([base,ext.bytes]))
      writeFileSync(join(into,'horizon-names.grove'),JSON.stringify(ids.concat(ext.ids)))
      scene.stream={...scene.stream,cells:scene.stream.cells.concat(groups),
        bytes:base.byteLength+ext.bytes.byteLength,count:ids.length+ext.ids.length}
    }else{
      install(join(area,'placements.bin'),'horizon.grove')
      install(join(area,'placement-ids.json'),'horizon-names.grove')
    }
    const definitions=scene.stream.names.map(asset=>{
      const entry=registry[asset]
      return {asset,levels:entry.levels.map(l=>l.name),ranges:entry.ranges,
        canopy:!!entry.canopy,radius:entry.radius||0,bole:entry.bole}
    })
    definitions.push(...pack.sockets)
    const {views,roam,stream,layout,world,ground,game,sky,canopy}=scene
    const config={schema:1,descriptor,world,sky,infrastructure:pack.infrastructure,hinterland:scene.hinterland,canopy,views,roam,layout,definitions,game,bounds,
      ...(flow?{riverField:flow.info}:{}),...(pack.course?{cascades:cascades(pack.course)}:{}),
      ground:{step:ground.step,nx:source.data.nx,nz:source.data.nz},stream,
      format,bulk,outskirts:outside.length,atlas,embeds:embeds?.instances,models:pack.models,materials:pack.materials,placements:source.siteReport.instances}
    writeFileSync(join(into,'site.grove'),JSON.stringify(config))
    const checks=hashes(into),items=Object.fromEntries(Object.keys(checks).map(f=>['grove/'+source.id+'/'+f,checks[f]]))
    for(const name of [...exampleFiles,'distance.grove'])items[name]=fileHash(join(root,name))
    if(encoded){
      save(join(root,'texture-report.json'),Object.fromEntries(Object.entries(encoded).map(([k,{path,...data}])=>[k,data])))
      items['texture-report.json']=fileHash(join(root,'texture-report.json'))
    }
    const textures=encoded?summary(encoded):{format:'RGBA8',textures:atlas.length,bytes:[...maps].reduce((a,name)=>a+source.maps.textures[name].rgba8Mips,embeds?.rgba8??0)}
    return {key,textures,engine:'godot',game:scene.game.name,descriptor,entry:'grove/'+source.id+'/habitat.tscn',
      placements:config.placements,models:Object.keys(pack.models).length,pages:Object.keys(bounds).length,
      bytes:pack.bytes.length,files:items}
  })
  return {dir,report}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [out,id,dest]=process.argv.slice(2)
  const {dir,report}=await godot(read(out,id,[0,0,0,0]),resolve(dest))
  const {files,...summary}=report
  console.log(dir,summary)
  save(join(dest,id+'.json'),{directory:id+'-'+report.key,entry:report.entry})
}

