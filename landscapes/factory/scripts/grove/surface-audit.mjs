// Prototype the cost of replacing baked bed plates with the game's layered
// sources. Cook complete sets. This does not claim the engine draws them.
import {join,resolve,basename} from 'node:path'
import {copyFileSync,readdirSync,mkdirSync,existsSync} from 'node:fs'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {fileHash,tools,stamp,verify,publish,json,save} from './files.mjs'
import {cook,storeReport} from './thrum.mjs'
import {reduceLevel,role,filterMask} from './mips.mjs'
import {coverage} from './leaves.mjs'
import {clamp} from './math.mjs'

const terrain=/^(weight-.*|wetness)\.linear\.png$|^landscape\.png$/
export function charge(w,h,mode){
  let bytes=0
  for(;;){
    bytes+=mode==='RGBA8'?4*w*h:16*Math.ceil(w/4)*Math.ceil(h/4)
    if(w===1&&h===1)return bytes
    w=Math.max(w>>1,1);h=Math.max(h>>1,1)
  }
}
// A resolution step costs more for canopy cutouts and unique bark. Keep a
// common pixel lattice for registered fields even after reducing a profile.
export function fitProfile(textures,limit,mode){
  const groups=new Map()
  for(const image of textures){
    const group=terrain.test(image.name)?'ground':image.name
    if(!groups.has(group))groups.set(group,{group,images:[],level:0})
    groups.get(group).images.push(image)
  }
  const bytes=(g,k=g.level)=>g.images.reduce((t,v)=>t+charge(Math.max(1,v.width>>k),Math.max(1,v.height>>k),mode),0)
  const rows=[...groups.values()]
  const first=rows.reduce((t,g)=>t+bytes(g),0)
  let total=first
  while(total>limit){
    let best,cost=Infinity
    for(const g of rows){
      const size=g.images[0]
      if(Math.min(size.width,size.height)>>g.level<=64)continue
      const emphasis=size.priority??(g.group==='ground'?2.43:/cutout|bark\.jpg/.test(g.group)?3.4:/breeze|orm/.test(g.group)?.49:1.55)
      const penalty=emphasis/(Math.max(size.width,size.height)>>g.level)
      if(penalty<cost){best=g;cost=penalty}
    }
    assert(best,'The minimum texture set is too large for this profile')
    total-=bytes(best)-bytes(best,best.level+1)
    best.level++
  }
  const levels=Object.fromEntries(rows.map(g=>[g.group,g.level]))
  return {first,total,limit,mode,levels}
}
export async function reduce(path,to,level,between){
  const name=basename(path)
  if(level===0&&!between){copyFileSync(path,to);return}
  const roleName=role(name.replace('-normal.linear.','.normal.').replace('-orm.linear.','.orm.'))
  let {data,info:{width,height}}=await sharp(path).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const target=roleName==='mask'?coverage(data):null
  if(between){
    assert(target!=null||roleName==='color','Only colour plates and cutouts support intermediate extents')
    const [w,h]=between
    data=filterMask(data,width,height,w,h,target!=null)
    width=w;height=h
  }else for(let i=0;i<level;i++){
    assert(!(width%2||height%2),'Odd texture size in '+name)
    data=reduceLevel(data,width,height,roleName)
    width>>=1;height>>=1
  }
  let info
  if(target!=null){
    const bins=new Uint32Array(256)
    for(let i=3;i<data.length;i+=4)bins[data[i]]++
    let sum=0,t=255
    for(;t>0&&sum+bins[t]<target*width*height;t--)sum+=bins[t]
    const gain=clamp(128/Math.max(1,t),.8,1.9)
    for(let i=3;i<data.length;i+=4)data[i]=Math.min(255,Math.round(data[i]*gain))
    info={target,actual:coverage(data)}
    assert(Math.abs(target-info.actual)<.035,'Coverage changed on '+name)
  }
  await sharp(data,{raw:{width,height,channels:4}}).png().toFile(to)
  return info
}
// Model maps need their original GLBs to select colour, ORM and normal
// mip filters. The texture audit counts only KTX payload from the store.
export function includePropMeshes(source,output){
  if(!readdirSync(output).some(f=>f.endsWith('.map.png')))return 0
  const meshes=readdirSync(source).filter(f=>f.startsWith('prop-')&&f.endsWith('.glb'))
  for(const name of meshes)copyFileSync(join(source,name),join(output,name))
  assert(meshes.length,'Model map without any prop mesh')
  return meshes.length
}
export async function auditSurfaces(surfaces,exhibit,base,devices,exe){
  assert(exe,'Set THRUM_COOK to verify the complete texture payload')
  exe=resolve(exe);exhibit=resolve(exhibit)
  const source=join(exhibit,'source')
  const projection=json(join(exhibit,'projection.json'))
  const product=verify(surfaces),entry=json(join(surfaces,'ground.json'))
  assert.deepEqual(product.input.descriptor,projection.source,'Expected a projection of the same published scene')
  const replaced=new Set(projection.tiles.map(p=>p.target+'.png'))
  if(projection.fine)replaced.add('fine-soil.linear.png')
  const inventory=new Map()
  for(const f of readdirSync(source).sort()){
    if(!/\.(jpg|png)$/.test(f)||replaced.has(f))continue
    inventory.set(f,join(source,f))
  }
  for(const [f,h] of Object.entries(entry.sourceHashes)){
    const name=f.replace('.normal.jpg','-normal.linear.jpg').replace('.orm.jpg','-orm.linear.jpg')
    if(inventory.has(name))assert.equal(fileHash(inventory.get(name)),h,'Layer mismatch '+name)
    else inventory.set(name,join(surfaces,f))
  }
  const textures=[]
  for(const [name,path] of inventory){
    const {width,height}=await sharp(path).metadata()
    textures.push({name,width,height,sha256:fileHash(path)})
  }
  const variants=[]
  for(const [id,mode] of [['mac','ASTC4x4'],['chrome','RGBA8']]){
    if(!devices[id])continue
    const plan=fitProfile(textures,devices[id].textureMiB*(1<<20),mode)
    const key=stamp([product.key,basename(exhibit),fileHash(exe),fileHash(join(tools,'surface-audit.mjs')),
      fileHash(join(tools,'mips.mjs')),textures,plan,sharp.versions])
    const dir=join(base,id+'-'+key)
    const report=await publish(dir,async folder=>{
      const output=join(folder,'source')
      mkdirSync(output)
      const table={}
      for(const row of textures){
        const {name}=row
        const level=plan.levels[terrain.test(name)?'ground':name]
        const file=level?name.replace(/\.jpg$/,'.png'):name
        const alpha=await reduce(inventory.get(name),join(output,file),level)
        table[name]={file,level,alpha}
      }
      const n=textures.length
      assert.equal(readdirSync(output).length,n)
      const meshCount=includePropMeshes(source,output)
      const pub=cook({dir:folder,expected:3*n+meshCount,textureCount:n,meshCount},exe)
      const actual=pub.profiles[mode].payload
      assert.equal(actual,plan.total,'Cooked bytes differ from the planned mips')
      assert(actual<=plan.limit)
      save(join(folder,'plan.json'),{surface:entry.key,projection:basename(exhibit),textures,table,plan})
      const files=Object.fromEntries(['publication.json','plan.json','store/HEAD',...readdirSync(output).map(f=>'source/'+f)]
        .map(f=>[f,fileHash(join(folder,f))]))
      return {id,key,mode,files,head:pub.head,fullBytes:plan.first,payload:actual,limit:plan.limit,images:n,
        description:'KTX2 mip payload of proposed replacement game textures only. Excludes GPU alignment, render targets, atmosphere and dynamic resources.'}
    })
    const actual=storeReport(join(dir,'store'))
    assert.deepEqual(actual,json(join(dir,'publication.json')).profiles)
    const {files,...summary}=report
    variants.push({dir,...summary})
  }
  assert(variants.length,'The project has no Mac or Chrome trial texture budget')
  return variants
}
