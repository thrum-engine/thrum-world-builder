import * as T from 'three'
import {GLTFLoader} from '/loaders/GLTFLoader.js'
import {decode,tier} from '/stream.mjs'
import {cameraLead,leafFringe,previewPlant,previewLevel,previewShadow,projectedDistance,settlePlant} from '/plant-lod.mjs'
import {resident,unpack} from '/pages.mjs'
import {refined} from './relief.js'
import {sample} from '/terrain.mjs'
import {roots} from '/grove/wood.mjs'
import {foliageVS,foliageFS,foliageDepthFS} from './light.js'

const fetchOK=async (url,signal)=>{
  const response=await fetch(url,{signal})
  if(!response.ok)throw Error(response.status+' '+url)
  return response
}
export const json=async url=>(await fetchOK(url)).json()
const bytes=async (url,signal)=>(await fetchOK(url,signal)).arrayBuffer()
const loader=new T.TextureLoader()
const texture=async (url,linear=false,repeat=true)=>{
  const t=await loader.loadAsync(url)
  t.flipY=false
  t.colorSpace=linear?T.NoColorSpace:T.SRGBColorSpace
  t.wrapS=t.wrapT=repeat?T.RepeatWrapping:T.ClampToEdgeWrapping
  t.anisotropy=4
  if(url.endsWith('.cutout.png')){
    const input=await bytes(url+'.mips')
    t.generateMipmaps=false
    let {width:w,height:h}=t.image,offset=0
    t.mipmaps=[t.image]
    while(w>1||h>1){
      w=Math.max(w>>1,1);h=Math.max(h>>1,1)
      t.mipmaps.push(new ImageData(new Uint8ClampedArray(input,offset,4*w*h),w,h))
      offset+=4*w*h
    }
    if(offset!==input.byteLength)throw Error('Incorrect mip file '+url)
  }
  t.needsUpdate=true
  return t
}
async function library(url){
  const doc=await json(url)
  const materials=Object.fromEntries(doc.materials.map(m=>{
    const ref=entry=>entry?doc.images[doc.textures[entry.index].source].uri.split('/').pop():null
    return [m.name,{map:ref(m.pbrMetallicRoughness.baseColorTexture),mask:m.alphaMode==='MASK',
      normal:ref(m.normalTexture),orm:ref(m.pbrMetallicRoughness.metallicRoughnessTexture),
      sides:m.doubleSided===true,cutoff:m.alphaCutoff??.5,emission:!!m.emissiveFactor}]
  }))
  // GLTFLoader decodes the geometry exactly as delivered. One shared texture
  // table binds the declared maps for both the site and library, including mips.
  doc.materials=doc.materials.map(({name})=>({name}))
  const gltf=await new GLTFLoader().parseAsync(JSON.stringify(doc),url.slice(0,url.lastIndexOf('/')+1))
  const nodes=Object.fromEntries(doc.nodes.map(({name},i)=>{
    const parts=[]
    gltf.scene.children[i].traverse(p=>{
      if(p.isMesh)parts.push({name:p.material.name,geometry:p.geometry})
    })
    return [name,parts]
  }))
  return {nodes,materials}
}
export async function load(descriptor){
  const a='/data/'+descriptor.site+'/',b='/data/'+descriptor.kit+'/'
  const scene=await json(a+'scene.json')
  const c='/data/'+descriptor.area+'/'
  const [hi,surf,stream,maps,kit,custom,g,extras,ids]=await Promise.all([
    bytes(c+'heights.f32'),bytes(c+'surface.u32'),bytes(c+'placements.bin'),
    json(b+'maps.json'),json(b+'registry.json'),json(a+'registry.json'),library(b+'library.gltf'),
    scene.attachments?library(a+'attachments.gltf'):{},json(c+'placement-ids.json')])
  const materials={...g.materials,...extras.materials}
  if(!materials.moss&&scene.canopy==='fir')materials.moss={map:'moss.jpg',normal:'moss.normal.jpg',orm:'moss.orm.jpg'}
  const files=new Set(Object.values(materials).flatMap(m=>[m.map,m.normal,m.orm]).filter(Boolean))
  for(const name of ['duff','moss','gneiss','gravel'])for(const ext of ['.jpg','.normal.jpg'])files.add(name+ext)
  if(maps.textures['needles.jpg'])for(const ext of ['.jpg','.normal.jpg'])files.add('needles'+ext)
  const textures={}
  await Promise.all([...files].map(async name=>{
    textures[name]=await texture(b+name,/\.(normal|orm)\./.test(name),!name.includes('.cutout.'))
  }))
  const heights=new Float32Array(hi),surfaces=new Uint32Array(surf)
  const placements=decode(stream,scene.stream.names)
  const idsByName=new Map()
  placements.forEach((p,i)=>{p.id=ids[i];idsByName.set(p.id,p)})
  const {world,layout}=scene
  const {width,length,step}=world.grid
  const coarse={h:heights,nx:width/step+1,nz:length/step+1}
  const low=(x,z)=>sample(coarse,world,x,z)
  const hooks={},listeners=new Set()
  let version=0
  hooks.changed=()=>{version++;for(const fn of listeners)fn()}
  const pages=resident(layout,async (entry,key,signal)=>{
    const raw=await bytes(c+entry.file,signal)
    if(raw.byteLength!==entry.raw)throw Error('Incorrect page size')
    if(globalThis.crypto?.subtle){
      const hash=await crypto.subtle.digest('SHA-256',raw)
      const hex=[...new Uint8Array(hash)].map(b=>b.toString(16).padStart(2,'0')).join('')
      if(hex!==entry.sha256)throw Error('Corrupt world page '+entry.file)
    }
    const p=unpack(raw)
    p.sample=refined(low,p.meta,p.heights)
    return p
  },hooks)
  const ground=(x,z)=>pages.page(x,z)?.sample(x,z)??low(x,z)
  let props,decks
  if(scene.embeds){
    const {loadProps,showProps}=await import('./props.js')
    const manifest=await json(a+'embeds.json')
    const items=await loadProps(a,manifest)
    decks=manifest.placements.flatMap(p=>p.runs??[])
    props=(scene,shared,white)=>showProps(scene,items,shared,white)
  }
  return {scene,heights,surfaces,textures,placements,materials,idsByName,pages,hooks,listeners,ground,props,decks,
    get version(){return version},registry:{...kit,...custom},maps,nodes:{...g.nodes,...extras.nodes}}
}

const vector=new T.Vector3(),euler=new T.Euler(),identity=new T.Matrix4(),quat=new T.Quaternion(),scale=new T.Vector3()
function prepare(p,entry){
  euler.set(p.tilt[0],p.yaw,p.tilt[1],'ZXY')
  identity.compose(vector.set(p.x,p.y,p.z),quat.setFromEuler(euler),scale.fromArray(p.scale))
  p.transform=new Float32Array(identity.elements)
  p.shade=p.tone
  if(p.asset.startsWith('tuft'))p.shade*=p.asset.endsWith('-1')?.42:.71
  p.detail=previewPlant(entry,p)
  const [min,max]=entry.levels[0].bounds
  const dx=Math.max(max[0],-min[0]),dz=Math.max(max[2],-min[2]),h=(max[1]-min[1])*.5
  p.sphere=new T.Sphere(new T.Vector3(p.x,p.y+(max[1]+min[1])*.5*p.scale[1],p.z),
    Math.hypot(dx*p.scale[0],dz*p.scale[2],h*p.scale[1])+.11)
  p.entry=entry
}
function pair(lib,name,shared,dummy,cutoff){
  const m=lib.materials[name]
  const leaf=['fir','fern','blade','petal','verge','sorrel','salal','willow','maple','cane','culm','willowfall','maplefall','sward','lamella','wax'].includes(name)
  const uniforms={...shared,bend:{value:['blade','petal','fern','verge','sorrel','salal','willow','maple','cane','culm','willowfall','maplefall','sward','wax'].includes(name)?.043:.148},
    albedo:{value:lib.textures[m.map]||dummy},mask:{value:+m.mask},leafCutoff:{value:cutoff??m.cutoff??.5},
    hasTexture:{value:+!!m.map},detail:{value:+!!m.normal},
    slopeMap:{value:lib.textures[m.normal]||dummy},orm:{value:lib.textures[m.orm]||dummy},
    leaf:{value:leaf?.83:0},shore:{value:+['riverstone','stone','bark','windbreak','stipe'].includes(name)},gill:{value:+(name==='lamella')},
    billboard:{value:+['vista','willowfall','maplefall','sward'].includes(name)},emission:{value:+m.emission}}
  return [foliageFS,foliageDepthFS].map(fragmentShader=>new T.ShaderMaterial({
    uniforms,vertexShader:foliageVS,fragmentShader,side:m.sides?T.DoubleSide:T.FrontSide}))
}
const frustum=new T.Frustum(),lightBox=new T.Frustum(),vp=new T.Matrix4()
export function forest(scene,lib,shared,dummy){
  const {placements,registry,nodes}=lib
  const props=lib.props?.(scene,shared,dummy)
  const materials=Object.fromEntries(Object.keys(lib.materials).map(name=>[name,pair(lib,name,shared,dummy)]))
  // Only an eligible far batch needs its own material uniforms. Reuse
  // both the original texture and the program in every pass.
  const fringes=new Map()
  function paints(b){
    const entry=b.list[0].entry
    if(b.list[0].detail?.last!==2||entry.levels[2].name!==b.name)return
    if(!fringes.has(b.name)){
      const fringe=leafFringe(nodes[entry.levels[1].name],nodes[b.name],lib.materials,entry.levels)
      if(fringe&&!fringe.original)fringe.pair=pair(lib,fringe.name,shared,dummy,fringe.cutoff)
      fringes.set(b.name,fringe)
    }
    return fringes.get(b.name)
  }
  for(const p of placements)prepare(p,registry[p.asset])
  const cells=lib.scene.stream.cells
  const rootMeshes=new Map(),edits=new Map()
  const removed=new Set()
  const batches=new Map(),parts=new WeakMap()
  function create(name,shadow){
    const batch={parts:[],count:0,capacity:0,list:[],cover:[],shadow,name}
    batches.set(name+(shadow?'*':''),batch)
    return batch
  }
  function grow(b){
    for(const obj of b.parts){scene.remove(obj);obj.dispose()}
    b.capacity=Math.max(2,2**Math.ceil(Math.log2(b.count)))
    const fringe=paints(b)
    b.parts=nodes[b.name].map(part=>{
      const leaf=fringe?.name===part.name?fringe:null
      const {name,geometry}=leaf?.original??part
      const mat=(leaf?.pair??materials[name])[+b.shadow]
      const obj=new T.InstancedMesh(geometry,mat,b.capacity)
      obj.setColorAt(0,new T.Color(1,1,1))
      obj.instanceMatrix.setUsage(T.DynamicDrawUsage)
      obj.instanceColor.setUsage(T.DynamicDrawUsage)
      obj.frustumCulled=false;obj.matrixAutoUpdate=false
      obj.name=b.name
      parts.set(obj,{batch:b,material:name})
      scene.add(obj)
      return obj
    })
  }
  const enqueue=(name,p,shadow,from=0,to=1)=>{
    const b=batches.get(name+(shadow?'*':''))||create(name,shadow)
    b.cover[2*b.count]=from
    b.cover[2*b.count+1]=to
    b.list[b.count++]=p
  }
  function drawPlant(p,level,shadow){
    const index=Math.floor(level),models=p.entry.levels
    const last=p.detail?.last??models.length-1
    if(index>last)return
    const split=1-(level-index)
    enqueue(models[index].name,p,shadow,0,split)
    if(split<1&&index<last)enqueue(models[index+1].name,p,shadow,split,1)
  }
  function fill(b){
    if(!b.count)return
    if(b.count>b.capacity)grow(b)
    for(const obj of b.parts){
      obj.count=b.count
      const matrix=obj.instanceMatrix,color=obj.instanceColor
      for(let i=0;i<b.count;i++){
        const p=b.list[i]
        matrix.array.set(p.transform,i*16)
        // The tint is monochrome. Use the other two lanes for the
        // complementary pixel range without another instance stream.
        color.array[i*3]=p.shade
        color.array[i*3+1]=b.cover[i*2]
        color.array[i*3+2]=b.cover[i*2+1]
      }
      matrix.clearUpdateRanges();color.clearUpdateRanges()
      matrix.addUpdateRange(0,b.count*16);color.addUpdateRange(0,b.count*3)
      matrix.needsUpdate=true;color.needsUpdate=true
    }
  }
  function socket(p,level){
    const name='root/'+p.id+'/'+level
    if(!rootMeshes.has(name)){
      const radius=p.scale[0]*p.entry.radius
      const {model}=roots({...p,radius,player:lib.scene.game?.player},lib.ground,level)
      nodes[name]=model.parts().map(s=>{
        const geometry=new T.BufferGeometry()
        geometry.setAttribute('position',new T.Float32BufferAttribute(s.p,3))
        geometry.setAttribute('normal',new T.Float32BufferAttribute(s.n,3))
        geometry.setAttribute('uv',new T.Float32BufferAttribute(s.uv,2))
        geometry.setAttribute('color',new T.Uint8BufferAttribute(s.c,4,true))
        geometry.setAttribute('_wind',new T.Uint8BufferAttribute(s.wind,4,true))
        geometry.setIndex(s.i)
        return {name:s.material,geometry}
      })
      const transform=new Float32Array(new T.Matrix4().makeTranslation(p.x,p.y,p.z).elements)
      rootMeshes.set(name,{id:'roots/'+p.id,key:p.key,parent:p.id,asset:'socket-'+p.id,x:p.x,y:p.y,z:p.z,transform,shade:p.shade})
    }
    const root=rootMeshes.get(name)
    return {name,root}
  }
  function releaseRoots(x,z,quality){
    for(const [name,root] of rootMeshes){
      if(Math.hypot(x-root.x,z-root.z)<26*quality)continue
      for(const key of [name,name+'*']){
        const b=batches.get(key)
        if(!b)continue
        for(const obj of b.parts){scene.remove(obj);obj.dispose()}
        batches.delete(key)
      }
      for(const {geometry} of nodes[name])geometry.dispose()
      delete nodes[name];rootMeshes.delete(name)
    }
  }
  const previous={}
  function set(camera,sun,reset=false,quality=1,steps=2){
    const {x,y,z}=camera.position
    const back=camera.matrixWorld.elements
    const ahead=cameraLead(previous,camera.position,back,reset?0:steps)
    const zoom=360*Math.abs(camera.projectionMatrix.elements[5])
    frustum.setFromProjectionMatrix(vp.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse))
    lightBox.setFromProjectionMatrix(vp.multiplyMatrices(sun.projectionMatrix,sun.matrixWorldInverse))
    for(const b of batches.values())b.count=0
    let active=0,visible=0,cast=0,swaps=0,blending=0
    const levels=[0,0,0,0]
    releaseRoots(x,z,quality)
    function addGroup(cell,page){
      const d=Math.hypot(cell.x-x,cell.z-z)
      if(d>cell.limit*quality*1.08+cell.margin){
        if(page&&d>cell.limit*quality*1.18+cell.margin+9)cell.decoded=null
        return
      }
      let list=placements,first=cell.start
      if(page){
        if(!cell.decoded){
          cell.decoded=page.records(lib.scene.stream.names,cell.start,cell.count)
          for(const p of cell.decoded)prepare(p,registry[p.asset])
        }
        list=cell.decoded;first=0
      }
      active++
      for(let i=first;i<first+cell.count;i++){
        const original=list[i],p=edits.size?edits.get(original.id)||original:original,e=p.entry
        if(removed.size&&removed.has(p.key))continue
        const dx=p.x-x,dz=p.z-z,dy=Math.max(0,Math.abs(y-p.y)-2.7)
        const dist=Math.sqrt(dx*dx+dy*dy+dz*dz)/quality
        let wanted
        if(p.detail){
          const h=p.y+p.detail.centre-y
          const depth=-(dx*back[8]+h*back[9]+dz*back[10])
          const centre=projectedDistance(Math.hypot(dx,h,dz),depth,ahead)
          wanted=previewLevel(p.detail,dist,centre/quality,zoom)
        }else wanted=tier(dist,e,p,!reset)
        const detail=p.detail?settlePlant(p.detail,wanted,reset?0:steps):wanted
        if(!Number.isInteger(detail))blending++
        const t=Math.round(detail)
        if(!reset&&p.previous>=0&&p.previous!==t)swaps++
        p.previous=t
        if(detail>=(p.detail?p.detail.last+1:e.levels.length))continue
        // Include silhouettes below the normal view that can reflect into it.
        const inFront=frustum.intersectsSphere(p.sphere)
        if(inFront||e.canopy&&inMirror(p.sphere)){
          drawPlant(p,detail,false);visible++;levels[Math.min(t,e.levels.length-1)]++
        }
        if(e.canopy&&dist<22&&e.radius*p.scale[0]>(lib.scene.canopy==='fir'?.123:.081)){
          const close=lightBox.intersectsSphere(p.sphere)
          if(inFront||close){
            const {name,root}=socket(p,dist>7.5?1:0)
            if(inFront)enqueue(name,root,false)
            if(close&&dist<12)enqueue(name,root,true)
          }
        }
        if(dist<52&&lightBox.intersectsSphere(p.sphere)){
          if(p.detail){
            const goal=previewShadow(dist,e.canopy,p.sphere.radius,wanted,p.detail.last)
            const shadow=settlePlant(p.detail.shadow??={},goal,reset?0:steps)
            if(!Number.isInteger(shadow))blending++
            if(shadow<p.detail.last+1){drawPlant(p,shadow,true);cast++}
            continue
          }
          // Preserve fine needles up close. Skip subpixel litter in the depth pass.
          if(!e.canopy&&(p.sphere.radius<.145||dist>6&&p.sphere.radius<.38||dist>15&&p.sphere.radius<.82))continue
          const lod=e.canopy?(dist>17?2:dist>3.2?1:0):dist>5?2:dist>1.3?1:0
          const shadow=e.levels[Math.max(t,Math.min(lod,e.levels.length-1))]
          enqueue(shadow.name,p,true);cast++
        }
      }
    }
    for(const cell of cells)addGroup(cell,null)
    for(const page of lib.pages.cells.values())for(const cell of page.meta.cells)addGroup(cell,page)
    const replacement=edits.get('fallen')
    if(replacement&&Math.hypot(x-replacement.x,z-replacement.z)<56){
      const name=replacement.entry.levels[Math.hypot(x-replacement.x,z-replacement.z)<12?0:1].name
      enqueue(name,replacement,false);enqueue(name,replacement,true)
    }
    for(const b of batches.values()){
      b.list.length=b.count
      fill(b)
    }
    return {active,visible,cast,levels,swaps,blending,advancing:previous.travel>0,
      rootMeshes:rootMeshes.size,pages:lib.pages.cells.size}
  }
  const mirrorBox=new T.Frustum()
  function mirror(camera){mirrorBox.setFromProjectionMatrix(vp.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse))}
  const inMirror=sphere=>mirrorBox.intersectsSphere(sphere)
  function pass(id){
    props?.(id==='depth')
    for(const b of batches.values())for(const p of b.parts)p.visible=b.count>0&&b.shadow===(id==='depth')
  }
  function cut(on){
    const state=lib.scene.state
    if(!state)return
    if(!on){edits.clear();return}
    const p=lib.idsByName.get(state.id)
    const stump={...p,asset:state.stump,scale:[state.scale,state.scale,state.scale],previous:-1}
    const wood={...state.replacement,previous:-1}
    prepare(stump,registry[stump.asset]);prepare(wood,registry[wood.asset])
    edits.set(p.id,stump);edits.set('fallen',wood)
  }
  function identify(object,i){
    if(object.userData.placement)return object.userData.placement
    const ref=parts.get(object)
    if(!ref)return null
    const {batch,material}=ref
    const p=batch.list[i]
    if(!p)throw Error('Missing visible instance')
    return {id:p.id,parent:p.parent,key:p.key,prototype:p.asset,model:batch.name,material,
      lod:p.entry?p.entry.levels.findIndex(v=>v.name===batch.name):Number(batch.name.split('/').pop()),
      origin:[p.x,p.y,p.z]}
  }
  return {set,pass,removed,mirror,cut,identify}
}

