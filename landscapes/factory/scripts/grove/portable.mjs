// A headless, self-contained placement check. The runtime keeps splat inputs
// separate. The standard glTF fallback bakes a local surface and shares mesh
// references between nodes. No custom renderer, codecs or extension required.
import {join,resolve} from 'node:path'
import {readFileSync,writeFileSync,mkdirSync,statSync,mkdtempSync,copyFileSync,rmSync,renameSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {Matrix4,Quaternion,Vector3} from 'three'
import {read,asModel,rotation} from './read.mjs'
import {Model} from './mesh.mjs'
import {basis} from './basis.mjs'
import {propMaterial} from './prop.mjs'
import {attachPoints} from './prop-light.mjs'
import {point,noise,ramp,mix,clamp} from './math.mjs'
import {rawImage} from './materials.mjs'
import {Document} from './gltf.mjs'
import {inspect} from './catalog.mjs'
import {openness} from './aperture.mjs'
import {localContact,continuousCover} from './occlusion.mjs'
import {plantContacts} from './plant-contact.mjs'
import {section,sample} from './survey.mjs'
import {jointFace} from './joint-face.mjs'
import {landReader} from './land.mjs'
import {cleavage} from './fracture.mjs'
import {fileHash,save} from './files.mjs'

const sat=x=>Math.round(clamp(x,0,255))
export function lowBand(src,w,radius){
  // Separable periodic box filters. Keep only the slow colour variations
  // where a second, repeating layer supplies the sub-texel structure.
  assert(src.length===w*w*3&&radius>0&&radius<w/2)
  const dst=Buffer.alloc(src.length),span=2*radius+1
  const wrap=i=>i<0?i+w:i>=w?i-w:i
  for(let y=0;y<w;y++)for(let c=0;c<3;c++){
    const at=i=>src[(y*w+wrap(i))*3+c]
    let t=0
    for(let i=-radius;i<=radius;i++)t+=at(i)
    for(let x=0;x<w;x++){
      dst[(x*w+y)*3+c]=Math.round(t/span)
      t+=at(x+radius+1)-at(x-radius)
    }
  }
  return dst
}
async function tile(dir,id,macro=false){
  const read=async s=>sharp(join(dir,id+s+'.jpg')).removeAlpha().raw().toBuffer({resolveWithObject:true})
  const [{info:{width},data:c},{data:n}]=await Promise.all([read(''),read('.normal')])
  const at=(u,v)=>3*(Math.floor((u-Math.floor(u))*width)+Math.floor((v-Math.floor(v))*width)*width)
  let grain
  if(macro){
    const r=Math.max(2,Math.round(width*(id==='gravel'?.067:.034)))
    const smoothed=lowBand(lowBand(c,width,r),width,r)
    if(id==='gneiss'||id==='basalt')grain=Int16Array.from({length:width*width},(_,i)=>c[3*i+1]-smoothed[3*i+1])
    for(let i=0;i<c.length;i++)c[i]=Math.round(.09*c[i]+.91*smoothed[i])
  }
  return {c,n,at,grain}
}
// The per-page RGB is the low frequency reflectance. Alpha interpolates
// through moss, needle litter, worn soil and river gravel. Keep noisy
// boundaries in world space so they continue across differences in texel size.
export function soilBand(path,brush,litter,turf,irregular,contact,ao,rockiness,cushion=0){
  const fall=(1-path)*clamp(litter*.91+.39*(1-ao/255)+.29*(1-contact))
  const pad=(1-path)*Math.max(cushion,ramp(.63,1.24,.81*turf+.58*brush+.18*irregular-.34*fall))
  const earth=mix(mix(.536,.279,fall),.055,pad)
  return mix(earth,.944,ramp(.064,.996,rockiness))
}
// The metre survey is the same one that limits tree growth. Sample the
// sheet, before adding freestanding boulders, so a detached stone does
// not paint a disk of rock through the ground. Keep volcanic shelves on
// their own, explicitly jointed surface.
export function mineralSurvey(source){
  const {scene:{strata,ground,canopy},area}=source
  const field=ground?.land
  if(!strata?.fracture||!field||canopy==='parasol')return
  return landReader(field,readFileSync(join(area,field.file)))
}
export function exposedBed(soil,grade,above,worn,grain=0){
  if(!soil)return 0
  const {bedrock,soilDepth,wetness}=soil
  const breakage=clamp(grain,-.5,.5)
  const bare=ramp(.41,.886,bedrock+.27*breakage)*ramp(.396,.063,soilDepth-.131*breakage)
  const face=ramp(.39,.803,grade+.18*breakage)
  return bare*face*ramp(.45,1.28,above)*(1-clamp(worn))*(1-.23*wetness)
}
export async function bake(source,dir,side,options={}){
  const {colorOnly=false,target='soil',cache,gutter=0,packed=false}=options
  const mineral=packed?Buffer.alloc(side*side):null
  let snow
  assert(Number.isInteger(side)&&side>=64&&side<=8192&&2*gutter<side)
  const texture=k=>{
    if(!cache)return tile(source.kit,k,packed)
    const key=(packed?'macro/':'')+k
    if(!cache.has(key))cache.set(key,tile(source.kit,k,packed))
    return cache.get(key)
  }
  const {world,patch:[left,top,right,bottom],canopy}=source.scene
  const ash=canopy==='parasol'
  const basalt=packed&&ash&&source.maps.textures['basalt.jpg']
  const [rock,moss,duff]=await Promise.all(['gravel','moss',basalt?'basalt':ash?'gneiss':'duff'].map(texture))
  // Use the game's local mineral family on steep banks. Sample on the
  // exposed face in world metres. A top-down plate cannot carry upright
  // relief by itself. Sharp detail is reserved for the runtime near field.
  const cut=cleavage(world,source.scene.strata)
  const survey=source.mineralSurvey??mineralSurvey(source)
  const ledge=(packed||cut||source.uplands)&&source.maps.textures['gneiss.jpg']?basalt?duff:await texture('gneiss'):null
  const needles=basalt?await texture('gneiss'):source.maps.textures['needles.jpg']?await texture('needles'):null
  const albedo=Buffer.alloc(side*side*3),normal=colorOnly?null:Buffer.alloc(side*side*3),orm=colorOnly?null:Buffer.alloc(side*side*3)
  const {height,cover}=localSurface(source)
  const near=localContact(source,side,gutter,await plantContacts(source,cache))
  const seams=source.scarp&&ledge&&jointFace(source.plates,source.scene.patch)
  const at=i=>(i+.5-gutter)/(side-2*gutter)
  for(let j=0;j<side;j++){
    const z=mix(top,bottom,at(j)),row=section(world,z)
    for(let i=0;i<side;i++){
      const x=mix(left,right,at(i)),y=height(x,z)-row.stage
      const [humus,worn,loose,ao]=cover(x,z),k=3*(j*side+i)
      const irregular=noise(x*.81,z*.81,world.seed+19)+.4*noise(x*3.1,z*3.1,100)
      const turf=noise(x*.45,z*.45,world.seed+21)
      const path=clamp(worn/255+.39*(irregular-.75))
      let talus=0,bed=0,wall=0,outcrop=0,u,v,ax=0,facet
      const dx=ledge||source.scarp?height(x+.34,z)-height(x-.34,z):0
      const dz=ledge||source.scarp?height(x,z+.34)-height(x,z-.34):0
      const grade=Math.hypot(dx,dz)/.68
      if(ledge&&grade>.41){
        wall=ramp(.74,1.77,grade+.39*(irregular-.7)+.21*(turf-.5))*ramp(.3,1.1,y)
        if(survey&&y>.45){
          outcrop=exposedBed(survey(x,z),grade,y,path,irregular-.7+.32*(turf-.5))
          wall=Math.max(wall,outcrop)
        }
        const h=y+row.stage
        u=ledge.at(.318*z+.079*h,.329*h-.061*z)
        v=ledge.at(.371*x-.117*h,.343*h+.093*x)
        ax=dx*dx/(dx*dx+dz*dz)
        if(cut&&wall)facet=cut(x,z,sample(source.data,world,x,z),grade,row.stage)
        if(seams&&!facet&&y>.38){
          const q=seams(x,z,y,grade,irregular)
          q.weight*=1-path
          wall=Math.max(wall,q.weight)
          if(q.weight>0)facet=q
        }
      }
      if(source.scarp){
        bed=ramp(.36,.96,grade+.59*(irregular-.7)+.21*(turf-.5))*ramp(.44,1.52,y)*(1-path)
        talus=1-(1-source.scarp(x,z,irregular))*(1-bed)
      }
      // Litter and live moss compete on the same shaded seedbed. Exposed
      // grit breaks the mat into patches even beneath a closed canopy.
      const cushion=!ash&&needles?ramp(.33,.86,(humus-.42*loose)/255+.31*(irregular-.7)+.21*(turf-.38))
        *ramp(.24,.81,y)*(1-talus):0
      const brush=(1-path)*Math.max(cushion,clamp(ramp(.42,1.16,.54*irregular+turf)+.52*humus/255))*(1-.93*talus)
      const rockiness=clamp(path*(.19+.26*loose/255)+1-ramp(.36,.9,y+.39*(irregular-.7)+.42*(turf-.5)))
      const r=rock.at(x*1.25,z*1.25),d=duff.at(x*.64,z*.64),m=moss.at(x*.86,z*.86)
      const shelterRock=source.rockShelter?.(x,z)??0
      const contact=near[j*side+i]*(1-.779*shelterRock)
      // Only a fixed terrain projection lacks the runtime's sky occlusion.
      // Keep the neutral reflectance of a portable material independent.
      const shelter=source.openings&&colorOnly ? .61+.73*Math.sqrt(openness(source.openings,x,z)) : 1
      const lum=(1-.43*talus)*(source.rockShelter?1-.13*bed:1)*shelter*(packed?1.36+.19*(1-rockiness)*(1-.69*path):1)*(.79+.29*irregular+.09*path)*(colorOnly?(.38+.62*(ao/255))*contact**(packed?.53:.67):1)
      const litter=needles?(1-.86*path)*(1-.56*talus)*ramp(.32,1.14,humus/255+.67*irregular+.32*turf):0
      if(mineral){
        const code=soilBand(path,brush,litter,turf,irregular,contact,ao,rockiness,cushion)
        mineral[k/3]=sat(255*mix(mix(code,.962,outcrop),.548,bed))
      }
      const index=needles?.at((.87*x+.49*z)*1.24,(.87*z-.49*x)*1.24)
      for(let f=0;f<3;f++){
        let loam=duff.c[d+f],pad=moss.c[m+f]
        if(cushion)pad*=mix(1,[.824,1.089,.956][f],cushion)
        let surface=duff.n[d+f]
        if(needles){
          loam=mix(loam,needles.c[index+f],litter)
          surface=mix(surface,needles.n[index+f],litter)
        }
        if(ash){
          // Split stone forms a ledge. The climb and valley floor are
          // broken down by frost and foot traffic into mineral fines.
          if(basalt&&needles){
            const slip=ramp(.22,1.08,irregular+.31*turf)
            const wear=clamp(.27+.5*path+.18*slip-.24*bed)
            loam=mix(loam,needles.c[index+f]*(.82+.24*turf),wear)
          }
          loam*=basalt?[.932,.934,.96][f]:.75
          pad=moss.c[m+2-f]*(basalt?[.77,.715,.64][f]:.52)
        }
        if(bed)loam*=mix(1,[.84,.93,.99][f]*(.89+.31*turf+.29*(irregular-.7)),bed)
        let colour=mix(mix(loam,pad*.88,brush),rock.c[r+f]*(ash?.76:1),rockiness)
        if(wall){
          const slab=mix(ledge.c[v+f],ledge.c[u+f],ax)
          const tone=ash?.901:[.68,.701,.724][f]
          const vein=clamp(.14+.24*brush+.26*(turf-.54),.035,.52)*(1-.77*outcrop)
          let strata=slab*tone*(.917+.19*turf+.26*(irregular-.7))
          if(facet){
            const {crack,weather,variation,weight}=facet
            const high=mix(ledge.grain?.[v/3]??0,ledge.grain?.[u/3]??0,ax)
            // Top-down texels widen over a steep face. Reserve the finer
            // mineral bands for the upright runtime charts on those faces.
            const detail=packed?1-ramp(1.11,2.38,grade):1
            const wash=ash&&seams?(1.03+(.3+.23*detail)*variation+.004*high*detail)*(1-(.15+.19*detail)*crack):
              (.851+(.62+.38*detail)*variation+.006*high*detail)*(1-(.34+.25*detail)*crack)
            const staining=mix([.873,1.04,1.17][f],[1.108,1.012,.887][f],weather)
            const gneiss=slab*tone*clamp(wash,.15,1.64)*staining
            strata=mix(strata,gneiss,weight)
          }
          colour=mix(colour,mix(strata,pad*.82,ash?vein*.12:vein*(1-.79*(facet?.weight??0))),wall)
        }
        albedo[k+f]=sat(lum*colour)
        if(normal)normal[k+f]=sat(mix(mix(surface,moss.n[m+f],brush),rock.n[r+f],rockiness))
      }
      const frost=source.uplands?.(albedo,k,x,y+row.stage,z,dx,dz,grade,path)
      if(frost>0&&source.snowLight?.expose){
        snow??=new Float32Array(side*side)
        snow[k/3]=frost
      }
      if(orm){orm[k]=sat(ao*contact);orm[k+1]=sat(216+15*(irregular-.7));orm[k+2]=0}
    }
  }
  // Only extend the range on plates which actually carry snow. Preserve
  // all bytes of an untouched plate, including the packed surface tags.
  if(snow)for(let i=0;i<snow.length;i++)source.snowLight.expose(albedo,3*i,snow[i])
  if(mineral){
    const rgba=Buffer.alloc(4*side*side)
    for(let i=0;i<side*side;i++){
      for(let j=0;j<3;j++)rgba[i*4+j]=albedo[i*3+j]
      rgba[i*4+3]=mineral[i]
    }
    await sharp(rgba,{raw:{width:side,height:side,channels:4}}).png({compressionLevel:3}).toFile(join(dir,target+'.png'))
    return !!snow
  }
  if(colorOnly){await rawImage(albedo,side).jpeg({quality:95,chromaSubsampling:'4:4:4'}).toFile(join(dir,target+'.jpg'));return !!snow}
  for(const [name,bytes,dim] of [['soil',albedo,side],['soil.normal',normal,side],['soil.orm',orm,side/2]]){
    await rawImage(bytes,side).resize(dim,dim).jpeg({quality:name==='soil.orm'?88:95,chromaSubsampling:'4:4:4'}).toFile(join(dir,name+'.jpg'))
  }
}
function localSurface(source){
  // Bind the pages once for the 4 million material samples.
  const {layout}=source.scene
  let i,j,p
  const get=(x,z)=>{
    const a=clamp(Math.floor((x-layout.origin[0])/layout.size),0,Math.ceil(source.scene.world.grid.width/layout.size)-1),b=clamp(Math.floor((z-layout.origin[1])/layout.size),0,Math.ceil(source.scene.world.grid.length/layout.size)-1)
    if(i!==a||j!==b){i=a;j=b;p=source.detail.page(a+'-'+b)}
    return p
  }
  const sample=new Float32Array(4)
  return {height:(x,z)=>get(x,z).sample(x,z),cover:(x,z)=>continuousCover(get(x,z),x,z,sample)}
}
function terrainTile({scene:{world,ground,patch:[x0,z0,x1,z1]},ground:h}){
  const d=ground.step
  const s=new Model('terrain'),m=s.part('loam')
  const nx=(x1-x0)/d+1,nz=(z1-z0)/d+1
  assert([nx,nz,(x0-world.grid.origin[0])/d,(z0-world.grid.origin[1])/d].every(Number.isInteger),'Align patch to grid')
  for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){
    const x=x0+i*d,z=z0+j*d
    const n=point(h(x-d,z)-h(x+d,z),2*d,h(x,z-d)-h(x,z+d)).normalize()
    const v=m.vertex(point(x,h(x,z),z),n,i/(nx-1),j/(nz-1))
    if(i>0&&j>0)m.i.push(v-nx-1,v-1,v,v-nx-1,v,v-nx)
  }
  const b=basis(m.buffers())
  return asModel({name:'terrain',tags:{step:d,origin:[x0,z0]},parts:[{...b,material:'soil'}]})
}
export async function embedTile(source,doc,scratch,report){
  if(!source.scene.embeds)return
  const {loadEmbeds}=await import('./embed-plan.mjs')
  const {models,placements}=await loadEmbeds(source)
  const [l,t,r,b]=source.scene.patch
  for(const {id,asset,at:[x,y,z],cooked} of placements){
    if(x<l||x>=r||z<t||z>=b)continue
    const model=models.get(asset)
    if(!doc.meshes.has(asset)){
      const texture=name=>{
        const {file,data}=model.maps.get(name)
        if(!doc.textures.has(file))writeFileSync(join(scratch,file),data)
        return doc.texture(file)
      }
      const parts=model.geometry.map(({slot,attributes,indices})=>{
        const material=asset+'-'+slot,paint=model.paints.get(slot)
        if(!doc.materials.has(material)){
          const m={name:material,...propMaterial(doc,paint,texture,{sides:model.sided.has(slot)})}
          doc.materials.set(material,doc.g.materials.push(m)-1)
        }
        if(!paint.normal)return {material,attributes,indices}
        const TANGENT=new Float32Array(attributes.POSITION.length/3*4)
        return basis({material,attributes:{...attributes,TANGENT},indices})
      })
      doc.add(asModel({name:asset,parts}))
    }
    const orientation=new Quaternion(),size=new Vector3()
    new Matrix4().fromArray(cooked.flat()).decompose(new Vector3(),orientation,size)
    doc.place(asset,{id,x,y,z,rotation:orientation.toArray(),scale:size.toArray(),extras:{id,asset}})
    attachPoints(doc,model.lights)
    if(model.lights.length)report.lights=(report.lights??0)+model.lights.length
    report.nodes++
    report.triangles+=model.triangles
    report.embeds=(report.embeds??0)+1
  }
}

export async function portable(source,out,side=2048,levelIndex=1){
  assert(Number.isInteger(levelIndex)&&levelIndex>=0&&levelIndex<=3,'Expected detail 0–3')
  const {scene,models,registry,kit}=source
  const [x0,z0,x1,z1]=scene.patch
  const doc=new Document()
  const file=source.id+'.glb',report={source:source.descriptor,bounds:scene.patch,triangles:0,levels:{},nodes:0}
  const cache=new Set()
  mkdirSync(out,{recursive:true})
  const scratch=mkdtempSync(join(out,'.tile-'))
  try{
    await bake(source,scratch,side)
    doc.materials.set('soil',doc.g.materials.push({name:'soil',
      pbrMetallicRoughness:{baseColorTexture:doc.texture('soil.jpg'),metallicFactor:0,roughnessFactor:1,
        metallicRoughnessTexture:doc.texture('soil.orm.jpg')},
      normalTexture:{...doc.texture('soil.normal.jpg'),scale:.66},
      occlusionTexture:{...doc.texture('soil.orm.jpg'),strength:.89}})-1)
    report.triangles+=doc.add(terrainTile(source)).triangles
    doc.place('terrain')
    const selected=source.instances.filter(p=>p.x>=x0&&p.x<x1&&p.z>=z0&&p.z<z1)
    const local=new Set(selected.map(p=>p.id))
    for(const p of selected){
      const entry=registry[p.asset]
      if(entry.parent&&!local.has(entry.parent))continue
      // A portable tile is static. Give every instance the chosen detail
      // independent of the trail, camera, scale or distance from the centre.
      const i=Math.min(levelIndex,entry.levels.length-1)
      const level=entry.levels[i]
      if(!cache.has(level.name)){
        doc.add(asModel(models[level.name]));cache.add(level.name)
      }
      doc.place(level.name,{...p,rotation:rotation(p),extras:{id:p.id,u64:p.key,prototype:p.asset,level:i,tone:p.tone}})
      report.triangles+=level.triangles
      report.levels[i]=(report.levels[i]||0)+1
      report.nodes++
    }
    doc.g.asset.extras={units:'metres',up:'+Y',source:source.descriptor}
    for(const {uri} of doc.g.images)if(!uri.startsWith('soil.'))copyFileSync(join(kit,uri),join(scratch,uri))
    await embedTile(source,doc,scratch,report)
    const path=join(scratch,file)
    doc.glb(path,scratch)
    report.validation=await inspect(path)
    report.meshes=doc.g.meshes.length
    report.materials=doc.g.materials.length
    report.bytes=statSync(path).size
    report.sha256=fileHash(path)
    assert.equal(doc.g.nodes.length,report.nodes+1+(report.lights??0))
    renameSync(path,join(out,file))
    save(join(out,source.id+'.json'),report)
    return report
  }finally{rmSync(scratch,{recursive:true,force:true})}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  assert(process.argv.length>=5,'Usage: node portable.mjs <products> <site> <output>')
  console.log(await portable(read(process.argv[2],process.argv[3]),resolve(process.argv[4])))
}

