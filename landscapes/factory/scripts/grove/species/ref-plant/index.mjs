// Private Craft adapter. Immutable fit data enters on stdin. The only
// filesystem writes are game-facing family members in the assigned kit.
import {readFileSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {fileURLToPath} from 'node:url'
import sharp from 'sharp'
import {save,sourceIndex} from '../../files.mjs'
import {material,rawImage} from '../../materials.mjs'
import {grow} from './growth.mjs'
import {bladeSections,fitCrown,clearLeaves} from './blade.mjs'
import {makeModel,exportPlant} from './model.mjs'

async function maps(root,size,tree){
  const textures={}
  const jpeg=image=>image.jpeg({quality:92,chromaSubsampling:'4:4:4'}).toBuffer()
  if(tree){
    const n=Math.max(128,size/2)
    let bark
    await material(null,'bark',n,parts=>{bark=parts})
    textures['bark.jpg']=await jpeg(rawImage(bark.rgb,n))
    textures['bark.normal.jpg']=await jpeg(rawImage(bark.normal,n))
    textures['bark.orm.jpg']=await jpeg(rawImage(bark.orm,n).resize(n/2))
  }
  textures['blade.png']=await sharp(join(root,'blade.png')).resize(size).png().toBuffer()
  textures['blade-normal.jpg']=await jpeg(sharp(join(root,'blade-normal.png')).resize(size))
  textures['blade-orm.jpg']=await jpeg(sharp(join(root,'blade-orm.png')).resize(size/2))
  return textures
}

function dimensions([lo,hi],plan){
  const radius=Math.max(...plan.leaves.map(l=>Math.hypot(l.origin.x,l.origin.z)+l.size))
  const crown=Math.min(...plan.leaves.map(l=>l.origin.y+Math.min(0,l.dir.y*l.size)))
  return {
    height_m:hi[1],radius_m:radius,root_radius_m:plan.stems[0].radii[0],
    crown_base_m:Math.max(0,crown),bounds_m:[lo,hi],size_m:hi.map((v,i)=>v-lo[i])
  }
}

// First budget the original fitted mesh. Keep its silhouette, leaf count,
// attachment points, wind and three levels. Only spend fewer triangles on
// the curvature between midrib and edge. Re-fit the alpha envelope for
// the sparser grid and retain a hard floor on the close inspection tier.
export function bladeBudget(shape,count,triangles,limit) {
  if(!(limit>0&&limit<triangles))return
  const full=shape[0].cols.length
  const extra=shape.length-8
  const budget=(full-1)*(shape.length-1)-Math.ceil((triangles-limit)/(count*2))
  const candidates=[]
  for(const cols of new Set([full,3]))for(let rows=8;rows>=5;rows--){
    const units=(cols-1)*(rows-1+extra)
    if(units<=budget)candidates.push({cols,rows,units})
  }
  return candidates.sort((a,b)=>b.units-a.units||b.rows-a.rows)[0]??{cols:3,rows:5}
}

export async function build({fit,root,kit}){
  const {texture,form,variants}=fit.options
  const bark=form==='rosette'?null:sourceIndex(['bark']).bark
  const sections=await bladeSections(join(root,'blade.png'),fit.observations.blade)
  const textures=await Promise.all([0,1,2].map(t=>maps(root,Math.max(128,texture>>t),!!bark)))
  const members={},studies={}
  for(let i=0;i<variants;i++){
    const name=String.fromCharCode(97+i)
    const plan=grow(fit,i),tiers=[]
    let selected=sections
    const spacingScale=fitCrown(plan,sections[0],fit)
    let ground=clearLeaves(plan,sections)
    let inspect,adapted
    for(const tier of [0,1,2]){
      const key=name+(tier?'-lod'+tier:'')
      const render=()=>{
        const plant=makeModel(key,plan,selected[tier],fit,tier)
        return {plant,...exportPlant(plant,textures[tier],key+'.glb')}
      }
      let {plant,binary,info}=render()
      const grid=!tier&&bladeBudget(sections[0],plant.count,info.triangles,fit.targets?.triangles)
      if(grid){
        adapted={before:info.triangles,leaves:plant.count,grid}
        selected=await bladeSections(join(root,'blade.png'),fit.observations.blade,grid)
        ground=clearLeaves(plan,selected)
        ;({plant,binary,info}=render())
        adapted.after=info.triangles
      }
      if(!tier)inspect=plant.target
      writeFileSync(join(kit,info.file),binary)
      tiers.push(info)
    }
    const [{file,bounds,triangles}]=tiers
    members[name]={model:file,lods:tiers.slice(1).map(t=>t.file),pivot:'ground',
      bearings_m:[[0,0,0]],growth:form,triangles,...dimensions(bounds,plan)}
    studies[name]={tiers,inspect,spacing:plan.spacing,spacingScale,ground,adapted}
  }
  save(join(kit,'scene.json'),{members})
  return {kind:'family',entry:members.a.model,members,
    evidence:{studies,bark:bark&&{license:bark.license,file:bark.file,sha256:bark.sha256}}}
}

if(process.argv[1]===fileURLToPath(import.meta.url)){
  process.stdout.write(JSON.stringify(await build(JSON.parse(readFileSync(0,'utf8')))))
}
