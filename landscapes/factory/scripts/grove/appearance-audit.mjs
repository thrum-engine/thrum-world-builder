// Cook *all* application texture inputs together. The native layered path
// is still in design. PNG transcodes are separate verification fixtures.
import assert from 'node:assert/strict'
import {join,resolve,basename} from 'node:path'
import {mkdirSync,readFileSync,readdirSync} from 'node:fs'
import sharp from 'sharp'
import {appearance,design} from './appearance.mjs'
import {reduce,charge,includePropMeshes} from './surface-audit.mjs'
import {planResidency} from './residency.mjs'
import {cook,storeReport} from './thrum.mjs'
import {tools,verify,stamp,publish,json,fileHash,save} from './files.mjs'
const priority={field:1.75,loam:3.34,gravel:3.54,rock:2.33,moss:2.52}

export async function setInputs(root,exhibit){
  const source=join(exhibit,'source')
  const projection=json(join(exhibit,'projection.json'))
  const ground=verify(root)
  assert.deepEqual(ground.input.descriptor,projection.source,'Select a projection of this world')
  const retired=new Set(projection.tiles.map(p=>p.target+'.png'))
  if(projection.fine)retired.add('fine-soil.linear.png')
  // Only surface-only materials retire. Rock and moss have other draws.
  const draws=json(join(exhibit,'probe.json')).draws
  for(const s of ['duff','gravel','needles']){
    if(draws.some(d=>[d.color,d.mask,d.normal].some(m=>m===s||m===s+'-normal')))continue
    for(const suffix of ['.jpg','-normal.linear.jpg','-orm.linear.jpg'])retired.add(s+suffix)
  }
  const inputs=[]
  for(const name of readdirSync(source).sort()){
    if(!/\.(jpg|png)$/.test(name)||retired.has(name))continue
    const path=join(source,name)
    const {width,height}=await sharp(path).metadata()
    const cut=/cutout|botanical|bark\.jpg/.test(name)
    const weight=cut?3.7:/breeze|orm/.test(name)?.657:1.5
    inputs.push({name,group:name,priority:weight,width,height,sha256:fileHash(path)})
  }
  for(const field of await design(root))inputs.push({...field,priority:priority[field.group]})
  return {source,inputs,retired:[...retired].sort()}
}
export async function auditAppearance(root,exhibit,base,devices,exe){
  assert(exe,'Set THRUM_COOK to verify the proposed texture profiles')
  exe=resolve(exe);exhibit=resolve(exhibit)
  const {source,inputs,retired}=await setInputs(root,exhibit)
  const checks=join(base,'appearance-costs')
  const list=[]
  for(const [id,mode]of [['mac','ASTC4x4'],['chrome','RGBA8']]){
    if(!devices[id])continue
    const plan=planResidency(inputs,devices[id],mode)
    const spec=await appearance(root,join(base,'appearance'),plan.level)
    const implementation=['residency','appearance-audit','surface-audit','thrum','mips'].map(name=>fileHash(join(tools,name+'.mjs')))
    const key=stamp([spec.report.key,basename(exhibit),fileHash(exe),implementation,inputs,retired,plan,sharp.versions])
    const dir=join(checks,id+'-'+key)
    const result=await publish(dir,async folder=>{
      const output=join(folder,'source')
      mkdirSync(output)
      const table={}
      let shared=0,aliasCount=0
      for(const row of inputs){
        const {name,role}=row,level=plan.level[row.group]
        if(role){
          const {file,width,height,format,space}=spec.report.map[name]
          const pixels=readFileSync(join(spec.dir,file))
          // Some device profiles can bind an identical albedo for
          // standing rock or deadwood. Prove equality before sharing.
          const prior=role==='colour'&&({'rock-colour':'gneiss.jpg','moss-colour':'moss.jpg'})[name]
          if(prior&&table[prior]){
            const {data,info}=await sharp(join(output,table[prior].file)).removeAlpha().raw().toBuffer({resolveWithObject:true})
            if(info.width===width&&info.height===height&&data.equals(pixels)){
              table[name]={file:table[prior].file,level,sharedWith:prior}
              shared+=charge(width,height,mode)
              aliasCount++
              continue
            }
          }
          const dst='ground-'+name+(space==='sRGB'?'':'.linear')+'.png'
          const channels=format==='RGB8'?3:1
          let image=sharp(pixels,{raw:{width,height,channels}})
          if(channels===1)image=image.toColourspace('b-w')
          await image.png().toFile(join(output,dst))
          table[name]={file:dst,level}
        }else{
          const dst=level?name.replace(/\.jpg$/,'.png'):name
          const alpha=await reduce(join(source,name),join(output,dst),level)
          table[name]={file:dst,level,alpha}
        }
      }
      const n=inputs.length-aliasCount
      assert.equal(readdirSync(output).length,n)
      const meshCount=includePropMeshes(source,output)
      const pub=cook({dir:folder,expected:3*n+meshCount,textureCount:n,meshCount},exe)
      const actual=pub.profiles[mode].payload
      assert.equal(actual+shared,plan.payload,'Mips differ from the admission plan')
      save(join(folder,'plan.json'),{surface:basename(spec.dir),projection:basename(exhibit),retired,inputs,table,plan})
      const files=Object.fromEntries(['publication.json','plan.json','store/HEAD',...readdirSync(output).sort().map(f=>'source/'+f)]
        .map(f=>[f,fileHash(join(folder,f))]))
      const {level,frames,...cost}=plan
      return {id,key,files,head:pub.head,images:n,cooked:actual,shared,...cost,frames:frames.length,field:level.field,
        description:'KTX2 payload measured with the current cooker. Replacement reservations and uploads are a model. Excludes buffers, atmosphere and frame targets.'}
    })
    assert.deepEqual(storeReport(join(dir,'store')),json(join(dir,'publication.json')).profiles)
    const {files,...summary}=result
    list.push({dir,appearance:spec.dir,...summary})
  }
  assert(list.length,'Set a Mac or Chrome profile for this audit')
  return list
}
