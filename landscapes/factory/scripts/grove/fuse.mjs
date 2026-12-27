// Fuse closed volumes once. The result is a portable input to later builds.
// Rendering and installing the game never require a matching Blender binary.
import {join,resolve,dirname,basename} from 'node:path'
import {readFileSync,writeFileSync,mkdirSync,existsSync,renameSync} from 'node:fs'
import {spawnSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {gzipSync,gunzipSync} from 'node:zlib'
import assert from 'node:assert/strict'
import {fileHash,sha,tools,sources,json,save} from './files.mjs'
import {refitNormals} from './reduce.mjs'
import {point,scale} from './math.mjs'
import {Model} from './mesh.mjs'
import {topology} from './topology.mjs'

const script=join(tools,'fuse.py')
const raw=m=>({name:m.name,parts:m.parts().map(({material,p,uv,i})=>({material,p,uv,i}))})
const digest=input=>sha(JSON.stringify(input))
export function sculpt(master,config,cache){
  const cmd=process.env.BLENDER_BIN||'blender'
  const input={...raw(master),...config}
  const cacheKey=digest({input,backend:fileHash(script)})
  const dir=join(cache,cacheKey)
  mkdirSync(dir,{recursive:true})
  const request=join(dir,'request.json'),out=join(dir,'union.json')
  if(!existsSync(out)){
    save(request,input)
    const temp=join(dir,'part-'+process.pid+'.json')
    const result=spawnSync(cmd,['--background','--factory-startup','--disable-autoexec','--threads','2',
      '--python-exit-code','1','--python',script,'--',request,temp],{encoding:'utf8',timeout:420000,maxBuffer:1600000})
    writeFileSync(join(dir,'blender.log'),(result.stdout??'')+'\n'+(result.stderr??''))
    if(result.error)throw result.error
    assert.equal(result.status,0,'Blender failed in '+dir+'\n'+result.stdout.slice(-620))
    renameSync(temp,out)
  }
  assert.equal(digest(json(request)),digest(input))
  return {dir,request,out,cacheKey}
}
export function readUnion(master,file){
  const data=json(file)
  assert.equal(data.shape,digest(raw(master)),'The sculpt belongs to an earlier version of '+master.name)
  const {levels}=JSON.parse(gunzipSync(Buffer.from(data.data,'base64')))
  const materials=master.parts().map(p=>p.material)
  return levels.map(({vertices,faces,repair},index)=>{
    const m=new Model(master.name.replace(/-0$/,'-'+index))
    const local=materials.map(()=>new Map())
    for(const [a,b,c,material,...uv] of faces){
      const name=materials[material]
      const s=m.part(name)
      const map=local[material]
      const ids=[a,b,c]
      for(let j=0;j<3;j++){
        const i=ids[j],u=uv[2*j],v=uv[2*j+1]
        const key=i+'/'+u+'/'+v
        let k=map.get(key)
        if(k===undefined){
          const q=vertices[i],n=point().fromArray(q,3).normalize()
          const color=scale(name==='heartwood'?[.86,.8,.69]:[.86,.821,.76],q[6]/255)
          k=s.vertex(point().fromArray(q),n,u,v,color)
          map.set(key,k)
        }
        s.i.push(k)
      }
    }
    const fixes=m.parts().map(refitNormals)
    m.tags={...master.tags,level:index,shells:1,repair,fixes,sculpt:data.key}
    return m
  })
}
export function retainSculpt(master,dir,place){
  const request=json(join(dir,'request.json')),data=readFileSync(join(dir,'union.json'))
  const {levels,version,build,discarded,highFaces}=JSON.parse(data)
  const {budgets,millimetres}=request
  const key=digest({input:request,backend:fileHash(script)})
  assert.equal(basename(dir),key)
  assert.equal(digest(request),digest({...raw(master),budgets,millimetres}))
  const config={key,shape:digest(raw(master)),backend:fileHash(script),budgets,millimetres,version,build,discarded,highFaces}
  mkdirSync(place,{recursive:true})
  const id=master.name.replace(/-0$/,'')+'-union'
  const file=id+'.json'
  const dest=join(place,file),candidate=join(dir,'candidate.json')
  save(candidate,{...config,data:gzipSync(data,{level:9}).toString('base64')})
  const metrics=[]
  for(const [i,m] of readUnion(master,candidate).entries()){
    const s=topology({name:m.name,tags:m.tags,parts:m.parts().map(q=>q.buffers())})
    assert.equal(s.shading.inverted,0,'Inside-out faces on '+m.name)
    assert(s.triangles<=budgets[i]+2&&s.triangles>budgets[i]*.7)
    metrics.push({faces:s.triangles,repairs:levels[i].repair,components:s.components,inverted:s.shading.inverted})
  }
  const index=join(place,'inputs.json'),list=existsSync(index)?json(index):{}
  const entry={file,input:{type:'Blender sculpt',...config},sha256:fileHash(candidate)}
  if(Object.hasOwn(list,id))assert.deepEqual(list[id],entry,'Already retained a different '+id)
  if(existsSync(dest))assert.equal(fileHash(dest),entry.sha256)
  else writeFileSync(dest,readFileSync(candidate),{flag:'wx'})
  list[id]=entry
  save(index,list)
  return {file,metrics,...config}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [kind,work,destination]=process.argv.slice(2)
  assert(['4','5','stump'].includes(kind)&&work,'Give a driftwood variant or stump and a work cache')
  const i=+kind
  const master=kind==='stump'?(await (await import('./windbreak.mjs')).windbreak())[0]:
    (await import('./windthrow.mjs')).windthrow(i,0)
  const settings=kind==='stump'?{budgets:[570],millimetres:13}:
    {budgets:i===4?[14360,3750,968]:[8290,2150,592],millimetres:i===4?6.6:4.7}
  const {dir}=sculpt(master,settings,resolve(work))
  console.log(JSON.stringify({dir,...retainSculpt(master,dir,resolve(destination||join(work,'results')))}))
}
