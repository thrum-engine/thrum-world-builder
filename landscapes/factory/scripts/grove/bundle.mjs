// The only boundary across the author's library, the sample game and a
// portable release. Ship selected sources, never a project, local settings,
// service tokens, stock photography, caches, engine binaries or build output.
import {join,resolve,dirname,relative} from 'node:path'
import {existsSync,readFileSync,mkdirSync,writeFileSync,lstatSync,copyFileSync,readdirSync,mkdtempSync,renameSync,rmSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {dependencies} from './deps.mjs'
import {starters,starterFiles} from './starters.mjs'
import {repo,tools,family,sourceIndex,fileHash,sha,save,stamp,json} from './files.mjs'
const dist=join(tools,'distribution')
const own=existsSync(join(repo,'skills'))?join(repo,'skills'):join(repo,'..','skills')
const text=file=>readFileSync(file,'utf8')
const pretty=data=>JSON.stringify(data,null,2)+'\n'
// Workspace tests can use development packages and reference images that
// aren't part of the portable game's dependency graph.
const named=(root,re)=>readdirSync(root).sort().filter(f=>!f.startsWith('.')&&!f.endsWith('.test.mjs')&&re.test(f))

export function bundle(out,sample=join(repo,'examples'),archive=true){
  mkdirSync(out,{recursive:true})
  const partial=mkdtempSync(join(out,'.bundle-'))
  try{
    function write(part,path,data){
      const file=join(partial,part,path)
      mkdirSync(dirname(file),{recursive:true})
      writeFileSync(file,data,{flag:'wx'})
      return fileHash(file)
    }
    const manifest={schema:1,tool:'grove',installer:write('','install.mjs',text(join(dist,'install.mjs'))),runtime:{},game:{}}
    const add=(part,path,data)=>manifest[part][path]=write(part,path,data)
    function copy(part,path,file=join(repo,path)){
      assert(lstatSync(file).isFile(),'Expected a regular file '+file)
      add(part,path,readFileSync(file))
    }
    const local=(path)=>copy('runtime',path)
    const folder=(root,re)=>{for(const name of named(root,re))local(relative(repo,join(root,name)).replaceAll('\\','/'))}
    const {manifest:pkg,lock}=dependencies()
    add('runtime','factory/package.json',pretty(pkg))
    add('runtime','factory/package-lock.json',pretty(lock))
    // The full library publisher needs the workspace contracts. The portable
    // runtime validates game recipes against its embedded schemas.
    folder(tools,/^(?!(?:bundle|kit)\.mjs$).+\.(mjs|py|gd|md)$/)
    folder(join(tools,'sdk'),/\.(?:mjs|rs\.in|html)$/)
    for(const family of ['species','props','machines','soil','settle'])folder(join(tools,family),/\.mjs$/)
    for(const dir of ['planning','planning/biomes','planning/settings','planning/assemblies'])folder(join(tools,dir),/\.(?:mjs|json)$/)
    local('factory/scripts/grove/machines/README.md')
    folder(join(repo,'factory/examples/flood'),/\.(?:json|md)$/)
    folder(join(repo,'factory/examples/flood/world'),/\.json$/)
    folder(join(tools,'erosion'),/\.rs$/)
    local('factory/scripts/grove/distribution/archive.py')
    folder(join(tools,'integration'),/\.(mjs|json|rs|in)$/)
    folder(join(tools,'integration/host'),/\.(gd|godot|tscn|md)$/)
    folder(join(tools,'godot'),/\.(gd|godot|gdshader|tscn)$/)
    folder(join(repo,'factory/viewers/grove'),/\.(js|html|css|mjs)$/)
    folder(join(repo,'factory/scripts/world'),/\.(mjs|json)$/)
    folder(join(repo,'factory/viewers/world'),/\.(js|html|css)$/)
    for(const src of ['client.py','generate.py','test_client.py','conifer.json','README.md'])local('factory/scripts/nano_banana/'+src)
    folder(join(family,'recipes'),/\.json$/)
    const entries=sourceIndex()
    local('assets.lock.json')
    local('factory/environments/grove/sources/LICENSE')
    copy('game','.grove/THRUM-ASSETS-LICENSE.txt',join(repo,'factory/environments/grove/sources/LICENSE'))
    const sources=new Set(['inputs.json','windbreak.json','rights.json',...Object.values(entries).map(q=>q.file)])
    for(const src of [...sources].sort()){
      assert(/^[a-z0-9._-]+\.(png|glb|json)$/.test(src),'Unexpected retained source '+src)
      local('factory/environments/grove/sources/'+src)
    }
    copy('runtime','examples/grove.json',join(sample,'grove.json'))
    for(const id of Object.keys(starters))for(const {from,source,optional} of starterFiles(id)){
      if(source){assert(entries[source],'Missing starter ingredient '+source);continue}
      // A caller can supply the original showcase data. Only ship the
      // reviewed starter modules from this repository.
      const file=join(starters[id].local?join(repo,'examples'):sample,from)
      if(optional&&!existsSync(file))continue
      copy('runtime','examples/'+from,file)
    }
    // The offline layout study keeps two camera plans as reference data.
    // They never enter a new SDK game's authoring folder.
    for(const id of ['river-bend','cinder']){
      const path='examples/world/'+id+'.thrum.json'
      if(!Object.hasOwn(manifest.runtime,path))copy('runtime',path)
    }
    copy('game','tools/grove.mjs',join(dist,'entry.mjs'))
    copy('game','.grove/guide.md',join(tools,'README.md'))
    copy('game','.grove/soundscapes.md',join(tools,'soundscapes.md'))
    add('game','.grove/.gdignore','')
    add('game','.grove/.gitignore','runtime/\n')
    for(const skill of ['build-game-world','build-asset-family']){
      const prefix='.agents/skills/'+skill+'/'
      const dir=join(own,skill)
      // Links inside an installed skill must resolve in the receiving
      // game even when it has no docs directory or network connection.
      const guide='../../../.grove/guide.md'
      const topic=skill==='build-asset-family'?'grow-a-game-local-species':'share-a-biome-and-its-materials'
      const instructions=text(join(dir,'SKILL.md'))
        .replaceAll('../../landscapes/factory/scripts/grove/README.md',guide)
        .replaceAll('../../factory/scripts/grove/README.md',guide)
        .replaceAll('../../landscapes/docs/extending.md',guide+'#'+topic)
        .replaceAll('../../docs/extending.md',guide+'#'+topic)
        .replaceAll('[docs/references/](../../landscapes/docs/references/README.md)','[your references]('+guide+'#sources-and-review-intent)')
        .replaceAll('[docs/references/](../../docs/references/README.md)','[your references]('+guide+'#sources-and-review-intent)')
      add('game',prefix+'SKILL.md',instructions)
      copy('game',prefix+'agents/openai.yaml',join(dir,'agents/openai.yaml'))
      const ref=skill==='build-game-world'?'references/game.md':'references/tools.md'
      add('game',prefix+ref,text(join(dir,ref))
        .replaceAll('../../../landscapes/factory/scripts/grove/README.md','../../../../.grove/guide.md')
        .replaceAll('../../../factory/scripts/grove/README.md','../../../../.grove/guide.md'))
    }
    // This one is generic. It links to nothing in this repository.
    copy('game','.agents/skills/inspect-3d/SKILL.md',join(own,'inspect-3d/SKILL.md'))
    const revision=manifest.revision=stamp([manifest.runtime,manifest.game])
    save(join(partial,'manifest.json'),manifest)
    const name='grove-'+revision+'-'+manifest.installer.slice(0,8),dir=resolve(out,name)
    if(existsSync(dir)){
      assert.deepEqual(json(join(dir,'manifest.json')),manifest)
      for(const part of ['runtime','game'])for(const [p,h] of Object.entries(manifest[part]))assert.equal(fileHash(join(dir,part,p)),h)
      assert.equal(fileHash(join(dir,'install.mjs')),manifest.installer)
    }else renameSync(partial,dir)
    if(!archive)return {dir,revision}
    const file=dir+'.tar.gz'
    execFileSync('python3',[join(dist,'archive.py'),dir,file])
    const digest=fileHash(file)
    writeFileSync(file+'.sha256',digest+'  '+name+'.tar.gz\n')
    return {dir,revision,file,sha256:digest}
  }finally{if(existsSync(partial))rmSync(partial,{recursive:true})}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  assert(process.argv[2],'node bundle.mjs <out> [game] [--dir]')
  console.log(JSON.stringify(bundle(resolve(process.argv[2]),process.argv[3]==='--dir'?undefined:process.argv[3],!process.argv.includes('--dir'))))
}
