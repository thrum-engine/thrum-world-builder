// A calibration pass must read the actor belonging to this build, even
// when another checkout has a viewer listening on the usual port.
import {once} from 'node:events'
import {mkdtemp,rm,readFile} from 'node:fs/promises'
import {createServer as http} from 'node:http'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {fileURLToPath} from 'node:url'
import {createServer} from 'vite'

export async function inViewer(run,{root=fileURLToPath(new URL('../../../',import.meta.url))}={}){
  const cacheDir=await mkdtemp(join(tmpdir(),'thrum-view-'))
  let vite,server
  try{
    vite=await createServer({root,cacheDir,configFile:false,logLevel:'error',
      server:{middlewareMode:true,hmr:false,ws:false,watch:null},
      optimizeDeps:{noDiscovery:true,include:['three','three/addons/loaders/GLTFLoader.js']}})
    server=http(vite.middlewares)
    server.listen(0,'127.0.0.1')
    await once(server,'listening')
    return await run(`http://127.0.0.1:${server.address().port}`)
  }finally{
    if(server?.listening){
      const ended=once(server,'close')
      server.close()
      server.closeAllConnections()
      await ended
    }
    await vite?.close()
    await rm(cacheDir,{recursive:true,force:true})
  }
}

export async function checkActor(id,root=fileURLToPath(new URL('../../../',import.meta.url))){
  if(!/^[a-zA-Z0-9_-]+$/.test(id))throw new Error('Bad actor id')
  const meta=JSON.parse(await readFile(join(root,'public','actors',id,'actor.json'),'utf8'))
  if(!meta.wears)throw new Error('Calibration needs a dressed actor')
  return meta
}
