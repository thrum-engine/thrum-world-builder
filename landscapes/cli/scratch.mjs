// Each invocation owns exactly one directory. Keep the game and pinned releases outside.
import {spawn} from 'node:child_process'
import {mkdirSync,mkdtempSync,rmSync,lstatSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {constants} from 'node:os'
import {once} from 'node:events'

const [command,...args]=process.argv.slice(2)
if(!command) throw Error('Usage: npm run scratch -- command [args containing {run}]')
const root=resolve(process.env.THRUM_SCRATCH_ROOT || fileURLToPath(new URL('../tmp/runs/',import.meta.url)))
mkdirSync(root,{recursive:true})
const run=mkdtempSync(join(root,'run-'))
const identity=lstatSync(run)
console.error('Temporary run',run)
try {
  const env={...process.env,THRUM_RUN:run,TMPDIR:run,TEMP:run,TMP:run}
  const child=spawn(command,args.map(arg=>arg.replaceAll('{run}',()=>run)),{env,stdio:'inherit'})
  const handlers=new Map()
  for(const signal of ['SIGINT','SIGTERM','SIGHUP']){
    const forward=()=>child.kill(signal)
    handlers.set(signal,forward)
    process.on(signal,forward)
  }
  try {
    const [code,signal]=await once(child,'close')
    process.exitCode=code ?? 128+constants.signals[signal]
  } finally {
    for(const [signal,forward] of handlers) process.off(signal,forward)
  }
} finally {
  const current=lstatSync(run,{throwIfNoEntry:false})
  if(current && (current.dev!==identity.dev || current.ino!==identity.ino || !current.isDirectory()))
    throw Error('Temporary directory replaced, leaving it untouched')
  if(current) rmSync(run,{recursive:true,force:true,maxRetries:3})
}
