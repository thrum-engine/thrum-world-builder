// Measure lip contacts on the drawn face for each line. No images are taken.
//   node web/lab/speech/check.mjs [actor [voice]]
import {open} from '../motion/tools/look.mjs'

const [requested,voice]=process.argv.slice(2)
const page=await open({c:requested,only:'mouth,expressions,speech',w:320,h:320})
const {run,errors}=page
const LOOSE=1.5 // mm at f and v
let bad=0
try{
  const id=await run('play.stage.id')
  const state=await run('[...play.features.list.values()].map(f=>f.topic+" "+f.state+(f.note?": "+f.note:""))')
  const off=['mouth','expressions','speech'].filter(t=>!state?.some(s=>s.startsWith(t+' on')))
  if(off.length)throw new Error(`Cannot check: ${off.map(t=>state?.find(s=>s.startsWith(t))??t+' did not load').join(' · ')}`)
  const {sum,shut,tuck}=await run(`{
    const {audit}=await import('/lab/speech/measure.js')
    const voice=${JSON.stringify(voice)}
    const takes=play.stage.others.speech.takes.filter(t=>!voice||t.voice===voice)
    if(!takes.length)throw Error("No matching recordings")
    return audit(play,{takes})
  }`,600000)
  if(!sum.closures&&!sum.fv)throw Error('No contacts to check in the selected recordings')
  const of=l=>l.map(n=>n??'–').join(' / ')
  bad=sum.closures-sum.met+tuck.filter(t=>t.least>LOOSE).length
  console.log(`${id}: ${sum.met} of ${sum.closures} times m, b, p shut the lips · gap while the recording says shut: half, 95%, worst ${of(sum.worst_inside_mm)} mm`)
  console.log(`  shut before the sound does ${of(sum.early_ms)} ms, open after it ${of(sum.late_ms)} ms (5%, half, 95%) · f and v, ${sum.fv} times: lower lip to upper teeth, half, 95%, worst ${of(sum.tooth_mm)} mm`)
  for(const s of shut)if(!s.met)console.log(`  OPEN ${s.take} ${s.sounds} at ${s.at.toFixed(2)} s, ${s.least.toFixed(2)} mm`)
  for(const t of tuck)if(t.least>1)console.log(`  loose ${t.take} ${t.sound} at ${t.at.toFixed(2)} s, ${t.least.toFixed(2)} mm from the teeth`)
}finally{await page.close()}
if(errors.length)console.log('  errors on the page: '+errors.slice(0,3).join(' | ').slice(0,900))
if(bad||errors.length)process.exitCode=1
