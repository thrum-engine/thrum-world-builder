// Costs here are useful separately. Two meshes that cost the same number
// of triangles may have different coverage, overdraw and texture footprints.
// Never collapse those into a guessed score or an estimate of GPU time.
import assert from 'node:assert/strict'
const round=q=>+q.toFixed(3)
const measured=['triangles','vertices','draws','instances','subpixelOrOutside','empty','fragments','pixels']
const headings=['Triangles','Vertices','Draws','Parts drawn','No pixel centre','Empty mask samples','All samples','Front pixels']
const count=n=>Math.abs(n)<10?+n.toFixed(2):Math.round(n).toLocaleString('en-US')
const mib=n=>(n/1048576).toFixed(2)
const plus=n=>(n>0?'+':'')+count(n)

export function textureBill(textures){
  const unique=new Set()
  let plain=0,blocks=0,shared=0
  for(const image of textures){
    assert(!unique.has(image.id),'Repeated image in inventory')
    unique.add(image.id)
    plain+=image.RGBA8
    blocks+=image.blocks
    if(image.users.length>1)shared+=image.RGBA8
  }
  return {count:unique.size,plain,blocks,shared}
}

function difference(a,b){
  return Object.fromEntries(measured.map(k=>[k,round((b?.[k]??0)-(a?.[k]??0))]))
}
function changes(before,after){
  const map=new Map(before.map(a=>[a.key,[a]]))
  for(const b of after){
    if(!map.has(b.key))map.set(b.key,[])
    map.get(b.key)[1]=b
  }
  return [...map.entries()].map(([key,[a,b]])=>({key,...difference(a,b),
    status:!a?'added':!b?'removed':'both'}))
    .filter(r=>r.status!=='both'||measured.some(k=>r[k]))
    .sort((a,b)=>Math.abs(b.triangles)-Math.abs(a.triangles)||Math.abs(b.empty)-Math.abs(a.empty))
}
export function compareWork(before,after){
  assert(!before.compared&&after.compared,'Replay the candidate using the baseline cameras')
  assert(before.path&&before.path===after.path&&before.world===after.world&&
    before.frames===after.frames&&before.capture===after.capture,'Use the same poses, field of view and render size')
  const a=textureBill(before.textures),b=textureBill(after.textures)
  return {before:before.projection,after:after.projection,path:before.path,frames:before.frames,
    plain:b.plain-a.plain,blocks:b.blocks-a.blocks,
    mean:difference(before.mean,after.mean),
    families:changes(before.families,after.families),tiers:changes(before.tiers,after.tiers)}
}

export function overview(q){
  const lines=['# '+q.world+' · main camera','',
    q.frames+' poses from '+q.capture.slice(0,12)+' · '+q.projection,
    '',q.note,'']
  const table=(title,rows,delta=false)=>{
    const column=delta?'Change':'Family or tier'
    lines.push('## '+title,'','| '+[column,...headings,...(delta?[]:['Peak triangles','Frame'])].join(' | ')+' |',
      '|---|'+'---:|'.repeat(headings.length+(delta?0:2)))
    for(const a of rows){
      const suffix=a.status&&a.status!=='both'?' ('+a.status+')':''
      const peak=delta?[]:[a.peak==null?'–':count(a.peak),a.at??'–']
      lines.push('| '+[a.key+suffix,...measured.map(k=>(delta?plus:count)(a[k])),...peak].join(' | ')+' |')
    }
    lines.push('')
  }
  if(q.delta){
    const d=q.delta
    lines.push('Replaying '+d.after+' against '+d.before+'. A positive change means more in the candidate. A fall in visible pixels can indicate a missing part. Verify the matched images and walk.','')
    table('Mean change per frame',[{key:'All',...d.mean},...d.families],true)
    if(d.tiers.length)table('Changed detail levels',d.tiers,true)
    lines.push('Change to the image inventory in MiB · RGBA8 '+mib(d.plain)+' · 4×4 block compression '+mib(d.blocks)+'.','')
  }
  if(q.checks){
    const labels={direct:'Main draws',draws:'Foliage draws',instances:'Foliage parts',triangles:'Foliage triangles',rigid:'Rigid LOD triangles'}
    const counters=Object.entries(q.checks).filter(([,v])=>v)
    if(counters.length){
      lines.push('## Recorded Thrum counters','','| Counter | Mean | Mean absolute error | Worst error | Absolute error / total |','|---|---:|---:|---:|---:|')
      for(const [key,r] of counters)lines.push('| '+[labels[key],count(r.mean),count(r.meanAbs),r.worst,r.absFraction==null?'–':(r.absFraction*100).toFixed(2)+'%'].join(' | ')+' |')
      lines.push('')
    }
  }
  if(q.cover){
    lines.push('## Recorded ground cover','','These streamed blades, stones and needles are separate from the model below.','',
      '| Counter | Mean | Peak |','|---|---:|---:|')
    for(const [k,v] of Object.entries(q.cover.counters))lines.push('| '+[k,count(v.mean),count(v.peak)].join(' | ')+' |')
    lines.push('')
  }
  lines.push('## Where to look','',
    'Revisit the peak frame for each family and inspect its transition in motion. Parts drawn counts each material batch instance separately. Triangles with no pixel centre include fully off-screen triangles. Empty mask samples happen before depth testing. Front pixels count the foremost surface at each covered pixel. Measure frame time separately.','')
  table('Mean per frame',[{key:'All',...q.mean},...q.families])
  table('Mean by detail level',q.tiers.filter(t=>t.triangles>0))
  const {count:n,plain,blocks,shared}=textureBill(q.textures)
  lines.push('## Image inventory','',
    n+' unique textures · '+mib(plain)+' MiB RGBA8 · '+mib(blocks)+' MiB at 16 bytes per 4×4 block. Shared textures account for '+mib(shared)+' MiB of the RGBA8 total. These are size estimates for the referenced materials.','',
    '| Map | Dimensions | RGBA8 MiB | Blocks MiB | Families |','|---|---|---:|---:|---|')
  for(const t of q.textures)lines.push('| '+[t.id,t.width+' × '+t.height,mib(t.RGBA8),mib(t.blocks),t.users.join(', ')].join(' | ')+' |')
  return lines.join('\n')+'\n'
}

