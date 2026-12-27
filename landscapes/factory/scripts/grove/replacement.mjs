// Compare complete published kits. Do the expensive masked projections
// once per pair of art revisions, even if a game has many worlds or drafts.
import {join} from 'node:path'
import {existsSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {local} from './project.mjs'
import {fileHash,json,publish,save,stamp,tools,verify} from './files.mjs'
import {revisions} from './outline.mjs'

const sum=(values,fn)=>values.reduce((s,q)=>s+fn(q),0)
const row=values=>'| '+values.join(' | ')+' |'
const pct=n=>Number.isFinite(n)?(100*n).toFixed(2)+'%':'–'
const both=(items,f=n=>n??'–')=>items.map(f).join(' → ')
const mib=n=>Number.isFinite(n)?(n/1048576).toFixed(2):'–'
const asList=a=>a.length?a.join(', '):'None'
const kind=id=>id.split('-')[0]
const pick=(a,comparator)=>a.length?a.reduce((x,y)=>comparator(x,y)?x:y):null
const digest=()=>stamp(['replacement','outline','normal-field','gltf','read'].map(n=>fileHash(join(tools,n+'.mjs'))))

// This comparison is separate from verifying or mounting an engine edition.
// Projects can retain a cooked build longer than its source kit.
export async function inspectPair(base,art){
  const names=[...art.changed.map(v=>v.id),...art.added,...art.removed].sort()
  if(!names.length)return {status:'same assets'}
  const dirs=[art.from,art.to].map(q=>local(base,'products/'+q))
  if(!dirs.every(d=>existsSync(join(d,'production.json'))))return {status:'missing production report'}
  const kits=dirs.map((d,i)=>{
    const info=verify(d)
    assert.equal(info.key,[art.from,art.to][i])
    assert(info.files['production.json'],'Production measurements are not part of this kit')
    return fileHash(join(d,'product.json'))
  })
  const id=stamp([kits,names,digest()])
  const folder=local(base,'checks/families/pair-'+id)
  const summary=await publish(folder,async dir=>{
    const report=await revisions(...dirs,names.join(','))
    assert.deepEqual([report.before,report.after],[art.from,art.to])
    const file=join(dir,'silhouettes.json')
    save(file,report)
    return {id,files:{'silhouettes.json':fileHash(file)}}
  })
  assert.equal(summary.id,id)
  const report=json(join(folder,'silhouettes.json'))
  assert.deepEqual([report.before,report.after],[art.from,art.to])
  assert.deepEqual(Object.keys(report.assets).sort(),names)
  const production=dirs.map((d,i)=>{
    const m=json(join(d,'production.json'))
    assert.equal(m.kit,[art.from,art.to][i])
    return m
  })
  return {status:'compared',id,production,bands:report.assets}
}

function costs(p){
  if(!p)return null
  return {triangles:p.triangles,vertices:p.vertices,mesh:p.bytes,texture:p.rgba8Mips,
    largest:p.maxTriangles,empty:p.emptyFraction,parts:p.maxParts}
}
function limits(rows){
  const gaps=rows.filter(q=>q.reach)
  const assessed=rows.filter(q=>q.iou)
  const match=pick(assessed,(x,y)=>x.iou.min<=y.iou.min)
  const lighting=pick(rows.filter(r=>r.normals?.common),(x,y)=>x.normals.jump>=y.normals.jump)
  return {surface:lighting&&{fraction:lighting.normals.jump,from:lighting.from,to:lighting.to},
    compared:assessed.length,unresolved:rows.length-gaps.length-assessed.length,
    reach:gaps.map(({from,to,reach})=>({from,to,reach})),
    worst:match&&{min:match.iou.min,view:match.iou.worst,from:match.from,to:match.to,
      before:match.before,after:match.after}}
}

export function productionDelta(art,pair,populations){
  const changes=Object.fromEntries(art.changed.map(q=>[q.id,q]))
  const ids=[...Object.keys(changes),...art.added,...art.removed].sort()
  const items=ids.map(id=>{
    const c=changes[id]
    const counts=populations.map(v=>v?(v[id]??0):null)
    const causes=c?[c.meshes.length&&'mesh',c.surfaces.length&&'material',c.ranges.length&&'distance',
      c.support&&'support'].filter(Boolean):[art.added.includes(id)?'added':'removed']
    const out={id,counts,causes}
    if(!pair.production)return out
    const profiles=pair.production.map(p=>p.assets[id]?.levels??[])
    const peaks=profiles.map(rows=>pick(rows.filter(r=>r.change),(x,y)=>x.change.lossPixels>=y.change.lossPixels))
    return {...out,outline:limits(pair.bands[id]),
      peak:peaks.map(q=>q&&{level:q.level,from:q.from,loss:q.change.lossPixels,view:q.change.angle}),
      near:profiles.map(rows=>rows[0]?.triangles??null)}
  })
  const families={}
  for(const name of [...new Set(items.map(v=>kind(v.id)))]){
    const changed=items.filter(v=>kind(v.id)===name)
    const all=[...new Set([...ids,...art.same])].filter(s=>kind(s)===name)
    const pairCosts=pair.production?.map(p=>costs(p.families[name]))
    families[name]={changed:changed.length,variants:all.length,costs:pairCosts,
      placements:populations.map(v=>v?sum(changed,q=>v[q.id]??0):null)}
  }
  return {status:pair.status,pair:pair.id,totals:pair.production?.map(p=>costs(p.total)),families,items}
}

export function replacementText({world,before,edition,art,placement,sameSurvey,choices,quality:q}){
  const out=['# '+world+' · edition review','',before+' → '+edition,'',
    art.changed.length+' revised variants, '+art.added.length+' added, '+art.removed.length+
    ' removed and '+art.same.length+' unchanged. '+(sameSurvey?'The height survey matches.':'The height survey changed.')+
    (choices.every(Boolean)?stamp(choices[0])===stamp(choices[1])?' Saved choices match.':' Saved choices differ.':'')]
  const t=placement.totals
  out.push('',t?t.unchanged+' placements match, '+t.changed+' changed, '+t.added+' added and '+t.removed+
      ' removed. Crossing a page boundary counts as removal and addition.':
    placement.sameArea?'The placement product matches across '+placement.count+' instances.':'The placement grids differ.')
  if(t?.fields){
    out.push('','| Placement field | Records | Largest absolute change | Example |','|---|---:|---:|---|')
    for(const [name,r] of Object.entries(t.fields)){
      const unit=['height','x','z'].includes(name)?' m':/^(yaw|tilt)/.test(name)?' rad':''
      out.push(row([name,r.count,r.maxAbs==null?'–':Number(r.maxAbs.toPrecision(5))+unit,r.site??'–']))
    }
    out.push('','One placement can change in several fields.')
  }
  if(q.items.length){
    out.push('','## Revised families','',
      'Placement counts include every occurrence of the affected variants. Mesh totals include every variant and tier of that family once. Texture totals assume RGBA8 with mips. Shared textures can appear in more than one family. Measure residency and frame time in the game.',
      '',row(['Family','Affected / both sets','Placements','Mesh MiB','Texture MiB','Largest model · triangles','Empty mask samples']),
      '|---|---:|---:|---:|---:|---:|---:|')
    function table(name,count,places,cost){
      const metric=(key,fmt)=>cost?both(cost.map(v=>v?.[key]),fmt):'–'
      out.push(row([name,count,places,metric('mesh',mib),metric('texture',mib),metric('largest'),metric('empty',pct)]))
    }
    for(const [name,r] of Object.entries(q.families))table(name,r.changed+' / '+r.variants,both(r.placements),r.costs)
    if(q.totals)table('Whole library','–','–',q.totals)
    else out.push('','Retain both original kits to compare geometry and budgets.')
    out.push('','## What to inspect','',
      'Compare the same distances across editions. The lowest outline overlap includes an azimuth and elevation in degrees. The biggest step is a separate estimate of coverage change within each model at a nominal detail switch, using a 1080p reference with 60° vertical field of view. Normal change is the largest fraction of common samples where the surface orientation changed more than 30° between editions. It can reflect a different surface coming into view. Inspect material, light and silhouette in motion.',
      '',row(['Variant','Changed','Near triangles','Worst matched outline','Normal change','Biggest step · px','New step · metres']),
      '|---|---|---:|---|---:|---:|---:|')
    const order=q.items.slice().sort((x,y)=>(y.peak?.[1]?.loss??0)-(x.peak?.[1]?.loss??0))
    for(const {id,causes,near,outline,peak} of order){
      const w=outline?.worst
      let info=w?pct(w.min)+' · '+w.from+'–'+w.to+' m · '+w.view.join('°, ')+'°':'–'
      for(const v of outline?.reach??[])info+=' · '+v.reach+' '+v.from+'–'+v.to+' m'
      if(outline?.unresolved)info+=' · '+outline.unresolved+' unmeasured'
      out.push(row([id,asList(causes),near?both(near):'–',info,pct(outline?.surface?.fraction),peak?both(peak.map(r=>r?.loss)):'–',peak?.[1]?.from??'–']))
    }
  }
  if(art.maps.length)out.push('','Changed texture files include '+asList(art.maps)+'.')
  if(q.pair)out.push('','[Distance and angle measurements](../../families/pair-'+q.pair+'/silhouettes.json)')
  out.push('','[Full changes](changes.json)','','The report compares two retained editions. It does not activate either one.','')
  return out.join('\n')
}

export function saveReview(folder,comparison){
  const f=join(folder,'changes.json'),guide=join(folder,'review.md')
  save(f,comparison)
  writeFileSync(guide,replacementText(comparison))
  return {files:{'changes.json':fileHash(f),'review.md':fileHash(guide)}}
}


