// One qualification pass for the standalone exporter and populated worlds.
// Only read the finished interchange here. Cost follows the delivered vertices,
// trunk bases, cutout masks and material maps, including generator mistakes.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {library} from './read.mjs'
import {normalTotals} from './normal-field.mjs'
import {inspectProfiles} from './outline.mjs'
import {contactGraph} from './crossings.mjs'
import {topology,textureStretch} from './topology.mjs'
import {describe} from './gltf.mjs'
import {json,save} from './files.mjs'
import {families} from './recipe.mjs'
import {failure,issue} from './problems.mjs'
import {writeFileSync} from 'node:fs'

const round=v=>Math.round(v*100000)/100000
const sum=(list,f)=>list.reduce((s,x)=>s+f(x),0)
const max=(list,f)=>Math.max(0,...list.map(f))
const min=(list,f)=>list.length?Math.min(...list.map(f)):null
const totals=()=>({variants:0,levels:0,triangles:0,vertices:0,bytes:0,primitives:0,
  maxTriangles:0,maxVertices:0,maxParts:0,maskSamples:0,emptySamples:0,sharedMaps:[],
  initialVertices:0,initialVisits:[0,0],visits:[0,0],reordered:0})
const fileRefs=({base,normal,orm})=>[base,normal,orm].filter(Boolean)
function measure(cost,tier,views){
  cost.levels++
  cost.bytes+=tier.bytes
  cost.triangles+=tier.triangles
  cost.primitives+=tier.parts.length
  const vertices=sum(tier.parts,p=>p.vertices)
  cost.vertices+=vertices
  cost.maxTriangles=Math.max(cost.maxTriangles,tier.triangles)
  cost.maxVertices=Math.max(cost.maxVertices,vertices)
  cost.maxParts=Math.max(cost.maxParts,tier.parts.length)
  for(const p of tier.parts){
    const l=p.layout
    cost.initialVertices+=l.initial
    for(let i=0;i<2;i++){
      cost.initialVisits[i]+=l.before[i]
      cost.visits[i]+=l.after[i]
    }
    cost.reordered+=Number(l.method!=='authored')
    for(const key of fileRefs(describe(p.material)))if(!cost.sharedMaps.includes(key))cost.sharedMaps.push(key)
  }
  cost.maskSamples+=sum(views,r=>r.mask?.tested??0)
  cost.emptySamples+=sum(views,r=>r.mask?.empty??0)
}
function textureCost(cost,textures){
  const files=cost.sharedMaps.sort()
  cost.stored=sum(files,f=>textures[f].stored)
  cost.rgba8Mips=sum(files,f=>textures[f].rgba8Mips)
  cost.bc7Estimate=sum(files,f=>textures[f].bc7Estimate)
  cost.emptyFraction=cost.maskSamples?round(cost.emptySamples/cost.maskSamples):null
}
// Read the actual quantised interchange, independently of the generator.
// Roots, clumps, fallen needles and basalt columns may have several bases.
// A propped branch can sit above its placement pivot. It still needs to
// be one piece. Cutouts are assessed separately with their alpha maps.
export function bearing(id,parts){
  const solid=parts.filter(p=>!describe(p.material).mask)
  if(!solid.length)return null
  const {assemblies,pieces,separated,unrooted}=contactGraph(solid)
  const loose=id.startsWith('litter-')&&!solid.some(p=>p.material==='straw')
  const single=loose||/^(fir|parasol|stump|windthrow|rock|glass)-/.test(id)
  const issue=single&&separated.length?separated[0]:!loose&&unrooted[0]
  assert(!issue,id+' unsupported solid '+JSON.stringify(issue))
  return {parts:solid.length,pieces,assemblies,mode:loose?'joined':single?'single root':'rooted'}
}

export function geometryCheck(id,model,index,tier,prev,at,last){
  assert(Number.isFinite(at)&&at>last,id+' non-increasing distance at level '+index)
  const t=topology(model)
  assert(t.triangles>0&&t.triangles===tier.triangles,id+' triangle count mismatch')
  assert(!t.degenerate&&!t.uvZero&&!t.shading.opposing&&!t.shading.inverted&&!t.inconsistentWind,
    id+' level '+index+' invalid geometry '+JSON.stringify(t))
  if(prev)assert(t.triangles<prev.triangles&&tier.bytes<prev.bytes,
    id+' level '+index+' saves no triangles or no geometry bytes')
  t.support=bearing(id,model.parts)
  return t
}

// Game/camera-independent loss is measured in square metres in an orthographic
// projection. Supply a common 1080p reference to rank the reviews. A light,
// a wall or a real perspective change can make the ordering quite different.
const focal=540/Math.tan(Math.PI/6)
function transition(row,at){
  if(!row)return
  const view=row.views.reduce((a,b)=>a.changedMetres2>=b.changedMetres2?a:b)
  return {mean:row.transition?.mean??0,minimum:row.transition?.min??0,
    leastArea:row.relativeArea?.min??0,mostArea:row.relativeArea?.max??0,
    above:row.views.find(r=>r.angle[1]===90)?.area??null,
    lossPixels:Math.round(view.changedMetres2*(focal/at)**2),angle:view.angle,at}
}
// Measurements belong to the geometry which ran the test. The atlas
// renderer may carry the source name and growth habit into a proxy.
export function growthEvidence({name,tags={},parts}){
  const {junctions,bladeFit}=tags
  if(!junctions&&!bladeFit)return {}
  assert(parts.some(p=>p.material==='cane'||p.material==='pnwbark'),name+' inherited growth checks without the wood')
  if(junctions){
    const {shoots,unverified,collars,smallestInset}=junctions
    assert([shoots,unverified,collars].every(x=>Number.isSafeInteger(x)&&x>=0)&&
      unverified+collars<=shoots,name+' invalid fork count')
    assert(!unverified&&shoots&&Number.isFinite(smallestInset)&&smallestInset>0,
      name+' has a branch start outside its parent or with no measured clearance')
  }
  if(bladeFit){
    const leaf=parts.find(p=>p.material===name.split('-')[0])
    assert(leaf&&bladeFit.triangles===leaf.indices.length/3&&bladeFit.triangles<=bladeFit.original,
      name+' blade count does not match the delivered surface')
    for(const field of ['p','n','c','wind']){
      const x=bladeFit.max[field]
      assert(Number.isFinite(x)&&x>=0&&x<=bladeFit.threshold[field]+1.e-7,name+' blade error '+field)
    }
  }
  return {junctions,bladeFit}
}
function reportText(report){
  const rows=Object.entries(report.families).sort((a,b)=>b[1].bytes-a[1].bytes)
  const ratio=n=>(100*n).toFixed(1)+'%'
  const mib=n=>(n/1048576).toFixed(2)
  const lines=['# Asset production review','',report.kit+' · '+report.total.variants+' variants · '+report.total.levels+' levels',
    '', '## Library cost','',
    'All levels in the portable library. Shared maps count once in each row and once across the library. Real targets can stream, compress, add or rescale maps. Vertex visits use simulated windows of 16 and 32 entries. Empty samples estimate cutout work at rest before depth rejection.',
    '', '| Family | Variants | Peak triangles | Peak vertices | Parts at peak count | Mesh MiB | RGBA8 MiB | BC7 MiB | Empty mask | Vertex visits saved |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
  for(const [name,r] of [...rows,['All',report.total]])lines.push('| '+[name,r.variants,r.maxTriangles,r.maxVertices,r.maxParts,
    mib(r.bytes),mib(r.rgba8Mips),mib(r.bc7Estimate),r.emptyFraction===null?'–':ratio(r.emptyFraction),
    r.visits.map((v,i)=>r.initialVisits[i]-v).join(' / ')].join(' | ')+' |')
  const tiers=Object.values(report.assets).flatMap(a=>a.levels)
  const supported=tiers.flatMap(t=>t.topology.support?[t.topology.support]:[])
  lines.push('','## Attachment','',
    supported.length+' solid levels checked, '+(tiers.length-supported.length)+' cutout-only levels. '+
    sum(supported,r=>r.pieces)+' indexed pieces form '+sum(supported,r=>r.assemblies)+' assemblies. '+
    'Each support must reach local ground or join its host. The test joins exact seam positions and intersecting triangles at rest. '+
    'Inspect cutout edges, moving joints and ground contact after placement.')
  const stems=tiers.flatMap(t=>t.junctions??[])
  if(stems.length)lines.push('',sum(stems,q=>q.shoots)+' open branch starts were measured on '+stems.length+
    ' wood meshes. The smallest clearance to the parent surface at rest was '+
    (1000*min(stems,q=>q.smallestInset)).toFixed(3)+' mm. These counts include each measured detail level once and exclude distant images. A collar overlaps its parent. It is not a continuous welded surface.')
  const blades=tiers.flatMap(t=>t.bladeFit??[])
  if(blades.length)lines.push('',sum(blades,q=>q.leaves)+' curved leaves checked. Their blades went from '+
    sum(blades,q=>q.original)+' to '+sum(blades,q=>q.triangles)+' triangles. Maximum measured displacement on the shared surface was '+
    (1000*max(blades,q=>q.max.p)).toFixed(3)+' mm before wind. Mask tests and the wood contact check are separate.')
  lines.push(
    '','## Review in motion','',
    'Highest estimated changes in coverage at nominal switch distance. View angles give azimuth and elevation in degrees. The pixel estimate uses a 1080-pixel tall reference with 60° vertical field of view. Actual game selection, occlusion, lighting, tint and motion need an engine capture.',
    '', '| Variant | Level | Switch m | Lost or gained px | View | Mean overlap | Area vs full |',
    '|---|---:|---:|---:|---|---:|---:|')
  for(const {id,level,change:c} of report.review.slice(0,20))lines.push('| '+[id,level,c.at,c.lossPixels,c.angle.join('°, ')+'°',
    ratio(c.mean),ratio(c.leastArea)+'–'+ratio(c.mostArea)].join(' | ')+' |')
  lines.push('', '## Surface continuity','',
    'A blade can keep its outline and still flash dark. These are geometric warnings. Facing away counts visible surface samples whose interpolated normal points away from the viewer by more than the grazing tolerance. Turned counts the share of samples covered at both levels where the normals differ by more than 30 degrees. This includes surfaces exposed by a change in shape. Each row pools all 11 views. Check the largest risk in the actual game with both models in the same frame and lighting.',
    '', '| Variant | Level | Facing away | Turned | Common samples | Most facing away at |',
    '|---|---:|---:|---:|---:|---|')
  const surfaces=Object.entries(report.assets).flatMap(([id,asset])=>
    asset.levels.filter(l=>l.normals?.visible).map(l=>({id,level:l.level,...l.normals})))
  surfaces.sort((a,b)=>b.reversed-a.reversed)
  for(const s of surfaces.slice(0,15))lines.push('| '+[s.id,s.level,ratio(s.away),
    s.jump==null?'–':ratio(s.jump),s.common,s.worst.angle.join('°, ')+'°'].join(' | ')+' |')
  const trials=Object.values(report.assets).flatMap(a=>a.choice?[a.choice]:[])
  if(trials.length){
    lines.push('','## Optional distance models','',
      'Each proposal is measured before including it. The model stays at its current detail when an angle is too different or the resource saving is small. The game can defer the switch to a greater distance.','',
      '| Model | Decision | Test height | Mean overlap | Worst view | Area | Triangles | Mesh bytes |',
      '|---|---|---:|---:|---:|---:|---:|---:|')
    for(const {name,chosen,reasons,policy,stats:s,reference:a,alternative:b} of trials)
      lines.push('| '+[name,chosen?'Use':'Keep previous · '+reasons.join(', '),policy.heightPx+' px',ratio(s.mean),
        ratio(s.min),ratio(s.least)+'–'+ratio(s.most),a.triangles+' → '+b.triangles,a.bytes+' → '+b.bytes].join(' | ')+' |')
  }
  lines.push('','Full measurements in production.json and profiles.json include per-material distortion, mask coverage and branch contacts. An automatic check cannot certify art direction, attachment or gameplay.','')
  return lines.join('\n')
}

export async function inspectProduction(kit,textures,evidence){
  const models=library(kit.dir,'library'),ids=Object.keys(kit.registry)
  const profiles=await inspectProfiles(kit,ids,models,true,evidence)
  const total=totals(),groups={},assets={},review=[]
  for(const id of ids){
    const kind=id.split('-')[0],{ranges,levels}=kit.registry[id]
    assert(Object.hasOwn(families,kind)&&ranges.length===levels.length&&levels.length,id)
    const group=groups[kind]??=totals()
    group.variants++;total.variants++
    const tests=profiles.penetration[id],contacts=profiles.contacts[id]
    const rows=[]
    for(const [index,l] of levels.entries()){
      const model=models[l.name],prev=levels[index-1],from=ranges[index-1]??0
      const prior=evidence?.get(id)?.asset.levels[index]
      if(prior)assert(prior.triangles===l.triangles&&prior.bytes===l.bytes&&prior.from===from&&prior.to===ranges[index])
      const t=prior?.topology??geometryCheck(id,model,index,l,prev,ranges[index],from)
      const stretch=prior?.stretch??model.parts.map(p=>{
        const file=describe(p.material).base,size=file?textures[file]:{width:1,height:1}
        return textureStretch(p,size.width,size.height)
      }).filter(Boolean)
      const islands=profiles.connectivity[id][index],views=islands.views
      const change=transition(profiles.assets[id][index-1],from)
      assert(views.some(r=>r.pixels>0),id+' has no visible coverage at level '+index)
      for(const cost of [group,total])measure(cost,l,views)
      const tested=sum(views,v=>v.mask?.tested??0),empty=sum(views,v=>v.mask?.empty??0)
      rows.push({level:index,from,to:ranges[index],parts:l.parts.length,triangles:l.triangles,vertices:sum(l.parts,p=>p.vertices),
        bytes:l.bytes,topology:t,stretch,change,normals:normalTotals(views),...growthEvidence(model),emptyFraction:tested?round(empty/tested):null,detached:islands.mean})
      if(change)review.push({id,level:index,change})
    }
    assets[id]={kind,levels:rows,choice:kit.registry[id].choice,pierced:tests?.pierced,joins:contacts?sum(contacts,r=>r.joins.length):undefined}
  }
  for(const [kind,cost] of Object.entries(groups)){
    const variants=Object.values(assets).filter(a=>a.kind===kind)
    const tiers=variants.flatMap(a=>a.levels),changes=tiers.flatMap(l=>l.change?[l.change]:[])
    cost.minMeanOverlap=min(changes,c=>c.mean)
    cost.minViewOverlap=min(changes,c=>c.minimum)
    cost.minArea=min(changes,c=>c.leastArea)
    cost.maxArea=max(changes,c=>c.mostArea)
    const surfaces=tiers.flatMap(t=>t.normals?.visible?[t.normals]:[])
    cost.maxFacingAway=surfaces.length?max(surfaces,q=>q.away):null
    cost.maxNormalJump=surfaces.some(s=>s.common)?max(surfaces,q=>q.jump??0):null
    cost.maxPierced=max(variants,a=>a.pierced??0)
    cost.maxJoins=max(variants,a=>a.joins??0)
    cost.minForkInsetMm=min(tiers.filter(t=>t.junctions),t=>1000*t.junctions.smallestInset)
    cost.maxBladeShiftMm=tiers.some(t=>t.bladeFit)?max(tiers,t=>1000*(t.bladeFit?.max.p??0)):null
    cost.maxStretchP95=max(tiers,l=>max(l.stretch,r=>r.p95Bound))
    textureCost(cost,textures)
  }
  textureCost(total,textures)
  review.sort((a,b)=>b.change.lossPixels-a.change.lossPixels)
  const report={schema:1,kit:kit.key,total,families:groups,assets,review}
  save(join(kit.dir,'production.json'),report)
  save(join(kit.dir,'profiles.json'),profiles)
  writeFileSync(join(kit.dir,'production.md'),reportText(report))
  return {total,review:review.slice(0,5),report:'production.md'}
}

// Evaluate game budgets on every use of a shared product. Tightening them
// must take effect even if all the content was built by a different project.
const limits={maxTriangles:'maxTriangles',maxVertices:'maxVertices',maxParts:'maxParts',maxMeshBytes:'bytes',
  maxTextureBytes:'rgba8Mips',maxEmptyFraction:'emptyFraction',maxPierced:'maxPierced',maxJoins:'maxJoins',
  maxFacingAway:'maxFacingAway',maxNormalJump:'maxNormalJump',
  minForkInsetMm:'minForkInsetMm',maxBladeShiftMm:'maxBladeShiftMm',minMeanOverlap:'minMeanOverlap',minViewOverlap:'minViewOverlap',minArea:'minArea',maxArea:'maxArea',maxStretchP95:'maxStretchP95'}
const record=o=>o&&typeof o==='object'&&!Array.isArray(o)
const violated=(name,actual,target)=>name.startsWith('min')?actual<target:actual>target
const perLevel={
  maxTriangles:l=>l.triangles,maxVertices:l=>l.vertices,maxParts:l=>l.parts,maxMeshBytes:l=>l.bytes,
  maxEmptyFraction:l=>l.emptyFraction===null?0:l.emptyFraction,maxStretchP95:l=>max(l.stretch,s=>s.p95Bound),
  maxFacingAway:l=>l.normals?.away,maxNormalJump:l=>l.normals?.jump,
  minMeanOverlap:l=>l.change?.mean,minViewOverlap:l=>l.change?.minimum,
  minArea:l=>l.change?.leastArea,maxArea:l=>l.change?.mostArea
}
export const familyLimitNames={family:Object.keys(limits),level:Object.keys(perLevel)}
// A family-wide peak says little about an expensive last tier repeated
// thousands of times. Apply the game's limits to each emitted variant.
// 'last' follows the actual fallback if a cheaper candidate was declined.
function gradeLevels(family,levels,assets,failures){
  assert(record(levels)&&Object.keys(levels).length,'Invalid level budgets '+family)
  for(const [tier,tests] of Object.entries(levels)){
    const label=family+'.levels.'+tier
    assert(/^(last|0|[1-9]\d*)$/.test(tier)&&record(tests)&&Object.keys(tests).length,'Invalid detail level '+label)
    for(const [name,value] of Object.entries(tests))
      assert(Object.hasOwn(perLevel,name)&&Number.isFinite(value)&&value>=0,'Invalid level limit '+label+'.'+name)
    assert(record(assets),'Level limits require the production report assets')
    for(const [id,{kind,levels:rows}] of Object.entries(assets)){
      if(family!=='*'&&family!==kind)continue
      const level=tier==='last'?rows.length-1:Number(tier)
      const l=rows[level]
      if(!l){
        failures.push({kind,id,level,name:'missingLevel'})
        continue
      }
      assert.equal(l.level,level,'Unexpected detail level '+id)
      for(const [name,limit] of Object.entries(tests)){
        const actual=perLevel[name](l)
        assert(Number.isFinite(actual),'Missing level metric '+id+'.'+level+'.'+name)
        if(violated(name,actual,limit))failures.push({kind,id,level,name,actual,limit})
      }
    }
  }
}
export function grade(groups,rules,assets){
  const failures=[]
  assert(record(rules),'Expected family budgets')
  for(const [family,goals] of Object.entries(rules)){
    assert(family==='*'||Object.hasOwn(families,family),'Unknown family budget '+family)
    assert(record(goals),'Invalid family budget '+family)
    for(const [name,value] of Object.entries(goals)){
      if(name==='levels'){gradeLevels(family,value,assets,failures);continue}
      assert(Object.hasOwn(limits,name)&&Number.isFinite(value)&&value>=0,'Invalid family limit '+family+'.'+name)
      for(const [kind,group] of Object.entries(groups)){
        if(family!=='*'&&family!==kind)continue
        const actual=group[limits[name]]
        if(actual===null)continue
        assert(Number.isFinite(actual),'Missing family metric '+kind+'.'+name)
        if(violated(name,actual,value))failures.push({kind,name,actual,limit:value})
      }
    }
  }
  return failures
}
export function admit(kit,rules){
  if(rules===undefined)return
  const report=json(join(kit.dir,'production.json'))
  assert.equal(kit.key,report.kit)
  const failures=grade(report.families,rules,report.assets)
  if(failures.length){
    const report=join(kit.dir,'production.md')
    throw failure('Family requirements failed before placement '+JSON.stringify(failures)+' · '+report,
      ...failures.map(({kind,id,level,name,actual,limit})=>issue('FAMILY_LIMIT',
        'families/'+kind+(id?'/'+id+'/levels/'+level:'')+'/'+name,actual,limit,
        name==='missingLevel'?'Use an existing level or last. Check the emitted variants.':
          'Review '+kind+' in production.md. Adjust its variants or detail level to meet '+name+'.',{report})))
  }
}

