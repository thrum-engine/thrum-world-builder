// A cheaper rendering of a plant can save enough to justify an extra
// distance band, or visibly change it underfoot. Render at screen scale
// and retain the more expensive model whenever the trial falls short.
import assert from 'node:assert/strict'
import {Document} from './gltf.mjs'
import {basis} from './basis.mjs'
import {finish} from './geometry-finish.mjs'
import {fit,masks,project,compare,reviewAngles} from './outline.mjs'

const round=v=>+v.toFixed(5)
function product(model){
  const parts=[]
  const doc=new Document({processPart:p=>{
    const v=finish(basis(p))
    parts.push(v)
    return v
  }})
  const {triangles,bytes,bounds}=doc.add(model)
  return {parts,bounds,cost:{triangles,bytes,draws:parts.length}}
}

// At the reference lens an instance scaled by s also switches s times
// farther away. Evaluate at prototype size, counting only height above
// the pivot, just as in the multi-angle shape test below.
export function switchHeight(model,metres){
  assert(Number.isFinite(metres)&&metres>0)
  let bottom=Infinity,top=-Infinity
  for(const {p} of model.parts())for(let i=1;i<p.length;i+=3){
    top=Math.max(top,p[i])
    bottom=Math.min(bottom,p[i])
  }
  const height=top-Math.max(0,bottom)
  assert(height>0&&Number.isFinite(height),'Expected visible plant height')
  return Math.max(4,Math.min(512,Math.round((360/Math.tan(29*Math.PI/180))*height/metres)))
}

export async function tierChoice(dir,reference,alternative,policy,images=new Map()){
  const {heightPx,minMean,minView,minArea,maxArea,minSaving}=policy
  assert(Number.isFinite(heightPx)&&heightPx>=4&&heightPx<=512)
  assert(0<minView&&minView<=minMean&&minMean<=1&&0<minArea&&minArea<=1&&maxArea>=1&&maxArea<Infinity)
  assert(minSaving>0&&minSaving<1)
  const a=product(reference),b=product(alternative)
  const frame=fit([a,b])
  const height=a.bounds[1][1]-Math.max(0,a.bounds[0][1])
  assert(height>0,'Expected visible height above the pivot')
  const size=Math.max(16,Math.min(512,Math.round(frame.span/height*heightPx)))
  await masks(dir,[a.parts,b.parts],images)
  const views=reviewAngles.map(angle=>{
    const render=p=>project(p,images,frame,angle,size,6)
    return {angle,...compare(render(a.parts),render(b.parts))}
  })
  const refs=views.filter(v=>v.area!=null)
  assert(refs.length,'Reference invisible at requested scale')
  const worst=refs.reduce((a,b)=>a.iou<=b.iou?a:b)
  const stats={
    mean:round(refs.reduce((s,v)=>s+v.iou,0)/refs.length),min:worst.iou,angle:worst.angle,
    least:Math.min(...refs.map(v=>v.area)),most:Math.max(...refs.map(v=>v.area)),
    saving:round(1-Math.max(b.cost.triangles/a.cost.triangles,b.cost.bytes/a.cost.bytes))
  }
  const reasons=[]
  if(stats.mean<minMean)reasons.push('average overlap')
  if(stats.min<minView||views.some(v=>!v.area&&v.iou!=null))reasons.push('missing view')
  if(stats.least<minArea||stats.most>maxArea)reasons.push('projected area')
  if(stats.saving<minSaving)reasons.push('insufficient saving')
  if(b.cost.draws>a.cost.draws)reasons.push('extra draw')
  return {name:alternative.name,chosen:!reasons.length,reasons,policy,stats,reference:a.cost,alternative:b.cost,views}
}


// Comparing candidates only to an absolute minimum can throw away an
// unusually good match. Bound loss against the original reduction too.
export async function chooseTier(dir,source,original,options,policy,metres,images){
  const heightPx=switchHeight(source,metres)
  async function evaluate(model){
    const c=await tierChoice(dir,source,model,policy,images)
    if(!c.chosen)return c
    const edge=await tierChoice(dir,source,model,{...policy,heightPx},images)
    c.switch={...edge.stats,heightPx}
    if(!edge.chosen){
      c.chosen=false
      c.reasons=edge.reasons.map(reason=>'at switch '+reason)
    }
    return c
  }
  const initial=await evaluate(original)
  let trial=original,choice=initial
  const near=(a,b)=>a.mean>=b.mean-.015&&a.min>=b.min-.03
  for(const candidate of options){
    const c=await evaluate(candidate)
    if(!c.chosen)continue
    if(initial.chosen&&(!near(c.stats,initial.stats)||!near(c.switch,initial.switch)))continue
    if(choice.chosen&&c.stats.saving<=choice.stats.saving)continue
    choice=c
    trial=candidate
  }
  if(trial!==original)choice.prior={stats:initial.stats,switch:initial.switch,alternative:initial.alternative}
  return {trial,choice}
}
