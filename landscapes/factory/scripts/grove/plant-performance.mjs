// A repeatable, GPU-free comparison of source meshes, distinct from the
// runtime's mesh-to-card transition. Pose the decoded wind bytes before
// rasterisation. Keep one framing across all poses and detail levels.
import assert from 'node:assert/strict'
import {Box3} from 'three'
import {fit,project,compare,masks,reviewAngles} from './outline.mjs'
import {describe} from './gltf.mjs'
import {motion,plantProfile,plantPair} from './plant-profile.mjs'
import {windSample,swayCycles} from './sdk/bend.mjs'
import {bandMetres,woodCost,woodDistances} from './sdk/wood-budget.mjs'

const round=value=>+value.toFixed(5)
const maskWork=()=>({tested:0,empty:0,covered:0})

// Use the existing projection's sample callbacks. Count a point once
// even if solid wood or other leaves have already covered it. Reuse
// the same scratch space for every view, pose and level in the report.
export function maskCoverage(images) {
  let marks,side
  return {
    dense:true,
    begin(size){
      if(size!==side)marks=new Uint8Array(size*size)
      else marks.fill(0)
      side=size
      this.covered=0
    },
    hit(part,x,y){
      if(!images.get(part.material))return
      const i=y*side+x
      if(marks[i])return
      marks[i]=1
      this.covered++
    }
  }
}

// Compare the cost of the same view at different levels. A small discard
// fraction can still hide many layers of foliage behind the first one.
const alphaCost=({tested,empty,covered})=>({tested,empty,covered,
  discard:tested?round(empty/tested):0,
  layers:covered?round((tested-empty)/covered):null,
  testsPerCovered:covered?round(tested/covered):null})
const bounds=parts=>{
  const box=new Box3()
  for(const p of parts)box.union(new Box3().setFromArray(p.attributes.POSITION))
  return [box.min.toArray(),box.max.toArray()]
}

function pose(parts,height,speed,seconds) {
  const sway=windSample(height,speed,seconds)
  const movement=[0,0,0]
  return parts.map(part=>{
    const {POSITION:p,_WIND:w}=part.attributes
    const positions=new Float32Array(p.length)
    for(let i=0;i<p.length/3;i++){
      sway(p,w,i,movement)
      for(let j=0;j<3;j++)positions[i*3+j]=p[i*3+j]+movement[j]
    }
    return {...part,attributes:{...part.attributes,POSITION:positions}}
  })
}

// Estimate the mixed draw directly from a new plant, before packaging.
// The SDK compiler checks the actual cropped maps again on export.
function automatic(geometry,rest,images){
  const profile=i=>plantProfile(geometry[i],rest[i],geometry[i].map(({material})=>{
    const m=describe(material)
    return {...m,map:m.base}
  }))
  const middle=profile(1),pair=plantPair(middle,profile(2))
  if(!pair)return
  const {height,pixels,leaf,drawTriangles}=pair
  const plan={from:1,to:2,drawTriangles,blendPixels720:pixels.map(v=>+v.toFixed(2)),
    meshToMeshM:bandMetres(pixels,height),viewBytes:woodCost(middle.triangles).viewBytes}
  if(!leaf)return {plan}
  if(leaf.keep!==undefined){
    const draw=levels=>levels[2].map((p,i)=>i===leaf.name?levels[1][leaf.keep]:p)
    plan.keepMiddleLeaves=true
    return {plan,draw,images}
  }
  // The outline sampler tests bytes against 128. Apply the predicted
  // threshold once on a private mask, leaving every authored level intact.
  const {material}=geometry[2][leaf.name],image=images.get(material)
  const maps=new Map(images),threshold=Math.ceil(255*leaf.cutoff)
  maps.set(material,{info:image.info,data:image.data.map(x=>x>=threshold?255:0)})
  plan.leafCutoff=round(leaf.cutoff)
  return {plan,draw:levels=>levels[2],images:maps}
}

const summary=samples=>({samples:samples.length,
  worst:samples.reduce((a,b)=>a.iou<=b.iou?a:b),
  mean:round(samples.reduce((n,s)=>n+s.iou,0)/samples.length)})

export async function plantPerformance(dir,sp,library,stats,{speed=18,times=[.83,2.1],angles=reviewAngles}={}) {
  const images=new Map(),variants=[]
  const hits=maskCoverage(images)
  for(const variant of sp.variants){
    const geometry=[0,1,2].map(lod=>library[[sp.id,variant,lod].join('-')].parts)
    await masks(dir,geometry,images)
    const rest=geometry.map(bounds)
    const auto=automatic(geometry,rest,images),mixed=[]
    const heights=rest.map(box=>box[1][1])
    const poses=[{seconds:null,levels:geometry},...times.map(seconds=>({seconds,
      levels:geometry.map((parts,i)=>pose(parts,heights[i],speed,seconds))}))]
    const frame=fit(poses.flatMap(p=>p.levels.map((parts,i)=>({bounds:p.seconds===null?rest[i]:bounds(parts)}))))
    const work=geometry.map(()=>({...maskWork(),worst:null}))
    const pairs=[[],[]]
    for(const {seconds,levels} of poses)for(const angle of angles){
      const cover=levels.map((parts,i)=>{
        const view=maskWork(),total=work[i]
        const pixels=project(parts,images,frame,angle,96,4,view,hits)
        view.covered=hits.covered
        total.tested+=view.tested
        total.empty+=view.empty
        total.covered+=view.covered
        if(view.tested>(total.worst?.tested??0))total.worst={angle,seconds,...alphaCost(view)}
        return pixels
      })
      for(const [i,pair] of pairs.entries()){
        const {iou,area}=compare(cover[i],cover[i+1])
        assert(iou!==null&&area!==null,'Empty silhouette '+sp.id+'-'+variant+' at '+angle)
        pair.push({iou,area,angle,seconds})
      }
      if(auto?.draw){
        const pixels=project(auto.draw(levels),auto.images,frame,angle)
        const {iou,area}=compare(cover[1],pixels)
        assert(iou!==null&&area!==null,'Empty automatic silhouette '+sp.id+'-'+variant+' at '+angle)
        mixed.push({iou,area,angle,seconds})
      }
    }
    const levels=stats[variant].map(({lod,triangles,bytes})=>{
      const moves=motion(geometry[lod])!=='still'
      const distances=woodDistances(triangles,{low:rest[lod][0][1],top:heights[lod],moves})
      return {lod,triangles,bytes,height:round(heights[lod]),cycles:swayCycles(heights[lod]),
        ...woodCost(triangles),distances,alpha:{...alphaCost(work[lod]),worst:work[lod].worst}}
    })
    const overlap=pairs.map((samples,i)=>({from:i,to:i+1,...summary(samples)}))
    variants.push({variant,levels,overlap,automatic:auto?
      {...auto.plan,overlap:summary(mixed.length?mixed:pairs[1])}:null})
  }
  const totals=[0,1,2].map(lod=>{
    const group=variants.map(v=>v.levels[lod])
    const sum=key=>group.reduce((n,level)=>n+level[key],0)
    // Sum the raw counts so sparse forms and dense crowns keep their
    // actual weight. Each form has its own projection and coverage.
    const masks=maskWork()
    let worst=null
    for(const {variant,levels} of variants){
      const {alpha}=levels[lod]
      masks.tested+=alpha.tested
      masks.empty+=alpha.empty
      masks.covered+=alpha.covered
      if(alpha.worst&&alpha.worst.tested>(worst?.tested??0))worst={variant,...alpha.worst}
    }
    return {lod,triangles:sum('triangles'),bytes:sum('bytes'),viewBytes:sum('viewBytes'),
      alpha:{...alphaCost(masks),worst},
      views:Object.fromEntries([64,128,256].map(size=>[size,group.filter(l=>l.side===size).length]))}
  })
  return {speed,times,angles,variants,totals}
}
