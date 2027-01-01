// Cost model for one SDK Plants::of(Model) source. Keep in step with
// wood/stand.rs, wood/pictures.rs and SHADES in thrum-asset-gpu. This
// estimates texture payload only. Scratch space, allocator padding, source
// maps, culling, view distance and lighting all affect the actual frame.
import assert from 'node:assert/strict'
import {modelPixels as pixels} from '../plant-lod.mjs'

function modelPixels(triangles) {
  assert(Number.isSafeInteger(triangles)&&triangles>0,'Expected a measured plant triangle count')
  return pixels(triangles)
}

const givesWay=.72

// Approximate distances to each end of a nominal projected-size band.
// The actual point of handover also depends on the individual, its
// previous level and how fast the camera is moving.
export function bandMetres(pixels,height,scale=1,verticalFov=50) {
  const zoom=360*Math.max(.001,1/Math.tan(verticalFov*Math.PI/360))
  const metres=p=>zoom*height*scale/p
  return [...pixels].reverse().map(metres).map(d=>d<.1?0:+d.toFixed(5))
}

// At full detail in a perspective view. Thrum measures from the eye to
// the middle of the rest height. Only the mesh handover depends on the lens.
export function woodDistances(triangles,{low,top,moves=true,scale=1,verticalFov=50}) {
  assert(Number.isFinite(low)&&Number.isFinite(top)&&top>low,'Expected the low and high points in metres')
  assert(Number.isFinite(scale)&&scale>0,'Expected a positive plant scale')
  assert(Number.isFinite(verticalFov)&&verticalFov>0&&verticalFov<180,'Expected a vertical field of view in degrees')
  const high=Math.max(.01,top)
  const start=modelPixels(triangles)
  // model_share never treats the eye as closer than 10 cm. A tiny
  // plant may therefore already be in transition at the closest view.
  const metres=d=>+d.toFixed(5)
  const meshToViewsM=bandMetres([givesWay*start,start],high-low,scale,verticalFov)
  const leanFadeM=moves?[21,30].map(n=>metres(n*high*scale)):null
  return {scale,verticalFov,meshToViewsM,leanFadeM}
}

export function woodCost(triangles) {
  const start=modelPixels(triangles)
  const side=start<=36?64:start<=80?128:256
  let texels=0
  for(let mip=0;mip<6;mip++)texels+=(side>>mip)**2
  return {side,viewBytes:texels*36*2*4,lampShadows:triangles<=24000,
    blendPixels720:[+(givesWay*start).toFixed(2),+start.toFixed(2)]}
}

// Repeated placements and different collision settings can use the same
// resident. Count each model once, but count every instance in mesh work.
export function woodBudget(groups,limits,world='scene') {
  const seen=new Set(),files=new Set()
  const total={models:0,meshFiles:0,instances:0,triangles:0,largestModelTriangles:0,allMeshTriangles:0,glbBytes:0,placementBytes:0,
    views:{64:0,128:0,256:0},viewBytes:0,withoutLampShadows:[]}
  for(const group of groups) {
    const {model,triangles,count,bytes,distant=[]}=group
    total.instances+=count
    // At most two consecutive levels draw together. The original and
    // first reduction are the most expensive such pair.
    total.allMeshTriangles+=(triangles+(distant[0]?.drawTriangles??distant[0]?.triangles??0))*count
    total.placementBytes+=bytes
    for(const entry of [group,...distant]){
      if(files.has(entry.model))continue
      files.add(entry.model)
      total.meshFiles++
      total.triangles+=entry.triangles
      total.largestModelTriangles=Math.max(total.largestModelTriangles,entry.triangles)
      total.glbBytes+=entry.glb
    }
    if(seen.has(model))continue
    seen.add(model)
    const {side,viewBytes,lampShadows}=woodCost(triangles)
    total.models++
    total.views[side]++
    total.viewBytes+=viewBytes
    if(!lampShadows)total.withoutLampShadows.push(model)
  }
  if(limits){
    // Measure the exact selection, without moving plants or silently
    // changing a requested source tier to make a budget fit.
    const mib=1024**2
    const check=(field,value,tune)=>{
      if(limits[field]===undefined)return
      assert(value<=limits[field],world+' plantBudget.'+field+' exceeded ('+
        value+' > '+limits[field]+'). '+tune)
    }
    check('viewMiB',total.viewBytes/mib,'Use fewer distinct members or a coarser source LOD.')
    check('glbMiB',total.glbBytes/mib,'Use fewer models or pin a numeric source LOD.')
    check('instances',total.instances,'Reduce patch density or set a patch maximum.')
    check('largestModelTriangles',total.largestModelTriangles,'Use a coarser source LOD for the largest model.')
    check('allMeshTriangles',total.allMeshTriangles,'Reduce density or use a coarser source LOD.')
  }
  return total
}
