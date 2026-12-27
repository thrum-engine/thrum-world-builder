// Re-read the result as the game does. A viable patch in the coarse
// survey cannot guarantee that the final collision shapes still fit.
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {json,fileHash} from './files.mjs'
import {openLand} from './land.mjs'
import {rooting} from './rooting.mjs'
import {sample} from './survey.mjs'
import {nearestEdge} from './neighbours.mjs'
import {mineral} from './formation.mjs'
import {rounded} from './math.mjs'

export function standReview({scene,area,registry,data,instances},solids){
  const {world,ground,canopy}=scene
  if(!ground.formation)return
  const h=(x,z)=>sample(data,world,x,z)
  const {land:field,formation}=ground
  const land=openLand(area,field,readFileSync(join(area,'land.rgba')),json(join(area,'formation.json')))
  const site=rooting(land,canopy)
  const stone=nearestEdge(solids.filter(mineral),4)
  const stems=solids.filter(p=>registry[p.asset]?.canopy||p.asset.startsWith('maple-'))
  const recipe=json(join(area,'recipe.json')).recipe
  const intentional=new Set([...(scene.protected??[]),...(recipe.anchors??[]).map(a=>a[0])])
  const counts={tested:stems.length,collisions:0,trees:0,overLimit:0,exceptions:0}
  const limited={},issues=[],saved=[]
  let closest=null,tallest=null
  function report(p,kind,detail){
    const row={id:p.id,x:p.x,z:p.z,kind,...detail}
    if(intentional.has(p.id)){
      counts.exceptions++
      if(saved.length<8)saved.push(row)
    }else{
      counts[kind]++
      if(issues.length<8)issues.push(row)
    }
  }
  for(const p of stems){
    const hit=stone(p.x,p.z)
    if(!hit)continue
    const gap=rounded(hit.distance-p.radius,5)
    if(!closest||gap<closest.gap)closest={id:p.id,stone:hit.id,gap}
    if(gap<-.001)report(p,'collisions',{stone:hit.id,gap})
  }
  for(const p of instances){
    const e=registry[p.asset]
    if(!e.canopy)continue
    const {x,z}=p
    const grade=Math.hypot(h(x+.5,z)-h(x-.5,z),h(x,z+.5)-h(x,z-.5))
    const {limit,limiting,survival}=site(x,z,grade)
    const height=rounded(e.height*Math.max(p.scale[0],p.scale[1]),4)
    if(!tallest||height>tallest.height)tallest={id:p.id,height,limit:rounded(limit)}
    counts.trees++
    limited[limiting]=(limited[limiting]??0)+1
    // Allow survey interpolation and position quantisation at the edge
    // of a sampled patch. Report any saved exception, never move it.
    if(!survival||height>limit+.03)report(p,'overLimit',{height,limit:rounded(limit),limiting})
  }
  return {formation,...counts,limited,closest,tallest,issues,saved}
}

export function history(before,after,a,b){
  const x=a?.formation,y=b?.formation
  if(!x||!y)return
  const equal=file=>fileHash(join(before,file))===fileHash(join(after,file))
  return {before:x.count,after:y.count,geometry:x.geometry===y.geometry,
    terrain:x.terrain&&y.terrain?x.terrain===y.terrain:undefined,
    plates:x.plates||y.plates?x.plates===y.plates:undefined,
    footprints:equal('formation.json'),soil:equal('land.rgba'),habitat:equal('habitat.rgba')}
}
