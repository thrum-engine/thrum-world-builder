// Put public SDK construction on the same annotated survey as roads and
// trees. Positions are plans in XZ. Final bearing is verified at delivery.
import {existsSync} from 'node:fs'
import {json} from '../files.mjs'
import {local} from '../project.mjs'
import {blueprint,publishChart} from '../blueprint.mjs'
import {offset} from './syntax.mjs'

const project=at=>[at[0],at.at(-1)]
export function overlay(chart,scene,routes=[],geometry) {
  const {features}=chart.summary
  const known=new Map(features.filter(f=>f.center).map(f=>[f.id,f.center]))
  function locate(at) {
    if(Array.isArray(at))return project(at)
    const p=known.get(at?.anchor)
    return p?project(offset([p[0],0,p[1]],0,at.offset??[0,0,0])):null
  }
  for(const {id,points,width} of scene.decks??[]){
    features.push({id,kind:'deck',width,points})
    known.set(id+'-start',points[0]);known.set(id+'-end',points.at(-1))
  }
  for(const {id,kit,at,yaw=0} of scene.buildings?.places??[]){
    const center=locate(at)
    if(!center)continue
    const site=geometry?.(kit)?.site
    const pad=features.find(f=>f.id===at.anchor)
    const size=site?.footprint?[0,1].map(i=>{
      const values=site.footprint.map(p=>p[i])
      return Math.max(...values)-Math.min(...values)
    }):pad?.size
    if(!size)continue
    known.set(id,center)
    features.push({id,kind:'building',size,center,yaw,asset:kit})
    if(site?.entrance)known.set(id+'-door0',project(offset([center[0],0,center[1]],yaw,site.entrance)))
  }
  for(const {id,corridor} of scene.patches??[])if(corridor)
    features.push({id,kind:'zone',points:corridor.points,radius:corridor.radius})
  for(const {id,at} of scene.marks??[]) {
    const center=locate(at)
    if(center)known.set(id,center)
  }
  for(const route of routes){
    const points=route.points.map(v=>typeof v==='string'?known.get(v):v)
    if(points.every(Boolean))features.push({id:route.id+'-route',kind:'route',points})
  }
  return chart
}

export function productionMap(root,base,land,player,bounds,geometry){
  const read=path=>existsSync(local(root,path))?json(local(root,path)).worlds[land.spec.id]:undefined
  const chart=blueprint(land,player,bounds)
  overlay(chart,read('world/production.json')??{},read('world/walks.json'),geometry)
  return publishChart(base,land,chart)
}
