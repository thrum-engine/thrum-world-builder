// Resolve a small room assembly for Craft's offline collision and camera
// inspection. SDK coordinates stay relative to the selected building.
import assert from 'node:assert/strict'
import {resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {json} from './files.mjs'
import {resolveKit} from './kit-library.mjs'
import {local} from './project.mjs'
import {offset} from './sdk/syntax.mjs'
import {validateProduction} from './sdk/validate.mjs'

export function resolveRoom(root,production,{world,building,fixtures}){
  validateProduction(production)
  const design=production.worlds[world]
  assert(design,'No world '+world)
  const pins={},inventory=new Map()
  function load(id,kind){
    if(!inventory.has(id)){
      const kit=resolveKit(root,id,production.pins?.[id])
      const m=kit.manifest
      assert.equal(m.schema,2,'Use version 2 kits')
      inventory.set(id,kit)
      pins[id]=m.fingerprint
    }
    const {manifest:m,assetDir}=inventory.get(id)
    assert.equal(m.kind,kind,'Invalid room kit '+id)
    function file(name){
      assert(Object.hasOwn(m.files,name),'No '+name+' in '+id)
      return local(assetDir,name)
    }
    return {m,file}
  }
  const {m,file}=load(building.kit,'building')
  const model=building.model??m.entry
  assert(m.semantics.access?.[model]?.passed,'Select an inspected enterable model')
  const place=design.buildings?.places?.find(p=>p.id===building.id)
  if(place){
    const actual=place.model??(place.foundation==='piles'?m.semantics.elevated:m.entry)
    assert(place.kit===building.kit&&place.enter!==false&&actual===model,'Review the same building as the production plan')
  }
  const spec=json(file('scene.json'))
  const doors=spec.doors.map(d=>({...d,path:file(d.model)}))
  const props=[],anchors=new Map([[building.id,{at:[0,0,0],yaw:0}]])
  function add(p){
    const parent=anchors.get(p.at.anchor)
    assert(!p.at.ground&&!p.row,'An indoor piece needs an individual local offset')
    assert(!anchors.has(p.id),'Duplicate room anchor '+p.id)
    const {m,file}=load(p.kit,'family')
    const part=m.semantics.members?.[p.member]
    assert(part?.bearings_m?.length,'Record mounting points for '+p.member)
    const at=offset(parent.at,parent.yaw,p.at.offset??[0,0,0])
    at[1]+=p.lift??0
    const yaw=parent.yaw+(p.yaw??0)
    props.push({id:p.id,path:file(part.model),at,yaw,pivot:part.pivot,
      bearings:part.bearings_m,light:part.point_light})
    anchors.set(p.id,{at,yaw})
    for(const [name,point] of Object.entries(part.sockets??{})){
      const socket=p.id+'-'+name,child=p.attach?.[name]
      assert(!anchors.has(socket),'Duplicate room socket '+socket)
      anchors.set(socket,{at:offset(at,yaw,point),yaw})
      if(child)add({...child,id:socket+'-child',kit:child.kit??p.kit,at:{anchor:socket}})
    }
    for(const name of Object.keys(p.attach??{}))assert(part.sockets?.[name],'Invalid room socket '+name)
  }
  if(fixtures)assert(Array.isArray(fixtures)&&new Set(fixtures).size===fixtures.length,'List unique room fixture ids')
  for(const p of design.props??[])if(anchors.has(p.at.anchor)&&(!fixtures||fixtures.includes(p.id)))add(p)
  for(const id of fixtures??[])assert(props.some(p=>p.id===id),'Missing mounted fixture '+id)
  assert(props.length,'No mounted props at '+building.id)
  return {model:file(model),pins,doors,props,lights:spec.point_lights}
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [library,production,brief]=process.argv.slice(2)
  console.log(JSON.stringify(resolveRoom(resolve(library),json(production),json(brief))))
}
