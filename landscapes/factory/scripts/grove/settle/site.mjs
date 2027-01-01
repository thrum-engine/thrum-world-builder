// Support geometry and broad-phase collision come from the same signed
// delivery as the player. Keep authored support planes usable without a game.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {sha,json} from '../files.mjs'
import {existsSync} from 'node:fs'
import {studies} from '../sdk/concepts.mjs'
import {resolveKit} from '../kit-library.mjs'
import {atPose,box,clearance,modelBounds,sdkSite,surface} from '../machines/site.mjs'
import {decodeProp} from '../prop.mjs'
import {local} from '../project.mjs'
import {treadAt} from '../sdk/adaptation.mjs'
import {previous} from '../sdk/managed.mjs'
import {offset,symbol,word} from '../sdk/syntax.mjs'
import {faces,triangle} from './contact.mjs'
import {measuredStage,visible} from './stage.mjs'

export function corners({x,z,c,s,w,d}){
  return [[-w,-d],[w,-d],[w,d],[-w,d]].map(([u,v])=>[x+c*u+s*v,z-s*u+c*v])
}

export function lineShapes(lanes){
  const shapes=[]
  lanes.forEach(({points,width_m},i)=>{
    const id='lane-'+i
    for(const [j,[x,z]] of points.entries()){
      shapes.push({id,x,z,radius:width_m/2})
      if(!j)continue
      const [a,b]=points[j-1],len=Math.hypot(x-a,z-b)
      assert(len>.001,id+' has coincident stations')
      shapes.push(box(id,(x+a)/2,(z+b)/2,width_m,len,Math.atan2(x-a,z-b)))
    }
  })
  return shapes
}

// The art pass precedes character spawn. Protect the same standing
// space and work routes in the first solve and in later receipt replays.
export function workAreas(actors=[],stage) {
  const shapes=[]
  for(const person of actors) {
    if(!['stand','round'].includes(person.activity))continue
    let posts=person.posts
    if(!posts&&stage){
      const stops=[person.at,...person.via??[]]
      if(stops.some(p=>p.anchor&&!stage.anchors.has(p.anchor)))continue
      posts=stops.map(at=>stage.locate({at,id:person.id}).at)
    }
    if(!posts?.length)continue
    for(const [index,[x,,z]] of posts.entries()){
      const [a,,b]=posts[(index+1)%posts.length]
      const distance=Math.hypot(a-x,b-z)
      shapes.push(box('worker-'+person.id,(x+a)/2,(b+z)/2,.84,distance+.84,Math.atan2(a-x,b-z)))
    }
  }
  return shapes
}

export function stock(root,pins,inventory,game,concepts={}){
  const kits=new Map(),assets=new Map()
  const file=game&&local(resolve(game),'world/production.json')
  const privateKits=file&&existsSync(file)?studies(resolve(game),json(file)):new Map()
  return async ({kit,member})=>{
    const key=kit+'/'+member
    if(!assets.has(key)){
      if(!kits.has(kit))kits.set(kit,inventory?inventory.kit(kit):privateKits.get(kit)??resolveKit(resolve(root),kit,{kind:'family'}))
      const {assetDir,manifest:m,file}=kits.get(kit)
      assert(m.schema===2&&m.kind==='family',key+' needs a v2 family kit')
      const record=m.semantics?.members?.[member]
      assert(record&&record.pivot==='ground'&&record.model?.endsWith('.glb')&&Object.hasOwn(m.files,record.model),
        key+' needs a static GLB member with a ground pivot')
      const bytes=inventory?file(record.model):readFileSync(local(assetDir,record.model))
      assert.equal(sha(bytes),m.files[record.model],'Changed member '+key)
      const model=await decodeProp(bytes)
      const bounds=modelBounds(bytes)
      const {biome,kind,fingerprint}=m
      if(m.scope==='private')concepts[kit]=kits.get(kit).pin
      else pins[kit]={biome,kind,fingerprint}
      assets.set(key,{model,bounds,centre:record.centre_m,footprint:record.footprint_m,
        file:record.model,fingerprint})
    }
    return assets.get(key)
  }
}

export function poseBox(id,{bounds},[x,,z],yaw){
  const a=yaw*Math.PI/180
  return atPose(id,x,z,Math.cos(a),Math.sin(a),bounds)
}

function planeSupport({at,size_m:[w,d],yaw=0}){
  const a=yaw*Math.PI/180
  const frame=box('',at[0],at[2],w,d,a)
  const corners=[[-w,-d],[w,-d],[w,d],[-w,d]].map(([x,z])=>offset(at,yaw,[x/2,0,z/2]))
  const [p,q,r,s]=corners
  const bed=[triangle(p,q,r),triangle(r,s,p)]
  const has=([x,z])=>Math.abs((x-frame.x)*frame.c-(z-frame.z)*frame.s)<=w/2+1e-6&&
    Math.abs((x-frame.x)*frame.s+(z-frame.z)*frame.c)<=d/2+1e-6
  return {frame,has,bed:()=>bed}
}

function groundSupport({height},grid){
  const {bounds:[west,north,east,south]}=grid,h=grid.width-1
  const cell=Math.round(grid.cell*1e4)/1e4
  // The terrain square centres a rectangular site on its shorter axis.
  const x0=grid.x-h*cell/2,z0=grid.z-h*cell/2
  const has=([x,z])=>x>=west&&x<=east&&z>=north&&z<=south
  const point=(i,j)=>{
    const x=x0+i*cell,z=z0+j*cell
    return [x,height(x,z),z]
  }
  function bed(frame){
    const pts=corners(frame)
    const edges=(index,origin)=>{
      const values=pts.map(p=>(p[index]-origin)/cell)
      return [Math.max(0,Math.floor(Math.min(...values))),Math.min(h,Math.ceil(Math.max(...values)))]
    }
    const [left,right]=edges(0,x0),[top,bottom]=edges(1,z0),rows=[]
    for(let i=left;i<right;i++)for(let j=top;j<bottom;j++){
      // Same diagonal as Grove's terrain sample and the SDK mesh.
      const a=point(i,j),b=point(i+1,j+1)
      rows.push(triangle(a,point(i+1,j),b),triangle(b,point(i,j+1),a))
    }
    return rows
  }
  return {has,bed}
}

export async function supports(rows,{game,world,stage:live}){
  let release,source,delivery
  const surfaces=new Map()
  if(live){
    source=measuredStage(live)
    delivery=source.delivery
    world=delivery.id
  }else if(game||world){
    assert(game&&world,'Supply both game and world')
    game=resolve(game)
    release=previous(game)
    delivery=release.report?.worlds.find(w=>w.id===world)
    assert(delivery,'Run the SDK compiler to measure this world first')
    // Reserve visible kit attachments as well as solid bodies. Use a copy
    // for the broad phase so lights, lines and signs can never be clipped by
    // a new load even if their actual gameplay collision is disabled.
    const items=visible(delivery.staging.items)
    const candidate={...delivery,staging:{...delivery.staging,items}}
    source=sdkSite(game,world,{files:release.files,report:{...release.report,worlds:[candidate]}},{})
  }
  for(const row of rows){
    const {id,plane,ground,deck}=row
    if(plane)surfaces.set(id,{id,...planeSupport(plane)})
    else if(ground){
      assert(delivery,'Ground requires a measured SDK site')
      surfaces.set(id,{id,...groundSupport(source,delivery.terrain.grid)})
    }else{
      const survey=delivery?.staging.decks.find(d=>d.id===deck)
      const anchor=delivery?.staging.items.find(d=>d.id===deck)
      assert(survey&&anchor,'Missing SDK deck '+deck)
      const path='assets/world/'+world+'/deck-'+deck+'.glb'
      const bytes=live?source.emitted('deck-'+deck+'.glb'):readFileSync(local(game,path))
      assert(Buffer.isBuffer(bytes),'Missing emitted deck '+deck)
      if(!live)assert.equal(sha(bytes),release.files[path],'Changed SDK deck '+deck)
      const model=await decodeProp(bytes)
      const {at,yaw}=anchor
      const bed=faces(model,at,yaw)
      surfaces.set(id,{id,deck,survey,at,yaw,model,bed:()=>bed,has:([x,z])=>!!treadAt(survey,[x,0,z])})
    }
  }
  const water=source?.waterLevels??(source?.fine?['mean','high','surge'].map(tide=>{
    const {depth,stage}=surface({...source,tide})
    return {tide,level:(x,z)=>depth(x,z)>0?stage(z):-Infinity}
  }):[])
  function flooding(frame,baseY){
    if(!water.length)return
    // Sample all corners and the centre. Reuse the same connected-water
    // threshold as the vehicle probe, even on the dry side of a levee.
    const points=[...corners(frame),[frame.x,frame.z]]
    return Object.fromEntries(water.map(({tide,level})=>[tide,
      Math.max(0,...points.map(([x,z])=>level(x,z)-baseY))]))
  }
  function separation(bodies,ids){
    if(!ids?.length||!bodies.length)return
    return Object.fromEntries(ids.map(id=>{
      const anchor=delivery?.staging.anchors[id]
      assert(anchor,'No measured SDK anchor '+id)
      const parts=source.solids.filter(shape=>shape.id===id)
      if(!parts.length)parts.push({id,x:anchor.at[0],z:anchor.at[2],radius:0})
      let nearest,gap=Infinity
      for(const b of bodies)for(const p of parts){
        const distance=clearance(b.frame,p)
        if(distance<gap){nearest=b.id;gap=distance}
      }
      return [id,{nearest,gap_m:Math.floor(gap*1e5)/1e5,geometry:parts[0].radius===0?'anchor':'envelope'}]
    }))
  }
  function installed({kit,id},model){
    if(!delivery||!Object.hasOwn(delivery.staging.anchors,id))return
    assert(!live,'Duplicate stage anchor '+id)
    const old=delivery.staging.items.find(i=>i.id===id)
    const pin=release.report.stock.find(record=>record.id===kit)
    const key='crate::art::world::stock::'+symbol(kit)+'::'+word(model.file.slice(0,-4)).toUpperCase()
    assert(old?.model===key&&old.solid==='mesh'&&pin?.fingerprint===model.fingerprint&&
      pin.files[model.file]===model.model.hash,'Keep the existing SDK object at '+id+'. Choose a new id.')
    return old
  }
  return {surfaces,flooding,separation,installed,solids:source?[...source.solids,...(source.reserved??[]),
    ...workAreas(live?.cast??delivery.staging.actors,live?.stage)]:[],
    site:delivery?{world,source:delivery.source.site,heights:source.heights.sha256,
      decks:Object.fromEntries([...surfaces.values()].filter(s=>s.deck).map(s=>[s.deck,s.model.hash]))}:undefined}
}
