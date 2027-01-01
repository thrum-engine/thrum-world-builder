// The probe can work on a bare Grove survey or on the exact signed
// 1/10000 m heights and planted colliders shipped through the public SDK.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {Box3,Matrix4,Quaternion,Vector3} from 'three'
import {sample,survey,section} from '../survey.mjs'
import {firstConnectedStage,floodSurvey} from '../hydrology.mjs'
import {json,sha,verify} from '../files.mjs'
import {local} from '../project.mjs'
import {symbol,word} from '../sdk/syntax.mjs'

// Include transformed child meshes, exclude empty attachment nodes.
export function modelBounds(bytes){
  assert.equal(bytes.toString('ascii',0,4),'glTF')
  const gltf=JSON.parse(bytes.toString('utf8',20,20+bytes.readUInt32LE(12)))
  const bounds=new Box3()
  function walk(i,parent){
    const node=gltf.nodes[i]
    const m=node.matrix?new Matrix4().fromArray(node.matrix):new Matrix4().compose(
      new Vector3(...node.translation??[0,0,0]),new Quaternion(...node.rotation??[0,0,0,1]),
      new Vector3(...node.scale??[1,1,1]))
    m.premultiply(parent)
    if(node.mesh!==undefined)for(const p of gltf.meshes[node.mesh].primitives){
      const {min,max}=gltf.accessors[p.attributes.POSITION]
      bounds.union(new Box3(new Vector3(...min),new Vector3(...max)).applyMatrix4(m))
    }
    for(const child of node.children??[])walk(child,m)
  }
  for(const node of gltf.scenes[gltf.scene??0].nodes)walk(node,new Matrix4())
  assert(!bounds.isEmpty(),'No GLB geometry')
  return [bounds.min.toArray(),bounds.max.toArray()]
}

export function box(id,x,z,w,d,yaw=0){
  return {id,x,z,w:w*.5,d:d*.5,c:Math.cos(yaw),s:Math.sin(yaw)}
}
export function atPose(id,x,z,c,s,[[x0,,z0],[x1,,z1]]){
  const dx=(x0+x1)/2,dz=(z0+z1)/2
  return {id,x:x+dx*c+dz*s,z:z+dz*c-dx*s,w:(x1-x0)/2,d:(z1-z0)/2,c,s}
}

// Separating axes for rectangular envelopes. For two offset corners
// the larger axis gap is a conservative lower bound on true clearance.
export function clearance(a,b){
  const x=b.x-a.x,z=b.z-a.z,u=Math.abs(a.c*x-a.s*z)-a.w,v=Math.abs(a.s*x+a.c*z)-a.d
  if(b.radius!==undefined)return Math.hypot(Math.max(u,0),Math.max(v,0))+Math.min(Math.max(u,v),0)-b.radius
  const c=Math.abs(a.c*b.c+a.s*b.s),s=Math.abs(a.s*b.c-a.c*b.s)
  return Math.max(u-c*b.w-s*b.d,v-s*b.w-c*b.d,
    Math.abs(b.c*x-b.s*z)-b.w-c*a.w-s*a.d,Math.abs(b.s*x+b.c*z)-b.d-s*a.w-c*a.d)
}

function obstacles(items){
  // Insert the complete obstacle into every bin touched by a 4 m
  // vehicle radius plus a 4 m reporting margin. Query in one lookup.
  const cells=new Map(),index=x=>Math.floor(x/8)
  for(const item of items){
    const span=(item.radius??Math.hypot(item.w,item.d))+8
    for(let i=index(item.x-span);i<=index(item.x+span);i++)for(let j=index(item.z-span);j<=index(item.z+span);j++){
      const key=i+':'+j
      if(!cells.has(key))cells.set(key,[])
      cells.get(key).push(item)
    }
  }
  return shape=>{
    let gap=4,hit
    const near=Math.hypot(shape.w,shape.d)>4?items:cells.get(index(shape.x)+':'+index(shape.z))??[]
    for(const prop of near){
      const d=clearance(shape,prop)
      if(d<gap){gap=d;hit=prop.id}
    }
    return {gap,hit}
  }
}

function deckShapes({id,points,width,levels},landing){
  return points.slice(1).map(([a,b],i)=>{
    const [u,v]=points[i]
    const segment=box(id,(u+a)/2,(v+b)/2,width,Math.hypot(a-u,b-v),Math.atan2(a-u,b-v))
    if(i===points.length-2)segment.landing=landing??[a,levels.at(-1),b]
    return segment
  })
}

export function surface({world,spec,source,height,solids,water,heights='survey',decks=[],tide='mean',fine}){
  const data=survey(world,source),{width,length,origin:[ax,az]}=world.grid
  const bounds=[ax,az,ax+width,az+length]
  height??=(x,z)=>sample(data,world,x,z)
  const controls=spec.hydrology
  assert(['low','mean','high','surge'].includes(tide),'Use low, mean, high or surge')
  assert(controls||tide==='mean','Flood stages need a hydrology survey')
  const channel=z=>(world.river.datum??0)-z*world.river.fall
  const stage=controls?z=>controls[tide]+(controls.kind==='river'?channel(z):0):z=>water??channel(z)
  const wet=!!controls||water!==undefined||world.river.enabled!==false
  const levels=fine?.data??data,definition=fine?.world??world
  const depth=wet?(x,z)=>{
    const level=stage(z),y=height(x,z)
    if(level>y&&controls&&firstConnectedStage(levels,definition,x,z,y)>level+1e-6)return 0
    return level-y
  }:()=>-Infinity
  if(controls||water!==undefined)data.rows=data.rows.map((row,j)=>({...row,stage:stage(az+j)}))
  const inside=(x,z,pad=0)=>x>=ax+pad&&z>=az+pad&&x<=ax+width-pad&&z<=az+length-pad
  solids??=[...(spec.settlementReport?.lots??[]).map(l=>box(l.id,...l.center,...l.size,-l.yaw*Math.PI/180)),
    ...decks.flatMap(d=>deckShapes(d))]
  return {id:spec.id,name:world.name,world,heights,data,bounds,height,stage,depth,inside,wet,tide:controls?tide:null,
    gap:obstacles(solids),solids,settlement:spec.settlementReport}
}

function plantShapes(delivery,load){
  const solids=[],{x,z}=delivery.terrain.grid
  for(const group of delivery.groups)if(group.radius>0){
    let count=0,index=0
    while(count<group.count){
      const data=load('assets/world/'+delivery.id+'/'+group.asset+'-p'+(index++)+'.data.bin')
      assert.equal(data.toString('utf8',0,4),'TPL1')
      assert(data.length>=26)
      for(let pos=4;pos<data.length;){
        const n=data[pos+20]
        assert(n>0&&n<=192&&pos+21+n<=data.length,'Invalid SDK placement')
        const id=data.toString('utf8',pos+21,pos+21+n)
        const f=k=>data.readInt32LE(pos+k*4)/10000
        solids.push({id,x:f(0)+x,z:f(2)+z,radius:group.radius*f(4)})
        pos+=21+n
        count++
      }
    }
    assert.equal(count,group.count,'Plant count changed')
  }
  return solids
}

// The compiler can measure its freshly emitted models and terrain through
// the same functions as the probe that reads a signed SDK delivery.
export function fixedShapes({items,decks},inventory,member,design={}){
  const solids=[],stock=new Map(),bounds=new Map()
  for(const row of inventory)for(const file of Object.keys(row.files))if(file.endsWith('.glb')){
    const key='crate::art::world::stock::'+symbol(row.id)+'::'+word(file.slice(0,-4)).toUpperCase()
    stock.set(key,()=>member(row.id,file))
  }
  for(const item of items)if(item.solid){
    const {id:name,model,at:[x,,z]}=item
    const deck=decks.find(d=>d.id===name)
    if(deck){
      const recipe=deck.levels&&deck.points?deck:design.decks?.find(r=>r.id===name)
      assert(recipe,'Missing deck definition '+name)
      solids.push(...deckShapes(recipe,deck.end))
    }else{
      assert(stock.has(model),'Missing solid model '+model)
      if(!bounds.has(model))bounds.set(model,modelBounds(stock.get(model)()))
      const yaw=item.yaw*Math.PI/180
      solids.push(atPose(name,x,z,Math.cos(yaw),Math.sin(yaw),bounds.get(model)))
    }
  }
  return solids
}

export function deliveredSurvey({world,spec},grid,bytes,hydrology,height){
  const n=grid.width
  assert.equal(bytes.length,n*n*4,'SDK height grid')
  const detail={nx:n,nz:n,h:Float64Array.from({length:n*n},(_,i)=>bytes.readInt32LE(4*i)/10000)}
  const cfg={grid:{step:grid.cell,origin:[grid.x-grid.side/2,grid.z-grid.side/2]}}
  height??=(x,z)=>sample(detail,cfg,x,z)
  const {width,length,origin:[x,z]}=world.grid
  const h=Float32Array.from({length:(width+1)*(length+1)},(_,i)=>height(x+i%(width+1),z+Math.floor(i/(width+1))))
  let fine
  if(spec.hydrology){
    // Re-evaluate connections on the delivered half-metre triangles.
    // Detailed relief can close a channel the coarse survey left open.
    const definition={...world,...cfg}
    const rows=Array.from({length:n},(_,j)=>section(world,cfg.grid.origin[1]+j*grid.cell))
    const data={nx:n,nz:n,h:Float32Array.from(detail.h),rows,hydrologyReport:hydrology}
    data.fields=floodSurvey(definition,data,spec.hydrology)
    fine={world:definition,data}
  }
  return {world,spec,source:{h},height,fine}
}

export function sdkSite(root,id,{files,report},design,outputs){
  const delivery=report.worlds.find(w=>w.id===id)
  assert(delivery,'Run grove sdk for '+id)
  const site=local(root,'build/grove/products/'+delivery.source.site)
  assert.equal(verify(site).key,delivery.source.site)
  const {world,spec}=json(local(site,'inputs.json'))
  assert.equal(spec.id,id)
  const load=path=>{
    const bytes=outputs?.get(path)??readFileSync(local(root,path))
    assert.equal(sha(bytes),files[path],'Changed SDK payload '+path)
    return bytes
  }
  const grid=delivery.terrain.grid,file='assets/world/'+id+'/heights.data.bin'
  const terrain=deliveredSurvey({world,spec},grid,load(file),delivery.hydrology)
  const member=(id,file)=>load('assets/world/stock/'+id+'/'+file)
  const solids=plantShapes(delivery,load).concat(fixedShapes(delivery.staging,report.stock,member,design))
  for(const {shape} of delivery.staging.machines??[])solids.push(shape)
  const sea=design.water?.find(w=>w.kind==='sea')
  return {...terrain,water:sea?.height,moorings:delivery.staging.moorings,solids,heights:{sha256:files[file],cell:grid.cell,site:delivery.source.site}}
}
