// Inspect the same active scene, transforms, paints and foot origin the
// game receives. The asset gate is stricter than a placement preview.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {extensionName} from './game-data.mjs'
import {topology} from './topology.mjs'
import {decodeProp} from './prop.mjs'
import {contactGraph} from './crossings.mjs'
import {inspectSurfaces} from './macro-inspect.mjs'
import {studioPart} from './prop-studio.mjs'
import {compareProps,transitionSheet} from './prop-coverage.mjs'

const turn=([x,z],[a,b],[u,v])=>(a-x)*(v-z)-(u-x)*(b-z)
function support(geometry){
  // Use only referenced vertices touching the bearing plane, excluding
  // a roof, root dummy or isolated unused vertex in an accessor.
  const points=new Map()
  for(const {attributes:{POSITION:p},indices} of geometry)for(const i of indices){
    if(p[3*i+1]>.0001)continue
    const x=p[3*i],z=p[3*i+2]
    points.set(x+'/'+z,[x,z])
  }
  const ordered=[...points.values()].sort(([x,z],[u,v])=>x-u||z-v)
  function half(list){
    const line=[]
    for(const p of list){
      while(line.length>=2&&turn(line.at(-2),line.at(-1),p)<=0)line.pop()
      line.push(p)
    }
    return line.slice(0,-1)
  }
  const hull=half(ordered).concat(half(ordered.reverse()))
  let area=0,margin=Infinity
  for(const [i,a] of hull.entries()){
    const b=hull[(i+1)%hull.length],twice=turn([0,0],a,b)
    area+=twice*.5
    margin=Math.min(margin,twice/Math.hypot(a[0]-b[0],a[1]-b[1]))
  }
  assert(hull.length>=3&&area>1e-8,'Give the prop a level bearing face or three non-collinear feet')
  assert(margin>=-.0001,'The placement origin falls outside the support polygon')
  return {points:points.size,hull,area,margin}
}

const vector=a=>Array.isArray(a)&&a.length===3&&a.every(Number.isFinite)
function validate(plan,id){
  assert(plan&&typeof plan==='object'&&!Array.isArray(plan),'Expected a prop review object')
  for(const name of Object.keys(plan))
    assert(['label','front','inspect','lods','closed'].includes(name),'Unknown prop review setting '+name)
  const {label=id,inspect=[],lods=[],closed=false}=plan
  assert(typeof label==='string'&&label.trim()&&typeof closed==='boolean','Expected label text and a closed flag')
  assert(Array.isArray(inspect)&&inspect.length<=3,'Supply up to three inspection cameras')
  for(const c of inspect)assert(typeof c?.name==='string'&&c.name.trim()&&vector(c.point)&&
    (c.eye===undefined||vector(c.eye))&&Number.isFinite(c.width)&&c.width>0&&
    Object.keys(c).every(k=>['name','point','eye','width'].includes(k)),'Expected camera name, point, optional eye and positive width')
  assert(Array.isArray(lods),'Expected an array of additional levels')
  let previous=0
  const ids=new Set([id])
  for(const level of lods){
    assert(extensionName(level?.id)&&!ids.has(level.id)&&Number.isFinite(level.distance)&&
      level.distance>previous&&Object.keys(level).length===2,'Use unique GLB ids with increasing positive distances')
    previous=level.distance
    ids.add(level.id)
  }
  return {label,inspect,closed,levels:[{id,distance:0},...lods]}
}

function inspectMesh(id,model,closed){
  const {geometry,textured,triangles,meshBytes,pivot,size,warnings}=model
  const parts=geometry.map(p=>({...p,material:String(p.slot)}))
  const mesh=topology({name:id,parts})
  const {degenerate,shading,misoriented,boundary,nonManifold}=mesh
  assert(!degenerate&&!shading.opposing&&!misoriented,
    id+' has degenerate triangles, reversed normals or inconsistent winding '+JSON.stringify(mesh))
  if(closed)assert(!boundary&&!nonManifold,id+' has open or non-manifold edges')
  if(mesh.uvZero&&textured.size){
    const mapped=topology({name:id,parts:parts.filter(p=>textured.has(p.slot))})
    assert.equal(mapped.uvZero,0,id+' has collapsed texture coordinates')
  }
  const {assemblies,pieces,unrooted}=contactGraph(parts)
  const loose=unrooted.find(p=>p.low>.0001)
  assert(!loose,id+' has an unsupported part '+JSON.stringify(loose))
  const maps=[...model.maps.values()].map(({data,...info})=>info)
  return {sha256:model.hash,triangles,meshBytes,pivot,size,bytes:model.bytes.length,
    ...(model.lights.length?{lights:model.lights}:{}),
    gltf:{errors:0,warnings},mesh,bearing:{...support(geometry),pieces,assemblies},maps,materials:model.paints.size}
}

async function reviewSheet(model,options,file,panelSize){
  const textures={}
  for(const [id,m] of model.maps){
    const data=await sharp(m.data).toColourspace('srgb').ensureAlpha().raw().toBuffer()
    textures[id]={w:m.width,h:m.height,data}
  }
  const parts=model.geometry.map(part=>studioPart(part,model,textures))
  return inspectSurfaces({name:options.title,parts:()=>parts,tags:{inspect:options.inspect}},textures,file,panelSize,options)
}

export async function inspectProp(id,plan,read,dir,panelSize){
  const {label,inspect,closed,levels}=validate(plan,id)
  const stats=[],sheets=[],transitions=[]
  let previousGeometry
  for(const [i,level] of levels.entries()){
    const bytes=read('world/props/'+level.id+'.glb')
    const model=await decodeProp(bytes)
    const row=inspectMesh(level.id,model,closed)
    if(i){
      const previous=stats[i-1]
      assert(row.triangles<previous.triangles&&row.meshBytes<previous.meshBytes,
        level.id+' must decrease triangles and resident mesh bytes')
      assert(row.pivot.every((p,k)=>Math.abs(p-stats[0].pivot[k])<=.001),
        level.id+' moves the GLB placement origin by more than 1 mm')
      assert(row.size.every((s,k)=>Math.abs(s-stats[0].size[k])<=Math.max(.001,stats[0].size[k]*.05)),
        level.id+' changes the prop dimensions by more than 5%')
      const reference=stats[0].lights??[],lights=row.lights??[]
      assert(lights.length===reference.length&&lights.every((p,j)=>{
        const q=reference[j]
        return p.range===q.range&&p.intensity===q.intensity&&p.color.every((c,k)=>c===q.color[k])&&
          p.position.every((x,k)=>Math.abs(x-q.position[k])<=.001)
      }),level.id+' changes the prop lighting or moves a light by more than 1 mm')
      const comparison=compareProps(previousGeometry,model.geometry,level.distance)
      const file='transition-'+i+'.png'
      const shown=await transitionSheet(comparison,label,i,join(dir,file),panelSize)
      const {summary,views,reference:frame}=comparison
      transitions.push({level:i,summary,views,reference:frame,...shown?{file}:{}})
    }
    previousGeometry=model.geometry
    stats.push({...level,...row})
    const file=i?'level-'+i+'.png':'preview.png'
    const sheet=await reviewSheet(model,{title:label,front:plan.front,inspect,
      subtitle:'Game prop   /   LOD '+i+'   /   '+row.materials+' materials'},join(dir,file),panelSize)
    sheets.push({...sheet,file})
  }
  const continuity=transitions.map(t=>({level:t.level,...t.summary}))
  return {label,levels:stats,sheets,...transitions.length?{transitions,continuity}:{}}
}
