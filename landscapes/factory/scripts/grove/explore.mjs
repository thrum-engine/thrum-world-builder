import {trailEdge} from './layout.mjs'
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {existsSync,readFileSync} from 'node:fs'
import {coverageGrid,distanceOffTrail,propose,worstTurn} from './coverage.mjs'
import {navigatorFor} from './ramble.mjs'
import {retainedScene} from './lens.mjs'
import {readRecording} from './stream-audit.mjs'
import {section} from './survey.mjs'
import {floorAt} from './reach.mjs'
import {fileHash,json,publish,save,stamp,tools} from './files.mjs'
import {drawCoverage} from './coverage-draw.mjs'

const horizontal=([x,,z])=>[x,z]
const angle=([x,z],[a,b])=>Math.atan2(a-x,z-b)*180/Math.PI

function prepare(base,dir){
  const receipt=json(join(dir,'receipt.json'))
  const {summary:reach,delivery}=receipt
  assert(receipt.mode==='reach'&&receipt.engine==='Thrum','Give the result of native <world> reach')
  const id=delivery.id
  const {exhibit,scene:camera}=retainedScene(base,dir,receipt,id)
  assert.deepEqual(delivery,json(join(base,'products',id+'.json')),'Refresh reach for the current delivery')
  assert.equal(receipt.hash,fileHash(join(dir,'reach.json')))
  assert.equal(reach.maskHash,fileHash(join(dir,'reach.u8')))
  const nav=json(join(exhibit,'walk.json')),file=join(exhibit,'floor.f32')
  assert.equal(fileHash(file),nav.sha256)
  assert.deepEqual(nav.bounds.map(Math.fround),reach.bounds)
  const {world}=json(join(base,'products',delivery.site,'scene.json'))
  const bytes=readFileSync(file),mesh=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4)
  const ground=(x,z)=>floorAt(nav,mesh,x,z)
  const wet=nav.water?(x,z)=>ground(x,z)<nav.water[0]-z*nav.water[1]:null
  const margin=world.trail.enabled===false&&!world.paths?.length?null:(x,z)=>trailEdge(world,section(world,z),x,z)
  const grid=coverageGrid(reach,readFileSync(join(dir,'reach.u8')),margin,wet)
  const shot=camera.shots[0]
  assert.deepEqual(horizontal(shot.eye).map(Math.fround),reach.origin)
  return {grid,id,shot,delivery,ground,nav,receipt}
}

function observations(base,source,files){
  const {grid,id,delivery,nav}=source
  const covered=new Uint8Array(grid.mask.length),runs=[],tracks=[]
  const seen=new Set()
  for(const dir of files){
    const receipt=json(join(dir,'receipt.json'))
    assert(receipt.package?receipt.mode==='measure':['film','measure','pace','window'].includes(receipt.mode),
      'Supply a player recording. A planned path or still camera cannot establish coverage.')
    const {exhibit,build}=retainedScene(base,dir,receipt,id)
    assert.deepEqual(build,delivery,'Use walks of the same delivered world')
    assert.deepEqual(json(join(exhibit,'walk.json')),nav,'Controller settings or walkable ground changed')
    const {renderer,digest,samples,feedback,world}=readRecording(dir)
    assert.equal(world,id)
    if(seen.has(digest))continue
    seen.add(digest)
    assert(samples.length>1&&samples.every(v=>v.grounded),'Use a recorded walk with ground support')
    const points=samples.map(v=>horizontal(v.eye??v.cover.eye))
    const stats=distanceOffTrail(points,grid.margin)
    assert(stats.sampledM>.25&&stats.sampledM<=feedback.travelM*1.01+.1,'Insufficient or inconsistent player movement')
    const before=grid.area(covered).cells
    grid.visit(covered,points)
    tracks.push(points)
    runs.push({renderer,digest,...stats,travelM:feedback.travelM,newCells:grid.area(covered).cells-before})
  }
  return {covered,tracks,runs}
}

// These are preview cameras at planned waypoints. Only a run in the
// controller counts towards the next survey's observed area.
function preview(source,points){
  const {ground,id,nav,shot}=source,pose=[]
  const n=Math.min(14,Math.max(3,Math.floor(points.length/6)))
  for(let i=0;i<n;i++){
    const j=Math.round(i*(points.length-1)/(n-1))
    const [x,z]=points[j],y=ground(x,z)+nav.player.eyeHeight
    const a=points[Math.max(0,j-2)],b=points[Math.min(points.length-1,j+6)]
    const t=angle(a,b)*Math.PI/180
    const at=[x+Math.sin(t)*3,y-.47,z-Math.cos(t)*3]
    pose.push({eye:[x,y,z],at})
  }
  return {world:id,renderer:'Grove / proposed walk',fov:shot.fov,fps:1,pose}
}

export async function explore(root,base,dir,recordings,flags={}){
  const seconds=flags.duration??40
  assert(Number.isSafeInteger(seconds)&&seconds>=12&&seconds<=120,'Choose 12–120 seconds for the walk')
  const source=prepare(base,dir)
  const {grid,id,shot,delivery,nav,receipt}=source
  const {covered,tracks,runs}=observations(base,source,recordings)
  const file=flags.settings?resolve(flags.settings):join(root,'world',id+'.thrum.json')
  const settings=flags.settings||existsSync(file)?json(file):{}
  assert((settings.opening?.name??settings.opening?.shore??shot.name)===shot.name,'Use the same opening as the reach study')
  const key=stamp([delivery,receipt.manifest,receipt.summary.maskHash,nav.sha256,runs,settings,seconds,
    ...['explore','coverage','coverage-draw','survey','ramble','visit','scout','sight','stream-audit'].map(name=>fileHash(join(tools,name+'.mjs')))])
  const path=join(base,'checks',id,'walk-'+key)
  const result=await publish(path,async out=>{
    let plan
    const route=(...args)=>(plan??=navigatorFor(join(base,'products'),id,grid.reach.bounds))(...args)
    const budget=(seconds-4.5)*nav.player.walkMps
    const {path:walk,stops,hit}=propose(grid,covered,shot.eye,budget,route)
    const observed=grid.area(covered),files={}
    const write=(name,data)=>{save(join(out,name),data);files[name]=fileHash(join(out,name))}
    let estimate=null
    if(stops.length){
      const yaw=angle(walk.points[0],walk.points[Math.min(walk.points.length-1,5)])
      write('settings.json',{...settings,opening:{...settings.opening,...(settings.opening?.shore?{}:{name:shot.name}),yaw,pitch:-7},
        visit:stops,looks:[]})
      const cameras=preview(source,walk.points)
      write('preview.json',cameras)
      write('views.json',{world:id,motion:'preview.json',frames:cameras.pose.map((_,k)=>k)})
      estimate={...distanceOffTrail(walk.points,grid.margin),sharpestDegrees:worstTurn(walk.points,0),bendDegrees:worstTurn(walk.points),stops,seconds,combined:grid.area(hit)}
      write('path.json',walk.points)
    }
    await drawCoverage(join(out,'coverage.png'),String(settings.title||id).slice(0,22),grid,tracks,covered,stops.length?walk.points:[],hit)
    files['coverage.png']=fileHash(join(out,'coverage.png'))
    return {world:id,delivery,mask:receipt.summary.maskHash,method:'Reachable cell centres within 3 m horizontally of a submitted player sample. No line-of-sight test.',
      reachableM2:grid.reach.reachableM2,observed,runs,estimate,files}
  })
  return {path,world:id,runs:result.runs.length,observed:result.observed,estimate:result.estimate,
    settings:result.estimate?join(path,'settings.json'):null}
}
