// Verify that an opaque housing has not trapped its own lights. Keep the
// luminous glass in both shots. Measure the path and foot of the post.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {existsSync,readFileSync} from 'node:fs'
import sharp from 'sharp'
import {json,fileHash} from '../files.mjs'

export async function lamplight(id,lit,control,retain){
  const load=(run,key)=>json(join(run.out,key+'.json'))
  const {lights,lightSetting,...scene}=load(lit,'scene')
  const {lightSetting:off,...unlit}=load(control,'scene')
  assert.equal(lightSetting,'dusk')
  assert.equal(off,'control')
  assert.equal(lights.length,6)
  assert.deepEqual(scene,unlit,'The only physical change must be the fitted lights')
  const a=load(lit,'thrum'),b=load(control,'thrum')
  assert.equal(a.dropped+b.dropped,0)
  assert.deepEqual(a.extent,b.extent)
  const pose=({file,name,eye,at,fov,frame,simulationUs})=>({file,name,eye,at,fov,frame,simulationUs})
  assert.deepEqual(a.shots.map(pose),b.shots.map(pose))
  assert(control.summary.images.every(q=>!q.clipped))
  const pixels=async(run,i)=>{
    const {file,hash}=run.summary.images[i]
    assert.equal(file,a.shots[i].file)
    const image=join(run.out,file)
    assert.equal(fileHash(image),hash)
    const [width,height]=a.extent
    const top=Math.floor(height*2/3)
    return sharp(image).removeAlpha().extract({left:0,top,width,height:height-top}).raw().toBuffer()
  }
  const images=[]
  for(const name of ['Lens','Boot','Parting','Lane','Twilight']){
    const i=a.shots.findIndex(q=>q.name===name)
    assert(i>=0,'Missing lamp camera '+name)
    const {file,simulationUs}=a.shots[i]
    const baseline=retain(join(control.out,file),id+'-control-'+file)
    const row={name,file:id+'-'+file,baseline,simulationUs}
    if(name==='Boot'||name==='Lane'){
      const [x,y]=await Promise.all([pixels(lit,i),pixels(control,i)])
      assert.equal(x.length,y.length)
      const samples=x.length/3
      let warm=0
      for(let j=0;j<x.length;j+=3){
        const red=x[j]-y[j],blue=x[j+2]-y[j+2]
        if(red>=15&&red-blue>=15)warm++
      }
      assert(warm>samples*.01,name+' needs visible warm light on the lower third of the frame')
      Object.assign(row,{samples,warm})
    }
    images.push(row)
  }
  return {extent:a.extent,poses:a.shots.length,images,
    receipt:retain(join(control.out,'receipt.json'),id+'-control-receipt.json')}
}

// A retained shelter study can be inspected without re-running its old host.
export async function checkShelter(dir,scene,site,{base,crossing,lines,walls,lamps,stock}){
  const {foundationDistance}=await import('../foundation.mjs')
  const {distanceTo}=await import('../../world/habitat.mjs')
  const {stats:{scatter,embeds},textures}=json(join(dir,'projection.json'))
  const {bounds,posts=[],panels=[],abutments=[],decks=[]}=json(join(dir,'walk.json'))
  if(crossing)assert.equal(decks.reduce((n,r)=>n+r.count,0),35)
  assert.equal(embeds.placements,scene.placements)
  if(lines)assert.equal(posts.length,scene.posts)
  if(walls)assert.equal(panels.length,scene.panels)
  const root=join(base,'scatter',scatter.version)
  let scanned=0
  for(const page of json(join(root,'product.json')).layer.pages){
    const raw=readFileSync(join(root,page.hash+'.bin'))
    for(let i=0;i<raw.length;i+=28){
      const x=raw.readFloatLE(i),z=raw.readFloatLE(i+8),r=raw.readFloatLE(i+12)
      assert(foundationDistance(site,x,z)>r-.0001,'Fine cover inside the shelter or apron')
      for(const post of posts)assert(Math.hypot(x-post.x,z-post.z)>r+post.radius-.0001,'Fine cover inside '+post.id)
      for(const panel of panels)assert(distanceTo(panel,x,z)>r-.0001,'Fine cover inside '+panel.id)
      for(const edge of abutments)assert(distanceTo(edge,x,z)>r-.0001,'Fine cover inside '+edge.id)
      scanned++
    }
  }
  assert(scanned>0&&scanned===scatter.total)
  const {navigatorFor}=await import('../ramble.mjs')
  const {draws,shots,lights=[]}=json(join(dir,'probe.json'))
  assert.equal(lights.length,lamps?6:0)
  if(lamps){
    assert.equal(embeds.lights,6)
    assert.equal(draws.filter(d=>d.emissive&&d.energy>1).length,3)
    assert(lights.every(l=>l.candela[0]>l.candela[1]&&l.candela[1]>l.candela[2]&&l.radius>0))
  }
  const fitted=draws.filter(d=>d.ownMaterial)
  assert.equal(fitted.length,embeds.draws,'Every prop primitive must use its imported material')
  const finishes=fitted.filter(d=>d.orm)
  const surfaces=new Set(finishes.map(d=>d.orm))
  assert.equal(surfaces.size,lamps||stock?3:2,'Share a single surface map for each of timber, stone and copper')
  for(const name of surfaces)assert(existsSync(join(dir,'source',name+'.linear.map.png')))
  assert(finishes.some(d=>d.normal&&d.rough===1))
  const first=shots.find(s=>s.name==='Rise')
  const navigate=navigatorFor(join(base,'products'),scene.id,bounds)
  const {points,metres,gap}=navigate(first,scene.visit)
  const [x,z]=points.at(-1)
  assert(Math.hypot(x-site.center[0],z-site.center[1])<.6)
  const approach={scanned,metres,gap,astc:textures.payload,textureBytes:textures.total,
    modelDraws:fitted.length,surfaceDraws:finishes.length,surfaces:surfaces.size}
  if(scene.gate){
    const [u,v]=scene.gate
    approach.gate=Math.min(...points.map(([x,z])=>Math.hypot(x-u,z-v)))
    assert(approach.gate<.65,'The walker missed the opening')
  }
  return approach
}
