// Pick a solid or instanced surface from a captured frame in a different chat.
// Geometry comes from the immutable take. New growth can use the same
// inspection poses without silently changing the thing we originally hit.
import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import {existsSync,mkdirSync,readFileSync,readdirSync} from 'node:fs'
import {Ray,Vector3 as V,Matrix4,Triangle} from 'three'
import {radial,referenceFocal,tierIndex,projected,coverage,dither} from './foliage-detail.mjs'
import sharp from 'sharp'
import {json,save,stamp,fileHash} from './files.mjs'
import {arrays} from './integration/root-clearance.mjs'
import {triangles,retainedScene} from './lens.mjs'
import {studyShots} from './views.mjs'
import {inspectVicinity,clearViews,sectionCandidates,inspectSections} from './inspection-visibility.mjs'
import {streamedCover} from './inspection-cover.mjs'
import {gravelHits} from './gravel-pick.mjs'
import {pebble} from './clast.mjs'
import {floorAt} from './reach.mjs'
import {loadPage} from './read.mjs'
import {instanceKey} from './probe.mjs'
import {decode} from './stream.mjs'
import {nearPlane,clipRays,readBounds,visibleSolids,placement,chartCrossing,solidContact,solidAngles} from './solid-view.mjs'

const up=new V(0,1,0),deg=Math.PI/180
const round=x=>+x.toFixed(5)
const tuple=p=>p.toArray().map(round)

function capture(base,dir,when){
  const receipt=json(join(dir,'receipt.json')),live=!!receipt.package
  let activeCells,world=receipt.delivery?.id,path,pose,frame,extent
  if(live){
    assert(/^[a-f0-9]{20}$/.test(receipt.package))
    const names=readdirSync(join(base,'browser','packages')).filter(p=>p.endsWith('-'+receipt.package))
    assert.equal(names.length,1,'Retain the original WebGPU package under --out')
    world=names[0].slice(0,-receipt.package.length-1)
  }
  const recorded=retainedScene(base,dir,receipt,world)
  const {scene}=recorded
  const percent=live?json(join(recorded.folder,'product.json')).config.percent:scene.capture?.percent
  const byTime=/^([0-9]+\.?[0-9]*|\.[0-9]+)s$/.test(when)
  assert(byTime||/^\d+$/.test(when),'Use a captured frame index or a second like 12.35s')
  frame=byTime?null:Number(when)
  if(receipt.mode==='window'){
    path=join(dir,'window.json')
    const {pictures,frames,samples}=json(path)
    assert(!byTime,'Use the number of the saved window picture')
    const selected=pictures.find(p=>p.file===String(frame).padStart(5,'0')+'.png')
    assert(selected,'Use a captured picture from --record')
    pose=frames.find(f=>f.submission===selected.submission)
    extent=samples.find(f=>f.submission===selected.submission)?.render
  }else if(['inspect','stills'].includes(receipt.mode)){
    assert(!byTime,'Use the number of the captured image')
    path=join(dir,live?'receipt.json':'thrum.json')
    pose=live?receipt.images.find(p=>p.file===String(frame).padStart(5,'0')+'.png')?.status:json(path).shots[frame]
    extent=pose?.extent
  }else{
    path=join(dir,existsSync(join(dir,'motion.json'))?'motion.json':'measure.json')
    const trip=json(path)
    if(trip.world)assert.equal(trip.world,world)
    const selection=byTime?{second:Number(when.slice(0,-1))}:{frame}
    ;[pose]=studyShots(trip,[selection],scene.shots[0].fov)
    frame=pose.sourceFrame
    const row=(trip.rows??trip.samples??trip.pose)[frame]
    activeCells=row.cover?.cells
    if(row.height&&row.width)extent=[row.width,row.height]
    if(row.quality?.scale){
      const p=({Half:50,Percent67:67,Percent75:75,Percent85:85,Native:100})[row.quality.scale]
      if(p)extent=scene.extent.map(n=>Math.round(n*p/100))
    }
    if(trip.rows&&frame>0)assert(row.presented>trip.rows[frame-1].presented,'Select a submitted frame or specify seconds')
  }
  assert(pose&&pose.eye?.length===3&&pose.at?.length===3&&pose.fov>0,'Missing recorded camera')
  const {eye,at,fov}=pose
  if(percent&&(!extent||live&&!pose.quality?.scale&&receipt.mode==='inspect'))extent=scene.extent.map(n=>Math.round(n*percent/100))
  const cells=activeCells??pose.cover?.cells,version=receipt.scatter?.version
  const gravel=scene.scatter?.chart&&cells&&/^[a-f0-9]{20}$/.test(version)?
    {folder:join(base,'scatter',version),layer:scene.scatter,cells}:undefined
  return {...recorded,gravel,world,frame,shot:{eye,at,fov},extent:extent??scene.extent,recording:fileHash(path)}
}

export function sightline({eye,at,fov},[w,h],u,v,mode){
  assert([u,v].every(n=>Number.isFinite(n)&&n>=0&&n<=1),'Use fractions from the upper left')
  assert(w>0&&h>0&&fov>0&&fov<180)
  const origin=new V(...eye),forward=new V(...at).sub(origin).normalize()
  const right=forward.clone().cross(up).normalize(),top=right.clone().cross(forward)
  assert(right.lengthSq()>.99,'Invalid view direction')
  const tangent=Math.tan(fov*deg*.5)
  const ray=new Ray(origin,forward.clone().addScaledVector(right,(2*u-1)*tangent*w/h)
    .addScaledVector(top,(1-2*v)*tangent).normalize())
  // See composition.rs FoliageDetailBand and Thrum projected_height_px.
  function visible([height,pivot,near,far],root,scale){
    if(mode===radial){
      const pixels=projected(referenceFocal(fov),root.x-origin.x,root.y+pivot*scale-origin.y,root.z-origin.z,height,scale)
      const focal=referenceFocal(58)
      return pixels>=height*focal/far&&(near===0||pixels<height*focal/near)
    }
    const depth=forward.dot(root)-forward.dot(origin)+pivot*scale*forward.y
    // The upper bound on the closest tier is exclusive even when it
    // is +infinity (Thrum 633f82a9). Preserve that behaviour in a pick.
    if(depth<=.05)return false
    const d=depth*tangent*720/(Math.tan(29*deg)*h*scale)
    return (near===0||d>near)&&d<=far
  }
  return {ray,visible,noise:dither(Math.min(w-1,Math.floor(w*u)),Math.min(h-1,Math.floor(h*v)))}
}

// A point closest to the requested pixel takes precedence. A small
// stencil catches needle-thin stems a fraction of a pixel from the ray.
// A fluted trunk can face the eye geometrically while all three vertex
// normals point behind it. This is a risk at grazing angles, even with
// correct winding. Sample the picked triangle before any shader correction.
export function shadingProbe([pos,idx,normals],triangle,point,direction){
  assert(Number.isSafeInteger(triangle)&&triangle>=0&&3*triangle+2<idx.length)
  const ids=Array.from(idx.slice(3*triangle,3*triangle+3))
  const p=ids.map(i=>new V().fromArray(pos,3*i)),n=ids.map(i=>new V().fromArray(normals,3*i))
  const b=Triangle.getBarycoord(new V(...point),...p,new V())
  if(!b)return {triangle,degenerate:true}
  const geometric=Triangle.getNormal(...p,new V())
  const smooth=n[0].multiplyScalar(b.x).addScaledVector(n[1],b.y).addScaledVector(n[2],b.z).normalize()
  const view=new V(...direction).normalize().negate(),a=geometric.dot(view),s=smooth.dot(view)
  return {triangle,faceDotView:round(a),normalDotView:round(s),
    angleDegrees:round(geometric.angleTo(smooth)/deg),oppositeSides:a*s<0}
}

export async function hitsAt({shot,extent,scene,folder,source,exhibit,gravel},u,v,cache={}){
  const {ray,visible,noise}=sightline(shot,extent,u,v,scene.foliageReplay)
  const rays=[ray],samples=[noise]
  for(const step of [1.4,3.8])for(let i=0;i<8;i++){
    const a=2*Math.PI*i/8,x=u+step*Math.cos(a)/extent[0],y=v+step*Math.sin(a)/extent[1]
    if(Math.min(x,y)>=0&&Math.max(x,y)<=1){
      const s=sightline(shot,extent,x,y)
      rays.push(s.ray);samples.push(s.noise)
    }
  }
  const bytes=readFileSync(join(folder,'plants.bin')),models=new Map(),masks=new Map()
  assert.equal(bytes.length%28,0)
  async function load(d){
    assert([d.mesh,d.color].every(q=>/^[a-z0-9-]+$/.test(q)))
    if(!models.has(d.mesh)){
      if(d.cutout&&!masks.has(d.color)){
        const {data,info:{width,height}}=await sharp(join(source,d.color+'.cutout.png')).extractChannel(3).raw().toBuffer({resolveWithObject:true})
        masks.set(d.color,{data,width,height})
      }
      models.set(d.mesh,triangles(...arrays(join(source,d.mesh+'.glb'),true),d.cutout?masks.get(d.color):null))
    }
    return models.get(d.mesh)
  }
  const startPlane=clipRays(shot,rays)
  cache.box=d=>readBounds(join(source,d.mesh+'.glb'))
  cache.model=load
  cache.bytes=bytes
  const root=new V(),local=new Ray(),point=new V(),best=rays.map(()=>null)
  const tiers=tierIndex(scene,bytes),cover={},focal=referenceFocal(shot.fov)
  for(const d of scene.draws){
    if(!d.bank||!d.mesh.startsWith('mesh-'))continue
    const [start,count]=d.bank
    const rules=tiers?.index.get(d)
    assert(start>=0&&count>=0&&(start+count)*28<=bytes.length)
    let model=models.get(d.mesh)
    for(let i=0;i<count;i++){
      const off=28*(start+i)
      root.set(bytes.readFloatLE(off+8),bytes.readFloatLE(off+12),bytes.readFloatLE(off+16))
      const scale=bytes.readFloatLE(off+20)
      // Holding a tier for a comparison deliberately removes its band.
      // Keep that instance in the pick, even past the normal cutoff.
      if(d.band){
        const reach=d.band[0]*2.3*scale+1.6
        if(ray.distanceSqToPoint(root)>reach*reach)continue
        if(rules){
          const px=projected(focal,root.x-ray.origin.x,root.y+d.band[1]*scale-ray.origin.y,root.z-ray.origin.z,d.band[0],scale)
          if(!coverage(rules[i],start+i,px,tiers.cutoffs,cover)||!cover.sink||cover.lo===cover.hi)continue
        }else if(!visible(d.band,root,scale))continue
      }
      const drawn=rules?scale*cover.sink:scale
      const yaw=bytes.readFloatLE(off+24)
      if(!model)model=await load(d)
      local.origin.copy(ray.origin).sub(root).applyAxisAngle(up,yaw*deg).multiplyScalar(1/drawn)
      for(let j=0;j<rays.length;j++){
        if(rules&&(samples[j]<cover.lo||samples[j]>=cover.hi))continue
        local.direction.copy(rays[j].direction).applyAxisAngle(up,yaw*deg)
        if(!local.intersectsBox(model.bounds))continue
        const range=(best[j]?.distance??512)/drawn
        const face={}
        const distance=model.cast(local,startPlane[j]/drawn,range,face)
        if(distance>=range)continue
        rays[j].at(distance*drawn,point)
        best[j]={key:bytes.readBigUInt64LE(off).toString(),mesh:d.mesh,distance:distance*drawn,probe:[face.index,local.at(distance,new V()).toArray(),local.direction.toArray()],
          ...(rules&&{coverage:[cover.lo,cover.hi],sink:cover.sink}),
          location:tuple(point),root:tuple(root),yaw:round(yaw),scale:round(scale),height:round((d.band?.[0]??(model.bounds.max.y-model.bounds.min.y))*scale),...(!d.band&&{held:true})}
      }
    }
  }
  await visibleSolids({scene,shot,extent,source},rays,best,load)
  if(gravel)gravelHits(gravel,rays,startPlane,best)
  const water=exhibit&&join(exhibit,'water.bin')
  if(scene.water&&water&&existsSync(water)){
    const b=readFileSync(water),chart=new Float32Array(b.buffer,b.byteOffset,b.byteLength/4)
    cache.water=chartCrossing(scene.water,chart,ray,best[0]?.distance??4096)
  }
  const groups=new Map()
  let drifts
  if(exhibit&&best.some(q=>q?.mesh.startsWith('drift-'))&&existsSync(join(exhibit,'projection.json'))){
    const hash=json(join(exhibit,'projection.json')).receipts?.['drifts.json']
    if(hash){
      const f=join(exhibit,'drifts.json')
      assert.equal(fileHash(f),hash,'Changed leaf addresses')
      drifts=json(f)
    }
  }
  for(const [j,hit] of best.entries())if(hit){
    if(drifts&&hit.mesh.startsWith('drift-')){
      const index=hit.probe[0],parts=drifts.batches[hit.mesh]
      const entry=parts?.find(([end])=>index<end)
      const row=entry&&drifts.records[entry[1]]
      assert(row&&Number.isSafeInteger(index)&&index>=0&&instanceKey(row.id)===row.key,'Missing drift placement')
      hit.key=row.key
      hit.record=row
    }
    const k=hit.mesh+'/'+(hit.key??'draw-'+hit.draw)
    if(!groups.has(k))groups.set(k,{...hit,distance:round(hit.distance),centre:j===0,votes:0})
    groups.get(k).votes++
  }
  for(const g of groups.values())if(g.probe){
    const [p,i,n]=g.raw??arrays(join(source,g.mesh+'.glb'),false,true)
    delete g.raw
    g.shading=shadingProbe([p,i,n],...g.probe)
    delete g.probe
  }
  return [...groups.values()].sort((a,b)=>Number(b.centre)-Number(a.centre)||b.votes-a.votes||a.distance-b.distance)
}

// Resolve the hashed placement against the original data, even if the
// current game has been edited since the recording. Far scenery can be
// presentation-only and therefore have no corresponding editable record.
function address(base,build,hit){
  if(hit.kind==='gravel'||hit.kind==='surface'&&hit.record)return hit.record
  assert(/^area-[a-f0-9]{20}$/.test(build.area))
  const area=join(base,'products',build.area),file=join(area,'manifest.json')
  if(!existsSync(file))return null
  const {layout,stream}=json(file),[x,,z]=hit.root
  if(hit.kind==='surface')return null
  const rigid=hit.kind==='rigid',asset=/^mesh-([a-z0-9-]+?-\d+)-\d+-/.exec(hit.mesh)?.[1]
  function match(row){
    return rigid?row.asset===asset&&Math.hypot(row.x-x,row.z-z)<.0001:row.key===hit.key
  }
  function record(row,page){
    assert.equal(row.key,instanceKey(row.id))
    return {id:row.id,asset:row.asset,key:row.key,...(page?{page}:{})}
  }
  for(const [page,p] of Object.entries(layout.index)){
    // The projected stem may be on the other side of a page seam.
    // The persistent ID and source reservation still belong to the seed.
    const pad=asset?.startsWith('glass-')?.5:.01
    if(x<p.x-pad||z<p.z-pad||x>p.x+p.w+pad||z>p.z+p.h+pad)continue
    assert(/^page-\d+-\d+\.gz$/.test(p.file))
    const rows=loadPage(area,p).records(stream.names).filter(match)
    if(rows.length)return rows.length===1?record(rows[0],page):null
  }
  const ids=json(join(area,'placement-ids.json'))
  if(rigid){
    const b=readFileSync(join(area,'placements.bin'))
    const rows=decode(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),stream.names)
      .map((row,i)=>({...row,id:ids[i]})).filter(match)
    return rows.length===1?record(rows[0]):null
  }
  const id=ids.find(id=>instanceKey(id)===hit.key)
  return id?{id}:null
}
// Search around the primary subject only. Other plants are deliberately
// left in the normal views and suppressed in the diagnostic controls.
async function sightTest(scene,cache,hit,extentPixels){
  const key=BigInt(hit.key)
  let index=-1
  for(let i=0;i<cache.bytes.length;i+=28)if(cache.bytes.readBigUInt64LE(i)===key){index=i/28;break}
  assert(index>=0)
  const parts=scene.draws.filter(d=>d.bank&&index>=d.bank[0]&&index<d.bank[0]+d.bank[1])
  const low=Math.min(...parts.map(d=>d.band?.[2]??0))
  const models=[]
  const primary=parts.filter(d=>(d.band?.[2]??0)===low)
  for(const d of primary)models.push(await cache.model(d))
  const root=new V(...hit.root),pivot=root.clone().addScaledVector(up,hit.scale*(primary[0].band?.[1]??models[0].bounds.getCenter(new V()).y))
  const ray=new Ray()
  const check=s=>{
    const distance=new V(...s.eye).distanceTo(new V(...s.at))
    const forward=new V(...s.at).sub(new V(...s.eye)).normalize()
    let covered=0,clipped=0,front
    for(const u of [0,-.17,.17])for(const v of [0,-.22,.22]){
      const {ray:world}=sightline(s,[16,9],.5+u,.5+v)
      if(!u&&!v)front=world.direction.dot(pivot.clone().sub(world.origin))
      ray.origin.copy(world.origin).sub(root).applyAxisAngle(up,hit.yaw*deg).multiplyScalar(1/hit.scale)
      ray.direction.copy(world.direction).applyAxisAngle(up,hit.yaw*deg)
      let r=distance/hit.scale
      for(const m of models)r=m.cast(ray,0,r)
      const obstruction=r*hit.scale/distance
      covered+=Math.max(0,.82-obstruction)*(!u&&!v?5:1)
      const visible=r*hit.scale*world.direction.dot(forward)
      if(obstruction<.26||visible<nearPlane+.014)clipped++
    }
    return {front,covered,clipped}
  }
  const bounds=models[0].bounds.clone()
  for(const m of models.slice(1))bounds.union(m.bounds)
  const center=bounds.getCenter(new V()).applyAxisAngle(up,-hit.yaw*deg).multiplyScalar(hit.scale).add(root)
  const extent=bounds.getSize(new V()).multiplyScalar(hit.scale)
  check.pivot=pivot
  check.closest=s=>!primary[0].band||sightline(s,extentPixels,.5,.5,scene.foliageReplay).visible(primary[0].band,root,hit.scale)
  check.envelope={center:center.toArray(),width:Math.max(extent.x,extent.z),height:extent.y,half:extent.length()*.5}
  check.shape={bounds,cast(ray,near,far){
    for(const m of models)far=m.cast(ray,near,far)
    return far
  }}
  return check
}
// The canopy can be ten metres across while the root is under a metre.
// Measure a section at the soil line. The first intersection from the axis
// ignores most remote branches. An open spray has no enclosing cross-section.
export function stemRadius(shape,height,scale){
  if(!shape)return 0
  const radial=new Ray(new V(0,height/scale,0)),radii=[]
  const limit=shape.bounds.getSize(new V()).length()+1
  for(let i=0;i<24;i++){
    const a=2*Math.PI*i/24
    radial.direction.set(Math.sin(a),0,Math.cos(a))
    const r=shape.cast(radial,.0001,limit)
    if(r>0&&r<limit)radii.push(r*scale)
  }
  if(radii.length<20)return 0
  radii.sort((l,r)=>l-r)
  return Math.min(radii[Math.floor(.85*radii.length)],1.8*radii[Math.floor(.5*radii.length)])
}

export function investigation(shot,hit,floor,probe){
  const [x,y,z]=hit.root,[a,b,c]=hit.location
  const az=Math.atan2(shot.eye[0]-a,shot.eye[2]-c),h=Math.max(.15,hit.height)
  const span=Math.min(.91,Math.max(.15,h*.32))
  // Lateral views alone can miss a floating canopy. Seek a low view
  // across the junction as well as a view steeply down into it.
  function look(at,angle,distance,elevation,fov){
    const phi=az+angle*deg,theta=elevation*deg
    const px=at[0]+Math.sin(phi)*distance*Math.cos(theta),pz=at[2]+Math.cos(phi)*distance*Math.cos(theta)
    const py=Math.max(at[1]+distance*Math.sin(theta),floor(px,pz)+.065)
    return {eye:[px,py,pz],at,fov}
  }
  const target=[a,b,c],contact=[x,Math.max(floor(x,z),y)+Math.min(.063,.082*hit.height),z]
  if(hit.kind==='surface'){
    // Terrain, rigid batches and fallen leaves don't have a useful pivot.
    // Revisit the picked point from the side, in context and in macro.
    const spot=(purpose,...params)=>({...look(target,...params),purpose})
    return [shot,spot('local surroundings',12,2.4,32,63),spot('surface profile',-22,.54,9,47),
      spot('surface contact from above',85,.49,62,54),spot('picked material',0,.23,41,33),
      spot('opposite edge',165,.36,13,38),spot('plan view',-90,1.14,79,59),
      spot('along the ground',-109,1.82,8,49)]
  }
  const whole=[x,y+.44*h,z]
  const foot=probe&&h>1.5?stemRadius(probe.shape,contact[1]-y,hit.scale):0
  function reveal(at,azimuth,elevation,fov){
    if(!probe)return look(at,azimuth,span,elevation,fov)
    const field=at===contact?Math.max(span,3.8*foot):span
    let selected,score=Infinity
    const radius=probe.envelope?.width*.734
    const steps=radius>field?[field,(field+radius)/2,radius]:[field]
    // A close lens can be inside the whorl. Try moving beyond its rim
    // and tightening the field of view to keep the same target in frame.
    for(const reach of steps)for(const turn of [0,20,-20,42,-42,66,-66,91,-91]){
      const {front}=probe(look(at,azimuth+turn,reach,elevation,fov))
      const d=front<.16?reach+.23-front:reach
      const zoom=2*Math.atan(Math.tan(.5*fov*deg)*field/d)/deg
      const camera=look(at,azimuth+turn,d,elevation,Math.max(9,zoom))
      const q=probe(camera)
      const loss=(q.front<=.05?1000:0)+q.clipped*9+q.covered+Math.abs(turn)*.0019+(reach-field)*.014
      if(loss<score){selected=camera;score=loss}
      if(loss===0)return selected
    }
    return selected
  }
  const result=[shot,look(whole,8,Math.max(.65,h*1.35),5,57),
    reveal(contact,29,13,51),reveal(contact,-88,65,58),
    look(target,0,span,1,39),reveal(target,-33,-46,48),reveal(target,70,66,54),
    look(whole,-124,Math.max(.68,h*1.11),-18,62)]
  // Retain the stress case too, so a clear illustration never conceals a
  // near-plane defect in the normal game.
  if(probe){
    const original=look(contact,-88,span,65,58)
    if(result[3].eye.some((q,i)=>Math.abs(q-original.eye[i])>.01))result.push(original)
    if(probe.envelope){
      const {center,width,height}=probe.envelope
      // Capture the complete plan as well as a joint in close-up. The
      // diameter of a rosette can be several times its standing height.
      const distance=height*.55+width*1.424+.045
      result.push({...look(center,17,distance,82,55),purpose:'whole crown from above'})
      const view=new V(...shot.eye).sub(new V(...target))
      const d=Math.min(view.length(),Math.max(span,width*.84))
      const angle=Math.asin(view.normalize().y)/deg
      const fov=2*Math.atan(Math.tan(24*deg)*span/d)/deg
      const detail=look(target,0,d,angle,Math.min(68,Math.max(10,fov)))
      result.push({...detail,purpose:'surface along the original sight line'})
    }
  }
  return result
}
// Carry an artist's feature list through the same placement used by the
// recorded game. Preserve the eye, pitch and framing. A buried or obstructed
// view is useful evidence and must not silently become a different angle.
export function featureShots(views,matrix,scale){
  const valid=a=>a?.length===3&&a.every(Number.isFinite)
  const shots=[]
  for(const view of views??[]){
    const {name,eye,point,width}=view
    if(!valid(point)||!(width>0&&Number.isFinite(width)))continue
    const target=new V(...point)
    const a=deg*(view.yaw??17),b=deg*(view.pitch??11)
    const dir=new V(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b))
    const camera=valid(eye)?new V(...eye):target.clone().addScaledVector(dir,1.34*width)
    target.applyMatrix4(matrix)
    camera.applyMatrix4(matrix)
    if(camera.distanceTo(target)<.035)continue
    const fov=2*Math.atan2(scale*width*.5,camera.distanceTo(target))/deg
    if(!Number.isFinite(fov))continue
    shots.push({eye:tuple(camera),at:tuple(target),fov:round(Math.max(6,Math.min(129,fov))),purpose:name})
  }
  return shots
}
function featurePlan(base,build,hit,matrix,study,floor){
  const id=/^mesh-([a-z0-9-]+?-\d+)-\d+-/.exec(hit.mesh)?.[1]
  if(!id||!/^kit-[a-f0-9]{20}$/.test(build.kit))return
  const file=join(base,'products',build.kit,'library.gltf')
  if(!existsSync(file))return
  const data=json(file).meshes.find(m=>m.name===id+'-0')?.extras?.inspect
  const samples=featureShots(data,matrix,hit.scale)
  if(!samples.length)return
  return {subject:{key:hit.key,id,kit:build.kit},pools:samples.map(s=>sectionCandidates(s,study.pivot,floor))}
}
function features(world,out,{subject,pools},study,floor,test){
  const review=inspectSections(pools,test,floor,study)
  save(join(out,'sightlines.json'),review.audit)
  const write=(samples,name,target)=>{
    save(join(out,name+'.json'),{world,renderer:'Studio targets on a recorded Thrum instance',fps:30,subject,samples})
    const files=[]
    for(let offset=0;offset<samples.length;offset+=60){
      const path=join(out,target+(offset?'-'+offset:'')+'.json')
      save(path,{world,motion:name+'.json',frames:samples.slice(offset,offset+60).map((_,i)=>i+offset)})
      files.push(path)
    }
    return files
  }
  const sections=write(pools.map(p=>p[0]),'sections','features')
  const focus=review.audit.some(q=>q.alternative)?write(review.samples,'focus-sections','focus-features'):sections
  return {sections,focus,unresolved:review.audit.filter(q=>q.unresolved).map(q=>q.frame)}
}

export function pickHit(hits,index=0){
  assert(Number.isSafeInteger(index)&&index>=0&&(index===0||index<hits.length),'Choose a zero-based candidate from trace.json hits')
  return hits[index]
}
export async function inspectPoint(base,dir,when,u,v,candidate=0){
  const state=capture(base,dir,when)
  const {world,frame,shot,extent,recording,projection,build,exhibit}=state
  const cache={},hits=await hitsAt(state,u,v,cache),hit=pickHit(hits,candidate)
  const observation='Estimated nearest geometry at rest. Centre water crossing uses the mean chart, without refraction. Rigid IDs require a unique prototype and origin. Picks omit wind, streamed grass, needles, distant impostors and temporal history. '+(state.gravel?'Gravel follows the retained chart and resident pages.':'This capture has no pickable gravel data.')+' Camera checks estimate near-plane clearance, grass risk and nearby occlusion at rest. Close ground views use gravel from the original shot. Validate against the image.'
  const solid=hit&&(hit.kind==='gravel'||hit.kind==='rigid'||/^mesh-(rock|column|stump|litter-[0134])-/.test(hit.mesh))
  const study=!hit||hit.kind||solid?null:await sightTest(state.scene,cache,hit,extent)
  if(study){
    // The projected extent includes atlas padding and can be nearly double
    // the actual trunk height. Frame inspection cameras around physical wood.
    hit.projectionHeight=hit.height
    hit.height=round(study.envelope.height)
  }
  const record=hit?address(base,build,hit):null
  const selected=hit?{...hit,key:hit.key??record?.key??null,record}:null
  const out=join(base,'checks',world,'trace-'+stamp([projection,recording,shot,u,v,hits,selected,cache.water,fileHash(fileURLToPath(import.meta.url)),fileHash(fileURLToPath(new URL('./lens.mjs',import.meta.url))),fileHash(fileURLToPath(new URL('./solid-view.mjs',import.meta.url))),fileHash(fileURLToPath(new URL('./inspection-visibility.mjs',import.meta.url))),fileHash(fileURLToPath(new URL('./inspection-cover.mjs',import.meta.url))),fileHash(fileURLToPath(new URL('./gravel-pick.mjs',import.meta.url))),fileHash(fileURLToPath(new URL('./clast.mjs',import.meta.url)))]))
  mkdirSync(out,{recursive:true})
  const report={world,recording,projection,build,frame,shot,extent,foliageReplay:state.scene.foliageReplay??'planar',
    fromTopLeft:[u,v],candidate,observation,water:cache.water??null,selected,hits}
  save(join(out,'trace.json'),report)
  let views,cutaway,closest,primary,stress,sections,focus,unresolved
  if(hit){
    const walk=json(join(exhibit,'walk.json')),bytes=readFileSync(join(exhibit,'floor.f32'))
    const grid=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4)
    assert.equal(grid.length,walk.size[0]*walk.size[1])
    const floor=(x,z)=>floorAt(walk,grid,x,z)
    cache.grass=streamedCover(base,exhibit)
    cache.gravel=state.gravel
    cache.aspect=extent[0]/extent[1]
    let samples
    if(hit.kind==='surface'){
      const d=state.scene.draws[hit.draw],matrix=placement(d)
      const geometry=await cache.model({...d,mesh:hit.mesh})
      const cameras=investigation(shot,hit,floor,study)
      const test=await inspectVicinity(state.scene,cache,hit,matrix,geometry,cameras,floor)
      const result=clearViews(cameras,test,floor,{clearance:.065})
      samples=result.samples
      save(join(out,'contact.json'),{mesh:hit.mesh,target:'picked surface',location:hit.location,visibility:result.audit})
    }else if(solid){
      const d=hit.kind==='rigid'?state.scene.draws[hit.draw]:null
      const chip=hit.kind==='gravel'?pebble(state.scene.scatter.chart,hit.record.site):null
      const matrix=chip?new Matrix4():d?new Matrix4().fromArray(d.matrix.flat()):new Matrix4()
        .makeRotationY(-hit.yaw*deg).scale(new V().setScalar(hit.scale)).setPosition(...hit.root)
      const close=hit.mesh.replace(/^(mesh-[a-z]+-\d+)-\d+-/,'$1-0-')
      const mesh=d?.mesh??(!hit.held&&state.scene.draws.some(row=>row.mesh===close)?close:hit.mesh)
      const [p,i]=chip?[chip.p,chip.faces]:arrays(join(state.source,mesh+'.glb'))
      const shape=solidContact(p,i,matrix,floor)
      const candidate=solidAngles(shot,hit,shape,floor)
      const geometry=chip?triangles(p,i):await cache.model(d??{mesh})
      const test=await inspectVicinity(state.scene,cache,hit,matrix,geometry,candidate.samples,floor)
      const result=clearViews(candidate.samples,test,floor,{clearance:candidate.clearance})
      samples=result.samples
      save(join(out,'contact.json'),{mesh,...candidate.fit,visibility:result.audit})
    }else samples=investigation(shot,hit,floor,study)
    if(study){
      const matrix=new Matrix4().makeRotationY(-hit.yaw*deg).scale(new V().setScalar(hit.scale)).setPosition(...hit.root)
      const plan=featurePlan(base,build,hit,matrix,study,floor)
      const all=plan?[...samples,...plan.pools.flat()]:samples
      const test=await inspectVicinity(state.scene,cache,hit,matrix,study.shape,all,floor)
      if(plan)({sections,focus,unresolved}=features(world,out,plan,study,floor,test))
      const result=clearViews(samples,test,floor,{plant:study})
      samples=result.samples
      if(hit.height<=1.5){
        const connection=test.connection()
        if(connection.best){
          connection.frame=samples.length
          const close=connection.best.shot
          samples.push(close)
          // Keep the entire root fan in view as well as its origin.
          const span=Math.tan(close.fov*deg*.5)
          const wider=Math.min(70,2*Math.atan(3.35*span)/deg)
          if(wider>close.fov*1.6){
            connection.context=samples.length
            samples.push({...close,fov:wider,purpose:'attachment and its surroundings'})
          }
        }
        save(join(out,'attachment.json'),connection)
      }
      save(join(out,'framing.json'),samples.map(study))
      save(join(out,'visibility.json'),result.audit)
    }
    save(join(out,'inspection.json'),{world,renderer:'Diagnostic cameras from a Thrum recording',fps:30,samples})
    views=join(out,'views.json')
    const review={world,motion:'inspection.json',frames:samples.map((_,frame)=>frame)}
    save(views,review)
    if(study){
      // Keep adverse camera positions for replay but distinguish them from
      // the views selected for judging the asset and its contact with soil.
      const good=review.frames.filter(i=>i<8||samples[i].purpose)
      primary=join(out,'primary.json')
      save(primary,{...review,frames:good})
      const rejected=review.frames.filter(i=>!good.includes(i))
      if(rejected.length){
        stress=join(out,'stress.json')
        save(stress,{...review,frames:rejected})
      }
      cutaway=join(out,'cutaway.json')
      const isolation={key:hit.key,radius:Math.min(9,Math.max(3,hit.height*.97))}
      save(cutaway,{...review,cutaway:isolation})
      closest=join(out,'closest.json')
      save(closest,{...review,cutaway:{...isolation,closest:true}})
    }
  }
  return {out,world,frame,selected,candidate,water:report.water,alternatives:hits.length?hits.length-1:0,views,primary,stress,cutaway,closest,sections,focus,unresolved,observation}
}
