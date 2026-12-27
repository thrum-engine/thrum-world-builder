// Ground truth for this study is the game's recording. Follow its camera
// rays through the delivered placement bank and the closest foliage meshes
// at rest. This measures a risk, not the state of the depth buffer.
// No editor, GPU, paid service or model is needed for a second inspection.
import {join,resolve} from 'node:path'
import {readFileSync,existsSync,mkdirSync} from 'node:fs'
import assert from 'node:assert/strict'
import {Box3,Ray,Triangle,Vector3} from 'three'
import sharp from 'sharp'
import {arrays} from './integration/root-clearance.mjs'
import {fileHash,json,save,stamp} from './files.mjs'
import {referenceFor} from './foliage-detail.mjs'
import {studyShots} from './views.mjs'

const vec=(...p)=>new Vector3(...p),unit=vec(0,1,0)
const round=x=>Math.round(x*1000)/1000
const fract=n=>n-Math.floor(n)

// Each prototype gets one local bounding volume tree. Adjacent rays only
// test leaves of the tree that overlap the short, near-camera segment.
export function triangles(positions,indices,uv,mask){
  const vertices=Array.from({length:positions.length/3},(_,k)=>vec().fromArray(positions,k*3))
  const centers=new Float32Array(indices.length)
  for(let i=0;i<indices.length;i+=3)for(let k=0;k<3;k++){
    centers[i+k]=(positions[3*indices[i]+k]+positions[3*indices[i+1]+k]+positions[3*indices[i+2]+k])/3
  }
  const span=vec()
  function split(list){
    const bounds=new Box3()
    for(const i of list)for(let k=i;k<i+3;k++)bounds.expandByPoint(vertices[indices[k]])
    if(list.length<=10)return {bounds,list}
    bounds.getSize(span)
    const axis=span.x>=span.y&&span.x>=span.z?0:span.y>=span.z?1:2
    list.sort((i,j)=>centers[i+axis]-centers[j+axis]||i-j)
    const half=list.length>>1
    return {bounds,left:split(list.slice(0,half)),right:split(list.slice(half))}
  }
  const root=split(Array.from({length:indices.length/3},(_,i)=>i*3))
  const point=vec(),bary=vec()
  function present(a,b,c){
    if(!mask)return true
    if(!Triangle.getBarycoord(point,vertices[a],vertices[b],vertices[c],bary))return false
    const u=fract(uv[a*2]*bary.x+uv[b*2]*bary.y+uv[c*2]*bary.z)
    const v=fract(uv[a*2+1]*bary.x+uv[b*2+1]*bary.y+uv[c*2+1]*bary.z)
    return mask.data[Math.floor(u*mask.width)+Math.floor(v*mask.height)*mask.width]>=128
  }
  function cast(ray,near,far,face){
    let best=far,triangle=-1
    function visit(node){
      if(!node.bounds.containsPoint(ray.origin)&&
        (!ray.intersectBox(node.bounds,point)||point.distanceToSquared(ray.origin)>best*best))return
      if(!node.list){visit(node.left);visit(node.right);return}
      for(const i of node.list){
        const a=indices[i],b=indices[i+1],c=indices[i+2]
        if(!ray.intersectTriangle(vertices[a],vertices[b],vertices[c],false,point))continue
        const d=point.distanceToSquared(ray.origin)
        if(d>near*near&&d<best*best&&present(a,b,c)){best=Math.sqrt(d);triangle=i}
      }
    }
    visit(root)
    if(face&&triangle>=0){
      const a=vertices[indices[triangle]],b=vertices[indices[triangle+1]],c=vertices[indices[triangle+2]]
      face.index=triangle/3
      face.back=Triangle.getNormal(a,b,c,bary).dot(ray.direction)>0
    }
    return best
  }
  return {cast,bounds:root.bounds}
}

const bucket=(x,z)=>Math.floor(x/4)+','+Math.floor(z/4)
const radians=Math.PI/180
// The solar disk is a useful regression target. Project its centre into
// the game camera and sample the centre and the eight compass points of
// the limb. A clear result here says nothing about distant occluders.
export function sunProbe(sun,radius=.2667){
  if(!sun||sun[1]<0)return null
  const [a,t]=sun.map(v=>v*radians)
  const beam=vec(Math.sin(a)*Math.cos(t),Math.sin(t),-Math.cos(a)*Math.cos(t))
  const across=vec(Math.cos(a),0,Math.sin(a))
  const above=vec().crossVectors(across,beam)
  const r=Math.tan(radius*radians)
  const rays=[beam]
  for(let i=0;i<8;i++){
    const angle=Math.PI*i/4
    rays.push(beam.clone().addScaledVector(across,Math.cos(angle)*r)
      .addScaledVector(above,Math.sin(angle)*r).normalize())
  }
  function project(forward,right,up,half,aspect){
    const den=beam.dot(forward)*half
    if(den<=0)return null
    const u=.5+.5*beam.dot(right)/den/aspect,v=.5-.5*beam.dot(up)/den
    if(u<0||u>1||v<0||v>1)return null
    return [round(u),round(v)]
  }
  return {rays,project}
}

export async function lens(scene,folder,source,{range=1.5,columns=15,rows=9,min=.045,sunRange=5}={}){
  assert(Number.isFinite(range)&&range>min&&range<=5&&min>=0)
  assert(Number.isFinite(sunRange)&&sunRange>min&&sunRange<=12)
  const sun=sunProbe(scene.sun),reach=sun?Math.max(range,sunRange):range
  assert([columns,rows].every(n=>Number.isSafeInteger(n)&&n>=3&&n<=65))
  const bytes=readFileSync(join(folder,'plants.bin')),tiles=new Map(),masks=new Map()
  assert.equal(bytes.length%28,0)
  const batches=scene.draws.filter(d=>d.bank&&(!d.band||d.band[2]===0)&&
    /^mesh-(fir|salal|maple|willow|parasol|column|fern|flower|tuft|glass|stump)-/.test(d.mesh))
  for(const d of batches){
    assert(/^[a-z0-9-]+$/.test(d.mesh)&&/^[a-z0-9-]+$/.test(d.color))
    if(d.cutout&&!masks.has(d.color)){
      const map=join(source,d.color+'.cutout.png')
      const {data,info:{width,height}}=await sharp(map).extractChannel(3).raw().toBuffer({resolveWithObject:true})
      masks.set(d.color,{width,height,data})
    }
    const model=triangles(...arrays(join(source,d.mesh+'.glb'),true),d.cutout?masks.get(d.color):undefined)
    const {min:a,max:b}=model.bounds
    const radius=Math.hypot(Math.max(-a.x,b.x),Math.max(-a.z,b.z))
    const [start,n]=d.bank
    assert(start>=0&&n>=1&&(start+n)*28<=bytes.length)
    for(let i=0;i<n;i++){
      const offset=28*(start+i)
      const x=bytes.readFloatLE(offset+8),y=bytes.readFloatLE(offset+12),z=bytes.readFloatLE(offset+16)
      const scale=bytes.readFloatLE(offset+20),angle=-bytes.readFloatLE(offset+24)*radians
      const r=radius*scale+reach
      const row={offset,x,y,z,scale,model,r2:r*r,c:Math.cos(angle),s:Math.sin(angle),name:d.mesh}
      for(let j=Math.floor((x-r)/4);j<=Math.floor((x+r)/4);j++)for(let k=Math.floor((z-r)/4);k<=Math.floor((z+r)/4);k++){
        const key=j+','+k
        if(!tiles.has(key))tiles.set(key,[])
        tiles.get(key).push(row)
      }
    }
  }
  const [width,height]=scene.extent
  const rays=Array.from({length:columns*rows},()=>vec())
  const N=rays.length
  if(sun)rays.push(...sun.rays)
  const best=new Float64Array(rays.length),found=Array(rays.length),ray=new Ray()
  function sample({eye,at,fov}){
    const [x,y,z]=eye,half=Math.tan(fov*radians/2)
    const forward=vec(...at).sub(vec(...eye)).normalize()
    const right=vec().crossVectors(forward,unit).normalize()
    const up=vec().crossVectors(right,forward)
    assert(forward.lengthSq()>.9&&right.lengthSq()>.9)
    for(let i=0;i<rows;i++)for(let j=0;j<columns;j++){
      rays[j+i*columns].copy(forward).addScaledVector(right,((2*j+1)/columns-1)*width/height*half)
        .addScaledVector(up,(1-(2*i+1)/rows)*half).normalize()
    }
    const uv=sun?.project(forward,right,up,half,width/height)
    best.fill(range,0,N)
    best.fill(sunRange,N)
    found.fill(null)
    for(const item of tiles.get(bucket(x,z))??[]){
      const dx=x-item.x,dy=y-item.y,dz=z-item.z
      if(dx*dx+dz*dz>item.r2)continue
      const {c,s,scale,model}=item
      ray.origin.set((c*dx-s*dz)/scale,dy/scale,(s*dx+c*dz)/scale)
      const gap=model.bounds.distanceToPoint(ray.origin)*scale
      const end=uv&&gap<=sunRange?rays.length:N
      for(let i=gap>range?N:0;i<end;i++){
        const q=rays[i]
        ray.direction.set(c*q.x-s*q.z,q.y,s*q.x+c*q.z)
        const limit=best[i]/scale
        const distance=model.cast(ray,min/scale,limit)
        if(distance<limit){best[i]=distance*scale;found[i]=item}
      }
    }
    let count=0,close=0,center=0,mid=0
    const kinds=new Map()
    for(let i=0;i<N;i++){
      const inner=Math.abs((2*(i%columns)+1)/columns-1)<.34&&Math.abs((2*Math.floor(i/columns)+1)/rows-1)<.34
      if(inner)mid++
      const row=found[i]
      if(!row)continue
      if(inner)center++
      if(best[i]<.5)close++
      count++
      kinds.set(row,(kinds.get(row)??0)+1)
    }
    const leaders=[...kinds.entries()].sort((a,b)=>b[1]-a[1]).slice(0,3).map(([row,hits])=>({
      key:bytes.readBigUInt64LE(row.offset).toString(),mesh:row.name,root:[row.x,row.y,row.z].map(round),rays:hits}))
    const disk=uv?{uv,rays:found.length-N,blocked:found.slice(N).filter(Boolean).length,
      centre:found[N]?{mesh:found[N].name,distance:round(best[N]),
        key:bytes.readBigUInt64LE(found[N].offset).toString()}:null}:null
    return {coverage:round(count/N),central:round(center/mid),withinHalfMetre:round(close/N),
      nearest:count?round(Math.min(...best.subarray(0,N))):null,leaders,...(disk?{disk}:{})}
  }
  return {sample,range,min,columns,rows,sunRange,batches:batches.length}
}


export function cameraSamples(trip,step=.1){
  assert(Number.isFinite(step)&&step>=0)
  const picks=[],times=[]
  let last=-Infinity
  if(trip.rows){
    const t0=trip.rows[0].clock-trip.rows[0].delta
    for(const [i,row] of trip.rows.entries()){
      if(i&&row.presented===trip.rows[i-1].presented)continue
      const t=(row.clock-t0)/1000
      if(t<last+step-.0005)continue
      last=t;picks.push(i);times.push(round(t))
    }
  }else if(trip.pose||trip.samples){
    const fixed=trip.pose??trip.samples
    assert(fixed.length&&Number.isFinite(trip.fps)&&trip.fps>0&&(trip.pose||fixed[0].at),
      'Use a recording with camera direction and simulation rate')
    for(let i=0;i<fixed.length;i++){
      const t=i/trip.fps
      if(t<last+step-.0005)continue
      last=t;picks.push(i);times.push(round(t))
    }
  }
  assert(picks.length>0&&picks.length<=18000,'Supply recorded Thrum gameplay')
  const shots=[]
  for(let i=0;i<picks.length;i+=60)shots.push(...studyShots(trip,picks.slice(i,i+60),58))
  return shots.map((shot,i)=>({...shot,second:times[i]}))
}

export function passages(samples){
  const events=[]
  let current
  for(const s of samples){
    if(s.coverage<.24&&s.central<.4&&s.withinHalfMetre<.11)continue
    if(!current||current.end+.24<s.second){
      current={start:s.second,end:s.second,peak:s,samples:0}
      events.push(current)
    }
    const peak=q=>q.coverage+.27*q.central+.77*q.withinHalfMetre
    current.end=s.second
    current.samples++
    if(peak(s)>peak(current.peak))current.peak=s
  }
  return events
}

const isName=s=>typeof s==='string'&&/^[a-z0-9][a-z0-9-]+$/.test(s)
// A capture can be older than the current project. Match the retained
// package by immutable ID and fail rather than sampling a newer layout.
export function retainedScene(base,dir,receipt,world){
  const live=!!receipt.package
  assert(isName(world),'Expected the world of the recorded game')
  let folder,projection=receipt.projection,source,scene
  if(live){
    assert(isName(receipt.package))
    folder=join(base,'browser','packages',world+'-'+receipt.package)
    const pkg=json(join(folder,'product.json'))
    assert(pkg.packageId===receipt.package&&pkg.id===world)
    projection=pkg.exhibit
    assert(isName(pkg.portableKey))
    source=join(base,'browser','portable',pkg.portableKey,'source')
    for(const name of ['plants.bin','scene.json'])assert.equal(fileHash(join(folder,name)),pkg.files[name])
    scene=json(join(folder,'scene.json'))
    if(!pkg.config.portable)source=null
  }else{
    assert.equal(receipt.engine,'Thrum')
    assert.equal(fileHash(join(dir,'scene.json')),receipt.manifest)
    scene=json(join(dir,'scene.json'))
    if(scene.localBank){
      assert.equal(fileHash(join(dir,'plants.bin')),receipt.plantBank)
      folder=dir
    }
  }
  assert(isName(projection))
  const replay=referenceFor(null,live?receipt.engine:receipt.consumer?.revision)
  if(!scene.foliageReplay&&replay)scene.foliageReplay=replay
  const exhibit=join(base,'exhibit',projection)
  const build=json(join(exhibit,'projection.json')).source
  assert.equal(build.id,world)
  if(!live){
    assert.deepEqual(build,receipt.delivery)
    if(receipt.plantBank)assert.equal(fileHash(join(folder??exhibit,'plants.bin')),receipt.plantBank)
  }
  return {scene,folder:folder??exhibit,source:source??join(exhibit,'source'),exhibit,projection,build}
}

export async function inspectLens(base,dir){
  const receipt=json(join(dir,'receipt.json'))
  const path=join(dir,existsSync(join(dir,'motion.json'))?'motion.json':'measure.json')
  const trip=json(path),world=trip.world??receipt.delivery?.id
  const {scene,folder,source,projection,build}=retainedScene(base,dir,receipt,world)
  const {sample,...sensor}=await lens(scene,folder,source)
  const samples=cameraSamples(trip).map(shot=>({second:shot.second,frame:shot.sourceFrame,
    eye:shot.eye.map(round),...sample(shot)}))
  const events=passages(samples)
  const covered=samples.filter(({disk})=>disk&&disk.blocked===disk.rays)
  const transits=passages(covered.map(s=>({...s,coverage:1,central:1,withinHalfMetre:1-s.disk.centre.distance/sensor.sunRange})))
    .map(({start,end,peak})=>({start,end,frame:peak.frame,...peak.disk}))
  const report={renderer:trip.renderer,world,projection,build,recording:fileHash(path),sensor,
    observation:'Near foliage at rest, closest tier and discrete alpha masks. Excludes wind, occlusion by terrain, camera clip and actual LOD choice.',
    count:samples.length,events,transits,samples}
  const out=join(base,'checks',world,'lens-'+stamp([report.recording,projection,events,transits,sensor]))
  mkdirSync(out,{recursive:true})
  save(join(out,'audit.json'),report)
  for(let i=0;i<events.length;i+=60){
    const file=i?'views-'+i/60+'.json':'views.json'
    save(join(out,file),{world,motion:resolve(path),frames:events.slice(i,i+60).map(({peak})=>peak.frame)})
  }
  if(transits.length)save(join(out,'disk.json'),{world,motion:resolve(path),frames:transits.slice(0,60).map(q=>q.frame)})
  return {out,renderer:trip.renderer,transits,world,count:samples.length,events:events.map(({start,end,peak})=>({
    start,end,frame:peak.frame,coverage:peak.coverage,central:peak.central,near:peak.withinHalfMetre,mesh:peak.leaders[0]?.mesh}))}
}

