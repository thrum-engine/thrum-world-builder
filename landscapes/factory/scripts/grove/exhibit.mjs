// A local Thrum integration study. The stable world stays in editable game
// coordinates. This projection bakes a visible area into ordinary cooked
// meshes to exercise the existing renderer before the streaming terrain API.
import {join,resolve,basename} from 'node:path'
import {execFileSync} from 'node:child_process'
import {mkdirSync,writeFileSync,readFileSync,copyFileSync,constants,readdirSync,existsSync,unlinkSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {publishProjection} from './projection-store.mjs'
import {canopyId,crownAtlas} from './impostor.mjs'
import {surround} from './surround.mjs'
import {woodline} from './woodline.mjs'
import {boxDistance,residentStand} from './banks.mjs'
import {meshContact} from './mesh-contact.mjs'
import {slopeBatches} from './slope-batches.mjs'
import {footholds} from './holdfast.mjs'
import {floorAt} from './reach.mjs'
import {rootBed} from './land.mjs'
import {outcrops,stonePlate} from './escarpment.mjs'
import {apron} from './apron.mjs'
import {uplands} from './uplands.mjs'
import {publishOpenings} from './aperture.mjs'
import {growInSitu} from './in-situ.mjs'
import {splitBanks} from './light-banks.mjs'
import {groundInputs} from './meadow.mjs'
import {mineralFooting} from './mineral-footing.mjs'
import {stoneDetail} from './mineral.mjs'
import {motionMasks} from './wind.mjs'
import {harmonise} from './throat.mjs'
import {driveWater} from './wake.mjs'
import {makeScatter,patchContacts} from './scatter.mjs'
import {plannedCoverBytes} from './bank-grain.mjs'
import {nav,support} from './walk.mjs'
import {shot} from './survey-camera.mjs'
export {shot}
import assert from 'node:assert/strict'
import {requireValue} from './problems.mjs'
import sharp from 'sharp'
import {json,save,tools,fileHash,stamp,sha} from './files.mjs'
import {read,asModel} from './read.mjs'
import {Document} from './gltf.mjs'
import {section,sample} from './survey.mjs'
import {mineralSurvey} from './portable.mjs'
import {groundTiles,groundTint,allocation,surfaceDetail,exposedFace} from './plates.mjs'
import {noise,ramp,clamp,mix} from './math.mjs'
import {cook} from './thrum.mjs'
import {sectors} from './hills.mjs'
import {gather,surfaceTiers} from './surface-tier.mjs'
import {ridges} from '../../viewers/grove/ridges.js'
import {inspect} from './catalog.mjs'
import {SPECIES,ATLAS_GROUPS} from './species-registry.mjs'
import {identify} from './browser-fit.mjs'

const defaultFoliageTransmission={
  sword:[.32,.62,.86,.28],salal:[.24,.54,.78,.24],maple:[.36,.78,.82,.26],
  willow:[.30,.64,.82,.32],verge:[.26,.58,.78,.26],fir:[.18,.42,.64,.22],
  sward:[.34,.68,.84,.28],culm:[.34,.68,.84,.28],oxalis:[.42,.66,.92,.30],
  florets:[.38,.78,.72,.84],wax:[.22,.56,.88,.76],lamella:[.28,.92,.66,.36],
  'pnw-leaves':[.32,.64,.84,.28],'pnw-forbs':[.42,.84,.76,.68]
}
export function foliageTransmissions(){
  const map={...defaultFoliageTransmission}
  for(const sp of Object.values(SPECIES)){
    for(const groupId of sp.atlas??[]){
      const group=ATLAS_GROUPS[groupId]
      if(!group?.cutout&&!group?.source)continue
      const key=identify(group.file)
      if(Object.hasOwn(defaultFoliageTransmission,key))continue
      const tr=group.transmission??sp.transmission
      if(tr)map[key]=tr
    }
  }
  for(const group of Object.values(ATLAS_GROUPS)){
    if((!group?.cutout&&!group?.source)||!group.transmission)continue
    const key=identify(group.file)
    if(!Object.hasOwn(map,key))map[key]=group.transmission
  }
  return map
}

const fileHead=dir=>execFileSync(resolve(process.env.THRUM_COOK),['read-publication',dir],{encoding:'utf8'}).trim().split(/\s+/)[1]
export function surfaceNormals(positions,indices){
  const n=positions.length,N=new Float32Array(n)
  for(let i=0;i<indices.length;i+=3){
    const a=indices[i]*3,b=indices[i+1]*3,c=indices[i+2]*3,p=positions
    const x=p[b]-p[a],y=p[b+1]-p[a+1],z=p[b+2]-p[a+2]
    const u=p[c]-p[a],v=p[c+1]-p[a+1],w=p[c+2]-p[a+2]
    for(const j of [a,b,c]){N[j]+=y*w-z*v;N[j+1]+=z*u-x*w;N[j+2]+=x*v-y*u}
  }
  for(let i=0;i<n;i+=3){
    const norm=Math.hypot(N[i],N[i+1],N[i+2])
    if(norm>1e-8){N[i]/=norm;N[i+1]/=norm;N[i+2]/=norm}
    else N[i+1]=1
  }
  return N
}
export function mesh(name,path,positions,indices,uvs=null,normals=null){
  const n=positions.length,uv=uvs||new Float32Array(n*2/3),N=normals||surfaceNormals(positions,indices)
  if(!uvs)for(let i=0;i<n/3;i++){uv[i*2]=positions[i*3]*.27;uv[i*2+1]=positions[i*3+2]*.27}
  const doc=new Document({wind:false})
  const indices32=new Uint32Array(indices)
  const part={material:'blade',attributes:{POSITION:new Float32Array(positions),NORMAL:N,TEXCOORD_0:uv},indices:indices32}
  doc.add(asModel({name,parts:[part]}))
  doc.place(name);doc.glb(join(path,name+'.glb'))
  return indices.length/3
}
function grid(name,dir,[a,b,c,d],step,height,repeat,gutter=0){
  const nx=(c-a)/step+1,nz=(d-b)/step+1
  assert(Number.isInteger(nx)&&Number.isInteger(nz)&&nx*nz<700000)
  const pos=new Float32Array(3*nx*nz),uv=new Float32Array(2*nx*nz),idx=new Uint32Array((nx-1)*(nz-1)*6)
  const normals=repeat?null:new Float32Array(pos.length)
  let k=0
  for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){
    const t=i+j*nx,x=a+i*step,z=b+j*step
    pos.set([x,height(x,z),z],3*t)
    uv.set(repeat?[x/repeat,z/repeat]:[gutter+(1-2*gutter)*i/(nx-1),gutter+(1-2*gutter)*j/(nz-1)],2*t)
    if(normals){
      const dx=height(x-step,z)-height(x+step,z),dz=height(x,z-step)-height(x,z+step)
      const mag=Math.hypot(dx,dz,2*step)
      normals[t*3]=dx/mag;normals[t*3+1]=2*step/mag;normals[t*3+2]=dz/mag
    }
    if(i&&j){idx.set([t-nx-1,t-1,t,t-nx-1,t,t-nx],k);k+=6}
  }
  return mesh(name,dir,pos,idx,uv,normals)
}
function tone(model,id,material){
  const c=model.parts.find(q=>q.material===material).attributes.COLOR_0
  const t=[0,0,0,1]
  if(c)for(let i=0;i<c.length;i+=4)for(let j=0;j<3;j++)t[j]+=c[i+j]/(255*c.length/4)
  else return [1,1,1,1]
  return t
}
const base=(mesh,color,tint=[1,1,1,1],rough=.87)=>({mesh,color,tint,rough})
// A still basin can spread far beyond the host's walkable patch. Keep its
// shoreline closed even when the player starts on a high bridge. Flowing
// reaches can use a smaller section with dry guards outside the view.
export function chartFootprint(world,h,[L,T,R,B],explicit,waterStep){
  const {grid:{origin:[x0,z0],width:w,length:l},river}=world
  const x1=x0+w,z1=z0+l
  let rect=explicit
  if(!rect&&river.fall===0){
    let x=w,z=l,right=0,bottom=0
    const stage=section(world,z0).stage
    for(let i=0;i<h.length;i++){
      if(h[i]>stage+1.5)continue
      const u=i%(w+1),v=Math.floor(i/(w+1))
      x=Math.min(x,u);right=Math.max(right,u)
      z=Math.min(z,v);bottom=Math.max(bottom,v)
    }
    if(x<=right&&z<=bottom)rect=[x0+x-7,z0+z-7,x0+right+7,z0+bottom+7]
  }
  if(!rect&&river.fall!==0){
    // A view from a high hillside may not have a single water sample
    // under it. Follow the actual river in this span, including the other
    // bank and dry margin. A chart centred on the camera can also cut a
    // bend in half even when the camera is standing right in the shallows.
    let lo=Infinity,hi=-Infinity
    const top=Math.max(z0,T-90),bottom=Math.min(z1,B+28)
    for(let j=Math.max(0,Math.floor(top-z0));j<=Math.min(l,Math.ceil(bottom-z0));j++){
      const level=section(world,z0+j).stage
      for(let i=0,k=j*(w+1);i<=w;i++){
        if(h[k+i]>level+1.5)continue
        lo=Math.min(lo,x0+i);hi=Math.max(hi,x0+i)
      }
    }
    if(lo<=hi)rect=[lo-7,top,hi+7,bottom]
  }
  rect=rect??[L-16,T-90,R+16,B+28]
  assert(rect.length===4&&rect.every(Number.isFinite),'Expected water bounds in metres')
  const [a,b,c,d]=[Math.max(x0,Math.floor(rect[0])),Math.max(z0,Math.floor(rect[1])),
    Math.min(x1,Math.ceil(rect[2])),Math.min(z1,Math.ceil(rect[3]))]
  assert(c-a>4&&d-b>4,'Water chart lies outside the survey')
  const automatic=Math.max(c-a,d-b)>511||(2*(c-a)+1)*(2*(d-b)+1)>524288?1:.5
  const step=waterStep===undefined?automatic:waterStep
  assert([.25,.5,1].includes(step),'Choose a waterStep of 0.25, 0.5 or 1 metre')
  assert(((c-a)/step+1)*((d-b)/step+1)<=1048576,'Limit the resident chart to one reach with waterBounds or increase waterStep')
  return [[a,b,c,d],step]
}
export function bed(source,file,bounds,step){
  const [a,b,c,d]=bounds,nx=(c-a)/step+1,nz=(d-b)/step+1
  const data=new Float32Array(nx*nz*4)
  for(let j=0;j<nz;j++){
    const z=b+j*step,row=section(source.scene.world,z)
    for(let i=0;i<nx;i++){
      const x=a+i*step,h=source.ground(x,z)
      data.set([h,row.stage,0,0],4*(i+j*nx))
    }
  }
  // Thrum reserves two dry cells at each edge. A genuinely dry extent
  // has no chart or river contribution, exactly as with a disabled river.
  let wet=false
  for(let j=2;j<nz-2&&!wet;j++)for(let i=2;i<nx-2;i++){
    const a=4*(i+j*nx)
    if(data[a]<data[a+1]){wet=true;break}
  }
  if(!wet)return null
  const power=new Float32Array(nx*nz)
  const {velocity,wake,flow}=driveWater(data,nx,nz,step,[a,b],source.scene.world,source.scene.solids,{power,guard:2})
  const breaking=[]
  for(let i=0;i<power.length;i++){
    if(power[i]>=.5)breaking.push([i,Math.round(power[i])])
  }
  writeFileSync(file,Buffer.from(data.buffer))
  return {file:basename(file),origin:[a,b],step,size:[nx,nz],velocity,wake,flow,breaking,fall:source.scene.world.river.fall}
}
// With no water chart, sample the same terrain used to seat objects. The
// atmosphere needs a broad datum for pooling, independent of fine foliage.
export function weatherGround({origin,width,length},height){
  const step=Math.max(2,Math.ceil(Math.max(width,length)/128))
  const size=[Math.ceil(width/step)+1,Math.ceil(length/step)+1]
  const heights=[]
  for(let j=0;j<size[1];j++)for(let i=0;i<size[0];i++){
    const h=height(origin[0]+Math.min(width,i*step),origin[1]+Math.min(length,j*step))
    assert(Number.isFinite(h),'Expected a finite terrain sample for dry weather')
    heights.push(Math.round(h*100)/100)
  }
  return {origin,step,size,heights}
}
export async function projection(products,delivery,dest,settings={}){
  const id=delivery.descriptor.id
  const bindings=json(join(delivery.dir,'bindings.json'))
  const basic=read(products,id,[0,0,0,0])
  assert.deepEqual(bindings.descriptor,basic.descriptor)
  const {scene}=basic,world=scene.world
  const {grid:{origin:[x0,z0],width,length}}=world
  const x1=x0+width,z1=z0+length
  const selected=settings.views??scene.views.filter(s=>!s.obstructed&&['Opening','Trail','Bend','Shingle','Woodland','Bank'].includes(s.name))
  if(!selected.length)selected.push(...scene.views.filter(s=>!s.obstructed))
  assert(selected.length,'Specify an unobstructed view in the game')
  const shots=selected.map(view=>shot(view,basic))
  const far=settings.far??410
  const general=(a,b)=>clamp(0,a+Math.min(56,(b-a)/2),b-Math.min(56,(b-a)/2))
  const cx=general(x0,x1),cz=general(z0,z1)
  const limits=settings.rect??[Math.max(x0+4,cx-40),Math.max(z0+4,cz-40),Math.min(x1-4,cx+40),Math.min(z1-4,cz+48)]
  assert(limits.length===4&&limits.every(Number.isFinite)&&limits[0]<limits[2]&&limits[1]<limits[3],'Invalid study area')
  const [L,T,R,B]=limits.map((v,i)=>i<2?Math.max(i?z0:x0,16*Math.floor((v-8)/16)):Math.min(i===2?x1:z1,16*Math.ceil((v+8)/16)))
  const bounds=[L,T,R,B],centres=[]
  for(let x=L;x<R;x+=16)for(let z=T;z<B;z+=16){
    if(boxDistance(limits,x+8,z+8)<2)centres.push([x+8,z+8])
  }
  assert(centres.length,'Study area outside populated world')
  const profiles=scene.game.delivery.devices
  const {device=Object.hasOwn(profiles,'mac')?'mac':Object.keys(profiles)[0],...options}=settings
  assert(Object.hasOwn(profiles,device),'Choose a device in the game budget')
  // Project once when two targets use the same compressed sources. A
  // fallback with a different storage format still gets its own fit.
  const textureMiB=Math.min(profiles[device].textureMiB,settings.textureMiB??Infinity)
  assert(Number.isFinite(textureMiB)&&textureMiB>0)
  const key=stamp([delivery.descriptor,limits,selected,options,textureMiB,bindings.hashes,fileHash(resolve(process.env.THRUM_COOK)),
    fileHash(join(tools,'plant-contact.mjs')),fileHash(join(tools,'bank-grain.mjs')),fileHash(join(tools,'survey-camera.mjs')),
    ...(bindings.embeds?[bindings.embeds]:[]),
    ...(settings.uplands!==undefined?['uplands.mjs','mountain-chart.mjs'].map(k=>fileHash(join(tools,k))):[]),
    ...[...(settings.surround?['surround.mjs']:[]),...(settings.escarpment?['escarpment.mjs','jointing.mjs','bedrock.mjs','plate-plan.mjs','mesh-contact.mjs']:[]),...(settings.inSitu?['in-situ.mjs']:[]),'exhibit.mjs','projection-store.mjs','mineral.mjs','scatter.mjs','meadow.mjs','stone-hull.mjs','land.mjs','formation.mjs','mineral-footing.mjs','neighbours.mjs','zones.mjs','reach.mjs','math.mjs','../world/terrain.mjs','impostor.mjs','crown-tiles.mjs','woodline.mjs','cohorts.mjs','plates.mjs','walk.mjs','banks.mjs','balance.mjs','twig-batches.mjs','cane-contact.mjs','slope-batches.mjs','ecology.mjs','holdfast.mjs','mesh.mjs','substrate.mjs','inclination.mjs','lens.mjs','integration/root-clearance.mjs','rigid.mjs','surface-tier.mjs','scarp-tier.mjs','burial.mjs','hills.mjs','apron.mjs','drape.mjs','litter-support.mjs','clast.mjs','spatial-batches.mjs','shed.mjs','wind.mjs','throat.mjs','pigment.mjs','cuticle.mjs','current.mjs','wake.mjs','wood.mjs','buttress.mjs','materials.mjs','fracture.mjs','joint-face.mjs','portable.mjs','occlusion.mjs','contact-rim.mjs','aperture.mjs','aperture-mask.mjs','light-banks.mjs','grounding.mjs','emergence.mjs','foot.mjs','../../viewers/grove/ridges.js','read.mjs','thrum.mjs'].map(k=>fileHash(join(tools,k)))])
  const destination=join(dest,id+'-'+key)
  return publishProjection(destination,!!settings.final,fileHead,async dir=>{
    const source=read(products,id,bounds,{rootFilter:()=>false})
    const now=join(dir,'source')
    mkdirSync(now,{recursive:true})
    const files=join(delivery.dir,'source')
    const plates={}
    for(const entry of readdirSync(files).sort()){
      assert.equal(fileHash(join(files,entry)),bindings.hashes[entry])
      if((settings.boulders||settings.escarpment)&&['gneiss-normal.linear.jpg','basalt-normal.linear.jpg'].includes(entry)){
        const name=entry.split('-normal')[0],colour=join(files,name+'.jpg')
        if(existsSync(colour)){
          plates[name]=await stoneDetail(colour,join(files,entry),join(now,name+'-normal.linear.png'))
          continue
        }
      }
      copyFileSync(join(files,entry),join(now,entry),constants.COPYFILE_FICLONE)
    }
    const motion=await motionMasks(source,bindings.entries,now,mesh)
    const coarse=(x,z)=>sample(source.data,world,x,z)
    const bedrock=mineralFooting(source)
    const relief=support(source,bounds)
    const outer=settings.apron===false?null:apron(world,bounds,coarse,{...settings.apron,edgeStep:source.scene.ground.step})
    const seat=outer?(x,z)=>x<L||x>R||z<T||z>B?outer.height(x,z):relief(x,z):relief
    if(bedrock){
      const base=support({...source,ground:bedrock.height},bounds)
      bedrock.project=(x,z)=>outer&&(x<L||x>R||z<T||z>B)?outer.height(x,z):base(x,z)
      bedrock.retained=[]
      source.bedrock=bedrock
    }
    const ridgeline=ridges(world,source.data.h,{section,noise,ramp,clamp,mix},scene.hinterland)
    const outskirts=woodline(scene,source.registry,ridgeline).filter(p=>boxDistance(limits,p.x,p.z)<=far)
    const mineral=rootBed(source.area,source.scene.ground.land)
    source.plates=mineral.plates
    source.hard=mineral.hard
    const scarp=settings.escarpment?outcrops(source,bedrock?.project??seat,settings.escarpment):null
    if(scarp?.tiles.size){
      source.scarp=scarp.field
      if(settings.escarpment.bed||source.plates)source.rockShelter=meshContact(scarp.tiles.values(),seat)
    }
    const trees=scarp?source.instances.filter(p=>!scarp.ids.has(p.id)):source.instances
    const stand={...source,instances:trees.concat(outskirts)}
    const {draws,stats,fitted,rootTraces,contacts,settled,rims,leafDrop}=residentStand(stand,bindings.entries,limits,dir,mesh,base,tone,far,seat,settings.drapedLeafLimit,settings.boulders,settings.staticDetail,settings.scatter?.needles)
    if(draws.some(d=>d.color==='lamella'))stats.collar=await harmonise(draws,now)
    stats.stoneDetail=plates
    if(plates.gneiss)for(const d of fitted){
      if(d.rough===.768&&d.normal==='gneiss-normal'&&d.matrix)d.rough=.773
    }
    source.rootTraces=rootTraces
    source.settled=settled
    source.rims=rims
    stats.outskirts=outskirts.length
    const profile=nav(source,dir,bounds,limits)
    const groundCover=settings.scatter?.grass||settings.scatter?.woodland
    if(groundCover)groundInputs(dir,source,profile)
    const cover=await makeScatter(dir,resolve(dest,'..'),settings.scatter,world.seed)
    stats.leafFall=leafDrop(cover)
    if(cover){
      const {version,total,bytes,largest,layer}=cover.product
      stats.scatter={version,total,bytes,largest,pages:layer.pages.length}
      source.patchContacts=patchContacts(cover)
    }
    if(contacts.length){
      source.patchContacts??=[]
      source.patchContacts.push({l:L,t:T,r:R,b:B,points:contacts})
    }
    const plains=[[x0,z0,x1,T],[x0,T,L,B],[R,T,x1,B],[x0,B,x1,z1]]
    let triangles=0
    const floor=[...fitted]
    if(scarp?.tiles.size){
      await stonePlate(source.kit,now)
      stats.escarpment=scarp.stats
      for(const {name,positions,indices,uv} of scarp.tiles.values()){
        triangles+=mesh(name,now,positions,indices,new Float32Array(uv))
        floor.push({...base(name,'scarp',[.218,.249,.273,1],plates.basalt ? .774 : .861),normal:'basalt-normal',relief:[1.28,.71]})
      }
    }
    if(draws.some(d=>d.mesh.startsWith('mesh-glass-'))){
      const raw=readFileSync(join(dir,'floor.f32'))
      const grid=new Float32Array(raw.buffer,raw.byteOffset,raw.length/4)
      const grade=(x,z)=>x<L||x>R||z<T||z>B?seat(x,z):floorAt(profile,grid,x,z)
      const coat=fitted.find(d=>d.mesh.startsWith('joint-')&&d.color==='stipe')
      const roots=coat&&footholds(profile.bounds,profile.player.stepHeight)
      stats.inclination=slopeBatches(dir,draws,floor,stand.registry,grade,mesh,undefined,stand.instances,roots,{
        cache:resolve(dest,'..','seating'),terrain:[delivery.descriptor,bounds,settings.apron]
      })
      if(roots){
        stats.holdfast=roots.emit((name,...shape)=>{
          triangles+=mesh(name,now,...shape)
          floor.push({...base(name,coat.color,[.284,.206,.143,1],.87),normal:coat.normal,relief:[.19,.57]})
        })
      }
      stats.mats=draws.length
    }
    if(bindings.civil){
      const {draws:structures,triangles:total}=bindings.civil
      floor.push(...structures)
      triangles+=total
      stats.construction={draws:structures.length,triangles:total,lots:bindings.civil.lots}
    }
    if(bindings.embeds){
      const {draws:props,triangles:total,meshCount,placements}=bindings.embeds
      floor.push(...props)
      triangles+=total
      stats.embeds={draws:props.length,triangles:total,meshCount,placements}
    }
    const landscape=settings.uplands===undefined?null:await uplands({
      world,kit:source.kit,outer,range:ridgeline,bounds,dir:now,normals:surfaceNormals,options:settings.uplands,
      heights:source.data.h,tint:groundTint(!!settings.fineSoil)})
    if(landscape){
      stats.uplands=landscape.stats
      source.uplands=landscape.blend
      source.snowLight=landscape.light
    }
    const horizon=name=>landscape?{...base(name,'uplands',landscape.light.tint,.926),
      normal:'gneiss-normal',relief:[2.78,.41]}:({...base(name,'gneiss',scene.canopy==='fir'?[.24,.301,.256,1]:[.318,.382,.378,1],.936),
      normal:'gneiss-normal',relief:[2.78,.53]})
    if(outer){
      stats.apron=outer.stats
      const publish=(name,...args)=>{
        triangles+=mesh(name,now,...args)
        floor.push(landscape||settings.surround?horizon(name):{...base(name,'gneiss',scene.canopy==='fir'?[.14,.18,.17,1]:[.36,.41,.38,1],.932),normal:'gneiss-normal',relief:[2.78,.53]})
      }
      const {positions:p,indices:i}=outer,uv=landscape?.chart.apron??new Float32Array(outer.uv)
      if(settings.staticDetail?.surveyError&&settings.staticDetail.extraMiB!==0){
        const n=surfaceNormals(p,i)
        for(const [j,ids] of sectors(p,i,limits,12).entries())publish('far-survey-'+j,...gather(p,uv,n,ids).args)
      }else publish('far-survey',p,i,uv)
    }else for(const [i,rect] of plains.entries()){
      if(rect[0]===rect[2]||rect[1]===rect[3])continue
      const name='far-'+i
      triangles+=grid(name,now,rect,2,coarse,3.8)
      floor.push(settings.surround?horizon(name):{...base(name,'gneiss',scene.canopy==='fir'?[.14,.18,.17,1]:[.36,.41,.38,1],.932),normal:'gneiss-normal',relief:[2.78,.53]})
    }
    const {pos,indices}=ridgeline
    const distantUV=landscape?.chart.ridges??(settings.surround?Float32Array.from({length:pos.length*2/3},(_,i)=>pos[3*Math.floor(i/2)+2*(i%2)]/3.8):null)
    const ridge=(name,...args)=>{
      triangles+=mesh(name,now,...args)
      floor.push(landscape||settings.surround?horizon(name):scene.hinterland?base(name,'ivory',[.071,.081,.099,1],.937):
        base(name,'gneiss',[.38,.49,.58,1],.935))
    }
    if(settings.staticDetail?.ridgeError&&settings.staticDetail.extraMiB!==0){
      // Accumulate on the intact range, then share normals along every cut.
      // The full ridge still carries the outer trees and the survey join.
      const n=surfaceNormals(pos,indices)
      const parts=sectors(pos,indices,limits)
      for(const [j,ids] of parts.entries())ridge('ridgeline-'+j,...gather(pos,distantUV,n,ids).args)
    }else ridge('ridgeline',pos,indices,distantUV)
    // Match the channels to the actual materials in this reach.
    const rock=scene.canopy==='parasol'?(source.maps.textures['basalt.jpg']?'basalt':'gneiss'):null
    source.mineralSurvey=mineralSurvey(source)
    const stone=!!(settings.fineSoil&&!rock&&source.maps.textures['gneiss.jpg']&&!source.rockShelter&&
      exposedFace(bounds,relief,z=>section(world,z).stage,scene.strata,source.mineralSurvey))
    const fine=settings.fineSoil
      ?await surfaceDetail(now,source.kit,!!source.maps.textures['needles.jpg'],1024,
        rock?{soil:rock,debris:'gneiss'}:{stone}):null
    const stones=Object.keys(stats.types).filter(k=>k.startsWith('rock-'))
    const gaps=settings.openings?await publishOpenings({...source,terrain:coarse},bounds,dir):null
    if(settings.inSitu){
      const raw=readFileSync(join(dir,'floor.f32'))
      const grid=new Float32Array(raw.buffer,raw.byteOffset,raw.length/4)
      const grade=(x,z)=>x<L||x>R||z<T||z>B?seat(x,z):floorAt(profile,grid,x,z)
      stats.inSitu=await growInSitu({
        source,dir,floor,draws,ground:grade,openings:gaps,
        limits,saveMesh:mesh,material:base,options:settings.inSitu
      })
      stats.mats=draws.length
    }
    if(settings.transmission||settings.inSitu){
      const foliageTransmission=foliageTransmissions()
      for(const d of draws){
        if(!d.transmission&&foliageTransmission[d.color])d.transmission=foliageTransmission[d.color]
      }
    }
    if(gaps){
      source.openings=gaps
      if(settings.openings!=='ground'){
        const file=join(dir,'plants.bin')
        const bins=splitBanks(draws,readFileSync(file),gaps,settings.openings)
        writeFileSync(file,bins.bytes)
        draws.splice(0,draws.length,...bins.draws)
        stats.mats=draws.length
        gaps.stats.groups=bins.summary
      }
    }
    if(settings.surround){
      const extension=surround(source,ridgeline,outer,limits,draws,dir,settings.surround)
      stats.surround=extension
      stats.instanceBytes+=extension.bytes
      stats.mats=draws.length
      stats.pieces+=extension.total
      stats.references+=extension.total
    }
    if(bedrock){
      const rows=bedrock.retained.sort(([a],[b])=>a<b?-1:a>b?1:0)
      assert.equal(new Set(rows.map(([id])=>id)).size,rows.length,'Double-counted a mineral placement')
      const cliffs=scarp&&[...scarp.tiles.values()].map(q=>[q.name,sha(JSON.stringify([q.positions,q.indices]))])
      stats.formation={pieces:rows.length,rigid:rows.filter(v=>Array.isArray(v[2])).length,
        transforms:sha(JSON.stringify(rows)),scarp:cliffs?sha(JSON.stringify(cliffs)):undefined,
        columns:scarp?.ids.size}
    }
    let crowns
    if(settings.crowns){
      const types=Array.from(new Set(draws.filter(d=>d.bank&&d.color==='vista')
        .map(d=>canopyId(d.mesh)).filter(type=>source.registry[type]?.canopy))).sort()
      if(types.length){
        const {gain,shadow,...layout}=settings.crowns
        const tables=await crownAtlas(source,now,types,layout,draws)
        crowns={tables,gain,shadow}
        stats.crowns={species:types.length,views:tables[types[0]].views.length,extent:tables[types[0]].atlas_extent_px}
      }
    }
    const boundTextures=new Set(fine?['fine-soil']:['gravel-normal','duff-normal','gneiss-normal'])
    for(const d of [...floor,...draws]){
      if(crowns&&d.bank&&d.color==='vista'&&crowns.tables[canopyId(d.mesh)])continue
      for(const id of [d.color,d.normal,d.mask,d.orm,d.emissive])if(id)boundTextures.add(id)
    }
    if(crowns){
      for(const table of Object.values(crowns.tables)){
        const family=table.family??'fir'
        boundTextures.add(family+'-colour')
        boundTextures.add(family+'-shape')
      }
    }
    for(const name of readdirSync(now)){
      if(/\.(png|jpg)$/.test(name)&&!boundTextures.has(identify(name)))unlinkSync(join(now,name))
    }
    const textures=await allocation(now,{textureMiB,cover:plannedCoverBytes(cover,settings.scatter)},settings.pixels)
    const surface=await groundTiles({source,dir:now,centres,relief,grid,bounds,pixels:textures.pixels,limits,packed:!!fine,stone:fine?.stone})
    triangles+=surface.triangles
    floor.push(...surface.draws)
    if(settings.staticDetail){
      const raw=readFileSync(join(dir,'floor.f32'))
      const ground={spec:profile,tiles:scarp?.tiles,heights:new Float32Array(raw.buffer,raw.byteOffset,raw.length/4)}
      stats.staticDetail=await surfaceTiers(now,floor,mesh,settings.staticDetail,limits,ground)
      triangles-=stats.staticDetail.burial?.triangles??0
      for(const id of Object.keys(stats.staticDetail.reports))await inspect(join(now,id+'-distance.glb'))
    }
    for(const [name,colour] of [['ivory.png','#ffffff'],['still.linear.png','#000000']]){
      await sharp({create:{width:8,height:8,channels:3,background:colour}}).png().toFile(join(now,name))
    }
    const water=world.river.enabled===false?null:bed(source,join(dir,'water.bin'),...chartFootprint(world,source.data.h,bounds,settings.waterBounds,settings.waterStep))
    for(const g of new Set([...floor,...draws.filter(q=>q.mesh.startsWith('insitu-'))].map(q=>q.mesh)))await inspect(join(now,g+'.glb'))
    const meshCount=readdirSync(now).filter(f=>f.endsWith('.glb')).length
    const textureCount=readdirSync(now).length-meshCount
    const expected=meshCount+textureCount*3
    const args={dir,expected,textureCount,meshCount}
    const publication=cook(args,resolve(process.env.THRUM_COOK),!!settings.final,join(dest,'..'))
    textures.payload=publication.profiles.ASTC4x4.payload
    textures.total=textures.payload+textures.cover
    requireValue(textures.total<=textures.limit,'Expanded study exceeds the receiving game texture budget','BUDGET_TEXTURE',
      'projection/textureMiB',textures.total,textures.limit,'Reduce texture sizes or narrow the projected area.',{unit:'bytes'})
    const config={crowns,fineSoil:!!fine,construction:scene.construction,extent:[1280,720],fps:30,settle:20,interval:12,
      temporal:'taau',sun:[(scene.sky.azimuth+360)%360,scene.sky.altitude],exposure:.17,shots,draws:[...floor,...draws],water}
    if(bindings.embeds?.lights?.length){
      config.lights=bindings.embeds.lights
      stats.embeds.lights=config.lights.length
    }
    if(landscape)config.uplands={bands:landscape.bands}
    if(!water)config.weatherGround=weatherGround(world.grid,seat)
    save(join(dir,'probe.json'),config)
    const receipts=Object.fromEntries(['probe.json','walk.json','floor.f32','plants.bin',...(stats.leafFall.leaves?['drifts.json']:[]),settings.final?'final-publication.json':'publication.json',...(water?['water.bin']:[]),...(settings.scatter?.needles?['needles.bin']:[]),...(groundCover?['habitat.json','habitat.rgba']:[]),...(gaps?['openings.linear.png']:[])].map(file=>[file,fileHash(join(dir,file))]))
    return {source:delivery.descriptor,openings:gaps?{encoding:gaps.encoding,...gaps.stats}:undefined,publication,settings:{far,bounds,limits,textureMiB},textures,fine,stones,stats,triangles,water,motion,tiles:surface.tiles,receipts}
  })
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [base,id,out]=process.argv.slice(2)
  const record=json(join(base,'thrum',id+'.json'))
  const {dir,publication,triangles,stats}=await projection(join(base,'products'),record,resolve(out))
  console.log(JSON.stringify({dir,generation:publication.generation,entries:publication.entries,triangles,draws:stats.mats,pieces:stats.pieces,roots:stats.contacts}))
}

