// The present low-level Thrum asset interface accepts uniform scale and
// clockwise yaw per instance. Keep the game data unchanged. The renderer
// chooses detail bands per view, including offscreen views and shadows.
import {join} from 'node:path'
import {json} from './files.mjs'
import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {clamp} from './math.mjs'
import {Matrix4,Euler,Vector3} from 'three'
import {contactRim} from './contact-rim.mjs'
import {canopyLevels,seatTrunk} from './grounding.mjs'
import {clusterBase,clusterGap} from './emergence.mjs'
import {seatFoot,gaps} from './foot.mjs'
import {roots} from './wood.mjs'
import {beds} from './slope-batches.mjs'
import {fallenNeedles} from './shed.mjs'
import {leafSurface,fallenBlade,needleSurface} from './drape.mjs'
import {caneContact} from './cane-contact.mjs'
import {settleLeaves} from './litter-support.mjs'
import {bankTwigs} from './twig-batches.mjs'
import {boulders,reductions,rigidShape} from './rigid.mjs'
import {SPECIES,ATLAS_GROUPS} from './species-registry.mjs'

const staticRough={
  wax:.49,pileus:.53,lamella:.67,fork:.77,stipe:.77,basalt:.861,riverstone:.768,stone:.768,
  bark:.897,pnwbark:.86,pnwleaves:.79,pnwforbs:.74,fir:.816,fern:.813,maple:.818,willow:.823,salal:.823,
  vista:.858,willowfall:.858,maplefall:.858,sward:.827,petal:.796,sorrel:.811,verge:.832,culm:.827,cane:.886
}
function speciesRoughness(type,mat){
  if(Object.hasOwn(staticRough,mat))return staticRough[mat]
  const kind=type.split('-')[0]
  const own=SPECIES[kind]
  const candidates=own?[own,...Object.values(SPECIES).filter(sp=>sp!==own)]:Object.values(SPECIES)
  for(const sp of candidates){
    if(sp.foliageMat===mat&&sp.roughness?.foliage!=null)return sp.roughness.foliage
    if(sp.accentMat===mat&&(sp.roughness?.accent??sp.roughness?.foliage)!=null)return sp.roughness.accent??sp.roughness.foliage
    if(sp.woodMat===mat&&sp.roughness?.wood!=null)return sp.roughness.wood
  }
  for(const [id,g] of Object.entries(ATLAS_GROUPS)){
    if(g?.rough!=null&&(g.material===mat||g.file.replace(/\.cutout\.png$/,'')===mat||id===mat))return g.rough
  }
  return .87
}

const degrees=180/Math.PI
export function prototypeRanges(type,ranges){
  if(/^rock-[0-5]$/.test(type))return [10,36,64]
  if(type.startsWith('rock-'))return [8,23,55]
  return ranges
}
// A compact Thrum foliage instance has one yaw and one scale. Resample
// actual underside points after this reduction. Horizontal rotting logs need
// their full orientation, so keep them as ordinary pitched mesh placements.
function checks(name,entry,models){
  if(entry.foot)return entry.foot
  const kind=name.split('-')[0]
  if(!/^(tuft|fern|salal|maple|willow|flower|sorrel|glass)-/.test(name)&&!Object.hasOwn(SPECIES,kind))return
  const mesh=models[entry.levels[0].name]
  const bins=new Map()
  for(const {material,attributes:{POSITION:p,TEXCOORD_0:uv,_WIND:w}} of mesh.parts){
    for(let i=0;i<p.length;i+=3){
      const x=p[i],y=p[i+1],z=p[i+2]
      // Only a rooted rachis or tiller belongs here. A cutout's outer
      // corners can be transparent and may extend far down a slope.
      const offset=4*i/3
      if(y>.0005||w[offset]||w[offset+1]||w[offset+2])continue
      if(material==='fern'&&Math.abs(uv[2*i/3]%.5-.25)>.02)continue
      if(material==='verge')continue
      if(Math.hypot(x,z)>.158)continue
      const k=Math.round(Math.atan2(z,x)*8/Math.PI)&15
      const score=Math.hypot(x,z)-y*1.6
      if(!bins.has(k)||score>bins.get(k)[0])bins.set(k,[score,[x,y,z]])
    }
  }
  return [...bins.values()].map(q=>q[1])
}
function fit(p,scale,points,ground,row,tilt=[0,0]){
  const rigid={...p,scale:[scale,scale,scale],tilt}
  const kind=p.asset.split('-')[0]
  const hard=/^(rock|column|stump|maple|willow)-/.test(p.asset)||SPECIES[kind]?.layer==='tree'
  const needed=hard?seatFoot(rigid,points,ground):Math.max(0,Math.max(...gaps(rigid,points,ground))+.002)
  const over=needed
  row.samples++
  if(over===0)return p.y
  row.reseated++
  row.maximumLowering=Math.max(over,row.maximumLowering)
  rigid.y=Math.fround(p.y-over)
  const sorted=gaps(rigid,points,ground).sort((a,b)=>a-b)
  const gap=p.asset.startsWith('rock')?sorted[Math.ceil(points.length*.82)-1]:sorted.at(-1)
  row.exposed+=Number(gap>.003)
  return rigid.y
}
export function boxDistance([l,t,r,b],x,z){
  return Math.hypot(x-clamp(x,l,r),z-clamp(z,t,b))
}
// Tinted mineral families compensate for a missing per-instance pigment
// in the current batch path. A variant keeps its lithology in every tier.
const gravelTones=[[.607,.64,.728],[.88,.81,.706],[.284,.326,.398],
  [.698,.557,.438],[.623,.63,.621],[.319,.414,.481]]
export function residentStand(source,entries,limits,dir,floorMesh,material,shade,far=430,surface=source.ground,limit=4500,solid=null,detail=null,streamNeedles=false){
  const stats={types:{},pieces:0,mats:0,references:0,trianglesByLevel:[],contacts:0}
  const draws=[],joints=new Map(),logs=[],rootTraces=[],settled=new Map()
  stats.seating={};stats.logs=0
  const bases=new Map()
  function seating(asset){
    return stats.seating[asset.split('-')[0]]??={samples:0,reseated:0,exposed:0,maximumLowering:0}
  }
  const byType=new Map(),fall=[],duff=[],contacts=[],rims=new Map()
  const drape=limit>0&&source.instances.filter(p=>fallenBlade(p.asset)&&boxDistance(limits,p.x,p.z)<=4).length<=limit
  const stems=new Map(source.scene.solids?.map(s=>[s.id,s.radius]))
  const pending=[]
  stats.rootStops=0
  function joint(p,canopy,hard){
    const radius=canopy.radius*p.scale[0]
    if(radius<(source.scene.canopy==='fir'?.123:.081))return
    const {model,trails,stops}=roots({...p,radius,hard,floor:source.scene.ground,player:source.scene.game?.player,stemRadius:stems.get(p.id)},surface,1)
    stats.rootStops+=stops
    rootTraces.push({x:p.x,y:p.y,z:p.z,radius,trails})
    for(const s of model.parts()){
      if(!s.i.length)continue
      const tile='joint-'+Math.floor(p.x/32)+'-'+Math.floor(p.z/32)+'-'+s.material
      if(!joints.has(tile))joints.set(tile,{positions:[],indices:[],uv:[],normals:[],surface:s.material})
      const {positions,indices,uv,normals}=joints.get(tile)
      const first=positions.length/3
      for(let j=0;j<s.p.length;j+=3)positions.push(s.p[j]+p.x,s.p[j+1]+p.y,s.p[j+2]+p.z)
      for(const index of s.i)indices.push(first+index)
      uv.push(...s.uv);normals.push(...s.n)
    }
    stats.contacts++
  }
  for(const p of source.instances){
    const e=source.registry[p.asset]
    if(!e||e.parent)continue
    const d=boxDistance(limits,p.x,p.z)
    const kind=p.asset.split('-')[0]
    const radius=e.canopy?far:Math.min(/^(willow|maple)-/.test(p.asset)||SPECIES[kind]?.layer==='tree'?126:32,e.ranges.at(-1)*p.range)
    if(d>radius)continue
    const s=p.scale
    const scale=e.canopy?Math.sqrt(s[1]*s[0]):Math.cbrt(s[0]*s[1]*s[2])
    if(p.asset==='litter-5'){
      if(d<=2)duff.push({p,name:e.levels.at(streamNeedles?0:-1).name})
      continue
    }
    if(drape&&fallenBlade(p.asset)){
      // Both versions carry the same petiole, contact, scale and curl.
      // Choose how much of that curve the game needs to tessellate.
      const level=detail?.leafLevel??0
      assert(Number.isSafeInteger(level)&&level>=0&&level<=1)
      if(d<=4)fall.push({p,name:e.levels[Math.min(level,e.levels.length-1)].name})
      continue
    }
    if(e.bole){
      const m=new Matrix4().makeRotationFromEuler(new Euler(p.tilt[0],p.yaw,p.tilt[1],'ZXY'))
      if(Math.max(...s)-Math.min(...s)>.0005)throw Error('Rigid placement stretched before publication '+p.id)
      m.multiply(new Matrix4().makeScale(scale,scale,scale)).setPosition(p.x,p.y,p.z)
      const matrix=Array.from({length:4},(_,j)=>m.elements.slice(4*j,4*j+4))
      const mesh=e.levels[d>6?2:e.bole.washed&&d===0?0:1].name
      for(const q of entries[mesh]){
        const tint=shade(source.models[mesh],p.asset,q.material).map((v,i)=>i===3?v:clamp(v*p.tone))
        logs.push({...material(q.key,q.color||'ivory',tint,e.bole.washed?.892:.87),normal:q.normal??undefined,matrix})
      }
      stats.logs++
      continue
    }
    let stemY
    if(e.canopy&&!p.outside){
      // A uniform instance on Thrum has a different footprint from the
      // authored anisotropic one. Use the actual packed yaw, scale and floor.
      if(!bases.has(p.asset))bases.set(p.asset,canopyLevels(source.models,e))
      const q=Math.fround(scale),yaw=-Math.fround(-p.yaw*degrees)/degrees
      const stem={...p,y:surface(p.x,p.z)-.031,scale:[q,q,q],yaw,tilt:[0,0]}
      stemY=Math.fround(seatTrunk(stem,bases.get(p.asset),source.scene.ground,surface,seating(p.asset)))
      if(d<=5)pending.push([{...stem,y:stemY},e])
    }
    if(!byType.has(p.asset))byType.set(p.asset,[])
    byType.get(p.asset).push({p,scale,stemY,distance:d/scale})
    stats.pieces++
  }
  const twigs=bankTwigs(byType,source.registry,surface,56,source.models)
  const errors=new Map()
  if(twigs.stats.count||twigs.stats.cones)stats.woodOnGround=twigs.stats
  const promoted=boulders(byType,solid)
  const retained=source.bedrock?.retained
  const direct=[]
  stats.boulders={count:promoted.size,models:{}}
  const bytes=Buffer.alloc((stats.pieces-promoted.size-twigs.stats.rigid)*28)
  let k=0
  for(const [type,all] of byType){
    const plants=[]
    const e=source.registry[type],start=k
    // A band for low flowers should never have to scan the entire forest.
    // Order by distance from the playable rectangle in object space. Include
    // a conservative frustum margin for landscape lenses and reflected views.
    all.sort((a,b)=>a.distance-b.distance)
    const [min,max]=e.levels[0].bounds
    const height=Math.max(.025,max[1]-min[1])
    // These are reference distances for a unit-size prototype. The host
    // switches on projected pixels, which already include each instance's
    // scale. A taller neighbour must not move this plant's LOD boundary.
    const ranges=prototypeRanges(type,e.ranges)
    const pivot=e.canopy?Math.min(2,height*.16):height*.35
    const base=clusterBase(type,e,source.models)
    const points=base?null:checks(type,e,source.models)
    const row=seating(type)
    for(const node of all){
      const {p,scale}=node
      // Outside the high mesh the displayed height blends back into the survey.
      // Carry each plant's original soil offset across that transition too.
      const formed=source.bedrock?.ids.has(p.id)
      const local=formed?source.bedrock.project:surface
      const floor=formed?source.bedrock.height:source.ground
      const here=p.outside?p.y:local(p.x,p.z)
      const plant={...p,y:e.canopy?here-.031:here+(p.y-floor(p.x,p.z))}
      const tilt=promoted.has(p.key)?p.tilt:undefined
      const wood=twigs.fitted.get(p.key)
      let y=node.stemY??wood?.pose.y??(points?.length?fit(plant,scale,points,local,row,tilt):plant.y)
      if(base){
        const pose={...plant,y,scale:[scale,scale,scale],tilt:tilt??[0,0]}
        const high=clusterGap(base,pose,source.scene.ground,local)
        row.samples++
        if(high>-.002){
          const extra=high+.002
          y=Math.fround(y-extra)
          row.reseated++
          row.maximumLowering=Math.max(extra,row.maximumLowering)
          if(high+(y-pose.y)>.0002)row.exposed++
        }
      }
      if(/^(?:willow|maple|salal)-/.test(type)&&node.distance<2.1){
        const part=source.models[e.levels[0].name].parts.find(q=>q.material==='cane')
        if(part)contacts.push(...caneContact(part,{x:p.x,z:p.z,y,scale,yaw:p.yaw},surface))
      }
      // Follow the full fitted pose, including the tilt of a large rigid
      // boulder. The fine ground sees a seam along the actual contact,
      // not a large shadow orthogonal to the pivot.
      if(type.startsWith('rock-')&&scale>.034&&node.distance<=15){
        const m=new Matrix4().makeRotationFromEuler(new Euler(tilt?.[0]??0,p.yaw,tilt?.[1]??0,'ZXY'))
          .scale(new Vector3(scale,scale,scale)).setPosition(p.x,y,p.z)
        const part=source.models[e.levels[0].name].parts[0]
        const rim=contactRim(part,m,surface)
        if(rim)rims.set(p.key,rim)
      }
      if(wood)settled.set(p.key,wood.pose)
      if(drape&&type.startsWith('rock-')&&boxDistance(limits,p.x,p.z)<=4.5+2*scale){
        settled.set(p.key,{asset:type,x:p.x,y,z:p.z,yaw:p.yaw,tilt:tilt??[0,0],scale:[scale,scale,scale]})
      }
      if(wood?.rigid){
        const levels=e.levels.map(l=>entries[l.name])
        for(const part of levels[0]){
          const materialId=part.material,lookup=type+'-'+materialId
          if(!errors.has(lookup))errors.set(lookup,reductions(e.levels.map(l=>source.models[l.name].parts.find(q=>q.material===materialId))))
          const names=levels.map(l=>l.find(q=>q.material===materialId).key)
          const shape=rigidShape(errors.get(lookup),names,{...wood.pose,scale},3.4)
          const tint=shade(source.models[e.levels[0].name],type,materialId).map((v,i)=>i===3?v:clamp(v*p.tone))
          const d={...material(part.key,part.color??'ivory',tint,.891),...shape}
          if(part.normal)Object.assign(d,{normal:part.normal,relief:[.24,.57]})
          direct.push(d)
        }
        continue
      }
      if(promoted.has(p.key)){
        const levels=e.levels.map(l=>entries[l.name])
        assert(levels.every(q=>q.length===1&&q[0].material==='riverstone'))
        const report=stats.boulders.models[type]??=reductions(e.levels.map(l=>source.models[l.name].parts[0]))
        const keys=levels.map(([q])=>q.key),part=levels[0][0]
        const tint=shade(source.models[e.levels[0].name],type,part.material)
          .map((v,i)=>i===3?v:clamp(v*p.tone))
        const shape=rigidShape(report,keys,{x:p.x,y,z:p.z,yaw:p.yaw,scale,tilt},solid.pixel??4)
        if(formed)retained.push([p.id,type,shape.matrix.flat().map(Math.fround)])
        // The baked triplanar colour has a per-stone unwrap. Reuse an
        // existing tiling detail normal in world metres on rigid draws.
        direct.push({...material(part.key,part.color,tint,.768),...shape,normal:'gneiss-normal',relief:[.71,.89]})
        continue
      }
      plants.push(node)
      const offset=28*k++
      bytes.writeBigUInt64LE(BigInt(p.key),offset)
      for(const [i,n] of [p.x,y,p.z,scale,-(wood?.pose.yaw??p.yaw)*degrees].entries())bytes.writeFloatLE(n,offset+8+i*4)
      if(formed)retained.push([p.id,type,bytes.subarray(offset,offset+28).toString('hex')])
    }
    stats.types[type]=all.length
    for(const [level,detail] of e.levels.entries()){
      // Keep the near river stones rounded when walking or wading. Small
      // stones alone made the shore silhouette flicker into facets.
      const band=[height,pivot,level?ranges[level-1]:0,ranges[level]]
      const radius=2.5*band[3]+height*2
      let length=plants.length
      while(length&&plants[length-1].distance>radius)length--
      if(!length)continue
      // Relative variation follows projected scale. A tree's materials must
      // choose the same band, so keep the reference axis identical.
      for(const part of entries[detail.name]){
        const {key,color,material:s,windTexture,cutoff}=part
        // The leaf studies already carry base colour and age. Preserve
        // their veins in backlight in the absence of leaf transmission.
        const broad=type.startsWith('salal-')&&(s==='salal'||s==='verge')
        const tint=s==='vista'&&type.startsWith('fir-')?[.26,.28,.31,1]:broad?[.915,.953,.972,1]:
          part.pigmented?[1,1,1,1]:shade(source.models[detail.name],type,s)
        if(source.scarp&&s==='basalt')for(let k=0;k<3;k++)tint[k]*=[.28,.31,.34][k]
        if(/^rock-[0-5]$/.test(type)){
          const tone=gravelTones[Number(type.slice(5))]
          for(let k=0;k<3;k++)tint[k]*=tone[k]
        }
        // Keep authored roughness. The current foliage pipeline samples no
        // detail normals even when bound. Leave them in the source kit.
        const rough=speciesRoughness(type,s)
        const g={...material(key,color??'ivory',tint,rough),
          mask:windTexture??'still',cutout:cutoff!=null,wind:windTexture?[1.6,.65]:[0,0],
          bank:[start,length],band,shadow:type.startsWith('rock-')?level===0:!!(e.canopy||height>.52)}
        draws.push(g)
        stats.mats++;stats.references+=length
        stats.trianglesByLevel[level]=(stats.trianglesByLevel[level]??0)+part.triangles*length
      }
    }
  }
  assert(direct.length>=promoted.size+twigs.stats.rigid)
  assert.equal(k+promoted.size+twigs.stats.rigid,stats.pieces)
  writeFileSync(join(dir,'plants.bin'),bytes)
  // Settle every mineral first. Authoring reserves cover the ancient
  // footprint. A projection can also expose talus and recent river stones.
  if(pending.length){
    const deposits=[...draws,...direct].filter(d=>/^mesh-(?:column|rock-[6-9])-/.test(d.mesh))
    const rock=beds(dir,deposits,bytes,surface)
    const hard=(x,z)=>source.hard?.(x,z)||source.rockShelter?.(x,z)>.24||rock(x,z)>surface(x,z)+.006
    for(const [p,canopy] of pending)joint(p,canopy,hard)
  }
  let triangles=0
  // Needle geometry seeds the same stream as the gravel. Defer light
  // debris until the mineral shapes in those pages are known.
  function leafDrop(cover){
    let rest
    if(fall.length){
      const anchors=source.area?json(join(source.area,'recipe.json')).recipe.anchors??[]:[]
      const keep=new Set([...(source.scene.protected??[]),...anchors.map(q=>q[0])])
      rest=settleLeaves(source.models,source.registry,settled,fall,surface,keep,cover)
    }
    const drifts=leafSurface(fall,source.models,surface,dir,floorMesh,material,detail?.leafBatches,rest)
    if(fall.length)writeFileSync(join(dir,'drifts.json'),JSON.stringify(drifts.lookup))
    fitted.splice(logs.length+direct.length,0,...drifts.draws)
    return drifts.stats
  }
  const loose=streamNeedles?fallenNeedles(duff,source.models,surface,dir)
    :needleSurface(duff,source.models,surface,dir,floorMesh,material)
  stats.needleFall=loose.stats
  const fitted=[...logs,...direct,...loose.draws]
  for(const [name,q] of joints){
    triangles+=floorMesh(name,join(dir,'source'),q.positions,q.indices,new Float32Array(q.uv),new Float32Array(q.normals))
    const {surface}=q
    const tint=surface==='moss'?[.465,.577,.362,1]:surface==='bark'?[.348,.307,.251,1]:[.229,.207,.173,1]
    fitted.push({...material(name,surface,tint),normal:surface+'-normal',relief:[.8,.66]})
  }
  return {draws,contacts,settled,rims,leafDrop,stats:{...stats,rockContacts:rims.size,canePoints:contacts.length,rootTriangles:triangles,instanceBytes:bytes.length},fitted,rootTraces}
}
