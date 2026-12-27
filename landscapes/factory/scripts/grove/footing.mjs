// Revisit a difficult hillside from a fresh game without moving the trees.
// Select against the actual uncorrected carrier used for Thrum instances.
// Include solid lower-detail stems in the search as well as the nearest one.
import {join,resolve} from 'node:path'
import {existsSync,mkdirSync} from 'node:fs'
import assert from 'node:assert/strict'
import {Matrix4,Vector3} from 'three'
import {read} from './read.mjs'
import {scout} from './scout.mjs'
import {lineOfSight} from './sight.mjs'
import {footing as canStand} from './ramble.mjs'
import {json,save,stamp} from './files.mjs'
import {canopyLevels,rimHeight} from './grounding.mjs'

export function difficultFoot(source,id){
  const {scene,models,ground,instances,registry}=source
  const bases=new Map(),pose=new Matrix4(),scale=new Vector3()
  let worst
  for(const p of instances){
    if(id&&id!==p.id&&id!==p.key)continue
    const entry=registry[p.asset]
    if(!entry.canopy)continue
    if(!bases.has(p.asset))bases.set(p.asset,canopyLevels(models,entry))
    const {x,z}=p,y=ground(x,z)-.031
    const s=Math.fround(Math.sqrt(p.scale[1]*p.scale[0]))
    const angle=Math.fround(p.yaw*180/Math.PI)*Math.PI/180
    pose.makeRotationY(angle).scale(scale.setScalar(s)).setPosition(x,y,z)
    for(const [lod,edges] of bases.get(p.asset).entries()){
      if(!edges)continue
      const {high,at}=rimHeight(edges,pose,scene.ground,ground)
      if(!worst||high>worst.rawGap){
        worst={id:p.id,key:p.key,asset:p.asset,lod,pivot:[x,y,z],extent:s*entry.radius,rawGap:high,at}
      }
    }
  }
  assert(worst,'Select a canopy tree or parasol from this build')
  return worst
}

export function approach(target,ground,eyeHeight=1.65,hidden=()=>false){
  const {pivot:[x,,z],extent,at:[u,,v],rawGap:h}=target
  const r=Math.max(.08,extent,Math.hypot(u-x,v-z))
  const a=Math.atan2(v-z,u-x)
  const focus=[u,ground(u,v)+Math.max(r*.39,h*.64),v]
  const samples=[]
  // Locate the camera on the exposed side. Back away before reducing the
  // field of view, and use the terrain along each ray to clear convex banks.
  const view=(name,yaw,distance,above,fov,look=focus,elevation=-Infinity)=>{
    let best
    // First preserve the authored angle. Where a cap or slope occludes it,
    // try a shorter ray below the canopy before orbiting the same height.
    const options=name==='overhead'?[1,.77,.57,1.3,.41]:[1,.8,1.3]
    for(const delta of [0,18,-18,36,-36]){
      const angle=a+(yaw+delta)*Math.PI/180
      for(const size of options){
        const d=distance*size
        const left=look[0]+d*Math.cos(angle),top=look[2]+d*Math.sin(angle)
        const floor=ground(left,top)
        let eyeY=Math.max(floor+Math.max(.09,above*size),look[1]+d*elevation)
        // A ray clearing a steep slope can still put a corner of the near
        // plane under the ground. Include the 10 cm near frustum.
        for(const i of [-.16,0,.16])for(const j of [-.16,0,.16])
          eyeY=Math.max(eyeY,ground(left+i,top+j)+.13)
        for(let i=1;i<32;i++){
          const t=i/32
          const h=ground(look[0]+t*(left-look[0]),look[2]+t*(top-look[2]))
          eyeY=Math.max(eyeY,look[1]+(h+.025-look[1])/t)
        }
        const reach=Math.hypot(d,eyeY-look[1])
        let obstructed=0
        const count=Math.ceil(reach/.088)
        for(let i=0;i<count;i++){
          const t=i/count
          if((1-t)*reach<Math.max(.43,r*1.35))break
          const x=left+(look[0]-left)*t,z=top+(look[2]-top)*t
          const y=eyeY+(look[1]-eyeY)*t
          if(hidden(x,y,z,.067,true))obstructed++
        }
        const fraction=obstructed/count
        const rank=obstructed*.088+.11*Math.abs(Math.log(size))+.004*Math.abs(delta)
        if(!best||rank<best.rank)best={rank,name,eye:[left,eyeY,top],at:look,fov,height:eyeY-floor,obstruction:fraction,delta,size}
        if(rank===0)break
      }
      if(best.rank===0)break
    }
    const {rank,...pose}=best
    samples.push(pose)
  }
  view('foot',0,.76+1.9*r,.12,58)
  view('left',-57,.72+1.6*r,.22,46)
  view('right',56,.72+1.6*r,.22,46)
  view('contact',-14,.51+r,.09,32,focus,.11)
  view('shoulder',7,1.58+2*r,eyeHeight,52)
  view('overhead',-18,1.12+r,3.8+3*r,56,focus,2.65)
  view('cross-slope',82,2.85+r*2,eyeHeight,48,focus,.12)
  view('slope',11,4.23+5*r,eyeHeight,62,[x,ground(x,z)+1.4*r,z])
  return samples
}

// Diagnostic cameras can float beside a cliff. The interactive opening
// must belong to a person who could actually stand there. Score sight of
// the subject through terrain separately from the player's collision rules.
export function lookout(ground,clearance,player,river,rect,target,hidden=()=>false){
  const [l,t,r,b]=rect,{radius,maxGrade=1,eyeHeight}=player
  const [u,,v]=target.pivot
  const at=[u,ground(u,v)+Math.max(.7,target.extent*1.5),v]
  const margin=radius+.08
  let best
  for(let x=Math.ceil((l+margin)*3)/3;x<r-margin;x+=1/3){
    for(let z=Math.ceil((t+margin)*3)/3;z<b-margin;z+=1/3){
      const d=Math.hypot(x-u,z-v)
      if(d<1.6||d<target.extent*3)continue
      const floor=ground(x,z)
      if(river.enabled!==false&&floor<(river.datum??0)-z*river.fall-.007)continue
      if(!canStand(ground,[x,z],[x,z],radius,.94*maxGrade))continue
      const space=clearance(x,z)
      if(space<margin)continue
      const eye=[x,floor+eyeHeight,z]
      const tilt=(at[1]-eye[1])/d
      const rank=Math.abs(d-4.1)+Math.abs(tilt)*3+2*Math.max(0,1.05-space)
      if(best&&rank>=best.score)continue
      let obstruction=0
      for(let i=1;i<32;i++){
        const s=i/32,a=x+(u-x)*s,c=z+(v-z)*s
        obstruction=Math.max(obstruction,ground(a,c)+.1-((1-s)*eye[1]+s*at[1]))
        if(d*(1-s)>target.extent*2+.28){
          if(clearance(a,c)<.15)obstruction=Math.max(.15,obstruction)
          if(hidden(a,(1-s)*eye[1]+s*at[1],c,.077,true))obstruction+=.035
        }
      }
      const score=rank+obstruction*24
      if(!best||score<best.score)best={score,eye,at,fov:57,name:'player',height:eyeHeight,obstruction}
    }
  }
  assert(best,'No safe opening near this trunk. Select a tree on walkable terrain.')
  return best
}

export function footing(root,base,world,id,file){
  const s=read(join(base,'products'),world,[0,0,0,0])
  const target=difficultFoot(s,id)
  const hidden=lineOfSight({dir:s.kit,registry:s.registry,models:s.models},s.area,s.scene.stream.names,
    {layout:s.scene.layout,page:s.detail.page})
  const samples=approach(target,s.ground,s.scene.game?.player?.eyeHeight,hidden)
  const [x,,z]=target.pivot,{origin:[l,t],width,length}=s.scene.world.grid
  const rect=[Math.max(l,Math.floor(x)-19),Math.max(t,Math.floor(z)-19),
              Math.min(l+width,Math.ceil(x)+19),Math.min(t+length,Math.ceil(z)+19)]
  const path=file?resolve(file):join(root,'world',world+'.thrum.json')
  const config=file||existsSync(path)?json(path):{}
  const {world:spec,layout,game}=s.scene
  const {clearance}=scout(spec,layout,{height:s.ground,page:s.detail.page},spec.seed,game.player)
  const opening=lookout(s.ground,clearance,game.player,spec.river,rect,target,hidden)
  samples.push(opening)
  const {eye,at,fov}=opening
  const dx=at[0]-eye[0],dz=at[2]-eye[2]
  const view={name:'Footing',x:eye[0],eyeY:eye[1],z:eye[2],fov,
    yaw:Math.atan2(dx,-dz)*180/Math.PI,pitch:Math.atan2(at[1]-eye[1],Math.hypot(dx,dz))*180/Math.PI}
  config.projection={...config.projection,rect,views:[view]}
  config.opening={name:view.name}
  delete config.visit
  delete config.looks
  const data={world,target,build:s.descriptor,renderer:'Diagnostic cameras for Thrum',fps:30,samples}
  const out=join(base,'checks',world,'footing-'+stamp([config,data]))
  const settings=join(out,'settings.json'),views=join(out,'views.json')
  mkdirSync(out,{recursive:true})
  save(settings,config)
  save(join(out,'angles.json'),data)
  save(views,{world,motion:'angles.json',frames:samples.map((_,i)=>i)})
  return {out,settings,views,rect,target,opening,meaning:'rawGap is the predicted opening before fitting, in metres. Verify the adjusted geometry in the game.'}
}
