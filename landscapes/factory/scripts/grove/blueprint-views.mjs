// A measured view of the graded metre survey before population. All poses
// use the game's +Y up, -Z forward and vertical field of view. There are
// no generated plants, simulated waves, or mountains beyond the survey.
import {join,dirname,resolve} from 'node:path'
import {existsSync} from 'node:fs'
import sharp from 'sharp'
import {clamp,mix,ramp} from './math.mjs'
import {featureDistance,layoutFor} from './layout.mjs'
import {zoneEdge} from './zones.mjs'
import {sample} from './survey.mjs'
import {shot} from './survey-camera.mjs'
import {json,fileHash,stamp,tools} from './files.mjs'
import {planEmbeds,seatEmbeds} from './embed-plan.mjs'
import {requireValue} from './problems.mjs'
import {target,lens,terrainLight,terrainPass,propPass,shadows} from './survey-render.mjs'

const width=1024,height=576
const sky=[232,235,227],high=[154,180,185]
const stone=[239,228,205],timber=[186,113,68],path=[235,157,48],shelf=[220,98,57],pool=[55,139,152],shoal=[155,214,205]
const opening=[157,189,129],boundary=[95,122,76]
const byte=n=>clamp(Math.round(n),0,255)

// The overlay uses the layout itself. Don't infer a route from the
// incline, a texture colour or the position of the observing camera.
function overlay(scene){
  const {world,data:{rows},summary:{bounds}}=scene
  const {nearest,footprints,sites}=layoutFor(world)
  const features=scene.summary.features??[]
  const openings=sites.filter(f=>f.kind==='meadow'||f.kind==='sightline')
    .concat(features.filter(f=>f.kind==='clearing'))
  const zones=features.filter(f=>f.kind==='zone').map(zoneEdge)
  const legacy=world.trail&&world.trail.enabled!==false,half=world.trail?.width/2
  const marked=!!world.paths?.length
  return (x,z,mark)=>{
    mark.zone=Infinity
    let edge=Infinity
    for(const f of footprints)edge=Math.min(edge,featureDistance(f,x,z))
    if(edge<=0){
      mark.edge=edge
      return shelf
    }
    const pad=edge
    if(legacy){
      const offset=clamp(z-bounds[1],0,rows.length-1)
      const j=Math.min(rows.length-2,Math.floor(offset))
      edge=Math.abs(x-mix(rows[j].path,rows[j+1].path,offset-j))-half
    }else edge=Infinity
    if(marked)edge=Math.min(edge,nearest(x,z,true)?.edge??Infinity)
    mark.edge=edge
    if(edge<=0)return path
    edge=Math.min(edge,pad)
    for(const f of openings)edge=Math.min(edge,featureDistance(f,x,z))
    mark.edge=edge
    if(edge<=0)return opening
    for(const distance of zones){
      const d=distance(x,z)
      mark.zone=Math.min(mark.zone,Math.abs(d+.105))
    }
    return mark.zone<=.105?boundary:stone
  }
}

export function paintView(scene,camera,w=width,h=height,screen=target(w*3,h*3)){
  // Three samples per axis retain an exact centre for object counts.
  // Shade the other eight only at silhouettes, surface breaks or ink.
  const stride=w*3,rows=h*3
  const eye=lens(screen,camera),{owner,depth,values}=screen
  owner.fill(0)
  depth.fill(0)
  terrainPass(scene,eye)
  propPass(scene,eye)
  if(scene.summary.water.enabled)terrainPass(scene,eye,true)
  const rgb=Buffer.alloc(w*h*3)
  const counts={sky:0,ground:0,water:0,path:0,footprint:0,opening:0,zoneEdge:0,structures:0}
  const objects=new Uint32Array(scene.placements.length)
  const at=[0,0,0],material=overlay(scene)
  const {world,data}=scene,mark={edge:0,zone:0},right=[0,0,0],below=[0,0,0]
  // A ten-metre survey grid. Constrain the stroke width in pixels and
  // fade the line before it aliases on slopes at grazing incidence.
  const grid=(value,scale)=>{
    if(scale>.75)return 0
    const d=Math.abs(value-Math.round(value*.1)*10)
    return (1-ramp(.14,1.12,d/Math.max(.0001,scale)))*(1-ramp(.13,.75,scale))
  }
  const sum=[0,0,0]
  function paint(i,j,k,centre){
    const id=owner[k]
    if(!id){
      const blend=ramp(.64,-.16,j/rows)
      for(let f=0;f<3;f++)sum[f]+=mix(sky[f],high[f],blend)
      if(centre)counts.sky++
      return false
    }
    const [x,y,z]=eye.point(at,i,j,depth[k])
    const shade=scene.shadow(x,y,z),mist=.83*(1-Math.exp(-.0043/depth[k]))
    let light=values[k]
    const pixel=3/(depth[k]*eye.f)
    let edge=false,zone=0
    let rim=0,ink=0
    let colour
    if(id===1){
      colour=material(x,z,mark)
      if(pixel<.45&&i+3<stride&&j+3<rows&&owner[k+3]===1&&owner[k+3*stride]===1){
        eye.point(right,i+3,j,depth[k+3])
        eye.point(below,i,j+3,depth[k+3*stride])
        const sx=Math.abs(x-right[0])+Math.abs(x-below[0]),sz=Math.abs(z-right[2])+Math.abs(z-below[2])
        const line=Math.max(grid(x,sx),grid(z,sz))
        light*=1-.175*line
        const size=Math.max(sx,sz)
        edge=Math.abs(mark.edge)<Math.min(.6,size)
        if(colour!==stone&&colour!==boundary)ink=(1-ramp(.016,.052+size,-mark.edge))*(1-ramp(.08,.72,size))
        if(mark.zone<1){
          const s=.62*size
          zone=(1-ramp(.105-s,.105+s,mark.zone))*(1-ramp(.25,.97,size))
        }
      }
      if(centre){
        if(colour===path)counts.path++
        else if(colour===shelf)counts.footprint++
        else if(colour===opening)counts.opening++
        else if(colour===boundary)counts.zoneEdge++
        else counts.ground++
      }
      if(colour===boundary)colour=stone
    }else if(id===2){
      if(centre)counts.water++
      colour=pool
      const waterDepth=Math.max(0,y-sample(data,world,x,z))
      rim=.78*(1-ramp(.023,.87,waterDepth))+.22*(1-ramp(.017,.132,waterDepth))
      light=.86+.11*ramp(2,45,1/depth[k])
    }else{
      if(centre){
        counts.structures++
        objects[id-3]++
      }
      colour=timber
    }
    for(let f=0;f<3;f++){
      const glow=light*(1-shade*(.53-.08*f))
      const base=zone?mix(colour[f],boundary[f],zone):colour[f]
      const hue=mix(mix(base,shoal[f],rim),sky[f],.76*ink)
      const face=hue*(.18+.91*glow)+(f*12-7)*(1-glow)
      sum[f]+=mix(face,sky[f],mist)
    }
    return edge
  }
  const taps=[-stride-1,-stride,1-stride,-1,1,stride-1,stride,stride+1]
  function mixed(k){
    const id=owner[k],q=depth[k],l=values[k]
    for(const offset of taps){
      const t=k+offset
      if(owner[t]!==id||id&&(Math.abs(q-depth[t])>q*.04||Math.abs(l-values[t])>.055))return true
    }
    return false
  }
  for(let j=1,p=0;j<rows;j+=3)for(let i=1;i<stride;i+=3,p+=3){
    const k=j*stride+i
    sum[0]=sum[1]=sum[2]=0
    const edge=paint(i,j,k,true)||mixed(k)
    if(edge)for(let v=-1;v<=1;v++)for(let u=-1;u<=1;u++){
      if(u||v)paint(i+u,j+v,k+u+stride*v,false)
    }
    for(let f=0;f<3;f++)rgb[p+f]=byte(sum[f]/(edge?9:1))
  }
  const visible=[]
  for(const [i,pixels] of objects.entries())if(pixels)visible.push({id:scene.placements[i].id,pixels})
  return {rgb,counts,visible}
}

function cameras(land,root,settings,engine){
  const file=settings?resolve(settings):join(root,'world',land.spec.id+'.thrum.json')
  let rows
  if(settings||engine==='thrum'&&existsSync(file)){
    const input=json(file)
    rows=Array.isArray(input)?input:input?.projection?.views
  }
  if(rows===undefined&&!settings)rows=land.world.views
  const advice='Use a nonempty camera array or a Thrum settings file with projection.views.'
  requireValue(Array.isArray(rows)&&rows.length,advice,'SURVEY_VIEW','views',rows?.length,null,advice)
  return rows
}

export async function planViews(chart,land,{root,file,profile,settings}){
  const {world,data,summary}=chart,{bounds:[l,t,r,b]}=summary
  const ground=(x,z)=>sample(data,world,x,z)
  const source={scene:{world},ground}
  const shots=cameras(land,root,settings,profile.engine).map((view,i)=>{
    const {name,x,z,height,eyeY,yaw,pitch,fov=58}=view??{}
    const how='Use a named camera inside the survey with height, yaw, pitch and a vertical field of view.'
    requireValue(typeof name==='string'&&name.trim()&&[x,z,pitch,yaw,fov].every(Number.isFinite)&&
      x>=l&&x<=r&&z>=t&&z<=b&&Math.abs(pitch)<90&&fov>0&&fov<180&&
      (eyeY===undefined?Number.isFinite(height)&&height>0:Number.isFinite(eyeY)),
      how,'SURVEY_VIEW','views/'+i,view,summary.bounds,how)
    const camera=shot(view,source)
    const {at,eye}=camera
    requireValue(Math.hypot(at[0]-eye[0],at[2]-eye[2])>0&&Number.isFinite(1/Math.tan(fov*Math.PI/360)),
      'Camera direction or field of view is too small to resolve.','SURVEY_VIEW','views/'+i,view,null,how)
    return camera
  })
  const {embeds,lines,walkways}=layoutFor(world)
  let models=new Map(),placements=[],assets
  if(embeds.length||lines.length||walkways.length){
    const plan=await planEmbeds(resolve(dirname(file),land.spec.terrain),root,world,profile.player,profile.delivery?.devices)
    const seated=seatEmbeds(plan,world,ground)
    models=plan.models;placements=seated.placements;assets=plan.key
  }
  const code=['survey-render','survey-camera','blueprint-views','layout','zones','../world/deck','math'].map(k=>fileHash(join(tools,k+'.mjs')))
  const key=stamp([shots,assets,placements,code])
  return {key,async draw(folder){
    const scene={world,data,summary,models,placements,light:terrainLight(data)}
    scene.shadow=shadows(scene)
    const images=[],screen=target(width*3,height*3)
    for(const [index,camera] of shots.entries()){
      const {rgb,counts,visible}=paintView(scene,camera,width,height,screen)
      const file='view-'+String(index).padStart(3,'0')+'.png'
      await sharp(rgb,{raw:{width,height,channels:3}}).png().toFile(join(folder,file))
      images.push({...camera,file,counts,visible})
    }
    return {mode:'survey',width,height,gridM:10,placements:placements.length,images}
  }}
}
