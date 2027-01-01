import * as T from 'three'
import {terrain} from './ground.js'
import {forest} from './forest.js'
import {skyVS,skyFS} from './light.js'
import {quad,river} from './water.js'
import {mist} from './mist.js'
import {picker} from './pick.js'
import {section} from '/terrain.mjs'

const rad=Math.PI/180
function orient(angle,h){
  const a=angle*rad,b=h*rad
  return new T.Vector3(Math.sin(a)*Math.cos(b),Math.sin(b),-Math.cos(a)*Math.cos(b))
}
const target=(w,h,type,depth=true)=>{
  const t=new T.WebGLRenderTarget(w,h,{type,depthBuffer:true})
  if(depth)t.depthTexture=new T.DepthTexture(w,h,T.UnsignedIntType)
  return t
}
export function renderStudy(canvas,lib,options={}){
  const r=new T.WebGLRenderer({canvas,alpha:false,powerPreference:'high-performance',antialias:false,preserveDrawingBuffer:!!options.manual})
  // Depth ties must resolve the same way after releasing and rebuilding
  // instance batches. The default uses the first frame's cached bounds.
  r.setOpaqueSort((a,b)=>a.groupOrder-b.groupOrder||a.renderOrder-b.renderOrder||
    a.material.id-b.material.id||(a.object.name<b.object.name?-1:a.object.name>b.object.name?1:0))
  const gl=r.getContext()
  const ext=gl.getExtension('WEBGL_debug_renderer_info')
  const device=ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER)
  const hdr=!!gl.getExtension('EXT_color_buffer_float')
  const type=hdr?T.HalfFloatType:T.UnsignedByteType
  const scene=new T.Scene(),final=new T.Scene()
  const eye=new T.PerspectiveCamera(58,1,.065,1800)
  const mirror=new T.PerspectiveCamera(),clip=new T.Camera()
  const {world,sky:settings,contactBox}=lib.scene
  const sun=new T.OrthographicCamera(-33,33,33,-33,.05,160)
  const sunClip=new T.Matrix4(),mirrorVP=new T.Matrix4(),inverse=new T.Matrix4()
  const plane=new T.Vector3(0,1,world.river.fall).normalize()
  const white=new T.DataTexture(new Uint8Array([255,255,255,255]),1,1)
  white.needsUpdate=true
  const shadeSize=options.shadow||2048
  const shadow=target(shadeSize,shadeSize,T.UnsignedByteType)
  const opaque=target(1,1,type)
  const lake=target(1,1,type,false)
  const mistTarget=target(1,1,type,false)
  const {origin:[,zStart],length:extent,step}=world.grid
  const samples=extent/step+1
  const course=new Float32Array(samples*2)
  for(let i=0;i<samples;i++){
    const {center,half}=section(world,zStart+i*step)
    course.set([center,half],2*i)
  }
  const courseMap=new T.DataTexture(course,1,samples,T.RGFormat,T.FloatType)
  courseMap.needsUpdate=true
  const quadParams={courseMap,courseRange:new T.Vector2(zStart-.5*step,extent+step),fogVolume:mistTarget.texture,opaque:opaque.texture,depthView:opaque.depthTexture,mirrorView:lake.texture,
    eye:eye.position,inverseVP:inverse,mirrorVP,screen:new T.Vector2(),nearEye:eye.near,farEye:eye.far,
    waterColor:new T.Vector3(...settings.water),exposure:1.04}
  const parameters={day:0,rain:0,snow:0,wind:1,dry:+(world.river.enabled===false),datum:world.river.datum??0,reflection:0,time:0,fall:world.river.fall,bend:.155,
    airColor:new T.Vector3(...settings.mist),skyTop:new T.Vector3(...settings.upper),
    horizon:new T.Vector3(...settings.horizon),airDensity:settings.air,lightColor:new T.Vector3(...settings.light),
    sun:orient(settings.azimuth,settings.altitude),sunClip,occluders:white,shadowTexel:1/shadeSize,
    visitor:new T.Vector4(),height_limit:lib.scene.game?.player.eyeHeight??1.65,
    viewer:new T.Vector3(),alien:lib.scene.canopy==='parasol'?1:0}
  const uni=o=>Object.fromEntries(Object.entries(o).map(([k,value])=>[k,{value}]))
  const u=uni(parameters),post={...u,...uni(quadParams)}
  const sky=new T.Mesh(new T.SphereGeometry(1250,32,20),new T.ShaderMaterial({
    uniforms:u,vertexShader:skyVS,fragmentShader:skyFS,side:T.BackSide,depthWrite:false,depthFunc:T.LessEqualDepth}))
  sky.renderOrder=3000;sky.frustumCulled=false
  scene.add(sky)
  const geometry=terrain(scene,lib,u)
  const stand=forest(scene,lib,u,white)
  const scattering=new T.Scene()
  const veil=new T.Mesh(new T.PlaneGeometry(2,2),new T.ShaderMaterial({
    vertexShader:quad,fragmentShader:mist,uniforms:post,depthTest:false,depthWrite:false}))
  veil.frustumCulled=false;scattering.add(veil)
  const composite=new T.Mesh(new T.PlaneGeometry(2,2),new T.ShaderMaterial({
    vertexShader:quad,fragmentShader:river,uniforms:post,depthTest:false,depthWrite:false}))
  composite.frustumCulled=false
  final.add(composite)
  function resize(w,h){
    const scale=options.scale||Math.min(1.33,window.devicePixelRatio,1680/w)
    r.setSize(Math.round(w*scale),Math.round(h*scale),false)
    const W=canvas.width,H=canvas.height
    eye.aspect=W/H;eye.updateProjectionMatrix()
    opaque.setSize(W,H)
    mistTarget.setSize(Math.ceil(W*.5),Math.ceil(H*.5))
    lake.setSize(Math.ceil(W*.59),Math.ceil(H*.59))
    post.screen.value.set(W,H)
  }
  function lighting(day=0,rain=0,snow=0){
    u.day.value=day;u.rain.value=rain;u.snow.value=snow
    u.lightColor.value=new T.Vector3(...settings.light).lerp(new T.Vector3(1,.963,.877),day)
    u.sun.value=orient(settings.azimuth+day*86,settings.altitude+day*36)
    post.exposure.value=(options.exposure||1.09)*(1.-day*.18)
  }
  let lastPose='',lastShadow=-Infinity,lastReflection=-Infinity
  let stats={}
  const pivot=new T.Vector3(),forward=new T.Vector3()
  r.info.autoReset=false
  function draw(pose,seconds,{reset=false,wind=1,quality=1,all=false,profile=false}={}){
    const started=performance.now()
    const [x,y,z,yaw,pitch]=pose
    const stamp=[x,y,z,yaw,pitch,eye.projectionMatrix.elements[5],u.day.value,quality,stand.removed.size,lib.version].join('/')
    const moved=stamp!==lastPose||reset||stats.blending>0||stats.advancing
    lastPose=stamp
    const elapsed=seconds-u.time.value
    u.time.value=seconds;u.wind.value=wind
    if(moved){
      eye.position.set(x,y,z)
      u.viewer.value.copy(eye.position)
      u.visitor.value.set(x,y,z,lib.scene.game?.player.radius??.24)
      eye.rotation.set(pitch*rad,-yaw*rad,0,'YXZ')
      eye.updateMatrixWorld()
      mirror.copy(eye)
      mirror.position.reflect(plane)
      mirror.up.copy(eye.up).reflect(plane)
      eye.getWorldDirection(forward)
      mirror.lookAt(forward.reflect(plane).add(mirror.position))
      mirror.updateMatrixWorld()
      mirrorVP.multiplyMatrices(mirror.projectionMatrix,mirror.matrixWorldInverse)
      inverse.multiplyMatrices(eye.matrixWorld,eye.projectionMatrixInverse)
      pivot.set(x,y,z)
      sun.position.copy(pivot).addScaledVector(u.sun.value,85)
      sun.lookAt(pivot);sun.updateMatrixWorld()
      // Keep projected texels stationary during subpixel eye motion.
      const du=66/shadeSize
      const local=pivot.clone().applyQuaternion(sun.quaternion.clone().invert())
      local.x=Math.round(local.x/du)*du
      local.y=Math.round(local.y/du)*du
      sun.position.copy(local.applyQuaternion(sun.quaternion)).addScaledVector(u.sun.value,85)
      sun.updateMatrixWorld()
      sunClip.multiplyMatrices(sun.projectionMatrix,sun.matrixWorldInverse)
      const steps=elapsed>0?Math.max(1,Math.min(4,Math.round(elapsed*120))):2
      stand.mirror(mirror);stats=stand.set(eye,sun,reset,quality,steps)
    }
    const measures={}
    const prepMs=performance.now()-started
    function pass(name,view,dest){
      const before=performance.now()
      r.info.reset()
      geometry(name,eye.position,view);stand.pass(name)
      r.setRenderTarget(dest)
      r.render(scene,view)
      measures[name]={calls:r.info.render.calls,triangles:r.info.render.triangles}
      if(profile){
        const submitted=performance.now()
        if(name==='depth'||!hdr)pixels()
        else gl.readPixels(0,0,1,1,gl.RGBA,gl.FLOAT,new Float32Array(4))
        const complete=performance.now()
        const groups={}
        const frustum=new T.Frustum().setFromProjectionMatrix(new T.Matrix4().multiplyMatrices(view.projectionMatrix,view.matrixWorldInverse))
        for(const item of scene.children){
          if(!item.visible||item.frustumCulled&&!frustum.intersectsObject(item))continue
          const key=item.name.split(/[-/]/)[0]||'sky'
          const g=groups[key]??={calls:0,triangles:0}
          const tri=(item.geometry.index?.count||item.geometry.attributes.position.count)/3
          g.calls++;g.triangles+=tri*(item.count??1)
        }
        Object.assign(measures[name],{cpuMs:submitted-before,syncMs:complete-submitted,groups})
      }
    }
    if(moved||all||Math.abs(seconds-lastShadow)>.071){
      lastShadow=seconds
      sky.visible=false
      u.occluders.value=white
      pass('depth',sun,shadow)
      sky.visible=true
      u.occluders.value=shadow.depthTexture
    }
    if(!u.dry.value&&(moved||all||Math.abs(seconds-lastReflection)>.089)){
      lastReflection=seconds
      u.reflection.value=1
      sky.position.copy(mirror.position)
      pass('reflection',mirror,lake)
      u.reflection.value=0
    }
    sky.position.copy(eye.position)
    pass('main',eye,opaque)
    r.setRenderTarget(mistTarget)
    r.render(scattering,clip)
    r.setRenderTarget(null)
    r.render(final,clip)
    return {...stats,measures,prepMs,device,hdr,width:canvas.width,height:canvas.height,
      textures:r.info.memory.textures,geometries:r.info.memory.geometries,pose,seconds}
  }
  const pixels=()=>{
    const bytes=new Uint8Array(4)
    gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,bytes)
    return [...bytes]
  }
  return {draw,lighting,resize,pick:picker(r,scene,eye,lib,stand),removed:stand.removed,cut:stand.cut,pixels,eye,device,gl,scene}
}

