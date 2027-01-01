// Isolated preview of a Fabrication GLB. The caller owns transport and timeline UI.
// Nothing fetches a network resource. Embedded lights and node tracks use one clock.
import * as T from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { lightTracks } from './prop-lights.js'

const clamp=T.MathUtils.clamp
const homeYaw=-0.826, homePitch=0.312
function release(scene) {
  const disposable = new Set()
  scene.traverse(o=>{
    if(o.geometry) disposable.add(o.geometry)
    if(!o.material) return
    for(const m of [o.material].flat()) {
      disposable.add(m)
      for(const field of Object.values(m)) if(field?.isTexture) disposable.add(field)
    }
  })
  for(const item of disposable) {
    item.image?.close?.()
    item.dispose()
  }
}

export class PropPreview {
  constructor(canvas, {onFrame=()=>{},shell=null,lightScale=1,clear=0xe6dbca}={}) {
    this.onFrame=onFrame
    this.shell=shell
    this.lightScale=lightScale
    this.uid=0
    this.renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:false})
    this.renderer.shadowMap.enabled=true
    this.renderer.shadowMap.type=T.PCFShadowMap
    this.renderer.toneMapping=T.ACESFilmicToneMapping
    this.renderer.toneMappingExposure=1.006
    this.backdrop=new T.Color(clear)
    this.renderer.setClearColor(this.backdrop,1)
    this.scene=new T.Scene()
    this.camera=new T.PerspectiveCamera(32,1,0.015,110)
    const env=new RoomEnvironment()
    const gen=new T.PMREMGenerator(this.renderer)
    this.target=gen.fromScene(env,0.04)
    this.scene.environment=this.target.texture
    this.scene.environmentIntensity=0.64
    env.dispose()
    gen.dispose()
    this.pedestal=new T.Group()
    this.scene.add(this.pedestal)
    const main=new T.DirectionalLight(0xffe6c6,3.3)
    main.position.set(-4,7,-4)
    main.castShadow=true
    main.shadow.mapSize.set(1536,1536)
    Object.assign(main.shadow.camera,{left:-2.5,right:2.5,bottom:-2.5,top:2.5,near:1,far:16})
    main.shadow.camera.updateProjectionMatrix()
    main.shadow.bias=-0.00018
    main.shadow.normalBias=0.005
    main.shadow.radius=3
    const rim=new T.DirectionalLight(0xffe8c5,2.1)
    rim.position.set(1,2,4)
    this.floor=new T.Mesh(new T.PlaneGeometry(360,360),new T.MeshStandardMaterial({color:0xb69c85,roughness:0.94}))
    this.floor.rotation.x=-Math.PI/2
    this.floor.receiveShadow=true
    const sky=new T.HemisphereLight(0xe5edff,0xffd9aa,0.35)
    this.scene.add(main,rim,this.floor,sky)
    this.studioLights=[main,rim,sky].map(lamp=>[lamp,lamp.intensity])
    this.studioEnvironment=this.scene.environmentIntensity
    this.main=main
    this.paused=true
    this.visible=false
    this.time=0
    this.last=0
    this.subject=new T.Vector3()
    this.centre=new T.Vector3()
    this.canvas=canvas
    this.reset()
    this.resize=new ResizeObserver(()=>this.fit())
    this.resize.observe(canvas)
    this.handle()
    this.fit()
  }
  fit(){
    const w=this.canvas.clientWidth,h=this.canvas.clientHeight
    if(!w||!h) return
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1,2,2350/w))
    this.renderer.setSize(w,h,false)
    this.camera.aspect=w/h
    this.autoFit()
    this.camera.updateProjectionMatrix()
    this.invalidate()
  }
  async load(bytes) {
    const id=++this.uid
    const glb=await new GLTFLoader().parseAsync(bytes,'')
    let lights
    try { lights=await lightTracks(glb,0,this.lightScale) }
    catch(error) { release(glb.scene); throw error }
    if(id!==this.uid) { release(glb.scene);return null }
    if(this.current) this.unload()
    this.current=glb.scene
    this.channels=lights
    const box=new T.Box3().setFromObject(glb.scene,true)
    const size=box.getSize(new T.Vector3())
    const scale=3/Math.max(1e-6,size.x,size.y,size.z)
    this.pedestal.scale.setScalar(scale)
    this.pedestal.add(glb.scene)
    box.getCenter(this.subject).multiplyScalar(scale)
    this.pedestal.position.copy(this.subject).negate()
    this.floor.position.y=box.min.y*scale-this.subject.y-0.018
    // Freeze section dimensions at import. A moving wheel or a changing
    // pose must not move the cutting plane with respect to the pedestal.
    this.pedestal.updateMatrixWorld(true)
    this.sectionBox=box.clone().applyMatrix4(this.pedestal.matrixWorld)
    this.subject.set(0,0,0)
    this.body=[]
    this.surfaces=[]
    glb.scene.traverse(o=>{
      if(!o.isMesh) return
      o.castShadow=!o.material.transparent
      o.receiveShadow=!o.material.transparent
      if(this.shell?.(o,glb.parser)) this.body.push(o)
      this.surfaces.push(o)
    })
    this.mixer=new T.AnimationMixer(glb.scene)
    const clip=glb.animations[0]
    this.duration=clip?.duration||0
    if(clip) {
      this.action=this.mixer.clipAction(clip)
      this.action.setLoop(T.LoopOnce,1)
      this.action.clampWhenFinished=true
      this.action.play()
    }
    this.reset()
    this.seek(0)
    this.frameModel()
    this.fit()
    return {duration:this.duration,channels:lights.count,parts:this.body.length}
  }
  // Temporarily enlarge the home framing for an articulated prop. Visit the
  // extrema once, before the first redraw. The client owns the pose and its
  // restoration. Pan, zoom and orbit stay with the user throughout the edit.
  framePoses(poses) {
    const uid=this.uid
    const base=this.homeBounds
    if(!base||!this.current) throw new Error('Load a prop before framing poses')
    const bounds=base.slice()
    for(const apply of poses) {
      apply()
      this.sampleFrame(bounds)
    }
    const fit=points=>{
      if(uid!==this.uid || !this.current) return
      this.homeBounds=points
      this.autoFit()
      this.invalidate()
    }
    fit(bounds)
    return ()=>{if(this.homeBounds===bounds) fit(base)}
  }
  frameModel() {
    this.homeBounds=[]
    this.sampleFrame(this.homeBounds)
    this.autoFit()
  }
  sampleFrame(corners) {
    // At the home angle solve the perspective constraints in camera space.
    // The asymmetric silhouettes of tall or long props can bias a sphere fit.
    // Keep this constant through a scrub to avoid camera pumping.
    const a=homeYaw,p=homePitch
    const axis=new T.Vector3(Math.sin(a)*Math.cos(p),Math.sin(p),-Math.cos(a)*Math.cos(p))
    const turn=new T.Matrix4().lookAt(axis,new T.Vector3(),new T.Vector3(0,1,0)).invert()
    const sample=new T.Vector3()
    this.pedestal.updateMatrixWorld(true)
    this.current.traverse(o=>{
      if(!o.isMesh) return
      const verts=o.geometry.attributes.position
      for(let j=0;j<verts.count;j++){
        sample.fromBufferAttribute(verts,j).applyMatrix4(o.matrixWorld).applyMatrix4(turn)
        corners.push(sample.x,sample.y,sample.z)
      }
    })
  }
  autoFit() {
    const pts=this.homeBounds
    if(!pts?.length) return
    const height=Math.tan(this.camera.fov*Math.PI/360)
    const width=height*this.camera.aspect
    const dy=height*0.796, dx=width*0.84
    let upper=-Infinity,lower=-Infinity,left=-Infinity,right=-Infinity
    for(let i=0;i<pts.length;i+=3) {
      const x=pts[i],y=pts[i+1],z=pts[i+2]
      left=Math.max(left,z-x/dx)
      right=Math.max(right,z+x/dx)
      upper=Math.max(upper,z+y/dy)
      lower=Math.max(lower,z-y/dy)
    }
    const nx=(right-left)*dx*.5, ny=(upper-lower)*dy*.5
    this.homeDist=Math.max( (left+right)*.5, (upper+lower)*.5 )
    const v=new T.Vector3(nx,ny,0)
    const delta=this.centre.clone().sub(this.subject)
    this.subject.copy(v).applyAxisAngle(new T.Vector3(1,0,0),-homePitch)
      .applyAxisAngle(new T.Vector3(0,1,0),Math.PI-homeYaw)
    this.centre.copy(this.subject).add(delta)
  }
  unload() {
    this.section()
    this.sectionBox=null
    this.mixer?.stopAllAction()
    this.mixer?.uncacheRoot(this.current)
    this.action=null
    if(this.current){
      this.pedestal.remove(this.current)
      release(this.current)
      this.current=null
    }
  }
  reset() {
    this.zoom=1
    this.azimuth=homeYaw
    this.elevation=homePitch
    this.centre.copy(this.subject)
    this.invalidate()
  }
  display({hideBody=false,wireframe=false}={}) {
    for(const o of this.body??[]) o.visible=!hideBody
    for(const o of this.surfaces??[]) if(o.material.wireframe!==wireframe){
      o.material.wireframe=wireframe
      o.material.needsUpdate=true
    }
    this.invalidate()
  }
  // Cut away a fraction from the low end of a scene axis. A minus sign
  // starts at its high end instead. Only the imported materials participate.
  section(axis=null,fraction=.5) {
    if(axis===null) {
      if(!this.sectionPlane) return
      for(const [m,prior] of this.sectionMaterials) {
        Object.assign(m,prior)
        m.needsUpdate=true
      }
      this.renderer.localClippingEnabled=false
      this.sectionPlane=this.sectionMaterials=null
      this.invalidate()
      return
    }
    if(typeof axis!=='string'||!/^\-?[xyz]$/.test(axis)||!Number.isFinite(fraction)||fraction<0||fraction>1)
      throw new RangeError('Expected an axis x, y, z, -x, -y, -z and a cut between 0 and 1')
    if(!this.current||!this.sectionBox) return
    const key=axis.at(-1),sign=axis[0]==='-'?-1:1
    const {min,max}=this.sectionBox
    const at=T.MathUtils.lerp(min[key],max[key],sign===1?fraction:1-fraction)
    if(!this.sectionPlane) {
      this.sectionPlane=new T.Plane()
      this.sectionMaterials=new Map()
      this.renderer.localClippingEnabled=true
      const planes=[this.sectionPlane]
      for(const o of this.surfaces) for(const m of [o.material].flat()) {
        if(this.sectionMaterials.has(m)) continue
        this.sectionMaterials.set(m,{side:m.side,clippingPlanes:m.clippingPlanes,clipShadows:m.clipShadows})
        m.side=T.DoubleSide
        m.clipShadows=true
        m.clippingPlanes=planes
        m.needsUpdate=true
      }
    }
    const p=this.sectionPlane
    p.normal.set(0,0,0)
    p.normal[key]=sign
    p.constant=-sign*at
    this.invalidate()
  }
  seek(seconds){
    if(!this.current) return
    this.time=clamp(seconds,0,this.duration)
    if(this.action) {
      this.action.paused=false
      this.action.enabled=true
      this.mixer.setTime(this.time)
    }
    this.channels.at(this.time)
    this.onFrame(this.time,this.duration)
    this.invalidate()
  }
  // Scale the photographer's lights independently of the prop's authored
  // light sources, emissions, animation and the camera's exposure.
  lighting(factor=1) {
    if(!Number.isFinite(factor) || factor<0) throw new RangeError('Expected nonnegative studio lighting')
    for(const [lamp,value] of this.studioLights) lamp.intensity=value*factor
    this.scene.environmentIntensity=this.studioEnvironment*factor
    this.renderer.setClearColor(this.backdrop.clone().multiplyScalar(Math.min(1,factor)),1)
    this.invalidate()
  }
  setPlaying(play) {
    this.paused=!play
    this.last=0
    this.invalidate()
  }
  activate(v) {
    this.visible=v
    this.last=0
    if(v) this.fit()
    if(!v&&this.raf) {cancelAnimationFrame(this.raf);this.raf=0}
  }
  invalidate(){
    if(!this.visible||this.raf) return
    this.raf=requestAnimationFrame(t=>{
      if(!this.paused && this.duration>0 && this.last) {
        this.seek((this.time+Math.min(0.115,(t-this.last)/1000))%this.duration)
      }
      this.raf=0
      this.last=t
      const a=this.azimuth,p=this.elevation
      this.dist=(this.homeDist??5.1)/this.zoom
      this.camera.position.set(Math.sin(a)*Math.cos(p),Math.sin(p),-Math.cos(a)*Math.cos(p))
        .multiplyScalar(this.dist).add(this.centre)
      this.camera.lookAt(this.centre)
      this.floor.visible=p>0.012
      this.renderer.render(this.scene,this.camera)
      if(!this.paused && this.duration) this.invalidate()
    })
  }
  scaleBy(factor) {
    this.zoom=clamp(this.zoom*factor,0.66,6.1)
    this.invalidate()
  }
  rotate(x,y) {
    this.azimuth+=x
    this.elevation=clamp(this.elevation+y,-1.519,1.519)
    this.invalidate()
  }
  shift(x,y) {
    const dir=new T.Vector3(-x,y,0).applyQuaternion(this.camera.quaternion)
    this.centre.addScaledVector(dir,0.58*(this.dist??5)/this.canvas.clientHeight).clampLength(0,1.9)
    this.invalidate()
  }
  handle(){
    const el=this.canvas, points=new Map()
    const ctrl=new AbortController()
    this.listeners=ctrl
    const on=(k,f)=>el.addEventListener(k,f,{passive:false,signal:ctrl.signal})
    const clear=e=>points.delete(e.pointerId)
    on('pointerdown',e=>{
      el.focus({preventScroll:true})
      el.setPointerCapture(e.pointerId)
      points.set(e.pointerId,new T.Vector2(e.clientX,e.clientY))
    })
    on('pointermove',e=>{
      const p=points.get(e.pointerId)
      if(!p) return
      const q=new T.Vector2(e.clientX,e.clientY)
      const dx=q.x-p.x,dy=q.y-p.y
      const second=[...points.values()].find(a=>a!==p)
      if(second) {
        this.scaleBy(q.distanceTo(second)/Math.max(1,p.distanceTo(second)))
        this.shift(dx*.5,dy*.5)
      } else if(e.shiftKey || e.buttons===2) this.shift(dx,dy)
      else this.rotate(dx*0.009,dy*0.008)
      p.copy(q)
    })
    for(const name of ['pointerup','pointercancel','lostpointercapture']) on(name,clear)
    on('contextmenu',e=>e.preventDefault())
    on('wheel',e=>{
      if(!e.ctrlKey && !e.metaKey && document.activeElement!==el) return
      e.preventDefault()
      if(e.ctrlKey||e.metaKey) this.scaleBy(Math.exp(-e.deltaY*.013))
      else if(e.deltaMode || Math.abs(e.deltaY)>62 && e.deltaX===0) this.scaleBy(Math.exp(-Math.sign(e.deltaY)*0.109))
      else this.shift(-e.deltaX,-e.deltaY)
    })
    on('keydown',e=>{
      const op={ArrowLeft:()=>this.rotate(-.16,0),ArrowRight:()=>this.rotate(.16,0),
        ArrowUp:()=>this.rotate(0,.15),ArrowDown:()=>this.rotate(0,-.15),
        '=':()=>this.scaleBy(1.19),'+':()=>this.scaleBy(1.19),'-':()=>this.scaleBy(1/1.19),
        '0':()=>this.reset()}
      if(Object.hasOwn(op,e.key)) { e.preventDefault();op[e.key]() }
    })
    on('dblclick',()=>this.reset())
  }
  dispose(){
    this.uid++
    this.activate(false)
    this.listeners.abort()
    this.resize.disconnect()
    this.unload()
    this.main.shadow.dispose()
    this.floor.geometry.dispose()
    this.floor.material.dispose()
    this.target.dispose()
    this.renderer.dispose()
  }
}
