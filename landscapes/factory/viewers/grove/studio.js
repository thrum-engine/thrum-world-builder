import * as T from 'three'
import {GLTFLoader} from '/loaders/GLTFLoader.js'

// Re-import the real interchange file. Neutral PBR lighting exposes material
// boundaries without the landscape's fog, palette, shadows or post processing.
export function studio(size){
  const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,.0001,1000)
  const renderer=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true})
  const gl=renderer.getContext()
  renderer.setSize(size,size)
  renderer.toneMapping=T.ACESFilmicToneMapping
  renderer.toneMappingExposure=1.07
  renderer.shadowMap.enabled=true
  renderer.shadowMap.type=T.PCFSoftShadowMap
  const sky=new T.HemisphereLight(0xddedff,0xfbefe3,1.3)
  const key=new T.DirectionalLight(0xffe6c6,2.38)
  const rim=new T.DirectionalLight(0xfff0ce,2.7)
  const bounce=new T.DirectionalLight(0xd0eaff,1.05)
  key.castShadow=true
  key.shadow.mapSize.set(2048,2048)
  scene.add(sky,key,key.target,rim,rim.target,bounce,bounce.target)
  const object=new T.Group()
  scene.add(object)
  let center,span,mesh
  const loader=new GLTFLoader()
  async function load(url){
    const file=await loader.loadAsync(url)
    object.clear()
    if(mesh){
      const disposed=new Set()
      mesh.traverse(m=>{
        if(!m.isMesh)return
        m.geometry.dispose()
        for(const mat of [m.material].flat()){
          if(disposed.has(mat))continue
          for(const map of Object.values(mat))if(map?.isTexture)map.dispose()
          mat.dispose();disposed.add(mat)
        }
      })
    }
    mesh=file.scene
    object.add(mesh)
    const materials=new Set()
    mesh.traverse(p=>{
      if(!p.isMesh)return
      p.castShadow=true;p.receiveShadow=true
      for(const mat of [p.material].flat()){
        materials.add(mat.name)
        if(mat.map)mat.map.anisotropy=4
      }
    })
    object.updateMatrixWorld(true)
    const box=new T.Box3().setFromObject(object,true)
    center=box.getCenter(new T.Vector3())
    span=Math.max(...box.getSize(new T.Vector3()).toArray())
    if(!(span>0))throw Error('Empty asset')
    for(const light of [key,rim,bounce])light.target.position.copy(center)
    key.position.set(-1.32,1.35,1).multiplyScalar(span*2).add(center)
    rim.position.set(1.02,1.06,-.93).multiplyScalar(span).add(center)
    bounce.position.set(.84,-1,.35).multiplyScalar(span).add(center)
    const r=span*.87
    Object.assign(key.shadow.camera,{left:-r,right:r,bottom:-r,top:r,near:.001*span,far:8*span})
    key.shadow.camera.updateProjectionMatrix()
    key.shadow.normalBias=span*.00095;key.shadow.bias=-.00015
    return {center:center.toArray(),size:box.getSize(new T.Vector3()).toArray(),
      materials:[...materials],span,renderer:'Three.js r'+T.REVISION+' / WebGL2'}
  }
  // Render the visible primitives into a tiny ID buffer and check the middle
  // of the frame. The actual depth test, culling and cutout alpha still apply.
  const ids=new T.WebGLRenderTarget(128,128)
  const pixels=new Uint8Array(64*64*4)
  function visibility(camera,names,target,tolerance){
    const changed=[],masks=[]
    camera.updateMatrixWorld()
    const forward=camera.getWorldDirection(new T.Vector3())
    const band=tolerance?[-1,1].map(s=>.5+.5*target.clone().addScaledVector(forward,s*tolerance).project(camera).z):[0,1]
    function mask(original){
      const id=names.indexOf(original.name)+1
      const m=new T.MeshBasicMaterial({side:original.side,map:original.map,alphaTest:original.alphaTest,toneMapped:false})
      m.onBeforeCompile=shader=>{
        shader.fragmentShader='uniform float partID; uniform vec2 band;\n'+shader.fragmentShader.replace('#include <opaque_fragment>',
          'gl_FragColor = vec4(gl_FragCoord.z>=band.x && gl_FragCoord.z<=band.y ? partID:0.,0.,0.,1.);')
        shader.uniforms.band={value:new T.Vector2(...band)}
        shader.uniforms.partID={value:id/255}
      }
      masks.push(m)
      return m
    }
    mesh.traverse(obj=>{
      if(!obj.isMesh)return
      changed.push([obj,obj.material])
      obj.material=Array.isArray(obj.material)?obj.material.map(mask):mask(obj.material)
    })
    renderer.shadowMap.enabled=false
    renderer.setRenderTarget(ids)
    renderer.render(scene,camera)
    renderer.readRenderTargetPixels(ids,32,32,64,64,pixels)
    renderer.setRenderTarget(null)
    renderer.shadowMap.enabled=true
    for(const [obj,original] of changed)obj.material=original
    for(const m of masks)m.dispose()
    const counts=names.map(()=>0)
    for(let i=0;i<pixels.length;i+=4)if(pixels[i])counts[pixels[i]-1]++
    return Object.fromEntries(names.map((s,i)=>[s,counts[i]/4096]))
  }
  function snap({yaw=17,pitch=11,point,width,eye,requires,backlit=false,probeOnly=false,tolerance}){
    const a=yaw*Math.PI/180,b=pitch*Math.PI/180
    const direction=new T.Vector3(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b))
    const target=point?new T.Vector3(...point):center.clone()
    const r=(width||span*1.41)/2
    sky.intensity=backlit?.56:1.3
    key.intensity=backlit?.55:2.38
    rim.intensity=backlit?4.7:2.7
    bounce.intensity=backlit?.16:1.05
    const view=eye?new T.PerspectiveCamera():camera
    if(eye){
      view.position.fromArray(eye)
      view.fov=2*Math.atan2(r,view.position.distanceTo(target))*180/Math.PI
    }else{
      view.position.copy(target).addScaledVector(direction,span*3)
      Object.assign(view,{left:-r,right:r,bottom:-r,top:r})
    }
    view.lookAt(target)
    Object.assign(view,{near:Math.min(r*.003,span*.001),far:span*8+view.position.distanceTo(target)})
    view.updateProjectionMatrix()
    const focus=requires?.length?visibility(view,requires,target,tolerance):undefined
    if(probeOnly)return {focus}
    renderer.render(scene,view)
    if(gl.getError()!==0)throw Error('GL error in review')
    return {focus,image:renderer.domElement.toDataURL('image/png').split(',')[1],triangles:renderer.info.render.triangles}
  }
  return {load,snap}
}
