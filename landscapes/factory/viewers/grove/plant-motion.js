// An optional review of the exported mesh, with the same deformation
// for the material, cutout shadows and painted-weight inspection.
import * as T from 'three'
import {GLTFLoader} from 'loader'
import {OrbitControls} from 'controls'
import {windFrame,windGLSL,defaultPhase} from 'wind'
import {settlePlant} from 'detail'

const $=id=>document.getElementById(id)
const rows=JSON.parse($('catalogue').textContent)
const button=$('toggle'),canvas=$('plant'),clock=$('seconds')
const selection=new URLSearchParams(location.hash.slice(1))
const motion={value:new Float32Array(8)},channel={value:0}
const loader=new GLTFLoader()
const speed=$('speed'),direction=$('direction')
const scene=new T.Scene()
const camera=new T.OrthographicCamera(-1,1,1,-1,.0001,1000)
const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:false})
renderer.setClearColor(0xe9e9df)
renderer.toneMapping=T.ACESFilmicToneMapping
renderer.toneMappingExposure=1.03
renderer.shadowMap.enabled=true
renderer.shadowMap.type=T.PCFSoftShadowMap
const controls=new OrbitControls(camera,canvas)
controls.minZoom=.42
controls.maxZoom=16
controls.zoomToCursor=true
const sky=new T.HemisphereLight(0xe0f3ff,0xfbefe3,1.3)
const key=new T.DirectionalLight(0xffeed9,2.52)
const rim=new T.DirectionalLight(0xffefd2,2.25)
key.shadow.mapSize.set(2048,2048)
key.castShadow=true
scene.add(sky,key,key.target,rim,rim.target)

// Receive the silhouette on the soil plane. The matching background
// colour hides the horizon. From below, show the whole buried base.
const plane=new T.PlaneGeometry(1,1)
const ground=new T.Mesh(plane,new T.MeshBasicMaterial({color:0xe9e9df,toneMapped:false}))
const shadow=new T.Mesh(plane,new T.ShadowMaterial({opacity:.22,color:0x263e2c,depthWrite:false}))
shadow.receiveShadow=true
for(const mesh of [ground,shadow]){
  mesh.rotation.x=-Math.PI*.5
  scene.add(mesh)
}

let active,model,transition,download,bounds,request=0,dirty=true,time=0,previous
let play=!matchMedia('(prefers-reduced-motion: reduce)').matches
const radios=[...document.querySelectorAll('input[name=lod]')]

function shade(material,depth,cover){
  material.customProgramCacheKey=()=>(depth?'groveDepth':'groveSurface')+(cover?'Fade':'')
  material.onBeforeCompile=shader=>{
    shader.uniforms.groveFrame=motion
    const debug=depth?'':'varying vec3 weights;\n'
    shader.vertexShader=debug+'attribute vec4 _wind;\nuniform vec4 groveFrame[2];\n'+windGLSL+
      shader.vertexShader.replace('#include <begin_vertex>',
        '#include <begin_vertex>\ntransformed=groveBend(transformed,_wind,groveFrame[0],groveFrame[1]);'+
        (depth?'':'\nweights=_wind.rgb;'))
    // Test complementary intervals after the texture samples, including
    // in the depth material. A shared crown always draws exactly once.
    if(cover){
      shader.uniforms.groveCover=cover
      shader.fragmentShader='uniform vec2 groveCover;\n'+shader.fragmentShader.replace(/\}\s*$/,[
        'if(groveCover.x>0.||groveCover.y<1.){',
        ' float p=fract(52.9829189*fract(dot(floor(gl_FragCoord.xy),vec2(.06711056,.00583715))));',
        ' if(p<groveCover.x||p>=groveCover.y)discard;',
        '}}'
      ].join('\n'))
    }
    if(depth)return
    shader.uniforms.groveChannel=channel
    shader.fragmentShader=debug+'uniform float groveChannel;\n'+
      shader.fragmentShader.replace('#include <colorspace_fragment>',[
        '#include <colorspace_fragment>',
        'if(groveChannel>0.){',
        ' float p=groveChannel<1.5?weights.x:(groveChannel<2.5?weights.y:weights.z);',
        ' vec3 low=vec3(.125,.2,.325),mid=vec3(.325,.6,.525),high=vec3(1.,.8,.365);',
        ' gl_FragColor.rgb=mix(mix(low,mid,min(1.,p*2.)),high,max(0.,2.*p-1.));',
        '}'
      ].join('\n'))
  }
}

function prepare(root,interval,shared,leaf){
  const done=new Set(),parts=[]
  root.traverse(obj=>{
    if(!obj.isMesh)return
    const index=parts.length,cover=index===shared?undefined:interval
    parts.push(obj)
    const p=obj.material
    if(!obj.geometry.attributes._wind?.normalized||Array.isArray(p))throw Error('Missing plant weights')
    obj.castShadow=true
    obj.receiveShadow=true
    obj.frustumCulled=false
    if(!done.has(p)){
      if(p.map)p.map.anisotropy=4
      if(index===leaf?.name&&leaf.cutoff!==undefined)p.alphaTest=leaf.cutoff
      shade(p,false,cover)
      done.add(p)
    }
    const depth=new T.MeshDepthMaterial({depthPacking:T.RGBADepthPacking,
      map:p.map,alphaTest:p.alphaTest,side:p.side})
    shade(depth,true,cover)
    obj.customDepthMaterial=depth
  })
  return parts
}

// Keep a single rest frame and wind clock for both meshes. Orthographic
// zoom changes the same projected height as a perspective approach.
function automatic(middle,far,row){
  const {height,pixels:[end,start],leaf,drawTriangles}=row.auto
  const dense={value:new T.Vector2(0,1)},light={value:new T.Vector2(1,1)}
  const keep=leaf?.keep
  const first=prepare(middle,dense,keep),last=prepare(far,light,undefined,leaf)
  const state={}
  const shared=keep===undefined?0:first[keep].geometry.index.count/3
  const hint=$('handoff')
  hint.title='Rest height in a 720 px view. The change spans '+Math.round(end)+'–'+Math.round(start)+' px.'
  let prior
  return dt=>{
    const px=720*height*camera.zoom/(camera.top-camera.bottom)
    const level=T.MathUtils.clamp((start-px)/(start-end),0,1)
    const mix=settlePlant(state,level,T.MathUtils.clamp(Math.round(dt*.12),1,4))
    if(mix!==prior){
      prior=mix
      dense.value.y=light.value.x=1-mix
      first.forEach((p,i)=>{p.visible=mix<1||i===keep})
      last.forEach((p,i)=>{p.visible=mix>0&&(keep===undefined||i!==leaf.name)})
      const count=mix===0?row.triangles:mix===1?drawTriangles:row.triangles+drawTriangles-shared
      $('triangles').textContent=count.toLocaleString('en-US')
      canvas.dataset.far=String(mix)
    }
    const phase=mix===0?'Middle':mix===1?'Far':'Blending'
    const text=phase+' · '+Math.round(px)+' px · Zoom '+(mix<.5?'out for far':'in for middle')
    if(hint.textContent!==text)hint.textContent=text
    return mix!==state.goal
  }
}

function release(root){
  scene.remove(root)
  const objects=new Set(),images=new Set()
  root.traverse(obj=>{
    if(!obj.isMesh)return
    objects.add(obj.geometry)
    for(const m of [obj.material,obj.customDepthMaterial].flat())if(m){
      objects.add(m)
      for(const value of Object.values(m))if(value?.isTexture){
        objects.add(value)
        images.add(value.image)
      }
    }
  })
  for(const object of objects)object.dispose()
  for(const image of images)image?.close?.()
}

function light(){
  const back=$('light').value==='1'
  sky.intensity=back?.94:1.55
  rim.intensity=back?.52:1.98
  key.intensity=back?4:2.61
  key.position.set(-1.28,back?.73:1.64,back?-1.35:1.22).multiplyScalar(bounds.span).add(bounds.center)
  rim.position.set(1.13,.97,back?1:-1).multiplyScalar(bounds.span).add(bounds.center)
  dirty=true
}

function fit(){
  if(!bounds)return
  const {size,span}=bounds
  const aspect=canvas.clientWidth/canvas.clientHeight
  const breadth=Math.max(size.x,size.z)
  const h=Math.max(size.y+.15*breadth,breadth*.7,1.16*breadth/aspect)*1.34
  Object.assign(camera,{left:-h*aspect/2,right:h*aspect/2,top:h*.46,bottom:-h*.54,near:.003*span,far:16*span})
  camera.updateProjectionMatrix()
  dirty=true
}

function resize(){
  const w=canvas.clientWidth,h=canvas.clientHeight
  renderer.setPixelRatio(Math.min(2,devicePixelRatio,2100/Math.max(w,h)))
  renderer.setSize(w,h,false)
  fit()
}
new ResizeObserver(resize).observe(canvas)
resize()

function reset(){
  if(!bounds)return
  const {center,span}=bounds
  camera.zoom=1
  camera.position.set(.44,active.host?.28:.36,1).normalize().multiplyScalar(3*span).add(center)
  controls.target.copy(center)
  controls.update()
  fit()
}

function frame(form){
  // Keep the framing fixed across levels, including while paused.
  const box=new T.Box3()
  for(const r of form){
    box.expandByPoint(new T.Vector3(...r.min))
    box.expandByPoint(new T.Vector3(...r.max))
  }
  if(!active.host)box.min.y=0
  const center=box.getCenter(new T.Vector3()),size=box.getSize(new T.Vector3())
  const span=Math.max(...size.toArray()),r=span*1.35
  bounds={center,size,span}
  key.target.position.copy(center)
  rim.target.position.copy(center)
  Object.assign(key.shadow.camera,{left:-r,right:r,bottom:-r,top:r,near:.001*span,far:7*span})
  key.shadow.camera.updateProjectionMatrix()
  key.shadow.bias=-.00015
  key.shadow.normalBias=span*.00075
  ground.scale.setScalar(80*span)
  shadow.scale.copy(ground.scale)
  shadow.position.y=.00008*span
  light()
  reset()
}

function ruler(){
  if(!bounds)return
  const world=(camera.right-camera.left)/camera.zoom/canvas.clientWidth
  const target=world*Math.min(90,.22*canvas.clientWidth)
  const unit=10**Math.floor(Math.log10(target))
  const length=unit*([5,2,1].find(n=>n*unit<=target)??1)
  const label=length>=1?length+' m':length>=.01?Math.round(length*100)+' cm':+(length*1000).toPrecision(2)+' mm'
  $('measure').textContent=label
  $('ruler').style.width=length/world+'px'
}

controls.addEventListener('change',()=>{dirty=true;ruler()})
$('reset').onclick=reset
canvas.onkeydown=e=>{
  if(e.key==='Home')reset()
  const step={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,-.11],ArrowDown:[0,.11]}[e.key]
  if(!step)return
  const v=camera.position.clone().sub(controls.target)
  const sphere=new T.Spherical().setFromVector3(v)
  sphere.theta+=step[0]
  sphere.phi=T.MathUtils.clamp(sphere.phi+step[1],.01,Math.PI-.01)
  camera.position.setFromSpherical(sphere).add(controls.target)
  controls.update()
  e.preventDefault()
}

// Release the previous scene and bitmap storage on each successful swap.
// Ignore an earlier request if the user moved on during texture decoding.
function bytes(file){
  return new Promise((resolve,reject)=>{
    const script=document.createElement('script')
    script.src='models/'+file
    script.onload=()=>{
      try{
        const data=script.glb
        const array=Uint8Array.fromBase64?Uint8Array.fromBase64(data):Uint8Array.from(atob(data),c=>c.charCodeAt(0))
        resolve(array.buffer)
      }catch(error){reject(error)}
      finally{delete script.glb;script.remove()}
    }
    script.onerror=()=>{script.remove();reject(Error('Keep the models folder beside this page.'))}
    document.head.append(script)
  })
}

function status(){
  const moving=active?.moving&&+speed.value>0
  button.disabled=clock.disabled=!moving
  button.classList.toggle('playing',!!(play&&moving))
  $('verb').textContent=moving?(play?'Pause':'Play'):'Still'
  $('air').hidden=$('bearing').hidden=!(active?.moving??true)
  $('still').hidden=!!(active?.moving??true)
  $('speedValue').textContent=speed.value+' m/s'
  $('heading').textContent=direction.value+'°'
  $('arrow').style.transform='rotate('+direction.value+'deg)'
  channel.value=+$('mode').value
  $('key').hidden=!channel.value
  previous=undefined
  dirty=true
}

function step(now){
  const run=play&&active?.moving&&+speed.value>0&&!document.hidden
  if(active&&(dirty||run)){
    if(run&&previous!==undefined)time=(time+Math.min(.1,(now-previous)/1000))%64
    clock.value=time
    $('clock').textContent=time.toFixed(1)+' s'
    windFrame(active.height,active.moving?+speed.value:0,time,defaultPhase,+direction.value*Math.PI/180,motion.value)
    ground.visible=shadow.visible=!active.host&&camera.position.y>0
    dirty=transition?.(now-(previous??now))??false
    renderer.render(scene,camera)
  }
  previous=now
  requestAnimationFrame(step)
}

const firstOf=(items,field)=>[...new Map(items.map(r=>[r[field],r])).values()]
const forms=firstOf(rows.map(r=>({...r,code:r.id+'/'+r.variant})),'code')
const species=firstOf(rows,'id').sort((a,b)=>a.label.localeCompare(b.label))
const one=($select,items,choose,value,label)=>{
  $select.replaceChildren(...items.map(x=>new Option(label(x),value(x))))
  if(items.some(x=>String(value(x))===String(choose)))$select.value=choose
  $select.disabled=items.length===1
}
const mib=n=>(n/1048576).toFixed(2)+' MiB'

async function show(){
  const id=$('species').value,index=+$('variant').value,serial=++request
  const form=rows.filter(r=>r.id===id&&r.variant===index)
  const middle=form.find(r=>r.lod===1)
  for(const rb of radios)rb.disabled=rb.value==='auto'?!middle?.auto:!form.some(r=>r.lod===+rb.value)
  if(!radios.some(rb=>rb.checked&&!rb.disabled))radios.find(rb=>!rb.disabled).checked=true
  const lod=radios.find(rb=>rb.checked).value
  const auto=lod==='auto',chosen=auto?middle:form.find(r=>r.lod===+lod)
  const far=auto&&form.find(r=>r.lod===2)
  $('notice').textContent='Loading '+chosen.label+'…'
  $('save').hidden=true
  const next=new T.Group()
  try{
    let raw
    for(const entry of far?[chosen,far]:[chosen]){
      raw=await bytes(entry.file)
      if(request!==serial)return
      const {scene:part}=await loader.parseAsync(raw,'')
      next.add(part)
      if(request!==serial)return
    }
    const change=far?automatic(...next.children,chosen):undefined
    if(!far)prepare(next)
    const changed=id!==active?.id||index!==active?.variant
    if(model)release(model)
    if(download)URL.revokeObjectURL(download)
    download=undefined
    model=next
    scene.add(model)
    transition=change
    delete canvas.dataset.far
    controls.minZoom=middle?.auto ? .04 : .42
    active=chosen
    if(changed)frame(form)
    ruler()
    status()
    const position=forms.findIndex(r=>r.id===id&&r.variant===index)+1
    $('counter').textContent='Specimen '+String(position).padStart(2,'0')+' / '+String(forms.length).padStart(2,'0')
    $('speciesName').textContent=chosen.label
    $('latin').textContent=chosen.latin??''
    $('height').textContent=chosen.host?'Host attachment':chosen.max[1].toFixed(2)+' m tall'
    $('triangles').textContent=chosen.triangles.toLocaleString('en-US')
    $('handoff').hidden=!auto
    $('files').textContent=auto?'Both GLBs':'GLB'
    $('bytes').textContent=mib(chosen.bytes+(far?far.bytes:0))
    $('residency').textContent=mib(chosen.viewBytes)
    $('residency').title='36 views at '+chosen.side+' px per model in Thrum'
    if(!auto){
      download=URL.createObjectURL(new Blob([raw],{type:'model/gltf-binary'}))
      $('save').href=download
      $('save').download=chosen.name
      $('save').hidden=false
    }else $('save').removeAttribute('href')
    $('notice').textContent=''
    document.title=chosen.label+' · Grove'
    canvas.dataset.file=chosen.file
    history.replaceState(null,'','#'+new URLSearchParams({species:id,form:index,lod}))
  }catch(error){
    if(request!==serial)return
    $('notice').textContent='Could not show this plant. '+error.message
    console.error(error)
  }finally{
    if(next!==model)release(next)
  }
}

function choose(id){
  const items=forms.filter(r=>r.id===$('species').value)
  one($('variant'),items,id,r=>r.variant,r=>r.role?r.role[0].toUpperCase()+r.role.slice(1).replaceAll('-',' '):'Form '+(r.variant+1))
  show()
}
button.onclick=()=>{play=!play;status()}
clock.oninput=()=>{play=false;time=+clock.value;status()}
speed.oninput=direction.oninput=$('mode').onchange=status
$('light').onchange=()=>{if(bounds)light()}
$('species').onchange=()=>choose()
$('variant').onchange=$('detail').onchange=show
one($('species'),species,selection.get('species')??'alder',r=>r.id,r=>r.label)
const lod=radios.find(rb=>rb.value===selection.get('lod'))
if(lod)lod.checked=true
choose(selection.get('form'))
requestAnimationFrame(step)
