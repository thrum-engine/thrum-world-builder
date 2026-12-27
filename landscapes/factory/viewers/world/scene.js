import * as T from '/three.js'
import {sample,hash} from '/terrain.mjs'
const $=q=>document.querySelector(q), canvas=$('#view'),status=$('#status')
const request=async(url,value)=>{
  const response=await fetch(url,value?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(value)}:{})
  if(!response.ok) throw Error(await response.text())
  return response
}
window.addEventListener('unhandledrejection',e=>status.textContent=e.reason)
window.addEventListener('error',e=>status.textContent=e.message)
const state=await (await request('/state')).json()
const old=location.hash==='#previous'&&state.previous
const {recipe:r,nx,nz,revision,checks,hashes,banks:habitat}=old||state.current
const streaming=habitat ? await import('/banks.js') : null
const stemSolids=new Map()
const product=f=>'/'+revision+'/'+f
const [h,surface]=await Promise.all(['ground.bin','surface.bin'].map(async(f,i)=>
  new (i?Uint32Array:Float32Array)(await (await request(product(f))).arrayBuffer(),28)))
const {width,length,step,origin:[x0,z0]}=r.grid
const ground=(x,z)=>sample({nx,nz,h},r,x,z)
const floor=(x,z)=>Math.max(ground(x,z),-z*r.river.fall)
const scene=new T.Scene(),camera=new T.PerspectiveCamera(58,1,0.07,2100)
const renderer=new T.WebGLRenderer({canvas,antialias:true})
renderer.setPixelRatio(Math.min(1.5,devicePixelRatio))
const fog=new T.Color('#987e82')
scene.fog=new T.FogExp2(fog,0.0052)
const sun=new T.DirectionalLight('#ffd29f',1.8),fill=new T.HemisphereLight('#ffe3d7','#9c8681',1.3)
sun.position.set(-2,1,-1)
scene.add(sun,fill)
const pos=new Float32Array(h.length*3),rgb=new Float32Array(pos.length),indices=[]
const colors=['#967457','#3e4933','#756760','#696465'].map(c=>new T.Color(c))
for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){
  const k=j*nx+i, x=x0+i*step,z=z0+j*step
  pos.set([x,h[k],z],k*3)
  colors[surface[k]&255].clone().multiplyScalar(0.73+0.48*hash(i,j,r.seed)).toArray(rgb,k*3)
  if(i<nx-1&&j<nz-1) indices.push(k,k+nx,k+nx+1,k,k+nx+1,k+1)
}
const geo=new T.BufferGeometry()
geo.setIndex(indices)
geo.setAttribute('position',new T.BufferAttribute(pos,3))
geo.setAttribute('color',new T.BufferAttribute(rgb,3))
geo.computeVertexNormals()
const terrain=new T.Mesh(geo,new T.MeshLambertMaterial({vertexColors:true,side:T.DoubleSide}))
scene.add(terrain)
// A reflected render of the same stand gives a visible test of the open sky corridor.
const target=new T.WebGLRenderTarget(640,384)
const reflection=new T.PerspectiveCamera()
const daylight={value:0}
const sky=new T.Mesh(new T.SphereGeometry(1300,40,28),new T.ShaderMaterial({
  uniforms:{day:daylight},side:T.BackSide,depthWrite:false,
  vertexShader:'varying vec3 dir; void main(){dir=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader:`
    varying vec3 dir; uniform float day;
    void main(){
      vec3 v=normalize(dir);
      float y=max(0.,v.y);
      vec3 dusk=mix(vec3(1.,.49,.27),vec3(.18,.19,.30),smoothstep(.0,.48,y));
      dusk+=vec3(.65,.29,.12)*pow(max(0.,dot(v,normalize(vec3(-.25,.12,-1.)))),15.);
      gl_FragColor=vec4(mix(dusk,mix(vec3(.79,.88,1.),vec3(.22,.45,.75),smoothstep(.0,.7,y)),day),1.);
      #include <colorspace_fragment>
    }`
}))
scene.add(sky)
const plane=new T.PlaneGeometry(width,length)
plane.rotateX(-Math.PI/2)
plane.translate(x0+width/2,0,z0+length/2)
const vertices=plane.attributes.position
for(let i=0;i<vertices.count;i++)vertices.setY(i,-vertices.getZ(i)*r.river.fall)
const water=new T.Mesh(plane,new T.ShaderMaterial({
  uniforms:{ref:{value:target.texture},mirror:{value:new T.Matrix4()}},side:T.DoubleSide,
  vertexShader:`uniform mat4 mirror; varying vec4 p; varying vec3 v;
    void main(){v=position;p=mirror*vec4(position,1.);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
  fragmentShader:`uniform sampler2D ref; varying vec4 p; varying vec3 v;
    void main(){
      vec2 uv=p.xy/p.w*.5+.5;
      float wave=sin(v.z*24.+3.*sin(v.x*1.6+v.z))*sin(v.z*8.+v.x*3.);
      float grazing=pow(1.-abs(normalize(cameraPosition-v).y),3.);
      vec3 c=texture2D(ref,uv+vec2(.001,.004)*wave).rgb;
      gl_FragColor=vec4(mix(vec3(.047,.086,.093),c,.22+.56*grazing)+.007*wave,1.);
      #include <colorspace_fragment>
    }`
}))
scene.add(water)
// Stacked tapered crowns give scale and skyline only. No library models required.
const trees=new T.Group()
scene.add(trees)
const stems=[],crowns=[],stones=[],dummy=new T.Object3D()
for(let j=1;j<nz-1;j++) for(let i=1;i<nx-1;i++){
  const k=j*nx+i, weight=(surface[k]>>>8)&255
  const rand=s=>hash(i,j,r.seed+s)
  const x=x0+(i+rand(2)-0.5)*step,z=z0+(j+rand(3)-0.5)*step
  if((surface[k]&255)===2 && h[k]+z*r.river.fall>-.25 && rand(4)<0.55){
    const a=0.045+rand(8)**5*0.36
    if(!habitat||!Object.hasOwn(habitat.tiles,Math.floor(x/habitat.cellSize)+'_'+Math.floor(z/habitat.cellSize)))
      stones.push([x,ground(x,z),z,a,a*0.6,a*0.83,rand(6)])
  }
  if(!weight||rand(0)>0.106*step*step*weight/255) continue
  const y=ground(x,z), size=4+rand(6)**1.4*19, w=size*(0.092+rand(5)*0.065)
  if(streaming){
    const solid={x,z,radius:size*.01}
    const buckets=new Set()
    for(const dx of [-.5,.5])for(const dz of [-.5,.5])buckets.add(streaming.keyForStem(x+dx,z+dz))
    for(const bucket of buckets){
      if(!stemSolids.has(bucket))stemSolids.set(bucket,[])
      stemSolids.get(bucket).push(solid)
    }
  }
  stems.push([x,y+size*.42-.24,z,size*.01,size*.86,size*.01,rand(6)])
  for(let m=0;m<6;m++){
    const a=w*(1-m*0.132), b=size*(.30-.016*m)
    crowns.push([x,y+size*(.22+m*.127)+b*.5,z,a,b,a,rand(7+m)])
  }
}
function instances(list,geometry,color,parent){
  const mesh=new T.InstancedMesh(geometry,new T.MeshLambertMaterial({color}),list.length)
  list.forEach(([x,y,z,a,b,c,s],i)=>{
    dummy.position.set(x,y,z);dummy.scale.set(a,b,c);dummy.rotation.y=s*6.28;dummy.updateMatrix()
    mesh.setMatrixAt(i,dummy.matrix)
    mesh.setColorAt(i,new T.Color().setScalar(.58+s*.65))
  })
  parent.add(mesh)
}
const crown=new T.ConeGeometry(1,1,9,1,true)
const tips=crown.attributes.position
for(let i=0;i<tips.count;i++){
  if(tips.getY(i)>0)continue
  const spread=.65+hash(i%9,2,1)*.52
  tips.setXYZ(i,tips.getX(i)*spread,-.3-.46*hash(i%9,4,9),tips.getZ(i)*spread)
}
crown.computeVertexNormals()
instances(crowns,crown,'#193a32',trees)
instances(stems,new T.CylinderGeometry(.62,1,1,6),'#493831',trees)
instances(stones,new T.DodecahedronGeometry(1),'#83766b',scene)
let yaw,pitch,lift,dirty=true,day=false,map=false
const study=streaming?.banks({manifest:habitat,terrain,stems,scene,trees,ground,stemSolids,request,invalidate:()=>{dirty=true}})
const rad=Math.PI/180
const pose=()=>[...camera.position.toArray(),yaw,pitch]
function restore([x,y,z,a,b]){
  camera.position.set(x,y,z);yaw=a;pitch=b;lift=y-floor(x,z);dirty=true
}
function jump(v){
  leaveMap()
  restore([v.x,floor(v.x,v.z)+v.height,v.z,v.yaw*rad,v.pitch*rad])
  document.querySelectorAll('nav button').forEach(el=>el.ariaPressed=String(el.textContent===v.name))
}
const top=new T.OrthographicCamera(-1,1,1,-1,1,2000)
top.position.set(x0+width/2,900,z0+length/2);top.up.set(0,0,-1);top.lookAt(top.position.x,0,top.position.z)
function resize(){
  const w=canvas.clientWidth,b=canvas.clientHeight
  renderer.setSize(w,b,false)
  camera.aspect=w/b;camera.updateProjectionMatrix()
  const span=Math.max(width/camera.aspect,length)*.515
  top.left=-span*camera.aspect;top.right=-top.left;top.top=span;top.bottom=-span;top.updateProjectionMatrix()
  dirty=true
}
new ResizeObserver(resize).observe(canvas)
const normal=new T.Vector3(0,1,r.river.fall).normalize()
function render(){
  study?.update(camera.position,yaw,map)
  const eye=map?top:camera
  camera.rotation.set(pitch,-yaw,0,'YXZ')
  camera.updateMatrixWorld();top.updateMatrixWorld()
  scene.fog=map?null:new T.FogExp2(day?'#c9dae4':fog,day ? .0024 : .0041)
  sky.visible=!map
  scene.background=new T.Color('#172323')
  reflection.copy(camera)
  reflection.position.reflect(normal)
  reflection.up.copy(camera.up).reflect(normal)
  reflection.lookAt(camera.getWorldDirection(new T.Vector3()).reflect(normal).add(reflection.position))
  reflection.updateMatrixWorld()
  water.material.uniforms.mirror.value.multiplyMatrices(reflection.projectionMatrix,reflection.matrixWorldInverse)
  // Hide submerged triangles from the reflected camera.
  renderer.clippingPlanes=[new T.Plane(normal,0)]
  sky.position.copy(reflection.position)
  water.visible=false;renderer.setRenderTarget(target);renderer.render(scene,reflection)
  renderer.clippingPlanes=[];renderer.setRenderTarget(null);water.visible=true
  sky.position.copy(camera.position)
  const here=$('#here')
  here.hidden=!map
  if(map){
    const p=camera.position.clone().project(top)
    here.style.left=(p.x+1)*50+'%';here.style.top=(1-p.y)*50+'%'
    here.style.transform='translate(-50%,-50%) rotate('+yaw+'rad)'
  }
  if(map)water.material=flat
  renderer.render(scene,eye)
  water.material=river
  const {x,y,z}=camera.position
  $('#coords').textContent=map?'Top view · north up':('X '+x.toFixed(1)+'   Z '+z.toFixed(1)+'   Elev. '+y.toFixed(1)+' m')
  for(const [el,n] of markers){
    const p=new T.Vector3(...n.point).project(eye)
    el.hidden=p.z>1||p.z< -1||Math.abs(p.x)>1||Math.abs(p.y)>1
    el.style.left=(p.x+1)*50+'%';el.style.top=(1-p.y)*50+'%'
  }
}
const flat=new T.MeshBasicMaterial({color:'#487c89',side:T.DoubleSide}),river=water.material
const keys=new Set(), markers=[]
let drag,placing=false,draft
function leaveMap(){
  map=false;$('#map').ariaPressed='false';dirty=true
  $('#help').textContent='Drag to look · WASD to walk · Shift for speed'
}
$('#map').onclick=()=>{
  if(map)return leaveMap()
  map=true;dirty=true;$('#map').ariaPressed='true'
  $('#help').textContent='Click terrain to walk there'
}
$('#light').onclick=()=>{
  day=!day;daylight.value=+day
  fill.color.set(day?'#e4f0ff':'#ffe3d7');fill.intensity=day?2:1.3
  sun.position.y=day?4:1;sun.color.set(day?'white':'#ffd29f')
  $('#light').textContent=day?'Sunset':'Daylight';dirty=true
}
$('#trees').onclick=()=>{
  trees.visible=!trees.visible;$('#trees').ariaPressed=String(trees.visible);dirty=true
}
function pick(e){
  const rect=canvas.getBoundingClientRect(),ray=new T.Raycaster()
  ray.setFromCamera({x:2*(e.clientX-rect.left)/rect.width-1,y:1-2*(e.clientY-rect.top)/rect.height},map?top:camera)
  return ray.intersectObjects([terrain,water],false)[0]?.point
}
canvas.onpointerdown=e=>{
  canvas.setPointerCapture(e.pointerId)
  drag=[e.clientX,e.clientY,yaw,pitch]
}
canvas.onpointermove=e=>{
  if(!drag||map||placing)return
  yaw=drag[2]-(e.clientX-drag[0])*.004
  pitch=T.MathUtils.clamp(drag[3]+(e.clientY-drag[1])*.004,-1.52,1.52)
  dirty=true
}
canvas.onpointercancel=()=>drag=null
canvas.onpointerup=e=>{
  drag=null
  if(!map&&!placing)return
  const p=pick(e)
  if(!p){status.textContent='Choose a spot on the terrain or river';return}
  if(placing){
    draft={revision,point:p.toArray(),camera:map?[p.x,p.y+1.65,p.z,yaw,0]:pose()}
    status.textContent='Pin at X '+p.x.toFixed(1)+' · Z '+p.z.toFixed(1)
    $('form').hidden=false;$('textarea').focus()
  } else {
    if(study && ground(p.x,p.z)+p.z*habitat.fall<-.36){status.textContent='Choose dry land or shallow water to walk';return}
    leaveMap();restore([p.x,floor(p.x,p.z)+1.65,p.z,yaw,0]);status.textContent=''
  }
}
function cancel(){
  placing=false;draft=null;canvas.style.cursor='';$('form').hidden=true
  $('textarea').value='';status.textContent='';$('#pin').textContent='＋ Pin feedback'
}
$('#cancel').onclick=cancel
$('#pin').onclick=()=>{
  if(placing)return cancel()
  placing=true;canvas.style.cursor='crosshair';status.textContent='Click the ground or water to pin a note'
  $('#pin').textContent='Cancel pin'
}
function addNote(n){
  const el=document.createElement('button'),btn=document.createElement('button')
  el.textContent=markers.length+1;el.className='marker';el.title=n.text
  btn.textContent=el.textContent+' · '+n.text+(n.revision===revision?'':' (earlier terrain)')
  el.onclick=btn.onclick=()=>{leaveMap();restore(n.camera)}
  $('#pins').append(el);$('#notes').append(btn);markers.push([el,n]);dirty=true
}
$('form').onsubmit=async e=>{
  e.preventDefault()
  const response=await request('/notes',{...draft,text:$('textarea').value})
  addNote(await response.json());cancel()
}
for(const n of await (await request('/notes')).json())addNote(n)
$('#name').textContent=document.title=r.name
$('#target').hidden=!state.reference
$('#rev').textContent=revision.slice(0,7)
$('#stats').textContent=width+' × '+length+' m · '+step+' m grid\n'+stems.length+' tree proxies\nMaximum trail grade '+(checks.maxTrailGrade*100).toFixed(1)+'%\nMinimum centre depth '+checks.minChannelDepth.toFixed(2)+' m'
for(const f of Object.keys(hashes)){
  const a=document.createElement('a');a.textContent=f;a.href=product(f);a.download=f;$('#files').append(a)
}
for(const v of [...r.views,...(habitat?.sites||[])]){
  const b=document.createElement('button')
  b.textContent=v.name;b.onclick=()=>jump(v);$('nav').append(b)
}
function reload(hash){
  sessionStorage.setItem('pose:'+r.name,JSON.stringify(pose()))
  location.hash=hash;location.reload()
}
$('#compare').hidden=!state.previous
$('#compare').textContent=old?'Latest':'Previous'
$('#compare').onclick=()=>reload(old?'':'previous')
$('#refresh').onclick=async()=>{status.textContent='Rebuilding…';await request('/refresh',{});reload('')}
window.onkeydown=e=>{
  if(e.target.tagName==='TEXTAREA')return
  if(e.code==='Escape')cancel()
  keys.add(e.code)
}
window.onkeyup=e=>keys.delete(e.code)
window.onblur=()=>{keys.clear();drag=null}
jump(r.views[0])
const saved=sessionStorage.getItem('pose:'+r.name)
if(saved){restore(JSON.parse(saved));sessionStorage.removeItem('pose:'+r.name)}
resize();status.textContent=''
let then=performance.now()
function tick(now){
  const dt=Math.min(.09,(now-then)/1000);then=now
  if(!map && keys.size){
    const speed=(keys.has('ShiftLeft')?12:2.8)*dt
    const f=keys.has('KeyW')-keys.has('KeyS'),s=keys.has('KeyD')-keys.has('KeyA')
    const p=camera.position
    const pace=speed/Math.max(1,Math.hypot(f,s))
    const dx=pace*(f*Math.sin(yaw)+s*Math.cos(yaw)),dz=pace*(s*Math.sin(yaw)-f*Math.cos(yaw))
    const target=study&&lift<3?study.move(p.x,p.z,dx,dz):{x:p.x+dx,z:p.z+dz}
    p.x=T.MathUtils.clamp(target.x,x0,x0+width)
    p.z=T.MathUtils.clamp(target.z,z0,z0+length)
    p.y=floor(p.x,p.z)+lift;dirty=true
  }
  if(dirty){render();dirty=false}
  requestAnimationFrame(tick)
}
tick(then)

// Never pull the reviewer away from a viewpoint or discard a note in progress.
const update=document.createElement('button')
update.textContent='New build available'
update.hidden=true
update.onclick=()=>reload('')
$('#tools').append(update)
setInterval(async()=>{
  if(document.hidden)return
  try{
    const next=await (await request('/state')).json()
    update.hidden=(next.current.revision===state.current.revision && next.current.banks?.id===state.current.banks?.id) || placing
    const entries=await (await request('/notes')).json()
    for(const entry of entries.slice(markers.length))addNote(entry)
  }catch{ /* Keep the loaded terrain explorable during a server restart. */ }
},6000)
