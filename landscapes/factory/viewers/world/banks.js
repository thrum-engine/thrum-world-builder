import * as T from '/three.js'
import {wanted,tier,walk,collisionRule} from '/habitat.mjs'
export {keyForStem} from '/habitat.mjs'
import {hash} from '/terrain.mjs'

const TAU=Math.PI*2
const tint=new T.Color(),up=new T.Vector3(0,1,0)
const tmp=new T.Object3D()
const bark=new T.MeshStandardMaterial({color:'#4c3525',roughness:.96})
const blade=new T.MeshLambertMaterial({vertexColors:true,side:T.DoubleSide})
const stone=new T.MeshStandardMaterial({roughness:.78,vertexColors:true})
const pebblePalette=['#91877e','#b3a493','#625d58','#75797b','#827269','#aa9a89'].map(c=>new T.Color(c))
function rock(variant,near){
  const g=new T.IcosahedronGeometry(1,near?1:0)
  const p=g.attributes.position
  const colors=[]
  for(let i=0;i<p.count;i++){
    const x=p.getX(i),y=p.getY(i),z=p.getZ(i)
    const s=1+.088*Math.sin(5*x+variant)*Math.cos(3*z+2*y)+.06*z
    p.setXYZ(i,s*(x+.1*y),s*y*(.51+.12*Math.sin(variant)),s*z*(.72+.1*Math.cos(variant)))
    const v=(.8+.28*y)*(.9+.13*Math.cos(x*7+variant+y*2))
    colors.push(v,v,v)
  }
  g.setAttribute('color',new T.Float32BufferAttribute(colors,3))
  g.computeVertexNormals()
  const normals=g.attributes.normal
  for(let i=0;i<p.count;i++){
    const n=new T.Vector3().fromBufferAttribute(p,i).multiply(new T.Vector3(1,3.8,1.9)).normalize()
    n.lerp(new T.Vector3().fromBufferAttribute(normals,i),.34).normalize()
    normals.setXYZ(i,n.x,n.y,n.z)
  }
  return g
}
function plant(kind,variant,near){
  const pos=[],rgb=[]
  const fern=kind==='fern'
  const triangle=(a,b,c,light)=>{
    for(const v of [a,b,c]){
      pos.push(...v)
      const k=light*(.4+v[1]*.83)
      rgb.push(k*(fern?.12:.29),k*(fern?.25:.31),k*.051)
    }
  }
  const count=fern?10:near?17:8
  for(let i=0;i<count;i++){
    const t=i*2.39996+variant*1.6
    const l=.68+.46*hash(i,variant,4),shade=.58+.63*hash(i,variant,7)
    const height=l*(1-i/count*.55),spread=l*(.23+.72*i/count)
    const v=(s,a=0,b=0)=>[Math.cos(t)*spread*s-Math.sin(t)*a,
      height*(1.9*s-1.08*s*s)+b, Math.sin(t)*spread*s+Math.cos(t)*a]
    if(!fern){
      triangle(v(0,-.021),v(0,.021),v(.65,.012),shade)
      triangle(v(0,-.021),v(.65,.012),v(.65,-.012),shade)
      triangle(v(.65,-.012),v(.65,.012),v(1),shade)
      continue
    }
    const segments=near?13:5
    for(let j=0;j<segments;j++){
      const s=j/segments,u=(j+1)/segments
      const w=near?.006:.065*Math.sin(Math.PI*s)+.007
      triangle(v(s,-w),v(s,w),v(u,w),shade)
      triangle(v(u,w),v(u,-w),v(s,-w),shade)
      if(near&&s>.14)for(const d of [1,-1]){
        const end=v(s+.115,d*(.15*Math.sin(Math.PI*s)**.7),.015)
        triangle(v(s),v(s+.065),end,shade*1.27)
      }
    }
  }
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.Float32BufferAttribute(pos,3))
  g.setAttribute('color',new T.Float32BufferAttribute(rgb,3))
  g.computeVertexNormals()
  return g
}
function branch(a,b,r,material){
  const delta=b.clone().sub(a)
  const obj=new T.Mesh(new T.CylinderGeometry(r*.81,r,delta.length(),12),material)
  obj.position.copy(a).lerp(b,.5)
  obj.quaternion.setFromUnitVectors(up,delta.normalize())
  return obj
}
const shapes=new Map()
function shape(kind,variant,near){
  const key=kind+variant+near
  if(!shapes.has(key))shapes.set(key,kind==='cobble'?rock(variant,near):
    kind==='twig'?new T.CylinderGeometry(.021,.036,2,5):plant(kind,variant,near))
  return shapes.get(key)
}
// Resolve the same stable cell records at either level. Never roll new transforms.
function assemble(items,near,ground){
  const group=new T.Group(),buckets=new Map()
  for(const p of items){
    if(!near && (p.kind==='twig'||p.size<.08))continue
    const geometry=shape(p.kind,p.kind==='cobble'?p.variant:p.variant%2,near)
    if(!buckets.has(geometry))buckets.set(geometry,[])
    buckets.get(geometry).push(p)
  }
  for(const [geometry,list] of buckets){
    const kind=list[0].kind
    const mesh=new T.InstancedMesh(geometry,kind==='cobble'?stone:kind==='twig'?bark:blade,list.length)
    list.forEach((p,i)=>{
      tmp.position.set(p.x,p.y,p.z)
      tmp.rotation.set(0,p.angle,0)
      tmp.scale.setScalar(p.size)
      tint.setScalar(.78+.46*p.tone)
      if(kind==='cobble'){
        tmp.position.y+=p.size*.087
        tmp.rotateX(.42*(p.tone-.5))
        tint.multiply(pebblePalette[p.variant]).multiplyScalar(1-.48*p.wet)
      }else if(kind==='twig'){
        const v=new T.Vector3(Math.cos(p.angle),0,Math.sin(p.angle))
        v.y=(ground(p.x+v.x*p.size,p.z+v.z*p.size)-ground(p.x-v.x*p.size,p.z-v.z*p.size))/(2*p.size)
        tmp.quaternion.setFromUnitVectors(up,v.normalize())
        tmp.position.y+=.007
      }else tmp.position.y-=.008
      tmp.updateMatrix();mesh.setMatrixAt(i,tmp.matrix);mesh.setColorAt(i,tint)
    })
    group.add(mesh)
  }
  return group
}

// A small, fixed review atlas. Stamp each verified cell once, independently
// of the draw tier. The second layer can change when a log is cleared.
function groundDetail(terrain,manifest,stems){
  const cells=Object.keys(manifest.tiles).map(k=>k.split('_').map(Number))
  const edge=(axis)=>Math.min(...cells.map(p=>p[axis]))*manifest.cellSize-2
  const west=edge(0),north=edge(1)
  const span=Math.max(...cells.map(([i,j])=>Math.max((i+1)*manifest.cellSize-west,(j+1)*manifest.cellSize-north)))+2
  const n=2048
  function layer(){
    const canvas=document.createElement('canvas')
    canvas.width=canvas.height=n
    const ctx=canvas.getContext('2d')
    ctx.fillStyle='#fff';ctx.fillRect(0,0,n,n)
    ctx.scale(n/span,n/span);ctx.translate(-west,-north)
    return ctx
  }
  const base=layer(),out=layer()
  const ao=new T.CanvasTexture(out.canvas)
  ao.flipY=false
  const stamp=document.createElement('canvas')
  stamp.width=stamp.height=64
  const ctx=stamp.getContext('2d'),gradient=ctx.createRadialGradient(32,32,0,32,32,32)
  gradient.addColorStop(0,'#000');gradient.addColorStop(.45,'#0008');gradient.addColorStop(1,'#0000')
  ctx.fillStyle=gradient;ctx.fillRect(0,0,64,64)
  function shade(layer,x,z,r,alpha){
    layer.globalAlpha=alpha
    layer.drawImage(stamp,x-r,z-r,r*2,r*2)
  }
  for(const [x,,z,r] of stems){
    if(x<west||z<north||x>west+span||z>north+span)continue
    shade(base,x,z,r*6,.75);shade(base,x+r*7,z,r*19,.29)
  }
  const pixels=new Uint8Array(512*512)
  for(let i=0;i<pixels.length;i++)pixels[i]=Math.round(255*hash(i%512,i>>9,362))
  const grain=new T.DataTexture(pixels,512,512,T.RedFormat)
  grain.wrapS=grain.wrapT=T.RepeatWrapping
  grain.generateMipmaps=true;grain.minFilter=T.LinearMipmapLinearFilter;grain.magFilter=T.LinearFilter;grain.needsUpdate=true
  terrain.material.onBeforeCompile=shader=>{
    shader.uniforms.contactMap={value:ao};shader.uniforms.grainMap={value:grain}
    shader.uniforms.area={value:new T.Vector3(west,north,span)}
    shader.uniforms.fall={value:manifest.fall}
    shader.vertexShader='varying vec3 site;\n'+shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\n site=position;')
    shader.fragmentShader='varying vec3 site; uniform sampler2D contactMap,grainMap; uniform vec3 area; uniform float fall;\n'+
      shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
        vec2 st=site.xz;
        float contact=texture2D(contactMap,clamp((st-area.xy)/area.z,0.001,0.999)).r;
        contact=mix(contact,1.,smoothstep(15.,26.,distance(cameraPosition,site)));
        float grain=.31+texture2D(grainMap,st/6.0).r*.8+texture2D(grainMap,st/32.0).r*.39+texture2D(grainMap,st/200.0).r*.34;
        float damp=smoothstep(.02,.23,site.y+site.z*fall+.07*(grain-1.));
        diffuseColor.rgb*=grain*contact*mix(vec3(.39,.46,.54),vec3(1.),damp);`)
  }
  let dirty=true
  const drawn=new Set()
  return {
    add(record){
      if(drawn.has(record.name))return
      drawn.add(record.name)
      for(const p of record.items){
        if(p.kind==='twig')continue
        const r=p.size*(p.kind==='cobble'?1.7:1.04)
        shade(base,p.x+r*.15,p.z+r*.09,r,.9)
      }
      dirty=true
    },
    refresh(logs,cleared,force=false){
      if(!dirty&&!force)return
      out.save();out.resetTransform();out.globalAlpha=1;out.drawImage(base.canvas,0,0);out.restore()
      for(const p of logs)if(!cleared.has(p.id)){
        const steps=Math.ceil(Math.hypot(p.endX-p.x,p.endZ-p.z)/p.radius)
        for(let i=0;i<=steps;i++)shade(out,p.x+(p.endX-p.x)*i/steps,p.z+(p.endZ-p.z)*i/steps,p.radius*2.7,.45)
      }
      ao.needsUpdate=true;dirty=false
    }
  }
}

export function banks({manifest,terrain,stems,scene,trees,ground,stemSolids,request,invalidate}){
  const detail=groundDetail(terrain,manifest,stems)
  const active=new Map(),layers=new T.Group(),names=Object.keys(manifest.tiles)
  scene.add(layers)
  const storageKey='valley:cleared:'+manifest.world
  const cleared=new Set(JSON.parse(localStorage.getItem(storageKey)||'[]'))
  const logs=manifest.solids.filter(p=>p.kind==='log')
  const objects=new Map()
  for(const p of logs){
    const a=new T.Vector3(p.x,p.y,p.z),b=new T.Vector3(p.endX,p.endY,p.endZ)
    const trunk=branch(a,b,p.radius,bark)
    trunk.visible=!cleared.has(p.id)
    scene.add(trunk);objects.set(p.id,trunk)
    for(let k=0;k<8;k++){
      const base=a.clone().lerp(b,(k+.5)/8)
      const tip=base.clone().add(new T.Vector3(.2*Math.cos(k),.28+.18*Math.sin(k),.4))
      const stub=branch(base,tip,p.radius*.23,bark)
      trunk.attach(stub)
    }
  }
  const counters={loads:0,evictions:0}
  const panel=document.createElement('details')
  panel.innerHTML='<summary>Walking study</summary><p></p><button>Clear windfall</button>'
  document.querySelector('#notes').after(panel)
  const button=panel.querySelector('button')
  const log=logs[0]
  button.hidden=!log
  function sync(){
    if(!log)return
    detail.refresh(logs,cleared,true)
    const gone=cleared.has(log.id)
    objects.get(log.id).visible=!gone
    button.textContent=gone?'Restore windfall':'Clear windfall'
    localStorage.setItem(storageKey,JSON.stringify([...cleared]))
    invalidate()
  }
  button.onclick=()=>{if(cleared.has(log.id))cleared.delete(log.id);else cleared.add(log.id);sync()}
  sync()
  function dispose(record){
    if(!record.group)return
    layers.remove(record.group)
    record.group.children.forEach(m=>m.dispose())
    record.group=null
  }
  async function load(record){
    try{
      const data=await (await request('/banks/'+manifest.id+'/'+record.name+'.json')).arrayBuffer()
      const digest=await crypto.subtle.digest('SHA-256',data)
      const hash=Array.from(new Uint8Array(digest),b=>b.toString(16).padStart(2,'0')).join('')
      if(hash!==manifest.tiles[record.name])throw Error('Cell digest mismatch')
      if(active.get(record.name)!==record)return
      record.items=JSON.parse(new TextDecoder().decode(data));counters.loads++;detail.add(record)
    }catch(error){
      record.error=error.message
    }
    invalidate()
  }
  let last=''
  function update(p,yaw,map){
    const list=map||p.y-ground(p.x,p.z)>40?[]:wanted(names,p.x,p.z,Math.sin(yaw),-Math.cos(yaw),active)
    const keep=new Set(list.map(it=>it.name))
    for(const [name,record] of active)if(!keep.has(name)){
      dispose(record);active.delete(name);counters.evictions++
    }
    let near=0,mid=0,pending=0,total=0
    const errors=[]
    for(const {name,distance} of list){
      if(!active.has(name)){
        const record={name}
        active.set(name,record);load(record)
      }
      const record=active.get(name)
      if(record.error){errors.push(record.error);continue}
      if(!record.items){pending++;continue}
      const level=tier(distance,record.level)
      if(record.level!==level){
        dispose(record);record.level=level
        if(level!=='hidden'){
          record.group=assemble(record.items,level==='near',ground)
          layers.add(record.group)
        }
      }
      if(record.group){
        if(level==='near')near++;else mid++
        for(const mesh of record.group.children){
          mesh.visible=trees.visible||mesh.material!==blade
          if(mesh.visible)total+=mesh.count
        }
      }
    }
    detail.refresh(logs,cleared)
    const info=near+' near · '+mid+' reduced · '+pending+' loading · '+total+' instances · '+counters.evictions+' evictions '+errors.join(', ')
    if(last!==info){panel.querySelector('p').textContent=info;last=info}
    panel.dataset.pending=pending
    panel.dataset.errors=errors.length
    panel.dataset.near=near
    panel.dataset.count=total
  }
  const allowed=collisionRule(manifest,ground,cleared,stemSolids)
  return {update,move:(x,z,dx,dz)=>walk(x,z,dx,dz,allowed)}
}
