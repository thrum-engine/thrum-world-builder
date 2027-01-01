import * as T from 'three'
import {cellAt,cellKey} from '/pages.mjs'
import {section} from '/terrain.mjs'
import {foliageVS,plantCoverage} from './light.js'

// A 3x3 raster uses the same camera, wind, level, sidedness, cutout textures
// and vertex programs as the last main pass. Only an explicit pick pays for it.
// Code zero is clear sky. The second pass reads depth to 24 bits on WebGL2
// without requiring a floating point colour target.
const fragment=`
varying float label;
uniform float writeDepth;
#ifdef PLANT
uniform vec2 firstPixel;
${plantCoverage}
#else
const float leafCutoff=.5;
#endif
#ifdef CUTOUT
uniform sampler2D albedo;
uniform float mask;
varying vec2 tex;
#endif
void main(){
  #ifdef CUTOUT
  if(mask>.5&&texture2D(albedo,tex).a<leafCutoff)discard;
  #endif
  #ifdef PLANT
  keepPlant(gl_FragCoord.xy+firstPixel);
  #endif
  float code=writeDepth>.5?round(gl_FragCoord.z*16777215.):label;
  gl_FragColor=vec4(mod(floor(code/vec3(1.,256.,65536.)),256.)/255.,1.);
}`
const read=(a,i)=>a[i*4]+256*a[i*4+1]+65536*a[i*4+2]
export function picker(renderer,scene,camera,lib,stand){
  const target=new T.WebGLRenderTarget(3,3,{depthBuffer:true})
  const surfaces=new Uint8Array(36),depth=new Uint8Array(36)
  const flag={value:0}
  const firstPixel={value:new T.Vector2()}
  const cache=new WeakMap()
  function material(source){
    if(cache.has(source))return cache.get(source)
    const result=new T.ShaderMaterial({
      vertexShader:'varying float label; uniform float offsetID;\n'+source.vertexShader.replace('void main(){',
        'void main(){ label=offsetID; \n#ifdef USE_INSTANCING\n label+=float(gl_InstanceID);\n#endif\n'),
      fragmentShader:fragment,
      uniforms:{...source.uniforms,writeDepth:flag,offsetID:{value:0},firstPixel},
      defines:{...(source.uniforms.albedo?{CUTOUT:1}:{}),...(source.vertexShader===foliageVS?{PLANT:1}:{})},
      side:source.side
    })
    cache.set(source,result)
    return result
  }
  return function pick(x,y){
    const {width:w,height:h}=renderer.domElement
    x=Math.floor(x??w/2);y=Math.floor(y??h/2)
    if(!(x>=0&&y>=0&&x<w&&y<h))throw Error('Pick outside canvas')
    const restore=[],spans=[]
    let cursor=1
    const oldTarget=renderer.getRenderTarget()
    try{
      for(const obj of scene.children){
        if(!obj.visible)continue
        const src=obj.material,fn=obj.onBeforeRender
        restore.push([obj,src,fn])
        if(!obj.name){obj.visible=false;continue}
        const start=cursor
        cursor+=obj.count??1
        const mat=material(src)
        obj.material=mat
        obj.onBeforeRender=()=>{
          mat.uniforms.offsetID.value=start
          mat.uniformsNeedUpdate=true
        }
        spans.push({start,end:cursor,obj})
      }
      if(cursor>=16777216)throw Error('Too many visible items to pick')
      target.viewport.set(1-x,1-(h-1-y),w,h)
      // Reconstruct the main canvas pixel for the two halves of a mesh blend.
      firstPixel.value.set(-target.viewport.x,-target.viewport.y)
      renderer.setRenderTarget(target)
      for(const [i,out] of [surfaces,depth].entries()){
        flag.value=i
        renderer.render(scene,camera)
        renderer.readRenderTargetPixels(target,0,0,3,3,out)
      }
    }finally{
      for(const [obj,src,fn] of restore){
        obj.visible=true;obj.material=src;obj.onBeforeRender=fn
      }
      renderer.setRenderTarget(oldTarget)
    }
    const {world,layout}=lib.scene
    const origin=camera.position
    function sample(i){
      const code=read(surfaces,i)
      const span=spans.find(s=>s.start<=code&&code<s.end)
      const ndc=new T.Vector3((x+i%3-.5)*2/w-1,1-(y+1.5-Math.floor(i/3))*2/h,span?read(depth,i)*2/16777215-1:1)
      const hit=ndc.unproject(camera)
      const ray=hit.clone().sub(origin).normalize()
      const result={kind:'sky'}
      if(span){
        const id=stand.identify(span.obj,code-span.start)
        const key=cellKey(...cellAt(layout,hit.x,hit.z))
        Object.assign(result,{kind:id?'asset':span.obj.name==='horizon'?'horizon':'ground',
          position:hit.toArray(),cell:key,...id})
        // Report the water seen by the player and keep the hit through it.
        const fall=world.river.fall,t=-(origin.y+origin.z*fall)/(ray.y+ray.z*fall)
        if(world.river.enabled!==false&&t>0&&t<origin.distanceTo(hit)&&t<395){
          const q=origin.clone().addScaledVector(ray,t)
          const channel=section(world,Math.max(world.grid.origin[1],Math.min(q.z,world.grid.origin[1]+world.grid.length)))
          if(Math.abs(q.x-channel.center)<channel.half+72)return {kind:'water',position:q.toArray(),under:result}
        }
      }
      return result
    }
    const middle=sample(4),id=p=>p.id??p.kind
    const neighbours=[...new Set(Array.from({length:9},(_,i)=>id(sample(i))))]
    return {pixel:[x,y],size:[w,h],eye:origin.toArray(),...middle,ambiguous:neighbours.length>1,neighbours}
  }
}
