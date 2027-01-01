// Where the skin is right now, for things that grow on it: every body vertex that carries a hair writes its place in the world into one pixel.
// It runs the body's own movement (bones, expressions, flesh, touch, clothes), so hair stays on the skin that is drawn.

import * as T from 'three'

export class Probe{
  constructor(stage,vertices){
    const {body}=stage
    this.stage=stage
    this.side=Math.ceil(Math.sqrt(body.geometry.attributes.position.count))
    this.target=new T.WebGLRenderTarget(this.side,this.side,{type:T.FloatType,format:T.RGBAFormat,minFilter:T.NearestFilter,magFilter:T.NearestFilter,depthBuffer:false,generateMipmaps:false})
    this.index=new T.BufferAttribute(Uint32Array.from(vertices),1)
    this.material=new T.MeshDepthMaterial({depthTest:false,depthWrite:false,blending:T.NoBlending})
    this.material.onBeforeCompile=(s,r)=>{
      body.customDepthMaterial?.onBeforeCompile?.(s,r)
      s.vertexShader=s.vertexShader.replace('void main() {',`varying vec3 vPlace;
void main() {`).replace('#include <project_vertex>',`#include <project_vertex>
vPlace=(modelMatrix*vec4(transformed,1.)).xyz;`).replace(/\}\s*$/,`
// Last of all, because others hide parts of the body here, and hair may still stand on those.
gl_Position=vec4((vec2(float(gl_VertexID%${this.side}),float(gl_VertexID/${this.side}))+.5)*2./${this.side}.-1.,0.,1.);gl_PointSize=1.;
}`)
      s.fragmentShader='varying vec3 vPlace;void main(){gl_FragColor=vec4(vPlace,1.);}'
    }
    this.material.customProgramCacheKey=()=>'hair-probe|'+(body.customDepthMaterial?.customProgramCacheKey?.()??'')
    const points=this.points=new T.Points(body.geometry,this.material)
    Object.assign(points,{isSkinnedMesh:true,skeleton:body.skeleton,bindMode:body.bindMode,frustumCulled:false,matrixAutoUpdate:false,matrixWorldAutoUpdate:false})
    this.scene=new T.Scene()
    this.scene.add(points)
    this.scene.matrixWorldAutoUpdate=false
    this.camera=new T.Camera()
    this.uniforms={skinPlace:{value:this.target.texture}}
  }

  step(){
    const {renderer,body}=this.stage,{points,material}=this,g=body.geometry,own=g.index
    points.matrixWorld=body.matrixWorld
    points.bindMatrix=body.bindMatrix
    points.bindMatrixInverse=body.bindMatrixInverse
    points.morphTargetInfluences=body.morphTargetInfluences
    points.morphTargetDictionary=body.morphTargetDictionary
    const key=material.customProgramCacheKey()
    if(key!==this.key){this.key=key;material.needsUpdate=true}
    const was=renderer.getRenderTarget(),clear=renderer.autoClear,shadow=renderer.shadowMap.autoUpdate
    renderer.autoClear=false
    renderer.shadowMap.autoUpdate=false
    renderer.setRenderTarget(this.target)
    g.index=this.index // same buffers and expression textures as the body, only fewer points
    try{renderer.render(this.scene,this.camera)}finally{g.index=own;renderer.setRenderTarget(was);renderer.autoClear=clear;renderer.shadowMap.autoUpdate=shadow}
  }

  dispose(){this.target.dispose();this.material.dispose()}
}

export const probeGlsl=side=>`
uniform highp sampler2D skinPlace;
vec3 placeOf(float v){int i=int(v+.5);return texelFetch(skinPlace,ivec2(i%${side},i/${side}),0).xyz;}`
