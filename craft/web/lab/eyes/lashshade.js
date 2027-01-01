// Lashes throw shadows on lids, cheeks and brow bone. The hair study draws the lashes; here they get the second material that the lamp's own picture of
// the scene is drawn with. A hair thinner than a texel of that picture would throw too wide a shadow, so then only as many are drawn as make up for it,
// always the same ones. From further away there is nothing left to see of them, and they are left out.

import * as T from 'three'

const DRAWN=/float pixel=[\s\S]*?gl_Position=projectionMatrix\*v;/ // in the vertex shader of web/lab/hair/short.js: from the width of a hair on the screen to its place
const FAR=.00034 // metres to a texel

export class LashShade{
  constructor(stage){this.stage=stage}
  step(){
    const mesh=this.stage.others?.hair?.short?.meshes?.lash??null,{key}=this.stage.light??{}
    if(mesh!==this.mesh){this.let();this.mesh=mesh;if(mesh)this.hang(mesh)}
    if(!this.material)return
    const {defines,uniforms}=mesh.material,mine=this.material.defines
    if(uniforms.lashRoots)this.material.uniforms.lashRoots=uniforms.lashRoots // comes with the first frame on the lids
    if(defines.LIDS!==mine.LIDS){if(defines.LIDS)mine.LIDS=defines.LIDS;else delete mine.LIDS;this.material.needsUpdate=true}
    this.texels.value=key?.shadow?.mapSize?.y??2048
    mesh.castShadow=(this.stage.light?.reach??1)*2/this.texels.value<FAR
  }
  hang(mesh){
    const from=mesh.material
    if(!DRAWN.test(from.vertexShader)||!/float chance\(float/.test(from.vertexShader)){console.warn('Lashes are drawn in a new way, so they throw no shadow. See DRAWN in web/lab/eyes/lashshade.js');return}
    this.texels={value:2048}
    // The values are shared, the list of them is not: the hair's own stays as it is. While the lamp's picture is drawn there are no shadows to read, so
    // whatever reads them goes.
    this.material=new T.ShaderMaterial({
      uniforms:{...from.uniforms,lashTexels:this.texels},defines:{...from.defines},side:T.DoubleSide,
      vertexShader:from.vertexShader.replace('#include <shadowmap_pars_vertex>','').replace(/#if defined\(USE_SHADOWMAP\)[\s\S]*?#endif/g,'').replace('void main(){','uniform float lashTexels;\nvoid main(){').replace(DRAWN,`float texel=2./(projectionMatrix[1][1]*lashTexels),half_=max(r,.5*texel);
  v.xyz+=normalize(cross(w,vec3(0.,0.,1.)))*position.y*half_;
  gl_Position=projectionMatrix*v;vCover=1.;
  if(chance(id+11.)*.5*texel>look.x*.001)gl_Position=vec4(2.,2.,2.,1.);
  if(vCover>0.)return;
`),
      fragmentShader:'void main(){gl_FragColor=vec4(1.);}'
    })
    mesh.customDepthMaterial=this.material
  }
  let(){
    if(this.mesh&&this.material){this.mesh.castShadow=false;this.mesh.customDepthMaterial=undefined}
    this.material?.dispose();this.material=null
  }
  dispose(){this.let();this.mesh=null}
}
