// Show the original game GLB in the field review, including the authored
// scene graph. Instances share geometry and paints. Every visible surface
// points back to its game ID for a field note.
import * as T from 'three'
import {GLTFLoader} from '/loaders/GLTFLoader.js'
import {MeshoptDecoder} from '/meshopt.js'
import {surface,depthFS,normalMap} from './light.js'

export async function loadProps(path,{assets,placements}){
  const loader=new GLTFLoader().setMeshoptDecoder(MeshoptDecoder)
  const meshes=new Map()
  await Promise.all(Object.entries(assets).map(async ([name,{file}])=>{
    const {scene}=await loader.loadAsync(path+file)
    scene.updateMatrixWorld(true)
    const parts=[]
    scene.traverse(node=>{if(node.isMesh)parts.push(node)})
    meshes.set(name,parts)
  }))
  return placements.flatMap(({id,asset,at,matrix})=>{
    const world=new T.Matrix4().fromArray(matrix.flat())
    return meshes.get(asset).map(({geometry,material,matrixWorld},i)=>({
      geometry,material,transform:world.clone().multiply(matrixWorld),
      hit:{id,prototype:asset,model:asset+'-'+i,material:material.name||'surface '+(i+1),lod:0,origin:at}
    }))
  })
}

const vertexShader=`
varying vec3 pos,n;
varying vec2 tex;
void main(){
  pos=(modelMatrix*vec4(position,1.)).xyz;
  n=(vec4(normalMatrix*normal,0.)*viewMatrix).xyz;
  tex=uv;
  gl_Position=projectionMatrix*viewMatrix*vec4(pos,1.);
}`
const propFS=surface+normalMap+`
uniform sampler2D albedo,slopeMap;
uniform float rough,metal,strength;
uniform vec3 tint;
void main(){
  if(reflection>.5&&pos.y+pos.z*fall<datum-.012)discard;
  vec3 pigment=texture2D(albedo,tex).rgb*tint;
  vec3 N=normalize(n)*(gl_FrontFacing?1.:-1.);
  if(strength>0.){
    vec3 detail=texture2D(slopeMap,tex).rgb*2.-1.;
    detail.xy*=strength;
    N=normalMap(N,detail);
  }
  vec3 lit=landscapeLight(pos,pigment,N,rough,1.,0.,0.);
  vec3 reflected=reflect(normalize(pos-cameraPosition),N);
  vec3 sky=mix(horizon,skyTop,smoothstep(0.,1.,reflected.y));
  lit=mix(lit,lit*.39+sky*pigment*(.88-.48*rough),metal);
  gl_FragColor=vec4(fog(lit,pos),1.);
}`

export function showProps(scene,items,shared,white){
  const paints=new Map(),parts=[]
  for(const {geometry,material:m,transform,hit} of items){
    if(!paints.has(m)){
      const uniforms={...shared,mask:{value:0},albedo:{value:m.map??white},tint:{value:m.color},
        rough:{value:m.roughness},metal:{value:m.metalness},slopeMap:{value:m.normalMap??white},
        strength:{value:m.normalMap?m.normalScale.x:0}}
      paints.set(m,[propFS,depthFS].map(fragmentShader=>new T.ShaderMaterial({
        uniforms,vertexShader,fragmentShader,side:m.side
      })))
    }
    const pair=paints.get(m),mesh=new T.Mesh(geometry,pair[0])
    mesh.matrixAutoUpdate=false
    mesh.matrix.copy(transform)
    mesh.name='prop-'+hit.id
    mesh.userData.placement=hit
    parts.push({mesh,pair})
    scene.add(mesh)
  }
  return depth=>{for(const {mesh,pair} of parts)mesh.material=pair[+depth]}
}
