import * as T from 'three'
import {section} from '/terrain.mjs'
import {noise,ramp,clamp,mix} from '/grove/math.mjs'

import {ridges} from './ridges.js'
export function horizon(lib){
  const {pos,indices}=ridges(lib.scene.world,lib.heights,{section,noise,ramp,clamp,mix},lib.scene.hinterland)
  const geo=new T.BufferGeometry()
  geo.setAttribute('position',new T.Float32BufferAttribute(pos,3))
  geo.setIndex(indices);geo.computeVertexNormals()
  return geo
}
export const backdropVS=`
varying vec3 pos,n;
varying vec2 route;
varying float fade;
void main(){
  pos=position;n=normal;route=vec2(99.,.49);fade=0.;
  gl_Position=projectionMatrix*viewMatrix*vec4(position,1.);
}`


