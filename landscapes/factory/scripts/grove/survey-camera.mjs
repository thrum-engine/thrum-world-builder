// The blueprint and the host use the same camera convention. The two
// surveys can have different vertical resolution under the player's feet.
import assert from 'node:assert/strict'
import {walkingSurface} from './layout.mjs'

const DEG=Math.PI/180
export function shot(view,source){
  const {name,x,z,height,yaw,pitch}=view
  const y=view.eyeY??(walkingSurface(source.scene?.world,source.ground)(x,z)+height)
  assert([x,y,z,yaw,pitch].every(Number.isFinite),'Specify a finite camera for '+name)
  const az=yaw*DEG,el=pitch*DEG
  return {name,eye:[x,y,z],at:[x+Math.sin(az)*Math.cos(el),y+Math.sin(el),z-Math.cos(az)*Math.cos(el)],fov:view.fov??58}
}
