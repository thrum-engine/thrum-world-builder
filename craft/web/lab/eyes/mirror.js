// The place around, with its lamp in it, as a wet eye mirrors it. The stage has it for the photographed places (light.mirror); where it is missing, the
// lamp is drawn from what LAMPS in ball.js knows of it, and the rest comes from the blurred room three.js keeps.

import * as T from 'three'

export const mirrorUniforms=()=>({eyeRoom:{value:null},eyeRoomIs:{value:new T.Vector2()},eyeWall:{value:new T.Vector4()}}) // whether there is one, and how far it is turned; the wall behind the person

export const mirrorGlsl=`
uniform sampler2D eyeRoom;uniform vec2 eyeRoomIs;
// r in the camera's axes; wide is the blur in radians. A texel is 0.7 degrees across.
vec3 eyeRoomAt(vec3 r,float wide){
  vec3 d=inverseTransformDirection(r,viewMatrix);
  return textureLod(eyeRoom,vec2((atan(d.z,d.x)+eyeRoomIs.y)*.15915494+.5,asin(clamp(d.y,-1.,1.))*.31830989+.5),log2(max(1.,wide*81.5))).rgb;
}
// A portrait stands before one even wall, which the light worked out from a face knows nothing of. Seen from the side an eye mirrors it, most at its rim: that lies as a pale
// veil over the far iris and ends in a bright line. How much of it is seen that way, r in the camera's axes.
uniform vec4 eyeWall;
float eyeBehind(vec3 r){
  float temple=(eyeSight*r).x*(eyeSide==0?1.:-1.); // toward the nose there is the nose
  return eyeWall.w*(.35*smoothstep(.55,.1,r.z)+.65*smoothstep(-.35,-.75,r.z))*smoothstep(-.35,.05,temple);
}
`

export class Mirror{
  constructor(uniforms){this.uniforms=uniforms;this.from=null}
  follow(light){
    const from=light?.mirror??null,{eyeRoom,eyeRoomIs,eyeWall}=this.uniforms,{backdrop,behind=1}=light?.now??{}
    eyeRoomIs.value.set(from?1:0,light?.mirrorTurn??0)
    if(Array.isArray(backdrop)&&(!from||light.now.glass))eyeWall.value.set(...backdrop.map(v=>v*behind),1);else eyeWall.value.set(0,0,0,0)
    if(from===this.from)return
    this.from=from
    this.dispose()
    if(!from)return
    // Halves can be filtered everywhere, and coarser copies serve wherever a pixel covers more of the place.
    const {data,width,height}=from.image,half=new Uint16Array(data.length)
    for(let i=0;i<data.length;i++)half[i]=T.DataUtils.toHalfFloat(Math.min(6e4,data[i]))
    eyeRoom.value=Object.assign(new T.DataTexture(half,width,height,T.RGBAFormat,T.HalfFloatType,T.UVMapping,T.RepeatWrapping,T.ClampToEdgeWrapping,T.LinearFilter,T.LinearMipmapLinearFilter),{generateMipmaps:true,needsUpdate:true})
  }
  dispose(){this.uniforms.eyeRoom.value?.dispose();this.uniforms.eyeRoom.value=null}
}
