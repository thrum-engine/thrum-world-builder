// Pictures of fine lines that were read from a person's own photographs: where the face folds (living skin), the creases and corners of the lips
// (mouth). A fragment shader can read sixteen textures and the skin's needs every one of them, so these share one, with a layer for each study.
//
//   const own=lines(stage)            the same object for everybody on this stage
//   uniforms.faceLines=own.uniform    in a patch, together with ${LINES} ahead of the first use
//   own.put('mouth',imageBitmap)      up to 1024 by 1024, laid into the upper left corner; own.drop('mouth') when leaving
//   texture(faceLines,vec3(place,LAYER.mouth))  place counts from that corner, 1 being 1024 texels, whatever the picture's own size
//   own.put('moods',imageBitmap,3)    a study with several layers: which of them, and the picture may hold them all, one below the other

import * as T from 'three'

export const SIDE=1024,LAYER={living:0,mouth:1,moods:2,limbs:10,films:11},DEEP={moods:8,films:3} // where a study's layers begin, and how many it has if more than one
const MANY=Object.keys(LAYER).reduce((n,k)=>n+(DEEP[k]??1),0)
export const LINES=`
#ifndef FACE_LINES
#define FACE_LINES
uniform mediump sampler2DArray faceLines;
#endif
`
const held=new WeakMap()

export function lines(stage){
  let own=held.get(stage)
  if(own)return own
  const {renderer}=stage,users=new Set(),uniform={value:null}
  own={uniform,
    put(name,image,at=0){
      if(!uniform.value){
        const t=uniform.value=new T.DataArrayTexture(null,SIDE,SIDE,MANY)
        Object.assign(t,{flipY:false,colorSpace:T.NoColorSpace,generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter,magFilter:T.LinearFilter,anisotropy:4,unpackAlignment:4,needsUpdate:true})
        t.source.dataReady=false // room only; the pictures are copied in
        renderer.initTexture(t)
      }
      const from=new T.Texture(image)
      Object.assign(from,{flipY:false,colorSpace:T.NoColorSpace,generateMipmaps:false,minFilter:T.LinearFilter})
      renderer.copyTextureToTexture(from,uniform.value,new T.Box2(new T.Vector2(0,DEEP[name]?at*SIDE:0),new T.Vector2(image.width,DEEP[name]?(at+1)*SIDE:image.height)),new T.Vector3(0,0,LAYER[name]+at))
      from.dispose()
      users.add(name)
    },
    drop(name){if(users.delete(name)&&!users.size){uniform.value.dispose();uniform.value=null}}}
  held.set(stage,own)
  return own
}
