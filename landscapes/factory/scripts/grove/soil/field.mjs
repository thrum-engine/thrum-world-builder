// Fields are periodic in tile coordinates [0,1). The texture origin is
// north-west. Relief is in millimetres and is independent of albedo.
import {hash} from '../../world/terrain.mjs'
import {clamp,mix,ramp} from '../math.mjs'

export const side=1024
export const byte=x=>clamp(Math.round(x),0,255)
export const wrap=x=>x-Math.floor(x)
export const pixel=(x,y)=>(x&(side-1))+(y&(side-1))*side
export const maps={color:'color.png',height:'height.png',normal:'normal.png',orm:'orm.png'}

export function field(x,y,across,down,seed){
  const u=wrap(x)*across,v=wrap(y)*down
  const i=Math.floor(u),j=Math.floor(v),a=ramp(0,1,u-i),b=ramp(0,1,v-j)
  const k=(i+1)%across,l=(j+1)%down
  return mix(mix(hash(i,j,seed),hash(k,j,seed),a),mix(hash(i,l,seed),hash(k,l,seed),a),b)
}

export function sheet(){
  const n=side**2
  return {rgb:Buffer.alloc(3*n),mm:new Float32Array(n),rough:new Float32Array(n),ao:new Float32Array(n)}
}

export function coat({rgb,mm,rough,ao},i,colour,rise,finish,coverage=1,open=1){
  for(let k=0;k<3;k++)rgb[3*i+k]=byte(mix(rgb[3*i+k],colour[k],coverage))
  mm[i]=mix(mm[i],rise,coverage)
  rough[i]=mix(rough[i],finish,coverage)
  ao[i]=mix(ao[i],open,coverage)
}

export function encode({rgb,mm,rough,ao},plan){
  const normal=Buffer.alloc(rgb.length),orm=Buffer.alloc(rgb.length),height=Buffer.alloc(mm.length)
  const pitch=1000*plan.repeat_m/side
  const sample=(x,y)=>mm[pixel(x,y)]
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const i=pixel(x,y),j=3*i,h=mm[i]
    // Positive green is north (OpenGL). Differentiate across the wrap
    // using the physical texel pitch, then encode the unit normal.
    const nx=(sample(x-1,y)-sample(x+1,y))/(2*pitch)
    const ny=(sample(x,y+1)-sample(x,y-1))/(2*pitch)
    const f=127/Math.hypot(nx,ny,1)
    normal[j]=byte(128+f*nx)
    normal[j+1]=byte(128+f*ny)
    normal[j+2]=byte(128+f)
    let cavity=0
    for(const d of [1,3,7,15]){
      const mean=(sample(x-d,y)+sample(x+d,y)+sample(x,y-d)+sample(x,y+d))*.25
      cavity+=Math.max(0,mean-h)/(pitch*d)
    }
    // Thrum reads R for occlusion, G for roughness. All are dielectrics.
    orm[j]=byte(255*clamp(ao[i]*Math.exp(-.32*cavity),.33,1))
    orm[j+1]=byte(255*clamp(rough[i],.14,1))
    height[i]=byte(255*h/32)
    for(let k=0;k<3;k++)rgb[j+k]=byte(rgb[j+k]*plan.tint[k])
  }
  return {color:rgb,height,normal,orm}
}
