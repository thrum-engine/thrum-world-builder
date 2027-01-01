// Opens the small files that thrum_pipeline.sculpt.joint.eyelids and .irises write.

import {inflate} from '../unpack.js'

const KINDS={float32:Float32Array,uint32:Uint32Array}

// Tables of whole numbers times a step. Each number is kept as what it misses the guess from its three neighbours by: the row before, the row `back`
// rows before, and the one before that.
export async function open(file,list){
  const bytes=await inflate(new Uint8Array(file)),out={}
  for(const [name,v] of Object.entries(list)){
    const {at,count:n,wide,planes,back}=v,a=out[name]=new KINDS[v.type](n*wide),q=new Int32Array(n)
    for(let c=0;c<wide;c++){
      const step=Array.isArray(v.step)?v.step[c]:v.step
      for(let i=0;i<n;i++){
        const o=at+c*n+i
        let z=bytes[o]
        for(let p=1,f=256;p<planes;p++,f*=256)z+=bytes[o+p*n*wide]*f
        let x=z%2?-(z+1)/2:z/2
        if(i)x+=q[i-1]
        if(back&&i>=back){x+=q[i-back];if(i>back)x-=q[i-back-1]}
        q[i]=x
        a[i*wide+c]=x*step
      }
    }
  }
  return out
}

// A grey picture that holds `n` layers one below the other, as one picture with a layer in each channel.
export async function layers(blob,n=4){
  const image=await createImageBitmap(blob,{premultiplyAlpha:'none',colorSpaceConversion:'none'}),wide=image.width,high=image.height/n
  const canvas=globalThis.OffscreenCanvas?new OffscreenCanvas(wide,high):Object.assign(document.createElement('canvas'),{width:wide,height:high})
  const g=canvas.getContext('2d',{willReadFrequently:true}),out=new Uint8Array(4*wide*high).fill(255)
  for(let k=0;k<n;k++){
    g.drawImage(image,0,-k*high)
    const {data}=g.getImageData(0,0,wide,high)
    for(let i=0;i<data.length;i+=4)out[i+k]=data[i+1]
  }
  image.close?.()
  return out
}
