import sharp from 'sharp'
import assert from 'node:assert/strict'
import {fileHash,sha} from './files.mjs'
import {clamp} from './math.mjs'

// In a detail-normal binding Thrum uses RG for the tangent slopes. Keep
// XYZ intact and give A a linear, mean-neutral high-pass of that same
// stone. The octave is authored in metres, independent of atlas UV area.
// Wrapped averages keep the high-pass periodic when source material tiles.
export function stoneGrain(colour,normal,w,h){
  assert(colour.length===w*h*3&&normal.length===colour.length)
  const bed=new Float32Array(w*h),middle=new Float32Array(w*h)
  const luma=new Float32Array(w*h),wide=new Float32Array(w*h),small=new Float32Array(w*h)
  for(let i=0;i<luma.length;i++){
    const j=i*3
    luma[i]=.246*colour[j]+.636*colour[j+1]+.118*colour[j+2]
  }
  function average(kernel,target){
    const row=new Float32Array(w*h),scale=1/(2*kernel+1)
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      let total=0
      for(let k=-kernel;k<=kernel;k++)total+=luma[y*w+(x+k+w)%w]
      row[y*w+x]=total*scale
    }
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      let total=0
      for(let k=-kernel;k<=kernel;k++)total+=row[(y+k+h)%h*w+x]
      target[y*w+x]=total*scale
    }
  }
  // Match a pit, a flake and a seam to the same chart. Pure high-pass
  // grain collapses to grey at the first few metres under mip filtering.
  // Capping the large-scale band keeps lighting out of the relief.
  const extent=Math.min(w,h)
  const kernel=f=>Math.min(extent-1,Math.max(1,Math.round(f*extent)))
  average(kernel(.002),small)
  average(kernel(.011),wide)
  average(kernel(.029),middle)
  average(kernel(.159),bed)
  const result=Buffer.alloc(w*h*4)
  for(let i=0;i<luma.length;i++){
    const base=(luma[i]-wide[i])+.52*(luma[i]-small[i])
    const wear=15*Math.tanh((wide[i]-middle[i])/11)+24*Math.tanh((middle[i]-bed[i])/19)
    const d=base+1.6*wear
    for(let j=0;j<3;j++)result[4*i+j]=normal[3*i+j]
    result[4*i+3]=Math.round(128+118*Math.tanh(.023*d))
  }
  return result
}
export async function stoneDetail(source,normal,dest){
  const rgb=path=>sharp(path).removeAlpha().raw().toBuffer({resolveWithObject:true})
  const {data:c,info:{width,height}}=await rgb(source)
  const {data:n,info}=await rgb(normal)
  assert(info.width===width&&info.height===height)
  const data=stoneGrain(c,n,width,height)
  await sharp(data,{raw:{width,height,channels:4}}).png().toFile(dest)
  return {width,height,normal:fileHash(normal),colour:fileHash(source),grain:sha(data)}
}
