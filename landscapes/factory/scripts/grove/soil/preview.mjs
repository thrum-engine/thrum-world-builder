import sharp from 'sharp'
import {rawImage} from '../materials.mjs'
import {byte,pixel,side} from './field.mjs'

const dim=384
const direction=(x,y,z)=>{
  const length=Math.hypot(x,y,z)
  return [x/length,y/length,z/length]
}

// A deterministic grazing-light study, independent of any renderer or
// display. Use the same decoded orientation as the packed Thrum texture.
function relight({color,normal,orm},near){
  const light=near?direction(-.56,.64,.39):direction(.32,.68,.78)
  const view=near?direction(.45,-.66,.61):direction(0,0,1)
  const half=direction(...view.map((v,i)=>v+light[i]))
  const image=Buffer.alloc(color.length)
  for(let i=0;i<image.length;i+=3){
    const x=(normal[i]-128)/127,y=(normal[i+1]-128)/127,z=(normal[i+2]-128)/127
    const facing=Math.max(0,light[0]*x+light[1]*y+light[2]*z)
    const glint=Math.max(0,half[0]*x+half[1]*y+half[2]*z)
    const occlusion=orm[i]/255,rough=orm[i+1]/255
    const exponent=Math.min(100,2/rough**4)
    const specular=.006*(exponent+2)*glint**exponent*facing
    const bright=(.41+1.31*facing)*occlusion
    for(let k=0;k<3;k++){
      const linear=(color[i+k]/255)**2.2*bright+specular
      image[i+k]=byte(255*linear**(1/2.2))
    }
  }
  return image
}

function perspective(lit){
  const n=dim*2,out=Buffer.alloc(n*n*3)
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    const depth=1/(.64+y/n)
    const tx=Math.floor(side*(.4+depth*(x/n-.5)*1.48)),ty=Math.floor(side*(1.9-depth*2.35))
    const i=3*pixel(tx,ty),j=3*(y*n+x)
    for(let k=0;k<3;k++)out[j+k]=lit[i+k]
  }
  return rawImage(out,n)
}

export async function preview(images,file){
  const broad=relight(images,false),low=relight(images,true)
  const tile=await rawImage(broad,side).resize(dim/2,dim/2).png().toBuffer()
  const repeated=sharp({create:{width:dim,height:dim,channels:3,background:'#000'}}).composite([{input:tile,tile:true}])
  const panels=[
    rawImage(images.color,side),perspective(low),rawImage(low,side).extract({left:145,top:172,width:dim,height:dim}),
    repeated,rawImage(images.height,side,1),rawImage(images.normal,side)
  ]
  const layers=await Promise.all(panels.map(async(panel,i)=>({
    input:await panel.resize(dim,dim).png().toBuffer(),left:i%3*dim,top:Math.floor(i/3)*dim
  })))
  await sharp({create:{width:dim*3,height:dim*2,channels:3,background:'#000'}})
    .composite(layers).removeAlpha().png().toFile(file)
}
