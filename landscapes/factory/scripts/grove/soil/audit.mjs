import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {json} from '../files.mjs'
import {maps,pixel,side} from './field.mjs'

const tidy=x=>+x.toFixed(5)

function variation(data,n){
  let x=0,y=0,wrapX=0,wrapY=0
  for(let j=0;j<side;j++)for(let i=0;i<side;i++){
    const current=n*pixel(i,j),left=n*pixel(i-1,j),above=n*pixel(i,j-1)
    for(let k=0;k<n;k++){
      const deltaX=Math.abs(data[current+k]-data[left+k])
      const deltaY=Math.abs(data[current+k]-data[above+k])
      if(i)x+=deltaX
      else wrapX+=deltaX
      if(j)y+=deltaY
      else wrapY+=deltaY
    }
  }
  assert(x>0&&y>0,'Expected surface variation on both axes')
  return {
    seamToInterior:[tidy(wrapX*(side-1)/x),tidy(wrapY*(side-1)/y)],
    meanStep:[tidy(x/(side*(side-1)*n)),tidy(y/(side*(side-1)*n))]
  }
}

// Reopen the release pixels. Check the physical direction of each normal
// against the quantised height map, including the two periodic seams.
export async function inspectSoil(dir,{maps:images,repeat_m,side_px,relief_mm,normal_space}){
  assert.deepEqual(images,maps,'Unexpected public soil map names')
  assert.equal(side_px,side)
  assert.equal(normal_space,'OpenGL')
  assert(Number.isFinite(repeat_m)&&repeat_m>=1.5&&repeat_m<=4,'Expected repeat metres')
  assert.equal(relief_mm,32)
  const pixels={},report={}
  for(const [role,name] of Object.entries(maps)){
    const image=sharp(join(dir,name),{limitInputPixels:side*side})
    const meta=await image.metadata(),n=role==='height'?1:3
    assert(meta.format==='png'&&meta.width===side&&meta.height===side&&meta.channels===n&&meta.depth==='uchar',
      'Expected a registered 1024² 8-bit '+role+' map')
    const data=await (n===1?image.greyscale():image).raw().toBuffer()
    pixels[role]=data
    const stats=variation(data,n)
    assert(stats.seamToInterior.every(v=>v<1.85),'Visible '+role+' seam '+JSON.stringify(stats.seamToInterior))
    report[role]=stats
  }
  const {height,normal,orm}=pixels
  const factor=relief_mm*side/(255*2000*repeat_m)
  const read=(x,y)=>height[pixel(x,y)]
  let lo=255,hi=0,smooth=255,rough=0,worst=0
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const i=pixel(x,y),j=3*i
    assert.equal(orm[j+2],0,'Metal in nonmetallic soil')
    lo=Math.min(height[i],lo)
    hi=Math.max(height[i],hi)
    smooth=Math.min(orm[j+1],smooth)
    rough=Math.max(orm[j+1],rough)
    const a=factor*(read(x-1,y)-read(x+1,y))
    const b=factor*(read(x,y+1)-read(x,y-1))
    const length=Math.hypot(a,b,1)
    const dx=(normal[j]-128)/127-a/length
    const dy=(normal[j+1]-128)/127-b/length
    const dz=(normal[j+2]-128)/127-1/length
    worst=Math.max(worst,Math.hypot(dx,dy,dz))
  }
  assert(worst<.075,'Inconsistent tangent normal or clipped height '+worst)
  assert(hi-lo>16&&rough-smooth>9,'Insufficient relief or surface response')
  return {maps:report,maxNormalError:tidy(worst),heightRange:[lo,hi],roughnessRange:[smooth,rough]}
}

export async function verifySoil(dir,m){
  assert.equal(m.entry,maps.color)
  for(const name of [...Object.values(maps),'tile.json'])assert(Object.hasOwn(m.files,name),'Missing soil data '+name)
  assert.deepEqual(await inspectSoil(dir,m.semantics),json(join(dir,'tile.json')),'Stale soil diagnostics')
}
