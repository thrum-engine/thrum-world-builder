// Reprofile a photographed leaf without stretching its margins across the blade.
// The species supplies shape, age and pigmentation. The scan supplies the actual
// cuticle, veins and wear. A square cell keeps traceLeafAtlas and wind in register.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {sources} from './files.mjs'
import {clamp, mix, noise, ramp} from './math.mjs'
import {bleed,rawImage} from './materials.mjs'

async function scan(name, size) {
  assert(/^[a-z][a-z0-9-]*$/.test(name))
  const data = await sharp(join(sources,name+'.png'))
    .resize(size,size,{fit:'contain',background:{r:0,g:0,b:0,alpha:0}})
    .ensureAlpha().raw().toBuffer()
  const rows = []
  for (let y=size-1;y>=0;y--) {
    let left=size,right=-1
    for (let x=0;x<size;x++) if (data[4*(y*size+x)+3] > 128) {
      left = Math.min(x,left)
      right = x
    }
    if (right>left) rows.push({left,right,y,width:right-left+1})
  }
  const span = Math.max(...rows.map(p=>p.width))
  const neck = rows.findIndex(p=>p.width>=span*.24)
  const tip = rows.findLastIndex(p=>p.width>=span*.15)
  assert(neck>=0 && tip-neck>size*.35,'Expected an isolated, upright blade in '+name)
  return (t,s) => {
    const row = rows[Math.round(mix(neck,tip,t))]
    const x = Math.round(mix(row.left,row.right,.5+s*.45))
    const offset = (row.y*size+x)*4
    return data.subarray(offset,offset+3)
  }
}

export async function bladeAtlas(file, stages, size=256, finish) {
  const columns = Math.sqrt(stages.length), width = columns*size
  assert(Number.isInteger(columns) && columns>0 && Number.isInteger(size) && size>=64)
  const pixels = Buffer.alloc(width*width*4)
  for (const [index,stage] of stages.entries()) {
    const {source,gain,form,midrib=[178,194,88],vein=.8,wear=.02} = stage
    const sample = await scan(source,size)
    const ox = index%columns*size, oy = Math.floor(index/columns)*size
    const span = size-16
    for (let h=0;h<=span;h++) {
      const t = h/span
      const {half,bend=0} = form(t)
      assert(half>=0 && half+Math.abs(bend)<.47,'Blade exceeds its cell')
      const row = Math.max(1.7,span*half)
      for (let i=0;i<size;i++) {
        const d = i+.5-(size/2+span*bend)
        const s = d/row
        if (Math.abs(s)>1) continue
        const base = sample(t,s)
        const shade = noise(i*.071,h*.071,index*79)
        const rib = vein*(1-ramp(.3,1.9+(1-t)*1.8,Math.abs(d)))
        const margin = ramp(.89,1,Math.abs(s))*(.2+.65*shade)
        const scar = ramp(1-wear,1,noise(i*.19,h*.22,190+index))
        // Give secondary veins and seasonal pigment the local blade
        // coordinates without sampling or cropping the image twice.
        const layer = stage.tissue?.(t,s,shade)
        const j = ((oy+size-9-h)*width+ox+i)*4
        for (let c=0;c<3;c++) {
          const pigment = base[c]*gain[c]*(.91+.2*shade+.045*s)
          const dye = layer ? pigment*layer.gain[c] : pigment
          const light = mix(dye,midrib[c],Math.max(rib,margin*.42,layer?.rib??0))
          pixels[j+c] = Math.round(clamp(mix(light,[82,54,24][c],scar),0,255))
        }
        pixels[j+3] = 255
      }
    }
  }
  if(finish)await finish(pixels,size)
  await rawImage(bleed(pixels,width,7),width,4).png().toFile(file)
  return {file,width,height:width}
}

// Four independent single-blade scans, in the order expected by
// traceLeafAtlas. Pick a source, a gain and a width profile per blade.
export function bladeChart(id,stages,finish){
  assert(stages.length===4,'A four-blade chart needs four profiles')
  const file=id+'.cutout.png'
  return {file,width:512,height:512,rgba8Mips:1398101,blockMips:349525,
    traceGrid:2,cutout:true,sources:[...new Set(stages.map(b=>b.source))],
    compile:dir=>bladeAtlas(join(dir,file),stages,256,finish)}
}
