// Metric timber and brushed enamel for the mechanical workshop. Only
// procedural pigments enter the glTF. Photos never become texture data.
import {join} from 'node:path'
import sharp from 'sharp'
import {Color} from 'three'
import {copper} from '../props/metalwork.mjs'
import {clamp,random,TAU} from '../math.mjs'

// U runs across the board. Follow wavy earlywood and denser latewood
// along V, including pores and knots. Wrap all three maps at tile edges.
async function plank(dir,seed){
  const side=256,n=side**2,r=random('quarter-sawn',seed)
  const grain=new Float32Array(n),oak=Buffer.alloc(3*n),orm=Buffer.alloc(3*n),normal=Buffer.alloc(3*n)
  const knots=Array.from({length:6},()=>[r(),r(),r(.024,.068)])
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const u=(x+.5)/side,v=(y+.5)/side,i=y*side+x
    let wave=.009*Math.sin(TAU*(u*4+v))+.006*Math.cos(TAU*(u*2-v*2))+.002*Math.sin(TAU*(u*4+v*5))
    let knot=0
    for(const [a,b,size] of knots){
      const dx=u-a-Math.round(u-a),dy=v-b-Math.round(v-b)
      const distance=(dx*dx+5*dy*dy)/(size*size)
      wave-=dx*.82*Math.exp(-distance)
      knot=Math.max(knot,Math.exp(-distance*9))
    }
    const line=TAU*(u+wave)
    const ring=(.5+.5*Math.sin(29*line+.58*Math.sin(3*line)))**5
    const pore=r(-1,1)*.067+.053*Math.cos(103*line)+.046*Math.sin(84*line)
    const tone=clamp(.895-.13*ring+.077*Math.sin(line*5)+.063*Math.cos(line*12)+pore-.54*knot,.18,1)
    grain[i]=.24*ring+pore-.28*knot
    oak[3*i]=Math.round(255*Math.sqrt(tone))
    oak[3*i+1]=Math.round(255*tone)
    oak[3*i+2]=Math.round(255*tone**1.25)
    orm[3*i]=Math.round(252-22*knot-12*ring)
    orm[3*i+1]=Math.round(201+21*ring+12*knot+46*pore)
    orm[3*i+2]=0
  }
  const at=(x,y)=>grain[((y+side)%side)*side+(x+side)%side]
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const i=y*side+x
    normal[3*i]=Math.round(127.5+96*(at(x-1,y)-at(x+1,y)))
    normal[3*i+1]=Math.round(127.5+96*(at(x,y-1)-at(x,y+1)))
    normal[3*i+2]=252
  }
  for(const [name,data] of Object.entries({oak,'oak.orm':orm,'oak.normal':normal})){
    await sharp(data,{raw:{width:side,height:side,channels:3}}).png().toFile(join(dir,name+'.png'))
  }
}

export async function makeFinishes(dir,seed){
  await Promise.all([plank(dir,seed),copper(dir)])
}

// sRGB paint, roughness, metallic, grain. Multiple materials share the
// same three texture views and differ in finish, never by copied images.
const finishes={
  oak:['#de944d',.54,0,'oak'],umber:['#8e4727',.56,0,'oak'],cedar:['#bb6430',.46,0,'oak'],
  ash:['#e8c287',.55,0,'oak'],pitch:['#4b3023',.62,0,'oak'],teal:['#146c6c',.48,0,'oak'],
  ivory:['#f2dfb6',.4,0,'copper'],red:['#c5482d',.45,0,'copper'],enamel:['#186b67',.49,.18,'copper'],
  iron:['#363d42',.58,.69,'copper'],steel:['#abbbc0',.4,.74,'copper'],brass:['#ebb261',.41,.7,'copper'],
  boot:['#22292b',.84,0,'copper'],tow:['#d4b989',.94,0,'oak'],linen:['#d6b989',.9,0,'oak'],
  hide:['#663d27',.72,0,'copper'],lamp:['#ffd894',.28,0,'copper']
}

export function finish(workshop,use,name,palette){
  const {doc}=workshop
  if(doc.materials.has(name))return
  const [hex,roughness,metal,grain]=finishes[name]
  const rgb=new Color(palette[name]??hex).toArray()
  use.push(name)
  const material=workshop.paint(name,grain,rgb,roughness,metal)
  const pbr=material.pbrMetallicRoughness
  pbr.metallicRoughnessTexture=doc.texture(grain+'.orm.png')
  pbr.roughnessFactor=roughness
  material.occlusionTexture={...pbr.metallicRoughnessTexture,strength:.77}
  material.normalTexture={...doc.texture(grain+'.normal.png'),scale:grain==='oak'?.39:.28}
  if(name==='lamp')material.emissiveFactor=[.57,.28,.046]
}

export function paintOptions(palette){
  return palette&&typeof palette==='object'&&!Array.isArray(palette)&&Object.entries(palette).every(([k,v])=>
    Object.hasOwn(finishes,k)&&typeof v==='string'&&/^#[a-f0-9]{6}$/i.test(v))
}
