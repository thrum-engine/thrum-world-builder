// The Thrum host accepts one constant linear tint for each foliage draw.
// Averaging a gradient separately on two parts creates a ring on living
// tissue even when the mesh, wind and source textures agree at the join.
// Express the common stem-to-gill colour ratio once in the existing tile.
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {join} from 'node:path'
import {mix,ramp,clamp,TAU} from './math.mjs'

const linear=Array.from({length:256},(_,i)=>i/255<=.04045?i/3294.6:((i/255+.055)/1.055)**2.4)
const byte=x=>Math.round(255*clamp(x>.0031308?1.055*x**(1/2.4)-.055:x*12.92))
const channels=[0,1,2]

export function palette(draws){
  const families=new Map()
  for(const d of draws){
    const type=/^mesh-parasol-(\d+)-(\d+)-(stipe|lamella|pileus|fork)$/.exec(d.mesh)
    if(!type)continue
    const [,id,level,key]=type
    if(!families.has(id))families.set(id,{rows:[],level:Infinity,values:{}})
    const group=families.get(id)
    group.rows.push([d,key])
    if(+level<group.level){group.level=+level;group.values={}}
    if(+level===group.level)group.values[key]=d.tint
  }
  if(!families.size)return null
  const sorted=[...families.keys()].sort().map(id=>families.get(id))
  for(const {values:v} of sorted)assert(v.stipe&&v.lamella&&v.pileus,'Incomplete parasol material group')
  const ratio=channels.map(c=>Math.exp(sorted.reduce((sum,{values:v})=>sum+Math.log(v.stipe[c]/v.lamella[c]),0)/sorted.length))
  assert(ratio.every(v=>Number.isFinite(v)&&v>0&&v<1))
  for(const {values:v,rows} of sorted){
    // Share deviations from the family mean equally in log space.
    // Nearby and distant shells retain the same colour despite differing
    // vertex counts along the dark foot and bright outer rim.
    const lamella=channels.map(c=>clamp(Math.sqrt(v.stipe[c]*v.lamella[c]/ratio[c])))
    const stipe=channels.map(c=>lamella[c]*ratio[c])
    const tones={stipe,fork:stipe,lamella,pileus:v.pileus}
    for(const [d,key] of rows){
      d.tint=[...tones[key].slice(0,3),d.tint[3]]
      if(key!=='pileus')d.rough=.733
    }
  }
  return {ratio,variants:families.size}
}

// Register a narrow matching band to the stem at v=.56. Keep the four
// rows that straddle the join equal through a vertical browser reduction.
// Let individual fibres fade out at different heights toward the cap.
export function collar(stem,gills,n,ratio){
  assert(stem.length===n*n*3&&stem.length===gills.length)
  const out=Buffer.from(gills)
  for(let y=Math.floor(n*.61);y<n;y++){
    const v=(y+.5)/n
    const d=(v-.92)*n
    const sample=.56*n-.5+d*ramp(2.6,6.1,Math.abs(d)),j=Math.floor(sample),t=sample-j
    for(let x=0;x<n;x++){
      const a=TAU*(x+.5)/n,k=3*(y*n+x),h=3*(j*n+x)
      const length=.022*Math.sin(a*7)+.031*Math.cos(a*4+.41)+.018*Math.cos(21*a-2*v)
      const fibre=.017*(stem[h+1]/255-.5)
      const weight=ramp(.644+length,.895+fibre,v)*(1-ramp(.96,1,v))
      for(let c=0;c<3;c++){
        const match=mix(linear[stem[h+c]],linear[stem[h+3*n+c]],t)*ratio[c]
        out[k+c]=byte(mix(linear[gills[k+c]],match,weight))
      }
    }
  }
  return out
}

export async function harmonise(draws,dir){
  const report=palette(draws)
  if(!report)return
  const read=async name=>sharp(join(dir,name+'.jpg')).removeAlpha().raw().toBuffer({resolveWithObject:true})
  const [stem,gills]=await Promise.all([read('stipe'),read('lamella')])
  const {width:n,height,channels}=stem.info
  assert(n===height&&channels===3&&gills.info.width===n&&gills.info.height===n&&gills.info.channels===3)
  const rgb=collar(stem.data,gills.data,n,report.ratio)
  await sharp(rgb,{raw:{width:n,height,channels}}).jpeg({quality:99,chromaSubsampling:'4:4:4'}).toFile(join(dir,'lamella.jpg'))
  return {...report,size:n}
}
