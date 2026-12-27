// Preserve age, edge pigment, and the light-to-dark roll of a sheathing
// leaf when the receiving material can't read a per-vertex colour. Project
// homologous rings from all forms into a bounded number of texture strips.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {clamp,mix,ramp,noise,TAU} from './math.mjs'
import {islands} from './pigment.mjs'
import {inspect} from './catalog.mjs'

const width=128,height=512,side=1024,nx=side/width,count=side*side/(width*height)
const gapX=12,gapY=20,spanX=width-gapX*2,spanY=height-gapY*2
const linear=x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4
const encoded=x=>Math.round(255*clamp(x<=.0031308?12.92*x:1.055*x**(1/2.4)-.055))
const dist=(a,b)=>(a[0]-b[0])**2+(a[1]-b[1])**2+(a[2]-b[2])**2
const rank=(colors,value)=>colors.reduce((j,c,i)=>dist(c,value)<dist(colors[j],value)?i:j,0)
const channels=[0,1,2]
const average=list=>channels.map(j=>list.reduce((v,p)=>v+p[j],0)/list.length)
function palette(leaves){
  const guide=[leaves[0].mean]
  while(guide.length<count-1){
    let far=0,pick
    for(const {mean:c} of leaves){
      const error=dist(guide[rank(guide,c)],c)
      if(error>far){far=error;pick=c}
    }
    if(far<1e-8)break
    guide.push(pick)
  }
  for(let i=0;i<6;i++){
    const bins=guide.map(()=>[])
    for(const l of leaves){
      l.tile=rank(guide,l.mean)
      bins[l.tile].push(l.mean)
    }
    for(const [k,bin] of bins.entries())if(bin.length)guide[k]=average(bin)
  }
  return guide
}

// Tangent seams may split a blade into one large component and several
// single triangles. Join copies only in this chart, retaining the actual
// split vertices and UV cuts in the delivered mesh.
function panels({part,a}){
  const p=a.POSITION,u=a.TEXCOORD_0,map=new Map(),edges=Array.from(part.indices)
  for(let i=0;i<p.length/3;i++){
    const name=[p[3*i],p[3*i+1],p[3*i+2],u[2*i],u[2*i+1]].join('|')
    if(map.has(name))edges.push(i,map.get(name),i)
    else map.set(name,i)
  }
  return islands(edges,p.length/3)
}
function chart(group,indices){
  const {TEXCOORD_0:uv,COLOR_0:c,_WIND:w}=group.a
  const blade=indices.some(i=>w[4*i+1]>0)
  const colour=i=>channels.map(j=>c[4*i+j]/255)
  if(!blade)return {indices,group,tile:count-1,mean:average(indices.map(colour)),local:i=>[uv[2*i],uv[2*i+1]]}
  const rings=new Map()
  for(const i of indices){
    const y=uv[i*2+1]
    if(!rings.has(y))rings.set(y,[])
    rings.get(y).push(i)
  }
  const rows=[...rings.entries()].sort((a,b)=>a[0]-b[0]).map(([v,ring])=>{
    ring.sort((a,b)=>uv[a*2]-uv[b*2])
    const samples=new Map(ring.map(i=>[uv[i*2],colour(i)]))
    const columns=[...samples.keys()]
    return {v,ring,columns,colours:[...samples.values()]}
  })
  const local=new Map()
  for(const {ring,v,columns} of rows){
    for(const i of ring)local.set(i,[columns.length===1?.5:columns.indexOf(uv[i*2])/(columns.length-1),v])
  }
  assert(rows[0].v===0&&rows.length>=3&&rows.at(-1).v>.9,'Expected rolled leaves with a tip and sheathing base')
  const core=rows.filter(q=>q.v>.17&&q.v<.72)
  const mean=average(core.flatMap(q=>q.colours))
  return {indices,group,mean,rows,local:i=>local.get(i)}
}
// Use the original growth chart throughout the life of a leaf. Sampling
// fewer rings would bias both its pigment and the palette assignment.
function pigment(rows,u,v){
  let j=0
  while(j+2<rows.length&&v>rows[j+1].v)j++
  const at=({colours:c})=>{
    const f=u*(c.length-1),i=Math.floor(f)
    return channels.map(k=>mix(c[i][k],c[Math.ceil(f)][k],f-i))
  }
  const a=at(rows[j]),b=at(rows[j+1])
  const t=clamp((v-rows[j].v)/(rows[j+1].v-rows[j].v))
  return channels.map(k=>mix(a[k],b[k],t))
}
// Distance from the tip along the growth chart. The final strip belongs
// to the underground shoulder, so it has no position along a blade.
export function bladeStation(u,v){
  const cell=Math.floor(u*nx)+Math.floor(v*side/height)*nx
  if(cell===count-1)return null
  return (v*side%height-gapY)/spanY
}
const x0=i=>(i%nx)*width
const y0=i=>Math.floor(i/nx)*height
export function strips(groups){
  const leaves=[],basal=[]
  for(const group of groups){
    const n=group.a.POSITION.length/3
    group.coat=new Float32Array(2*n)
    for(const indices of panels(group)){
      const strip=chart(group,indices)
      if(strip.rows)leaves.push(strip)
      else basal.push(strip)
    }
  }
  assert(basal.length&&leaves.length)
  // Every descendant shares its exact apex with its source. Integer phase
  // disambiguates a coincident tip without relying on GLB vertex order.
  const source=new Map()
  for(const leaf of leaves){
    const i=leaf.rows[0].ring[0],{POSITION:p,_WIND:w}=leaf.group.a
    const key=p.subarray(3*i,3*i+3).join('/')+'/'+w[4*i+3]
    leaf.key=key
    const old=source.get(key)
    if(!old||leaf.indices.length>old.indices.length)source.set(key,leaf)
  }
  const growth=[...source.values()]
  const guide=palette(growth)
  const bins=Array.from({length:count},()=>[])
  let error=0,worst=0
  for(const leaf of growth){
    bins[leaf.tile].push(leaf)
    const e=dist(guide[leaf.tile],leaf.mean)
    error+=e;worst=Math.max(worst,e)
  }
  for(const leaf of [...leaves,...basal]){
    if(leaf.rows)leaf.tile=source.get(leaf.key).tile
    else bins[leaf.tile].push(leaf)
    for(const i of leaf.indices){
      const [u,v]=leaf.local(i)
      const uv=leaf.group.coat
      uv[2*i]=(x0(leaf.tile)+gapX+u*spanX)/side
      uv[2*i+1]=(y0(leaf.tile)+gapY+v*spanY)/side
    }
  }
  return {bins,report:{swatches:guide.length,leaves:leaves.length,sources:growth.length,size:side,strip:[width,height],
    meanColourRms:Math.sqrt(error/(growth.length*3)),worstColourRms:Math.sqrt(worst/3)}}
}
// Sample the interpolated growth colours on a modest grid. The smooth
// roll comes from the actual mesh. Fibre, bloom and weathering belong to
// the higher resolution surface. U wraps around the whole blade.
function growthChart(bin){
  const w=32,h=72
  const grid=Array.from({length:(w+1)*(h+1)},(_,i)=>{
    const u=i%(w+1)/w,v=Math.floor(i/(w+1))/h
    return average(bin.map(l=>l.rows?pigment(l.rows,u,v):l.mean))
  })
  return (u,v,f)=>{
    const x=u*w,z=v*h,a=Math.min(w-1,Math.floor(x)),b=Math.min(h-1,Math.floor(z)),k=a+(w+1)*b
    return mix(mix(grid[k][f],grid[k+1][f],x-a),mix(grid[k+w+1][f],grid[k+w+2][f],x-a),z-b)
  }
}

export function waxPlate(bin,n,raw,pixels){
  const colour=growthChart(bin)
  const mineral=[.56,.31,.104],base=[.071,.018,.008]
  for(let j=0;j<height;j++)for(let i=0;i<width;i++){
    const u=clamp((i+.5-gapX)/spanX),v=clamp((j+.5-gapY)/spanY)
    const s=Math.cos(u*TAU),up=Math.sin(u*TAU),across=.5-.5*s
    const age=1-v
    const cloud=noise(s*2.7,v*7.7,n+681)
    const drift=noise(s*3,v*2.4,n+512)
    const rib=across+.011*Math.sin(v*18+n+3*drift)+.018*(drift-.5)
    const veins=noise(52*rib,v*3,n+389)-.5
    const fibres=noise(29*rib,v*5.7,n+327)-.5
    const pore=noise(across*37,v*171,n+274)
    const bloom=noise(11*s,v*68+up*2,n+722)
    const nick=noise(27*s,v*153+up*2,n+577)
    const lip=ramp(.896,.984,Math.abs(s)+.078*(cloud-.5)+.043*(pore-.5))
    const tip=ramp(.867,.997,age+.052*(bloom-.5))
    const scratch=ramp(.775,.914,nick+.196*(cloud-.5)+.161*(bloom-.5))
    const dry=clamp((.69*tip+.55*lip)*(.68+.74*nick))
    const spots=clamp(scratch*(.52+.42*lip)+.74*ramp(.69,.86,bloom)*ramp(.4,.96,cloud))
    const gain=(.98+.417*veins+.25*fibres+.44*(cloud-.5)+.27*(bloom-.5)+.35*(pore-.5))
    const x=(Math.floor(n*91+across*223))%side,y=(Math.floor(v*(side-1))+n*149)%side
    const k=3*((y0(n)+j)*side+x0(n)+i)
    for(const f of channels){
      const surface=linear(raw[(x+y*side)*3+f]/255)
      const pigment=colour(u,v,f)*surface*gain
      const value=mix(mix(pigment,mineral[f]*surface,dry),base[f],spots)
      pixels[k+f]=encoded(value)
    }
  }
}

export async function glaze(list,dir,mesh){
  const {bins,report}=strips(list)
  const file=join(dir,'wax.jpg')
  const raw=await sharp(file).removeAlpha().resize(side,side).raw().toBuffer()
  const pixels=Buffer.alloc(raw.length)
  for(const [n,bin] of bins.entries())if(bin.length)waxPlate(bin,n,raw,pixels)
  await sharp(pixels,{raw:{width:side,height:side,channels:3}}).jpeg({quality:96,chromaSubsampling:'4:4:4'}).toFile(file)
  for(const g of list){
    g.a={...g.a,TEXCOORD_0:g.coat}
    g.entry.pigmented=true
    mesh(g.entry.key,dir,g.a.POSITION,g.part.indices,g.coat,g.a.NORMAL)
    await inspect(join(dir,g.entry.file))
  }
  return report
}
