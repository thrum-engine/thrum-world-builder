// Streamable ground cover. Local processes choose a habitat and grade the
// particles on the actual triangulated play surface. Only the observer's
// residency changes with travel. World coordinates own the seeds and seams.
import {join} from 'node:path'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {requireValue} from './problems.mjs'
import {tools,sha,stamp,fileHash,json,publish} from './files.mjs'
import {clamp,ramp,noise,random,seed} from './math.mjs'
import {localHabitat,meadow} from './meadow.mjs'
import {floorAt} from './reach.mjs'
import {foundationDistance} from './foundation.mjs'
import {nearestEdge} from './neighbours.mjs'

const stride=28,side=6
const byte=f=>Math.round(clamp(f)*255)
const file=hash=>hash+'.bin'

// Instance coordinates are the support point, in metres. Cos/sin precede
// the two derivatives of its support plane. Ratios preserve proportions.
export function encodeScatter(sites){
  const out=Buffer.alloc(stride*sites.length)
  let i=0
  for(const p of sites){
    assert(p.radius>=.001&&p.radius<=.46,'Ground detail must be 1–460 mm at '+p.x+', '+p.z)
    assert(Number.isInteger(p.material)&&p.material>=0&&p.material<24,'Unknown ground material')
    for(const n of [p.x,p.y,p.z,p.radius]){
      assert(Number.isFinite(n))
      out.writeFloatLE(n,i);i+=4
    }
    for(const n of [Math.cos(p.angle),Math.sin(p.angle),p.dx,p.dz]){
      out.writeInt16LE(Math.round(clamp(n,-1,1)*32767),i);i+=2
    }
    out[i++]=byte(p.height)
    out[i++]=byte(p.width)
    out[i++]=p.material
    out[i++]=byte(p.phase)
  }
  return out
}

function gravel(spec,h,randSeed,rate,emit){
  if(rate===0||!spec.water)return
  const [x0,z0,x1,z1]=spec.bounds,[water,fall]=spec.water
  // Local competition excludes neighbours across metre and page edges.
  // Grade larger particles first. Don't reserve room in deep pools.
  const positions=new Map()
  const key=(a,b)=>a+','+b
  const candidates=[]
  function lodge(p){
    const u=Math.floor(p.x*4),v=Math.floor(p.z*4),cell=key(u,v)
    if(!positions.has(cell))positions.set(cell,[])
    positions.get(cell).push(p)
    candidates.push(p)
  }
  // Suppress a point against *all* higher ranked candidates. Chaining
  // through accepted neighbours would let a local edit move a distant stone.
  function wins({x,z,radius:r}){
    const u=Math.floor(x*4),v=Math.floor(z*4)
    for(let i=u-1;i<=u+1;i++)for(let j=v-1;j<=v+1;j++){
      const group=positions.get(key(i,j))
      if(group&&group.some(q=>(q.radius>r||q.radius===r&&(q.x>x||q.x===x&&q.z>z))&&
          (q.x-x)**2+(q.z-z)**2<(.87*(r+q.radius))**2))return false
    }
    return true
  }
  const k=seed(randSeed,'gravel')
  const near=(x,z)=>h(x,z)-water+z*fall
  // Preserve the same stones on overlapping exports. A two metre skirt
  // keeps full neighbouring candidates, including the slope samples.
  const active=[]
  for(let i=Math.floor(x0)-2;i<Math.ceil(x1)+2;i++)for(let j=Math.floor(z0)-2;j<Math.ceil(z1)+2;j++){
    const d=near(i+.5,j+.5)
    if(d>1.18||d< -1.02)continue
    active.push([i,j])
  }
  for(const [band,n,min,max] of [[0,6,.053,.124],[1,32,.021,.055],[2,93,.010,.025]]){
    for(const [i,j] of active){
      for(let t=0;t<n;t++){
        const r=random(k,i,j,band,t)
        const x=i+r(),z=j+r(),d=near(x,z)
        if(d> .68||d<-.31)continue
        const reach=ramp(-.31,-.055,d)*ramp(.68,.145,d)
        if(r()>reach)continue
        // Discontinuous lenses bend with the drift. Finer particles
        // settle in the lee of the coarser bed.
        const warp=noise(x*.45,z*.39,k)-.5
        const arc=x+.39*z+1.23*warp
        const bar=noise(arc*.86,z*.35,k+13)
        const pocket=noise(arc*2.7,z*1.23,k+32)
        const shore=Math.exp(-((d/.113)**2))
        const backwash=noise(.48*arc+.72*warp,.56*z,k+20)
        const lens=.65*bar+.32*pocket+.21*backwash+.079*shore
        const packed=ramp(.442,.872,lens)
        const sizeBias=band===0?.12+.98*ramp(.455,.84,backwash*.4+bar*.6):band===1?1.:1.25
        const chance=(.011+.869*packed**1.49)*(.42+.40*shore+.25*bar)*sizeBias
        if(r()>rate*chance)continue
        const radius=r(min,max)
        const dx=(h(x+radius,z)-h(x-radius,z))/(2*radius)
        const dz=(h(x,z+radius)-h(x,z-radius))/(2*radius)
        if(Math.hypot(dx,dz)>.73)continue
        const wet=d-radius*r(.13,.74)<r(.02,.104)
        const tone=Math.floor(6*Math.min(.999,r()**1.25))
        const phase=r(),height=.226+.62*r()**1.65,width=r(.45,1)
        const angle=(bar-.56)*1.3+r(-.48,.78)+r(-1,1)*pocket
        const y=h(x,z)-radius*height*r(.022,.49)
        lodge({x,y,z,dx,dz,radius,angle,height,width,material:tone+(wet?6:0),phase})
      }
    }
  }
  for(const p of candidates){
    if(p.x>=x0&&p.x<x1&&p.z>=z0&&p.z<z1&&wins(p))emit(p)
  }
}

export function scatter(spec,floor,options,habitat,needles){
  assert(spec.size[0]*spec.size[1]===floor.length&&spec.step>0,'Missing scatter surface')
  const {gravel:rate=1,seed:randSeed=0}=options
  assert(Number.isFinite(rate)&&rate>=0&&rate<=2,'Choose a gravel density from zero to two')
  const chunks=new Map()
  const bases=[...spec.posts??[],...spec.panels??[],...spec.abutments??[]]
  const post=bases.length?nearestEdge(bases,.5):null
  const emit=(site,kind=0)=>{
    if(spec.footprints?.some(f=>foundationDistance(f,site.x,site.z)<=site.radius))return
    if(post&&post(site.x,site.z)?.distance<=site.radius)return
    const i=Math.floor(site.x/side),j=Math.floor(site.z/side)
    const key=i+','+j
    if(!chunks.has(key))chunks.set(key,{i,j,groups:options.needles?[[],[],[]]:(options.grass||options.woodland)?[[],[]]:[[]]})
    chunks.get(key).groups[kind].push(site)
  }
  const height=(x,z)=>floorAt(spec,floor,x,z)
  gravel(spec,height,randSeed,rate,p=>{
    if((habitat?.art.density('rock',p.x,p.z)??1)>0)emit(p)
  })
  meadow(spec,height,options,habitat,emit)
  if(options.needles){
    assert(Buffer.isBuffer(needles)&&needles.length%stride===0,'Missing packed needle records')
    for(let i=0;i<needles.length;i+=stride){
      const record=needles.subarray(i,i+stride)
      const x=record.readFloatLE(0),y=record.readFloatLE(4),z=record.readFloatLE(8),radius=record.readFloatLE(12)
      assert([x,y,z,radius].every(Number.isFinite)&&radius>=.001&&radius<=.14&&record[26]>=24&&record[26]<28,'Invalid needle')
      emit({x,y,z,radius:.075,record},2)
    }
  }
  const cells=[]
  for(const {i,j,groups} of chunks.values()){
    const points=groups.flat()
    const main=encodeScatter(groups.length<3?points:groups[0].concat(groups[1]))
    const bytes=groups[2]?.length?Buffer.concat([main,...groups[2].map(p=>p.record)]):main
    const hash=sha(bytes)
    const lo=points.reduce((a,p)=>Math.min(a,p.y-p.radius*2),Infinity)
    const hi=points.reduce((a,p)=>Math.max(a,p.y+p.radius*2),-Infinity)
    const counts=groups.map(a=>a.length)
    const description={i,j,low:Math.floor(lo*100)/100,high:Math.ceil(hi*100)/100,counts,hash}
    cells.push({description,bytes})
  }
  return cells.sort((a,b)=>a.description.i-b.description.i||a.description.j-b.description.j)
}

export async function makeScatter(dir,base,options,worldSeed=0){
  if(!options)return
  assert(options&&typeof options==='object'&&!Array.isArray(options),'Supply scatter settings')
  const config={seed:worldSeed,...options}
  const walk=json(join(dir,'walk.json'))
  const floor=readFileSync(join(dir,'floor.f32'))
  assert.equal(sha(floor),walk.sha256,'Scatter and playable terrain must match')
  const meta=(options.grass||options.woodland)?json(join(dir,'habitat.json')):null
  const habitat=meta?localHabitat(walk,meta,readFileSync(join(dir,'habitat.rgba'))):null
  if(options.needles!=null)assert(typeof options.needles==='boolean','Choose whether to stream needle fall')
  const needles=options.needles?readFileSync(join(dir,'needles.bin')):null
  const version=stamp([config,meta,...(needles?[sha(needles)]:[]),walk.solids,walk.sha256,walk.bounds,walk.water,walk.size,walk.step,walk.origin,
    ...(walk.footprints?[walk.footprints,fileHash(join(tools,'foundation.mjs'))]:[]),
    ...(walk.posts?[walk.posts]:[]),...(walk.panels?[walk.panels]:[]),...(walk.abutments?[walk.abutments]:[]),
    ...['scatter','meadow','neighbours','zones','math','reach','../world/terrain'].map(k=>fileHash(join(tools,k+'.mjs')))])
  const root=join(base,'scatter',version)
  const product=await publish(root,async path=>{
    const cells=scatter(walk,new Float32Array(floor.buffer,floor.byteOffset,floor.length/4),config,habitat,needles)
    const files={},pages=[]
    let total=0,bytes=0,largest=0
    for(const {description:p,bytes:raw} of cells){
      const name=file(p.hash)
      writeFileSync(join(path,name),raw)
      files[name]=p.hash
      pages.push(p)
      total+=raw.length/stride
      bytes+=raw.length
      largest=Math.max(largest,raw.length)
    }
    requireValue(largest<=256*1024,'A detail page exceeds the upload limit','BUDGET_UPLOAD','projection/scatter',
      largest,256*1024,'Reduce the density of the heaviest detail page.',{unit:'bytes'})
    return {files,version,settings:config,total,bytes,largest,layer:{side,pages}}
  })
  return {root,product}
}

// Paint only a soft contact footprint in the existing terrain mips.
// Close geometry and ground shading use the identical packed sites.
// Residual dark flecks read as distant stone without a culling boundary.
export function patchContacts({root,product}){
  const patches=[]
  for(const p of product.layer.pages){
    const data=readFileSync(join(root,file(p.hash)))
    assert.equal(sha(data),p.hash)
    const points=[]
    for(let i=0;i<stride*p.counts[0];i+=stride){
      const x=data.readFloatLE(i),z=data.readFloatLE(i+8),r=data.readFloatLE(i+12)
      const width=data[i+25]/255
      if(r>.014)points.push([x,z,r*(1.75+.68*width),.78])
    }
    for(let i=stride*p.counts[0];i<stride*(p.counts[0]+(p.counts[1]??0));i+=stride){
      const x=data.readFloatLE(i),z=data.readFloatLE(i+8),r=data.readFloatLE(i+12)
      points.push([x,z,.035+.313*r,.34])
    }
    const a=product.layer.side,l=p.i*a,t=p.j*a
    if(points.length)patches.push({l,t,r:l+a,b:t+a,points})
  }
  return patches
}
