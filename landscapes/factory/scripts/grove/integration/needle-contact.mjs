// How far is the lowest vertex of each loose needle from the rendered
// triangular floor? Read the actual export, including the adapter's pose
// reduction. The original batched asset provides the regression case.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {readFileSync,existsSync} from 'node:fs'
import {needlePoints} from '../shed.mjs'
import {fileHash,json} from '../files.mjs'
import {arrays} from './root-clearance.mjs'

function islands(n,indices){
  const roots=Array.from({length:n},(_,i)=>i)
  const find=v=>roots[v]===v?v:(roots[v]=find(roots[v]))
  for(let i=0;i<indices.length;i+=3){
    const a=find(indices[i])
    roots[find(indices[i+1])]=a
    roots[find(indices[i+2])]=a
  }
  const groups=new Map()
  for(let i=0;i<n;i++){
    const r=find(i)
    if(!groups.has(r))groups.set(r,[])
    groups.get(r).push(i)
  }
  return [...groups.values()]
}
export function needleContact(dir){
  const nav=json(join(dir,'walk.json')),file=join(dir,'floor.f32')
  assert.equal(fileHash(file),nav.sha256)
  const scene=json(join(dir,'probe.json')),placements=readFileSync(join(dir,'plants.bin'))
  const {step,size:[nx,nz],origin:[x0,z0],bounds:[l,t,r,b]}=nav
  const raw=readFileSync(file),data=new Float32Array(raw.buffer,raw.byteOffset,raw.byteLength/4)
  assert.equal(data.length,nx*nz)
  function height(x,z){
    const a=(x-x0)/step,b=(z-z0)/step,i=Math.floor(a),j=Math.floor(b)
    assert(i>=0&&i<nx-1&&j>=0&&j<nz-1)
    const u=a-i,v=b-j,k=i+j*nx
    return data[k]*(1-Math.max(u,v))+data[k+nx+1]*Math.min(u,v)+data[u>v?k+1:k+nx]*Math.abs(u-v)
  }
  const gaps=[],authored=[],onGrade=[]
  let instances=0,mode,worst
  for(const d of scene.draws){
    if(!/^(needledrop-|mesh-litter-5-0-)/.test(d.mesh))continue
    const [v,idx]=arrays(join(dir,'source',d.mesh+'.glb'))
    const groups=islands(v.length/3,idx)
    function add(x,z,gap,id){
      if(x<l||x>=r||z<t||z>=b)return
      gaps.push(gap)
      if(!worst||gap>worst.gap)worst={mesh:d.mesh,x,z,gap,id}
    }
    if(!d.bank){
      mode='fitted'
      for(const row of groups){
        const j=row[0]*3
        add(v[j],v[j+2],Math.min(...row.map(i=>v[3*i+1]-height(v[3*i],v[3*i+2]))),row[0])
      }
      continue
    }
    mode='batch'
    const [start,count]=d.bank
    for(let i=start;i<start+count;i++){
      const n=k=>placements.readFloatLE(i*28+8+k*4)
      const x=n(0),y=n(1),z=n(2),k=n(3),angle=-n(4)*Math.PI/180
      if(x<l||x>=r||z<t||z>=b)continue
      const c=k*Math.cos(angle),s=k*Math.sin(angle)
      const dx=(height(x+.08,z)-height(x-.08,z))/.16
      const dz=(height(x,z+.08)-height(x,z-.08))/.16
      instances++
      for(const row of groups){
        let min=Infinity,low=Infinity,tilt=Infinity
        for(const j of row){
          const u=c*v[3*j]+s*v[3*j+2],w=c*v[3*j+2]-s*v[3*j]
          const h=k*v[3*j+1],gap=y+h-height(x+u,z+w)
          min=Math.min(min,gap)
          low=Math.min(low,h)
          tilt=Math.min(tilt,gap+dx*u+dz*w)
        }
        add(x,z,min,i)
        authored.push(low)
        onGrade.push(tilt)
      }
    }
  }
  const records=join(dir,'needles.bin')
  if(existsSync(records)){
    assert(!mode,'A site should have just one representation of needle fall')
    mode='streamed'
    const plan=json(join(dir,'projection.json')).stats.needleFall
    assert.equal(fileHash(records),plan.sha256)
    const bytes=readFileSync(records)
    assert.equal(bytes.length,plan.needles*28)
    for(let i=0;i<bytes.length;i+=28){
      const samples=needlePoints(bytes,i)
      if(samples.some(([x,,z])=>x<l||x>=r||z<t||z>=b))continue
      const gap=Math.min(...samples.map(([x,y,z])=>y-height(x,z)))
      gaps.push(gap)
      if(!worst||Math.abs(gap)>Math.abs(worst.gap))worst={mesh:'needles.bin',x:samples[0][0],z:samples[0][2],gap,id:i/28}
    }
  }
  assert(gaps.length>0)
  function summary(list){
    list.sort((a,b)=>a-b)
    const quantile=q=>list[Math.floor(q*(list.length-1))]
    return {count:list.length,above2mm:list.filter(g=>g>.002).length,above10mm:list.filter(g=>g>.01).length,
      below2mm:list.filter(g=>g<-.002).length,medianM:quantile(.5),p99M:quantile(.99),maxM:quantile(1)}
  }
  return {mode,floor:nav.sha256,actual:summary(gaps),worst,
    ...(instances?{instances,flatPrototype:summary(authored),estimatedTangent:summary(onGrade)}:{})}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const report=needleContact(resolve(process.argv[2]))
  console.log(JSON.stringify(report))
  if(report.actual.above2mm||report.actual.below2mm)process.exitCode=1
}
