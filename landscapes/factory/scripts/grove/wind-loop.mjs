// Optional, fixed-weather glTF playback for tools that don't run Thrum's
// vertex shader. These copies never replace the interactive game models.
import assert from 'node:assert/strict'
import {mkdirSync,readFileSync,renameSync,writeFileSync} from 'node:fs'
import {basename,join} from 'node:path'
import {Document} from './gltf.mjs'
import {motionPlant} from './motion-source.mjs'
import {windFrame,windSample} from './sdk/bend.mjs'
import {sha} from './files.mjs'

// Keep to eight POSITION targets. The glTF implementation recommendation
// counts attributes, including any normals or tangents, against this total.
const labels=['Lean','Crosswind','Branch A','Branch B','Twig A','Twig B','Flutter A','Flutter B']
const period=64,rate=32,steps=period*rate
const waves=t=>[61,97,173].flatMap(cycles=>{
  const a=2*Math.PI*cycles*t
  return [Math.cos(a),Math.sin(a)]
})
const fit=(x,lo,hi)=>hi===lo?0:(x-lo)/(hi-lo)

function track(height,speed,channels){
  const poses=[],time=new Float32Array(steps+1),weight=new Float32Array(time.length*channels.length)
  let low=Infinity,high=-Infinity,left=Infinity,right=-Infinity
  for(let i=0;i<steps;i++){
    const p=windFrame(height,speed,i/rate)
    poses.push(p)
    low=Math.min(low,p[0]);high=Math.max(high,p[0])
    left=Math.min(left,p[2]);right=Math.max(right,p[2])
  }
  // The downwards sag is nearly linear over the short arc of one gust.
  // Centre its residual between the two extremes, keeping a second pair
  // of targets available for the higher-frequency movement of the twigs.
  const slope=high===low?0:(poses.find(p=>p[0]===high)[1]-poses.find(p=>p[0]===low)[1])/(high-low)
  let lo=Infinity,hi=-Infinity
  for(const [i,[x,y,z]] of poses.entries()){
    time[i]=i/rate
    const w=[fit(x,low,high),fit(z,left,right),...waves(i/steps).map(v=>.5+.5*v)]
    for(const [k,c] of channels.entries())weight[i*channels.length+k]=w[c]
    lo=Math.min(lo,y-slope*x);hi=Math.max(hi,y-slope*x)
  }
  time[steps]=period
  weight.copyWithin(steps*channels.length,0,channels.length)
  return {time,weight,start:[low,low*slope+.5*(hi+lo),left],range:[high-low,(high-low)*slope,right-left]}
}

// At five equally spaced phases the two vertical modes (61 and 97)
// occupy frequencies 1 and 2 modulo 5. The horizontal flutter (173)
// is separate. Project those five samples onto sine and cosine to recover
// each coefficient without copying the shader's per-vertex phase rules.
function shapes(position,paint,track,samples){
  const rest=position.slice(),delta=labels.map(()=>new Float32Array(rest.length))
  const [x,y,z]=track.start,[dx,dy,dz]=track.range
  const tips=paint.slice(),d=[0,0,0]
  for(let i=0,j=0;i<paint.length;i+=4,j+=3){
    const w=paint[i]/255,v=w*Math.sqrt(w)
    tips[i]=0
    rest[j]+=x*w;rest[j+1]+=y*v;rest[j+2]+=z*w
    delta[0][j]=dx*w;delta[0][j+1]=dy*v;delta[1][j+2]=dz*w
    if(!paint[i+1]&&!paint[i+2])continue
    for(const {sample,coeff} of samples){
      sample(position,tips,i/4,d)
      for(let k=0;k<4;k++)delta[k+2][j+1]+=coeff[k]*d[1]
      for(let k=4;k<6;k++){
        delta[k+2][j]+=coeff[k]*d[0]
        delta[k+2][j+2]+=coeff[k]*d[2]
      }
    }
    // Centre each signed wave at 0.5 for editors with [0,1] sliders.
    for(let k=2;k<8;k++)for(let a=j;a<j+3;a++)rest[a]-=.5*delta[k][a]
  }
  return {rest,delta}
}

// A bark primitive can have a few flexible tips or none at all.
// Pay for sparse indices only where they actually reduce the file.
function target(doc,xyz,zeros){
  const count=xyz.length/3,Index=count<=65535?Uint16Array:Uint32Array
  let n=0
  for(let i=0;i<xyz.length;i+=3)if(xyz[i]||xyz[i+1]||xyz[i+2])n++
  if(!n){
    if(!zeros.has(count))zeros.set(count,doc.attribute('POSITION',xyz))
    return zeros.get(count)
  }
  if(n*(12+Index.BYTES_PER_ELEMENT)+100>=xyz.byteLength)return doc.attribute('POSITION',xyz)
  const indices=new Index(n),values=new Float32Array(3*n),min=[0,0,0],max=[0,0,0]
  for(let j=0,k=0;j<xyz.length;j+=3){
    if(!xyz[j]&&!xyz[j+1]&&!xyz[j+2])continue
    indices[k]=j/3
    for(let a=0;a<3;a++){
      const v=values[3*k+a]=xyz[j+a]
      min[a]=Math.min(min[a],v);max[a]=Math.max(max[a],v)
    }
    k++
  }
  return doc.g.accessors.push({componentType:5126,type:'VEC3',count,min,max,sparse:{count:n,
    indices:{bufferView:doc.bytes(indices),componentType:Index===Uint16Array?5123:5125},
    values:{bufferView:doc.bytes(values)}}})-1
}

function scalar(doc,array,range){
  return doc.g.accessors.push({bufferView:doc.bytes(array),componentType:5126,type:'SCALAR',count:array.length,...range})-1
}

export function windLoop(source,speed,member){
  assert(Number.isFinite(speed)&&speed>=.05&&speed<=150,'Choose a wind speed between 0.05 and 150 m/s')
  const {g,bin,mesh,plant:{parts},use,height}=motionPlant(source,member)
  const channels=[0,0,1,1,1,1,2,2].flatMap((layer,i)=>use[layer]?[i]:[])
  if(!channels.length)return {bytes:source,targets:0}
  const curve=track(height,speed,channels),zeros=new Map()
  const samples=Array.from({length:5},(_,i)=>({sample:windSample(height,speed,period*i/5),
    coeff:waves(i/5).map(v=>v*4/5)}))
  // Rebuild only this single embedded GLB. Keep the texture bytes, UVs,
  // indices and rest lighting. Drop _WIND to avoid applying a second bend.
  const doc=new Document()
  doc.g={...g,accessors:[],bufferViews:[]}
  doc.g.images??=[]
  doc.g.textures??=[]
  for(const [i,p] of mesh.primitives.entries()){
    const {attributes,indices}=parts[i],{_WIND,POSITION,...other}=attributes
    const {rest,delta}=shapes(POSITION,_WIND,curve,samples)
    p.attributes={POSITION:doc.attribute('POSITION',rest)}
    for(const [key,data] of Object.entries(other))p.attributes[key]=doc.attribute(key,data)
    p.indices=doc.attribute('indices',indices)
    p.targets=channels.map(k=>({POSITION:target(doc,delta[k],zeros)}))
  }
  for(const image of doc.g.images){
    const view=g.bufferViews[image.bufferView],offset=view.byteOffset??0
    image.bufferView=doc.bytes(bin.subarray(offset,offset+view.byteLength))
  }
  delete mesh.extras.animation
  mesh.extras.targetNames=channels.map(i=>labels[i])
  mesh.weights=Array.from(curve.weight.subarray(0,channels.length))
  doc.g.animations=[{name:'Wind '+speed+' m/s',
    channels:[{sampler:0,target:{node:0,path:'weights'}}],
    samplers:[{input:scalar(doc,curve.time,{min:[0],max:[period]}),output:scalar(doc,curve.weight),interpolation:'LINEAR'}]}]
  return {bytes:doc.binary(),targets:channels.length}
}

export function loopFamily(dir,files,speed){
  mkdirSync(dir,{recursive:true})
  const models=files.map(input=>{
    const member=typeof input==='string'?undefined:input,path=member?.path??input
    const source=readFileSync(path),{bytes,targets}=windLoop(source,speed,member)
    const name=basename(path),out=join(dir,name),temp=out+'.'+process.pid
    writeFileSync(temp,bytes)
    renameSync(temp,out)
    return {name,targets,height:member?.height,bytes:bytes.length,sha256:sha(bytes),source:sha(source)}
  })
  const summary={speed,seconds:period,keysPerSecond:rate,models}
  writeFileSync(join(dir,'loops.json'),JSON.stringify(summary,null,2)+'\n')
  return {dir,speed,seconds:period,animated:models.filter(m=>m.targets).length,models:models.length}
}
