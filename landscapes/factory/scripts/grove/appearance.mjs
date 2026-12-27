// A game-side source adapter for Thrum's proposed terrain appearance v1.
// Keep this independent of cooker slots, hardware packing and gameplay data.
import {join} from 'node:path'
import {mkdirSync,writeFileSync,statSync} from 'node:fs'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {sha,json,tools,stamp,verify,publish,fileHash,save} from './files.mjs'
import {normalized} from './surfaces.mjs'
import {reduceLevel} from './mips.mjs'

// These IDs depend only on authored names. New paint, sort order, tiling,
// resolution, and a change of device must leave every one untouched.
export const surfaceKey=name=>parseInt(sha('ground:'+name).slice(0,8),16)||1
const localKeys={gravel:11,rock:12,loam:13,moss:14}
const srgb=x=>Math.round(255*Math.min(1,x>.0031308?1.055*x**(1/2.4)-.055:x*12.92))
const linear=Float64Array.from({length:256},(_,i)=>i<=10?i/3294.6:((i/255+.055)/1.055)**2.4)
const channels=role=>role==='colour'||role==='normal'?3:1

// A texel of the receiving lattice sits ON each endpoint. Filter each
// Voronoi interval against the centred source cells. The two outside
// intervals are half-width and exactly conserve area in world space.
export function intervals(n,m){
  assert(Number.isSafeInteger(n)&&n>=2&&Number.isSafeInteger(m)&&m>=2)
  return Array.from({length:m},(_,i)=>{
    const a=Math.max(0,i-.5)*n/(m-1),b=Math.min(m-1,i+.5)*n/(m-1)
    const result=[]
    for(let j=Math.floor(a);j<Math.ceil(b);j++){
      const weight=(Math.min(b,j+1)-Math.max(a,j))/(b-a)
      if(weight>0)result.push([j,weight])
    }
    return result
  })
}
export function fields({width:w,height:h,colour,weights,wetness},width,height){
  assert(weights.length===4&&colour.length===w*h*3)
  for(const p of [wetness,...weights])assert.equal(p.length,w*h)
  const N=width*height,base=Buffer.alloc(3*N),wet=Buffer.alloc(N),layers=weights.map(()=>Buffer.alloc(N))
  const xs=intervals(w,width),ys=intervals(h,height)
  const mix=new Float64Array(4)
  for(let j=0;j<height;j++)for(let i=0;i<width;i++){
    const k=j*width+i
    let r=0,g=0,b=0,t=0
    mix.fill(0)
    for(const [z,dz] of ys[j])for(const [x,dx]of xs[i]){
      const index=z*w+x,a=dx*dz
      r+=a*linear[colour[3*index]]
      g+=a*linear[colour[3*index+1]]
      b+=a*linear[colour[3*index+2]]
      t+=a*wetness[index]
      for(let m=0;m<4;m++)mix[m]+=a*weights[m][index]/255
    }
    assert(Math.abs(mix[0]+mix[1]+mix[2]+mix[3]-1)<.00001)
    normalized(mix,layers,k)
    base[3*k]=srgb(r);base[3*k+1]=srgb(g);base[3*k+2]=srgb(b)
    wet[k]=Math.round(t)
  }
  return {colour:base,wetness:wet,weights:layers}
}

async function grid(root,ground,width,height){
  const read=(name,n)=>sharp(join(root,name)).toColourspace(n===1?'b-w':'srgb').removeAlpha().raw().toBuffer()
  const weights=[]
  for(const name of Object.keys(localKeys))weights.push(await read(ground.layers[name].coverage,1))
  // Litter is the microstructure of the forest soil. Its tint and the
  // exposed loam colour remain independent in the five-source broad map.
  if(ground.layers.litter){
    const litter=await read(ground.layers.litter.coverage,1)
    for(let i=0;i<litter.length;i++)weights[2][i]+=litter[i]
  }
  return fields({...ground.registration,colour:await read(ground.broad.file,3),
    wetness:await read(ground.wetness.file,1),weights},width,height)
}

function wrapUpsample(plane,w,h){
  // Roughness is retained as a half-size green channel. Interpolate the
  // squared values periodically instead of flattening the last texel.
  const out=Buffer.alloc(w*h*4)
  const read=(x,y)=>plane[((x+w)%w+(y+h)%h*w)*4+1]**2
  for(let j=0;j<h*2;j++)for(let i=0;i<w*2;i++){
    const x=i>>1,y=j>>1,u=x+(i%2?1:-1),v=y+(j%2?1:-1)
    const value=(9*read(x,y)+3*read(u,y)+3*read(x,v)+read(u,v))/16
    out[i+j*w*2]=Math.round(Math.sqrt(value))
  }
  return out
}
async function periodic(file,role,width,height){
  let {data,info:{width:w,height:h}}=await sharp(file).ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const mode={colour:'color',roughness:'orm',normal:'normal'}[role]
  assert(mode)
  while(w>width||h>height){
    assert(w%2===0&&h%2===0)
    data=reduceLevel(data,w,h,mode)
    w>>=1;h>>=1
  }
  if(role==='roughness'&&width===w*2&&height===h*2)return wrapUpsample(data,w,h)
  assert(w===width&&h===height,'Map dimensions differ for '+file)
  const out=Buffer.alloc(w*h*channels(role))
  const encode=x=>128+Math.round(127*x)
  for(let i=0;i<w*h;i++){
    if(role==='roughness')out[i]=data[i*4+1]
    else if(role==='colour')for(let k=0;k<3;k++)out[i*3+k]=data[i*4+k]
    else{
      const a=data[4*i]-128,b=data[4*i+1]-128,c=Math.max(1,data[4*i+2]-128)
      const length=Math.hypot(a,b,c)
      out[i*3]=encode(a/length);out[i*3+1]=encode(b/length);out[i*3+2]=encode(c/length)
    }
  }
  return out
}
export function layerPlan(ground){
  const out=[]
  for(const [name,key] of Object.entries(localKeys)){
    const map=ground.layers[name==='loam'&&ground.layers.litter?'litter':name]
    assert(map&&Number.isFinite(map.metresPerRepeat)&&map.metresPerRepeat>0)
    out.push({name,key,source:map.key,metresPerRepeat:map.metresPerRepeat})
  }
  return out
}
export async function design(root){
  const ground=json(join(root,'ground.json'))
  const {width,height}=ground.registration
  const items=[]
  const add=(name,role,w,h,group)=>items.push({name,role,width:w,height:h,group})
  add('base','colour',width,height,'field')
  add('wet','wetness',width,height,'field')
  for(const layer of layerPlan(ground)){
    const {name,source}=layer,map=ground.layers[source]
    add(name+'-coverage','coverage',width,height,'field')
    const {width:w,height:h}=await sharp(join(root,map.colour.file)).metadata()
    for(const role of ['colour','normal','roughness'])add(name+'-'+role,role,w,h,name)
  }
  return items
}

export function checkAppearance(root,entry=json(join(root,'appearance.json'))){
  const isID=x=>Number.isSafeInteger(x)&&x>0&&x<=4294967295
  const {key,defaultLayer,layers,registration,colour,wetness}=entry
  assert(isID(key)&&layers.length>=1&&layers.length<=4,'Invalid surface key or layer count')
  const ids=new Set(layers.map(l=>l.key))
  assert(ids.size===layers.length&&ids.has(defaultLayer),'Duplicate layer or missing default')
  const {width,height,extent,origin}=registration
  assert(registration.units==='metres'&&registration.fast==='+X'&&registration.rows==='+Z','Unregistered map axes')
  assert(registration.samples==='endpoints'&&extent.length===2&&extent.every(x=>Number.isFinite(x)&&x>0))
  assert(origin.length===2&&origin.every(Number.isFinite)&&[width,height].every(x=>Number.isSafeInteger(x)&&x>=2))
  function validate(asset,role,w,h){
    const {file,bytes,sha256,format,space}=asset
    assert.match(file,/^images\/[0-9a-f]{64}\.(rgb8|r8)$/)
    assert(w===asset.width&&h===asset.height&&Number.isSafeInteger(w)&&Number.isSafeInteger(h)&&Math.min(w,h)>=1)
    assert.equal(format,channels(role)===3?'RGB8':'R8')
    assert.equal(space,role==='colour'?'sRGB':'linear')
    assert.equal(w*h*channels(role),bytes)
    const path=join(root,file)
    assert.equal(statSync(path).size,bytes)
    assert.equal(fileHash(path),sha256)
    assert.equal(file,'images/'+sha256+'.'+format.toLowerCase())
  }
  validate(colour,'colour',width,height)
  if(wetness)validate(wetness,'wetness',width,height)
  for(const layer of layers){
    assert(isID(layer.key)&&Number.isFinite(layer.metresPerRepeat)&&layer.metresPerRepeat>0)
    validate(layer.coverage,'coverage',width,height)
    for(const role of ['colour','normal','roughness'])validate(layer[role],role,layer.colour.width,layer.colour.height)
  }
  return entry
}

export async function appearance(root,base,reductions={}){
  const product=verify(root),ground=json(join(root,'ground.json'))
  const {origin,extent}=ground.registration
  const files=['surfaces','appearance','mips'].map(m=>fileHash(join(tools,m+'.mjs')))
  const items=await design(root)
  const groups={}
  for(const item of items){
    const n=reductions[item.group]??0
    assert(Number.isSafeInteger(n)&&n>=0&&n<=10)
    const d=2**n
    const width=item.width/d,height=item.height/d
    assert(Number.isInteger(width)&&Number.isInteger(height)&&Math.min(width,height)>=2,'Unsupported map level')
    groups[item.group]={width,height}
  }
  const key=stamp([product.key,files,groups,sharp.versions,process.version]),dir=join(base,product.input.world+'-'+key)
  const report=await publish(dir,async folder=>{
    const images=join(folder,'images')
    const files={},map={}
    mkdirSync(images)
    function add(name,role,pixels,size){
      const format=channels(role)===3?'RGB8':'R8'
      const sha256=sha(pixels),file='images/'+sha256+'.'+format.toLowerCase()
      if(!files[file])writeFileSync(join(folder,file),pixels)
      files[file]=sha256
      const ref={file,sha256,bytes:pixels.length,format,...size,space:role==='colour'?'sRGB':'linear'}
      map[name]=ref
      return ref
    }
    const {width,height}=groups.field
    const registration={origin,extent,width,height,samples:'endpoints',units:'metres',fast:'+X',rows:'+Z'}
    const field=await grid(root,ground,width,height)
    const colour=add('base','colour',field.colour,groups.field)
    const wetness=add('wet','wetness',field.wetness,groups.field)
    const layers=layerPlan(ground)
    for(const [index,l] of layers.entries()){
      const layer=ground.layers[l.source],size=groups[l.name]
      l.coverage=add(l.name+'-coverage','coverage',field.weights[index],groups.field)
      for(const role of ['colour','normal','roughness']){
        const pixels=await periodic(join(root,layer[role].file),role,size.width,size.height)
        l[role]=add(l.name+'-'+role,role,pixels,size)
      }
    }
    const entry={schema:'grove-appearance-1',target:'Thrum proposed terrain appearance v1',
      key:surfaceKey(ground.key),author:ground.key,registration,colour,wetness,defaultLayer:localKeys.loam,
      normalConvention:'+U, +V, outward. Flat XY 128',layers}
    checkAppearance(folder,entry)
    save(join(folder,'appearance.json'),entry)
    files['appearance.json']=fileHash(join(folder,'appearance.json'))
    return {key,source:product.key,surface:entry.key,files,map}
  })
  checkAppearance(dir)
  return {dir,report}
}
