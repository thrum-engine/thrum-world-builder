// Game-owned terrain sources. All layers share a datum and a stable key.
// No shader binding, texture packing or visibility decision belongs here.
import {join} from 'node:path'
import {copyFileSync,readdirSync} from 'node:fs'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {clamp,ramp,noise} from './math.mjs'
import {section} from './survey.mjs'
import {fileHash,publish,tools,save,stamp} from './files.mjs'
const srgb=x=>Math.round(255*clamp(x>.0031308?1.055*x**(1/2.4)-.055:x*12.92))
const linear=Array.from({length:256},(_,i)=>i<=10?i/(255*12.92):((i/255+.055)/1.055)**2.4)
const materials=[
  ['gravel','gravel',.8],['rock','gneiss',3.23],['loam','duff',1.56],
  ['moss','moss',1.19],['litter','needles',.806]
]
const png=async(path,pixels,width,height,channels)=>{
  let image=sharp(pixels,{raw:{width,height,channels}})
  if(channels===1)image=image.toColourspace('b-w')
  await image.png({compressionLevel:5}).toFile(path)
}
export function normalized(values,out,start=0){
  // Quantise the cumulative distribution so every pixel sums to 255. This
  // also keeps filtered coverage normalised before block compression.
  let running=0,prior=0
  for(let i=0;i<values.length;i++){
    running+=values[i]
    const after=i===values.length-1?255:Math.round(clamp(running)*255)
    out[i][start]=after-prior
    prior=after
  }
}
async function masters(source,dir){
  const layers={}
  for(const [name,id,repeat] of materials){
    if(!source.maps.textures[id+'.jpg']){
      assert(name==='litter','Missing layer '+id)
      continue
    }
    const [colour,normal,orm]=['','.normal','.orm'].map(s=>id+s+'.jpg')
    for(const f of [colour,normal,orm])copyFileSync(join(source.kit,f),join(dir,f))
    const rgb=await sharp(join(dir,colour)).removeAlpha().raw().toBuffer()
    const mean=[0,0,0]
    for(let i=0;i<rgb.length;i++)mean[i%3]+=linear[rgb[i]]
    layers[name]={key:name,metresPerRepeat:repeat,wrap:'repeat',
      coverage:'weight-'+name+'.linear.png',
      colour:{file:colour,space:'sRGB',averageLinear:mean.map(x=>+(3*x/rgb.length).toFixed(7))},
      normal:{file:normal,space:'linear',frame:'tangent',x:'+U',y:'+V',z:'out',encoding:'RGB * 2 - 1, normalise'},
      roughness:{file:orm,space:'linear',channel:'G'},source:'Estimated relief and roughness from approved colour studies'}
  }
  return layers
}
function draw(source,materials,samples){
  const {world,layout,canopy}=source.scene,{seed,grid}=world
  const {width:w,length:l,origin:[ax,az]}=grid
  const ash=canopy==='parasol',river=world.river.enabled!==false
  const width=w*samples,height=l*samples,N=width*height
  const keys=Object.keys(materials),weights=keys.map(()=>Buffer.alloc(N))
  const averages=Object.values(materials).map(p=>p.colour.averageLinear)
  const base=Buffer.alloc(3*N),wetness=Buffer.alloc(N)
  const sum=new Float64Array(keys.length),acc=[0,0,0]
  let visited=0,wetRock=0,mixed=0
  // Read each surface page once. The existing one-sample halo supplies
  // derivatives at page edges. Every output sample lives at a cell centre.
  for(const [id,p] of Object.entries(layout.index)){
    const {meta,surface,sample}=source.detail.page(id)
    const {step,nx,origin:[x0,z0]}=meta
    const radius=step*.88
    const u0=Math.round((p.x-ax)*samples),v0=Math.round((p.z-az)*samples)
    for(let j=v0;j<v0+p.h*samples;j++){
      const z=az+(j+.5)/samples,stage=section(world,z).stage
      for(let i=u0;i<u0+p.w*samples;i++){
        const x=ax+(i+.5)/samples,k=j*width+i
        const local=noise(x*.73,z*.73,seed+21)
        const broad=noise(.082*x,.082*z,seed+120)
        const y=sample(x,z),shore=y-stage
        const gradient=Math.hypot(sample(x+radius,z)-sample(x-radius,z),sample(x,z+radius)-sample(x,z-radius))/(2*radius)
        // Four area taps integrate the high-resolution deposits. AO stays
        // in the gameplay data and never darkens this source colour.
        let humus=0,wear=0,loose=0
        for(let v=-1;v<=1;v+=2)for(let u=-1;u<=1;u+=2){
          const a=Math.round((x+.25*u/samples-x0)/step),b=Math.round((z+.25*v/samples-z0)/step)
          const s=4*(a+b*nx)
          humus+=surface[s];wear+=surface[s+1];loose+=surface[s+2]
        }
        humus/=1020;wear/=1020;loose/=1020
        const shift=(local-.5)*.37+(broad-.5)*.48
        const washed=river?1-ramp(.22,.96,shore+shift):0
        const rock=clamp(ramp(.44,1.22,gradient+shift*.48)+(ash?.54*ramp(.36,.89,broad+.4*local):0))
        const gravel=(1-rock)*clamp(washed+.34*wear+.22*loose)
        const rest=1-rock-gravel
        const moss=rest*(1-wear)*(ash?.15:.76)*ramp(.42,1.12,.54*humus+local*.62+.48*broad)
        const litter=materials.litter?(rest-moss)*(1-.9*wear)*ramp(.12,.99,humus+.65*local+.28*broad):0
        const values=[gravel,rock,Math.max(0,rest-moss-litter),moss,litter]
        const wet=river?1-ramp(.025,.43,shore+.062*shift):0
        wetness[k]=Math.round(255*wet)
        if(rock>.2&&wet>.35)wetRock++
        if(Math.max(...values)<.92)mixed++
        normalized(values.slice(0,keys.length),weights,k)
        acc.fill(0)
        for(let n=0;n<keys.length;n++){
          const a=weights[n][k]
          sum[n]+=a
          for(let c=0;c<3;c++)acc[c]+=averages[n][c]*a
        }
        const weathering=.82+.4*broad
        for(let c=0;c<3;c++)base[3*k+c]=srgb(acc[c]/255*weathering)
        visited++
      }
    }
  }
  assert.equal(visited,N,'Unregistered terrain pages')
  for(let k=0;k<N;k++){
    let total=0
    for(const image of weights)total+=image[k]
    if(total!==255)throw Error('Missing ground cover at '+k)
  }
  const metrics={pixels:N,wetRock,mixed,totals:Object.fromEntries(keys.map((name,i)=>[name,sum[i]/(255*N)]))}
  return {width,height,weights,base,wetness,metrics}
}
export async function surfaces(source,out,{samples=2}={}){
  assert([1,2,4].includes(samples))
  const {world}=source.scene,{origin,width:w,length:l}=world.grid
  assert(w*l*samples*samples<=20*1024*1024,'Choose a lower surface map resolution for this extent')
  const input={world:source.id,descriptor:source.descriptor,samples}
  const files=['surfaces','read','survey','pages','math'].map(f=>fileHash(join(tools,f+'.mjs')))
  const key=stamp([input,files,sharp.versions,process.version]),dir=join(out,source.id+'-'+key)
  const report=await publish(dir,async path=>{
    const layers=await masters(source,path)
    const {width,height,weights,base,wetness,metrics}=draw(source,layers,samples)
    const colour='landscape.png',wet='wetness.linear.png'
    for(const [i,p] of Object.values(layers).entries())await png(join(path,p.coverage),weights[i],width,height,1)
    await png(join(path,wet),wetness,width,height,1)
    await png(join(path,colour),base,width,height,3)
    const maps=Object.fromEntries(readdirSync(path).sort().map(f=>[f,fileHash(join(path,f))]))
    const registration={origin,extent:[w,l],units:'metres',up:'+Y',u:'+X',v:'+Z',width,height,pixel:'centre',
      uv:'(world.xz - origin) / extent',boundary:'clamp',filter:'bilinear with mipmaps'}
    const surface={schema:'grove-terrain-1',key:'ground/'+source.id,registration,
      broad:{file:colour,space:'sRGB',usage:'Unlit base colour at landscape scale'},
      coverage:{space:'linear',encoding:'UNORM8',sum:255},wetness:{file:wet,space:'linear',encoding:'UNORM8',usage:'Independent of coverage'},
      layers,queryData:source.descriptor.area,sourceHashes:maps}
    save(join(path,'ground.json'),surface)
    return {key,input,registration,metrics,files:{...maps,'ground.json':fileHash(join(path,'ground.json'))}}
  })
  return {dir,report}
}
