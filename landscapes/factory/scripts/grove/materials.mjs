// Compile tileable material studies from approved source images. Estimated relief
// is deliberately separate from colour. Never promise recovered physical height.
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {fitBranch} from './shoot.mjs'
import {join} from 'node:path'
import {readFileSync} from 'node:fs'
import {clamp,ramp,mix,noise,TAU} from './math.mjs'
import {sources} from './files.mjs'
export const tileSizes={basalt:1024,riverstone:1024,drift:512,bark:1024,duff:1024,moss:1024,needles:1024,gneiss:1024,gravel:1024,stipe:1024,lamella:1024,pileus:1024,heartwood:512,wax:512}
const byte=x=>clamp(Math.round(x),0,255)

// Minimum-error cut through a rolling overlap. Unlike mirrored tiling there is
// no reflection axis. Do this once per direction by transposing on output.
export function quilt(image,w,h,side,guide=image){
  const overlap=w-side,prev=new Float64Array(overlap),row=new Float64Array(overlap)
  const step=new Int16Array(overlap*h)
  for(let y=0;y<h;y++){
    for(let i=0;i<overlap;i++){
      const a=3*(y*w+i),b=a+side*3
      let cost=0
      for(let j=0;j<3;j++)cost+=(guide[a+j]-guide[b+j])**2
      let best=i
      if(i>0&&prev[i-1]<prev[best])best=i-1
      if(i+1<overlap&&prev[i+1]<prev[best])best=i+1
      step[y*overlap+i]=best
      row[i]=prev[best]+cost+((i<5||i>=overlap-5)?1000000:0)
    }
    prev.set(row)
  }
  let x=prev.indexOf(Math.min(...prev))
  const out=Buffer.alloc(h*side*3)
  for(let y=h-1;y>=0;y--){
    for(let i=0;i<side;i++){
      const a=3*(y*w+i),b=3*(i*h+y),t=ramp(x-2,x+2,i)
      for(let k=0;k<3;k++)out[b+k]=i>x+2?image[a+k]:byte(mix(image[a+3*side+k],image[a+k],t))
    }
    x=step[y*overlap+x]
  }
  return out
}
export const rawImage=(b,w,channels=3)=>sharp(b,{raw:{width:w,height:b.length/(w*channels),channels}})
// A provider may return several copies of a swatch in one picture.
// The game can keep a single useful area without repainting the original.
// Cut before resize on every channel, in unrotated source pixel coordinates.
function region(input,crop){
  if(!crop)return input
  const [left,top,width]=crop
  return input.extract({left,top,width,height:width})
}
async function tile(id,size,crop){
  const w=size+Math.floor(size/6)
  const data=await region(sharp(join(sources,id+'.png')),crop).removeAlpha().resize(w,w).raw().toBuffer()
  return quilt(quilt(data,w,w,size),w,size,size)
}
// Make a single cut through the colour tile. Every authored channel must
// sample the same side of both cuts. Transposition changes traversal only,
// never the handedness of the stored tangent normal.
export async function gameTiles(data,source,size,crop){
  const w=source.tileable?size:size+Math.floor(size/6),result={}
  let shape,guide,transposed
  for(const key of ['base','normal','orm']){
    if(!data[key])continue
    const input=sharp(data[key],{limitInputPixels:8192**2,ignoreIcc:key!=='base'})
    const {width,height,format,pages,hasAlpha,space,orientation}=await input.metadata()
    assert(['png','jpeg','webp'].includes(format)&&width>=16&&height>=16&&(!pages||pages===1)&&(!orientation||orientation===1),
      'Use a single unrotated PNG, JPEG or WebP of at least 16×16')
    assert(key==='base'||space==='srgb'||space==='rgb16','Expected an RGB data map')
    if(hasAlpha)assert.equal((await input.stats()).channels.at(-1).min,255,'Ground layers must be opaque')
    if(shape)assert.deepEqual([width,height],shape,'Register all maps in the same source pixels')
    shape=[width,height]
    // Preserve the aspect of a photographed swatch. Already repeating
    // rectangles instead need the full period on both axes.
    const raw=await region(input,crop).removeAlpha().resize(w,w,{fit:source.tileable?'fill':'cover'}).toColourspace('srgb').raw().toBuffer()
    assert.equal(raw.length,3*w*w)
    if(source.tileable)result[key]=raw
    else{
      guide??=raw
      const first=quilt(raw,w,w,size,guide)
      transposed??=first
      result[key]=quilt(first,w,size,size,transposed)
    }
  }
  return {...result,shape}
}
// Reserve both ends of a periodic strip for the rolled rim and the gills
// that continue down the stalk. Match stipe UVs exactly at the lower join.
// The transition is baked, so independent consumers see the same surface.
async function tissue(gills,size){
  const [stem,skin]=await Promise.all(['stipe','pileus'].map(id=>tile(id,size)))
  const out=Buffer.alloc(gills.length)
  const ix=x=>(Math.floor(x*size+size*8)%size)
  const {sin,cos}=Math
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const u=x/size,v=y/size,a=u*TAU
    const wrinkle=.014*cos(21*a-2*v)+.012*sin(13*a)+.019*sin(5*a+.6)
    const length=.049*cos(a*3+1)+.038*sin(a*7)+wrinkle
    const grain=3*(ix(u)+size*ix(.56+(v-.92)*2))
    const pore=3*(ix(u)+size*y)
    const stretch=.0024*cos(11*a-2*v)+.005*sin(4*a+v*5)
    const rib=3*(ix(2*u+stretch)+size*ix((v-.05)*1.23))
    const tone=stem[grain+1]/255-.58
    const fade=ramp(.584,.828,v+length*.59-tone*.096)
    const roll=ramp(.028,.147,v+wrinkle*.26)
    const veil=.71+.088*sin(12*a+2)+.081*cos(3*a+v*5)+.063*sin(5*a+2)
    for(let k=0;k<3;k++){
      const coat=.54*skin[pore+k]+.46*[247,217,178][k]
      const tint=mix(.53*coat+.47*stem[grain+k],gills[rib+k],veil)
      const strand=mix(coat,tint,roll)
      out[pore+k]=byte(mix(strand,stem[grain+k]*1.03/1.04,fade))
    }
  }
  return out
}
export async function material(dir,id,size=tileSizes[id],consume=null,override={},local=null){
  const given=local?await gameTiles(local,override.source,size,override.crop):null
  let rgb=given?given.base:id==='heartwood'?await sharp(join(sources,id+'.png')).removeAlpha().resize(size,size).raw().toBuffer():await tile(override.source??id,size,override.crop)
  if(id==='lamella')rgb=await tissue(rgb,size)
  const height=new Float32Array(size*size)
  const [baseLight,baseStrength,baseRoughness]={
    bark:[1.02,1.34,.86],duff:[1.13,.77,.94],needles:[1.07,.93,.9],moss:[1.25,.84,.93],gravel:[.94,1.25,.82],gneiss:[.93,.89,.73],
    basalt:[1.19,1.31,.861],riverstone:[1.08,1.11,.78],drift:[.84,1.66,.794],heartwood:[1.13,1.58,.81],wax:[1.17,1.84,.49],
    stipe:[1.03,1.3,.77],lamella:[1.04,1.19,.67],pileus:[1.18,1.13,.53]
  }[id]
  const {gain:light=given?1:baseLight,depth:strength=given?.normal?1:baseStrength,roughness:rough=baseRoughness}=override
  for(let i=0;i<height.length;i++){
    const j=i*3
    height[i]=(.27*rgb[j]+.61*rgb[j+1]+.12*rgb[j+2])/255
    // Keep relief and occlusion tied to the source before colour grading.
    for(let k=0;k<3;k++)rgb[j+k]=byte(light*rgb[j+k]*(override.tint?.[k]??1))
  }
  const normal=Buffer.alloc(rgb.length),orm=Buffer.alloc(rgb.length)
  const read=(x,y)=>height[((y+size)%size)*size+((x+size)%size)]
  let dx=0,dy=0,occlusion=0
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const i=3*(y*size+x)
    dx=dy=occlusion=0
    for(let r=1;r<=8;r*=2){
      const a=read(x-r,y),b=read(x+r,y),c=read(x,y-r),d=read(x,y+r)
      dx+=(a-b)*strength/Math.sqrt(r);dy+=(c-d)*strength/Math.sqrt(r)
      occlusion+=Math.max(0,(a+b+c+d)*.25-read(x,y))
    }
    const l=127/Math.hypot(dx,dy,1)
    normal[i]=byte(128+l*dx);normal[i+1]=byte(128+l*dy);normal[i+2]=byte(128+l)
    orm[i]=byte(255*(1-clamp(.62*occlusion,0,.33)))
    orm[i+1]=byte(255*clamp(rough+.27*(.33-read(x,y)),.52,1));orm[i+2]=0
  }
  if(given?.normal){
    const src=given.normal,sign=override.source.flipY?-1:1
    let invalid=0
    for(let i=0;i<normal.length;i+=3){
      const x=(src[i]-128)*strength,y=(src[i+1]-128)*strength*sign,z=Math.max(0,src[i+2]-128)
      if(src[i+2]<112)invalid++
      const k=127/Math.max(1,Math.hypot(x,y,z))
      normal[i]=byte(128+k*x);normal[i+1]=byte(128+k*y);normal[i+2]=z||x||y?byte(128+k*z):255
    }
    assert(invalid<.01*size*size,'Expected a tangent normal map with positive Z')
  }
  if(given?.orm)given.orm.copy(orm)
  if(consume)consume({rgb,normal,orm,size})
  else await writeTile(dir,id,{rgb,normal,orm,size})
  const seam=(vertical)=>{
    let edge=0,interior=0
    for(let i=0;i<size;i++){
      const at=j=>vertical?read(i,j):read(j,i)
      edge+=Math.abs(at(size-1)-at(0))
      for(let j=1;j<size;j++)interior+=Math.abs(at(j)-at(j-1))
    }
    return +((size-1)*edge/Math.max(1,interior)).toFixed(3)
  }
  return {size,source:override.source??id,...(override.crop?{crop:override.crop}:{}),...(override.tint?{tint:override.tint}:{}),
    seamToInterior:id==='heartwood'?null:[seam(false),seam(true)],estimatedRoughness:given?.orm?null:rough,
    ...(given?{pixels:given.shape,normal:given.normal?'authored':'estimated',orm:given.orm?'authored':'estimated',
      tile:override.source.tileable?'repeat':'cut',gain:light,depth:strength}:{})}
}

// Library hits and offline materials use the same delivery encoding.
export async function writeTile(dir,id,{rgb,normal,orm,size}){
  for(const [name,pix,n,quality] of [[id,rgb,size,92],[id+'.normal',normal,size,94],[id+'.orm',orm,size/2,88]]){
    await rawImage(pix,size).resize(n,n).jpeg({quality,chromaSubsampling:'4:4:4'}).toFile(join(dir,name+'.jpg'))
  }
}

// Dilate valid RGB into empty pixels before generating mips. Never expand alpha.
export function bleed(buf,w,steps=6){
  const known=new Uint8Array(buf.length/4)
  for(let i=0;i<known.length;i++)known[i]=buf[i*4+3]>16?1:0
  for(let d=1;d<=steps;d++){
    for(let i=0;i<known.length;i++){
      if(known[i])continue
      const j=known[i-1]===d&&i%w?i-1:known[i+1]===d&&(i+1)%w?i+1:
        known[i-w]===d?i-w:known[i+w]===d?i+w:-1
      if(j>=0){
        known[i]=d+1
        for(let k=0;k<3;k++)buf[4*i+k]=buf[4*j+k]
      }
    }
  }
  return buf
}
export async function conifers(dir){
  const w=1024,gutter=12
  const pieces=[],frames={}
  for(const [i,name] of ['bough','fan'].entries()){
    const src=join(sources,name+'.png')
    const dim=w-2*gutter
    const base=await sharp(src).resize(dim,dim).ensureAlpha().raw().toBuffer()
    // Locate the exposed woody base. Centre the mesh pivot on the bottom 3 rows.
    let x=0,y=0,n=0
    for(let row=dim-1;row>=0;row--){
      if(n&&row<y-3)break
      for(let col=0;col<dim;col++){
        if(base[(row*dim+col)*4+3]>127){
          if(!n)y=row
          x+=col;n++
        }
      }
    }
    if(!n||n>dim*.4||y<dim*.8)throw Error('Check stem base for '+name)
    frames[name]=[i*.5,0,(i+1)*.5,1,(gutter+x/n+.5)/w,(gutter+y+.5)/w]
    const frame=frames[name]
    fitBranch(base,w,gutter,frame)
    for(let k=0;k<base.length;k+=4){
      if(base[k+3]<16)base[k+3]=0
      // Slight value lift for shadow detail under nested boughs.
      for(let j=0;j<3;j++)base[k+j]=byte(4+base[k+j]*1.09)
    }
    pieces.push({input:base,raw:{width:dim,height:dim,channels:4},left:i*w+gutter,top:gutter})
  }
  const atlas=await sharp({create:{width:2*w,height:w,channels:4,background:'#00000000'}}).composite(pieces).raw().toBuffer()
  await rawImage(bleed(atlas,w*2),w*2,4).png().toFile(join(dir,'fir.cutout.png'))
  return frames
}

export function readStump(){
  const bytes=readFileSync(join(sources,'windbreak.glb')),end=20+bytes.readUInt32LE(12)
  if(bytes.readUInt32LE(0)!==0x46546c67||bytes.readUInt32LE(8)!==bytes.length)throw Error('Invalid stump source')
  return {data:bytes.subarray(end+8),doc:JSON.parse(bytes.subarray(20,end))}
}
export async function stumpMaps(dir){
  const {data,doc}=readStump()
  const mat=doc.materials[0],pbr=mat.pbrMetallicRoughness
  for(const [map,input,size] of [['',pbr.baseColorTexture,1024],['.normal',mat.normalTexture,1024],['.orm',pbr.metallicRoughnessTexture,512]]){
    const img=doc.images[doc.textures[input.index].source]
    const {byteOffset=0,byteLength}=doc.bufferViews[img.bufferView]
    const raw=await sharp(data.subarray(byteOffset,byteOffset+byteLength)).resize(size,size).removeAlpha().raw().toBuffer()
    if(map==='.orm'){
      // Nonmetallic dead wood. The source texture has no declared AO.
      for(let i=0;i<raw.length;i+=3){raw[i]=255;raw[i+1]=Math.max(138,raw[i+1]);raw[i+2]=0}
    }
    await rawImage(raw,size).jpeg({quality:map==='.normal'?94:90,chromaSubsampling:'4:4:4'}).toFile(join(dir,'windbreak'+map+'.jpg'))
  }
}


// Radial fibres across a seed scale and a narrow strip of lighter bracts.
// A 128-square shared by the two tiers lets even a very close camera see
// growth lines without spending a separate set of textures on a small prop.
export async function coneTile(dir){
  const n=128,data=Buffer.alloc(n*n*3)
  for(let j=0;j<n;j++)for(let i=0;i<n;i++){
    const u=(i+.5)/n,v=(j+.5)/n,x=(u-.5)*2
    const paper=v>.7,t=paper?(.965-v)/.225:(.658-v)/.609
    const edge=clamp(t+.176*x*x)
    const warp=noise(x*4.9,v*1.1,181)-.5
    const g=x/(.66+.48*t)+.087*warp
    const stripe=noise(g*41,v*4,50)-.5
    const fibres=.72*stripe+.28*(noise(g*16,v*2.7,64)-.5)
    const blot=noise(x*3.1,v*3.8,71)-.5
    const pore=noise(117*u,134*v,71)-.5
    const scar=ramp(.914,1.,edge+.111*fibres+.09*blot)
    const split=ramp(.921,.996,noise(g*26,t*2,862))*ramp(.44,.9,t)
    const k=(.532+.417*edge+.41*fibres+.216*blot+.155*pore+.187*scar-.329*split)
    const base=u<.041?[79,57,41]:paper?[198,170,127]:[134+25*edge,93+24*edge,67+15*edge]
    for(let c=0;c<3;c++)data[(i+j*n)*3+c]=byte(base[c]*k)
  }
  await rawImage(data,n).png().toFile(join(dir,'cone.png'))
}
