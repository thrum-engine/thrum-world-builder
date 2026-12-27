// Static sky access, independent of sun angle and camera. The distant sky
// and direct light are still supplied by the engine. Rasterise nearby crown
// mass into metre cells, then integrate the openings above the forest floor.
// Four linear channels encode a horizontal moment, sky visibility and height.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {clamp,mix} from './math.mjs'
import {crownMasks,foliage,masked} from './aperture-mask.mjs'

const solid=new Set(['pileus','bark','cane','stipe'])
function mass(model,masks){
  const samples=[]
  for(const part of model.parts){
    const {attributes:{POSITION:p},indices,material}=part
    if(masked.has(material)){
      for(const row of foliage(part,masks[material]))samples.push(row)
      continue
    }
    if(!solid.has(material))continue
    for(let i=0;i<indices.length;i+=3){
      const a=3*indices[i],b=3*indices[i+1],c=3*indices[i+2]
      const x=p[b]-p[a],y=p[b+1]-p[a+1],z=p[b+2]-p[a+2]
      const u=p[c]-p[a],v=p[c+1]-p[a+1],w=p[c+2]-p[a+2]
      const area=Math.hypot(y*w-z*v,z*u-x*w,x*v-y*u)*.5
      const n=clamp(Math.ceil(Math.sqrt(area*2)),1,6)
      const weight=area/(n*n)
      // Stratified barycentric samples avoid holes in long sticks and leave
      // thin branches fractional. Coordinates are local until an instance uses them.
      for(let j=0;j<n;j++)for(let k=0;k<n;k++){
        let s=(j+.333)/n,t=(k+.333)/n
        if(s+t>1){s=1-s;t=1-t}
        samples.push([p[a]+s*x+t*u,p[a+1]+s*y+t*v,p[a+2]+s*z+t*w,weight])
      }
    }
  }
  return samples
}
const byte=v=>Math.round(255*clamp(v))
export function openings({models,registry,instances,terrain,masks={}},bounds,{size=128,step=1,reach=32}={}){
  const [x0,z0,x1,z1]=bounds,span=step*size
  assert(size>0&&size<=1024&&step>=.5&&reach>=1&&reach<=96)
  assert(span>=Math.max(x1-x0,z1-z0),'Increase field size or spacing')
  const left=(x0+x1-span)*.5,top=(z0+z1-span)*.5
  const pad=Math.ceil(reach/step)+1,width=size+2*pad,count=width**2
  const startX=left-pad*step,startZ=top-pad*step
  const y=new Float32Array(count),h=40,leaf=new Float32Array(count*h)
  let min=Infinity,max=-Infinity
  for(let j=0;j<width;j++)for(let i=0;i<width;i++){
    const v=y[j*width+i]=terrain(startX+(i+.5)*step,startZ+(j+.5)*step)
    min=Math.min(min,v);max=Math.max(max,v)
  }
  assert(Number.isFinite(min+max))
  const floor=Math.floor(min),extent=Math.max(1,Math.ceil(max)-floor),cache=new Map()
  let trees=0,samples=0
  for(const p of instances){
    if(p.x<startX-13||p.z<startZ-13||p.x>startX+width*step+13||p.z>startZ+width*step+13)continue
    const info=registry[p.asset]
    if(!info?.canopy&&!/^(willow|maple|salal)-/.test(p.asset))continue
    const model=info.levels[Math.min(1,info.levels.length-1)].name
    if(!cache.has(model))cache.set(model,mass(models[model],masks))
    const c=Math.cos(p.yaw),s=Math.sin(p.yaw),[sx,sy,sz]=p.scale
    const scale=(sx*sy+sy*sz+sz*sx)/(3*step*step)
    trees++
    for(const [a,b,d,w] of cache.get(model)){
      const u=(p.x+a*sx*c+d*sz*s-startX)/step-.5,v=(p.z-a*sx*s+d*sz*c-startZ)/step-.5
      const i=Math.floor(u),j=Math.floor(v)
      if(i<0||j<0||i>=width-1||j>=width-1)continue
      samples++
      for(let r=0;r<4;r++){
        const k=i+(r&1)+(j+(r>>1))*width
        const alt=p.y+b*sy-y[k],q=Math.floor(alt)
        if(q<0||q>=h-1)continue
        const fill=w*scale*(r&1?u-i:1-u+i)*(r>>1?v-j:1-v+j)
        leaf[k+q*count]+=fill*(1-alt+q)
        leaf[k+(q+1)*count]+=fill*(alt-q)
      }
    }
  }
  const rays=[]
  for(let j=0;j<4;j++){
    const up=[.21,.47,.71,.926][j],over=Math.sqrt(1-up*up)
    const n=[16,16,14,12][j],weight=[.14,.24,.31,.31][j]/n
    for(let i=0;i<n;i++){
      const turn=(i+.41*j)*Math.PI*2/n
      const x=Math.cos(turn),z=Math.sin(turn),row=[]
      for(let d=.59;d<=reach;d++){
        const offset=Math.round(d*x*over/step)+Math.round(d*z*over/step)*width
        row.push([offset,d*up])
      }
      rays.push({row,weight,x,z})
    }
  }
  const data=Buffer.alloc(size*size*4),values=[]
  let moment=0
  for(let j=0;j<size;j++)for(let i=0;i<size;i++){
    const k=pad+i+(pad+j)*width,b=4*(i+j*size),eye=y[k]+.84
    let x=0,z=0,sky=0
    for(const ray of rays){
      let optical=0
      for(const [d,dy] of ray.row){
        const q=k+d,v=eye+dy-y[q]
        if(v<0){optical=10;break}
        if(v<h-.001)optical+=leaf[q+Math.floor(v)*count]
        if(optical>9)break
      }
      const light=ray.weight*Math.exp(-.54*optical)
      x+=light*ray.x;z+=light*ray.z;sky+=light
    }
    moment+=Math.hypot(x,z)
    values.push(sky)
    data[b]=byte(.5+1.5*x);data[b+1]=byte(.5+1.5*z)
    data[b+2]=byte(sky);data[b+3]=byte((y[k]-floor)/extent)
  }
  values.sort((a,b)=>a-b)
  const percentiles=[.05,.25,.5,.75,.95].map(f=>+values[Math.floor(values.length*f)].toFixed(4))
  const encoding=[left,top,span,floor,extent]
  const stats={trees,samples,rays:rays.length,percentiles,meanDirection:+(moment/values.length).toFixed(7)}
  return {data,size,encoding,stats}
}
export function openness(field,x,z){
  const {size,data,encoding:[left,top,span]}=field
  const u=clamp(size*(x-left)/span-.5,0,size-1),v=clamp(size*(z-top)/span-.5,0,size-1)
  const i=Math.min(size-2,Math.floor(u)),j=Math.min(size-2,Math.floor(v)),start=4*(i+j*size)+2,end=start+4*size
  return mix(mix(data[start],data[start+4],u-i),mix(data[end],data[end+4],u-i),v-j)/255
}
export async function publishOpenings(source,bounds,dir){
  const distance=Math.max(bounds[2]-bounds[0],bounds[3]-bounds[1])
  const masks=await crownMasks(source.kit,source.models)
  const field=openings({...source,masks},bounds,{step:Math.max(1,Math.ceil((distance+12)/128))})
  const {size,data}=field
  await sharp(data,{raw:{width:size,height:size,channels:4}}).png().toFile(join(dir,'openings.linear.png'))
  // This world-space analysis stays outside the engine store.
  return field
}
