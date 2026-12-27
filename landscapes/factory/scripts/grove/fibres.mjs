// A saddle has two natural fibre fields. Sample the parent's cylinder
// continuously up to the shoulder and carry the shoot's twist into it.
// Each chart is open at the same two lines as the graft's UV cylinder.
import {join} from 'node:path'
import sharp from 'sharp'
import assert from 'node:assert/strict'
import {mix,clamp,noise,ramp} from './math.mjs'
import {shed} from './graft.mjs'
import {rawImage} from './materials.mjs'

const frac=x=>x-Math.floor(x)
const byte=x=>Math.round(clamp(x,0,255))
function ring(host,t){
  const q=frac(t)*host.length,i=Math.floor(q),u=q-i
  return host[i].map((x,k)=>mix(x,host[(i+1)%host.length][k],u))
}
function tissue(source){
  const {data,info:{width:w,height:h}}=source
  return (u,v,target)=>{
    const x=frac(u)*w-.5,y=frac(v)*h-.5,i=Math.floor(x),j=Math.floor(y)
    const a=3*((j+h)%h*w+(i+w)%w),b=3*((j+h)%h*w+(i+1)%w)
    const c=3*((j+1)%h*w+(i+w)%w),d=3*((j+1)%h*w+(i+1)%w)
    for(let k=0;k<3;k++)target[k]=mix(mix(data[a+k],data[b+k],x-i),mix(data[c+k],data[d+k],x-i),y-j)
  }
}
function bake(chart,texel,rect){
  const {host,u0,v0,repeat,R}=chart
  const centre=[0,1].map(k=>host.reduce((s,p)=>s+p[k],0)/host.length)
  const {left,top,w,h,margin:g,side,rgb}=rect
  const a=[0,0,0],b=[0,0,0]
  // Wrap the horizontal seam in the guard pixels too. Horizontal motion
  // is periodic, motion from trunk to branch is clamped at both edges.
  for(let col=0;col<w;col++){
    const u=frac((col+.5-g)/(w-2*g)),[s,t,du,dv]=ring(host,u)
    const az=u0+repeat*u
    for(let row=0;row<h;row++){
      const v=(row+.5-g)/(h-2*g)
      const span=1-v*.64
      const carry=.27*Math.tanh(v/.27)
      const wave=noise(s*6+v*1.7,t*4-v*.92,351)-.5
      const seam=noise(s*24,t*14+v*5,732)-.5
      const warp=v*(1-v)
      const f=ramp(.05,.81,v)
      texel(mix(s+carry*du,mix(centre[0],s,span),f)+warp*.03*wave,
        mix(t+carry*dv,mix(centre[1],t,span),f),a)
      texel(az+warp*(.18*wave+.045*seam),v0+1.32*R*(1-v),b)
      // Let individual fibres cross the transition. Preserve the exact
      // endpoint colours even on highly contrasting patches.
      const shift=warp*(1.07*wave+.43*seam+.006*(b[1]-a[1]))
      const factor=ramp(.12,.84,v+shift)
      const tone=1+.14*warp*wave
      const index=((row+top)*side+left+col)*3
      for(let k=0;k<3;k++)rgb[index+k]=byte(Math.sqrt(mix(a[k]**2,b[k]**2,factor))*tone)
    }
  }
}

function separate(model,cells){
  const s=model.part('stipe'),other=model.part('fork')
  const ids=new Map()
  for(const [chart,cell] of cells){
    const {n,k,bands,first}=chart
    const {left,top,w,h,margin,side,height}=cell
    const rows=[...bands,1]
    let j=first
    for(const v of rows){
      const size=v===1?k:n
      for(let i=0;i<=size;i++,j++){
        const u=(left+margin+(w-margin*2)*i/size)/side
        const y=(top+margin+(h-margin*2)*v)/height
        ids.set(j,other.count)
        other.uv.push(u,y)
        for(const [key,d] of Object.entries({p:3,n:3,wind:4,c:4}))other[key].push(...s[key].slice(j*d,(j+1)*d))
      }
    }
  }
  const keep=[]
  for(let i=0;i<s.i.length;i+=3){
    const [a,b,c]=s.i.slice(i,i+3)
    const d=ids.has(a)
    assert(d===ids.has(b)&&d===ids.has(c),'A collar shares a material index')
    if(d)other.i.push(ids.get(a),ids.get(b),ids.get(c))
    else keep.push(a,b,c)
  }
  s.i=keep
  delete s.charts
  shed(s)
}

export async function weave(dir,forms){
  const groups=[0,1,2].map(level=>forms.flatMap(set=>{
    const model=set[level]
    return (model.part('stipe').charts??[]).map(chart=>({model,chart}))
  }))
  const count=Math.max(...groups.map(a=>a.length))
  if(!count)return
  const source=await sharp(join(dir,'stipe.jpg')).removeAlpha().raw().toBuffer({resolveWithObject:true})
  const texel=tissue(source)
  const nx=Math.ceil(Math.sqrt(count))
  const width=nx<=4?768:nx<=8?384:nx<=16?192:nx<=32?96:48
  const side=width*nx
  const heights=groups.map((a,i)=>Math.ceil(a.length/(nx<<i))*(width/3>>i))
  const height=Math.ceil(heights.reduce((s,n)=>s+n,0)/32)*32
  assert(side<=4096&&height<=4096,'Split very large families to retain collar detail')
  const rgb=Buffer.alloc(side*height*3,98)
  let y=0
  for(const [i,group] of groups.entries()){
    const jobs=new Map(),w=width>>i,h=w/3,columns=nx<<i
    for(const [j,{chart,model}] of group.entries()){
      const cell={left:j%columns*w,top:y+Math.floor(j/columns)*h,w,h,side,height,margin:Math.max(1,Math.min(8,h>>3))}
      bake(chart,texel,{...cell,rgb})
      if(!jobs.has(model))jobs.set(model,[])
      jobs.get(model).push([chart,cell])
    }
    for(const [model,charts] of jobs)separate(model,charts)
    y+=heights[i]
  }
  const normal=Buffer.alloc(rgb.length),orm=Buffer.alloc(rgb.length)
  const read=(x,y)=>rgb[3*(clamp(x,0,side-1)+side*clamp(y,0,height-1))+1]/255
  for(let j=0;j<height;j++)for(let i=0;i<side;i++){
    const p=(j*side+i)*3
    const dx=(read(i-1,j)-read(i+1,j))*.84,dy=(read(i,j-1)-read(i,j+1))*.84
    const gain=127/Math.hypot(dx,dy,1)
    normal[p]=byte(128+gain*dx);normal[p+1]=byte(128+gain*dy);normal[p+2]=byte(128+gain)
    orm[p]=byte(232+33*read(i,j));orm[p+1]=byte(219-64*read(i,j))
  }
  for(const [name,data] of [['fork',rgb],['fork.normal',normal],['fork.orm',orm]]){
    const n=name==='fork.orm'?2:1
    await rawImage(data,side).resize(side/n,height/n).jpeg({quality:name==='fork'?97:91,chromaSubsampling:'4:4:4'}).toFile(join(dir,name+'.jpg'))
  }
  return {side,height,charts:groups.map(a=>a.length)}
}
