// The current Thrum mesh path has UV0 and one constant tint per draw.
// Keep related surfaces instanced together. Group disconnected leaflets,
// petals, stalks and blades by pigment and preserve their axial gradients.
// Only this compatibility projection replaces the vertex-colour attribute.
import {join} from 'node:path'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {clamp} from './math.mjs'
import {inspect} from './catalog.mjs'

export function islands(indices,n){
  const tree=Int32Array.from({length:n},(_,i)=>i)
  const find=v=>{
    while(tree[v]!==v){tree[v]=tree[tree[v]];v=tree[v]}
    return v
  }
  for(let i=0;i<indices.length;i+=3){
    const p=find(indices[i])
    tree[find(indices[i+1])]=p
    tree[find(indices[i+2])]=p
  }
  const sets=new Map()
  for(let i=0;i<n;i++){
    const c=find(i)
    if(!sets.has(c))sets.set(c,[])
    sets.get(c).push(i)
  }
  return [...sets.values()]
}
const gamma=x=>Math.round(255*(x<=.0031308?12.92*x:1.055*x**(1/2.4)-.055))
const linear=x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4
// Integrate source texels over a destination pixel in linear light. Share
// filtered bands across all tints of the same organ. Outward padding uses
// the last covered texel, so the neighbour cannot tint a cut edge.
const linearByte=Float32Array.from({length:256},(_,i)=>linear(i/255))
function spanTable(lo,hi,n){
  return Array.from({length:n},(_,i)=>{
    const a=lo+(hi-lo)*i/n,b=lo+(hi-lo)*(i+1)/n
    const list=[]
    for(let k=Math.floor(a);k<b;k++)list.push([k,(Math.min(k+1,b)-Math.max(k,a))/(b-a)])
    return list
  })
}
export function chart(image,rect,side){
  const [l,t,r,b]=rect,{width:w,height:h}=image.info
  const cols=spanTable(l*w,r*w,side),rows=spanTable(t*h,b*h,side)
  const data=new Float32Array(side*side*3)
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const i=3*(y*side+x)
    for(const [j,Y] of rows[y])for(const [k,X] of cols[x]){
      const weight=X*Y,offset=3*(j*w+k)
      for(let m=0;m<3;m++)data[i+m]+=weight*linearByte[image.data[offset+m]]
    }
  }
  return data
}

function area(p,i,j,k){
  const x=p[3*j]-p[3*i],y=p[3*j+1]-p[3*i+1],z=p[3*j+2]-p[3*i+2]
  const u=p[3*k]-p[3*i],v=p[3*k+1]-p[3*i+1],w=p[3*k+2]-p[3*i+2]
  return .5*Math.hypot(y*w-z*v,z*u-x*w,x*v-y*u)
}

// A fourth colour should not take a tile's worth of detail from the
// ground. Set the page size by material. Start every swatch at a valid
// padded size, then spend remaining quadrants on the most surface per
// texel. The dyadic squares pack by size in Morton order without search.
export function swatchPlan(list,size){
  const cells=list.map((c,id)=>({id,span:64,chart:!!c.rect,area:c.area}))
  let room=size**2-4096*cells.length
  assert(Number.isInteger(Math.log2(size))&&size>=64&&room>=0,'Insufficient space for protected swatches')
  while(room>=3*64**2){
    let best=null,score=-1
    for(const c of cells){
      if(!c.chart||c.span>=256||3*c.span**2>room)continue
      const value=c.area/c.span**4
      if(value>score){score=value;best=c}
    }
    if(!best)break
    room-=3*best.span**2
    best.span*=2
  }
  let code=0
  for(const c of cells.toSorted((a,b)=>b.span-a.span)){
    let x=0,y=0
    for(let step=64,index=code;step<size;step*=2,index>>=2){
      if(index&1)x+=step
      if(index&2)y+=step
    }
    const edge=c.span===256?16:c.span===128?12:8
    Object.assign(c,{x,y,edge,width:c.span-2*edge})
    code+=(c.span/64)**2
  }
  return cells
}
export function partition(name,points,attrs){
  const uv=attrs.TEXCOORD_0,c=attrs.COLOR_0
  let l=Infinity,r=-Infinity,b=-Infinity,t=Infinity
  const sum=[0,0,0]
  for(const i of points){
    const u=uv[2*i],v=uv[2*i+1]
    l=Math.min(l,u);r=Math.max(r,u);t=Math.min(t,v);b=Math.max(b,v)
    for(let k=0;k<3;k++)sum[k]+=c[i*4+k]
  }
  let rect=null
  if(name==='petal'){
    if(r<=.5&&l>0&&t>0&&b<1)rect=[0,0,.5,1]
    if(l>.5&&r<1&&t>0&&b<1)rect=[.5,0,1,1]
    if(rect&&b<.5)rect[3]=.5
    if(rect&&t>.5)rect[1]=.5
  }
  if(name==='sorrel'){
    if(r<.652)rect=[0,0,.652,1]
    else if(l>.652&&r<.94)rect=[.652,0,.94,1]
  }
  // Tube caps can have a different UV chart than their stems. Their
  // neutral source strip contributes no detail, just the original colour.
  const [x,y,a,z]=rect||[l,t,r,b]
  const local=i=>[(uv[2*i]-x)/Math.max(.0001,a-x),(uv[2*i+1]-y)/Math.max(.0001,z-y)]
  const colour=sum.map(v=>v/(255*points.length))
  const bucket=colour.map(v=>Math.round(gamma(v)/18)).join('-')
  const key=(rect?'map'+x+'/'+y:'flat')+'-'+bucket
  return {key,rect,local,colour}
}
function include(cell,rgb,v){
  cell.count++;cell.sum+=v;cell.square+=v*v
  for(let i=0;i<3;i++){cell.a[i]+=rgb[i];cell.b[i]+=rgb[i]*v}
}
export async function dye(name,list,source,dir,mesh){
  if(name==='cane')return bark(list,source,dir,mesh)
  const pigment=name+'-botanical'
  const tile=name==='petal'?'florets.png':name==='sorrel'?'oxalis.png':null
  const image=tile?await sharp(join(source.kit,tile)).removeAlpha().raw().toBuffer({resolveWithObject:true}):null
  const cells=new Map(),table=[]
  let pieces=0,vertices=0
  for(const group of list){
    const a=group.a,colors=a.COLOR_0,n=a.POSITION.length/3
    group.projection=new Float32Array(2*n)
    group.address=new Uint32Array(n)
    for(const points of islands(group.part.indices,n)){
      const {key,rect,local}=partition(name,points,a)
      let cell=cells.get(key)
      if(!cell){
        cell={rect,id:cells.size,area:0,count:0,a:[0,0,0],b:[0,0,0],sum:0,square:0}
        cells.set(key,cell)
        table.push(cell)
      }
      for(const i of points){
        const [u,v]=local(i)
        group.projection[2*i]=u;group.projection[2*i+1]=v;group.address[i]=cell.id
        include(cell,[colors[4*i]/255,colors[4*i+1]/255,colors[4*i+2]/255],v)
      }
      pieces++
    }
    const I=group.part.indices
    for(let j=0;j<I.length;j+=3)table[group.address[I[j]]].area+=area(a.POSITION,I[j],I[j+1],I[j+2])
    vertices+=n
  }
  const target=name==='petal'?1024:name==='sorrel'?512:256
  const size=Math.max(target,64*2**Math.ceil(Math.log2(Math.sqrt(cells.size))))
  assert(size<=2048,'Too many swatches for a 2048 texture')
  const layout=swatchPlan(table,size),charts=new Map(),histogram={}
  const bytes=Buffer.alloc(size*size*3)
  for(const c of table){
    const {x,y,span,width,edge}=layout[c.id]
    histogram[span]=(histogram[span]??0)+1
    const mu=c.sum/c.count,variance=c.square/c.count-mu*mu
    const slopes=c.a.map((a,i)=>variance>.001?(c.b[i]-a*mu)/(c.count*variance):0)
    const key=c.rect&&c.rect.join('/')+'/'+width
    if(key&&!charts.has(key))charts.set(key,chart(image,c.rect,width))
    const sample=charts.get(key)
    for(let j=0;j<span;j++)for(let i=0;i<span;i++){
      const v=clamp((j+.5-edge)/width),q=3*(x+i+(y+j)*size)
      const pixel=3*(clamp(i-edge,0,width-1)+width*clamp(j-edge,0,width-1))
      for(let k=0;k<3;k++){
        const tone=clamp(c.a[k]/c.count+slopes[k]*(v-mu))
        bytes[q+k]=gamma(tone*(sample?sample[pixel+k]:1))
      }
    }
  }
  await sharp(bytes,{raw:{width:size,height:size,channels:3}}).png().toFile(join(dir,pigment+'.png'))
  for(const group of list){
    const {entry,part,a,projection:uv,address}=group
    for(let i=0;i<address.length;i++){
      const {x,y,span,edge}=layout[address[i]]
      uv[2*i]=(x+edge+uv[2*i]*(span-2*edge))/size
      uv[2*i+1]=(y+edge+uv[2*i+1]*(span-2*edge))/size
    }
    group.a={...a,TEXCOORD_0:uv}
    entry.color=pigment
    entry.pigmented=true
    mesh(entry.key,dir,a.POSITION,part.indices,uv,a.NORMAL)
    await inspect(join(dir,entry.file))
  }
  return {pieces,vertices,swatches:cells.size,size,histogram}
}

// Preserve longitudinal tiling on shoots. A trunk repeats its fine bark
// many times and a petiole has more vertices per cm² than a trunk. Never
// collapse these to a single vertex average. Fit horizontal strips to the
// actual colours of individual parts, even when the game lacks COLOR_0.
async function bark(list,source,dir,mesh){
  const width=768,height=192,pad=6,items=[]
  for(const g of list){
    const {TEXCOORD_0:uv,COLOR_0:color}=g.a
    g.projection=uv.slice()
    for(const points of islands(g.part.indices,uv.length/2)){
      let lo=Infinity,hi=-Infinity
      const rgb=[0,0,0]
      for(const i of points){
        lo=Math.min(lo,uv[i*2]);hi=Math.max(hi,uv[i*2])
        for(let k=0;k<3;k++)rgb[k]+=color[i*4+k]
      }
      assert(hi>lo,'A stem needs nonzero UV width')
      items.push({g,points,lo,hi,rgb:rgb.map(x=>x/(255*points.length)),error:Infinity})
    }
  }
  // Choose separated colours first. A large stem gets more texels around
  // its circumference, regardless of how many tiny shoots share the draw.
  const groups=[]
  const distance=(a,b)=>a.reduce((s,n,j)=>s+(n-b[j])**2,0)
  let pick=items.reduce((a,b)=>a.points.length>=b.points.length?a:b)
  while(groups.length<8&&pick.error>.035**2){
    const group={rgb:pick.rgb,weight:0}
    groups.push(group)
    for(const item of items){
      const error=distance(group.rgb,item.rgb)
      if(error<item.error)Object.assign(item,{group,error})
    }
    pick=items.reduce((a,b)=>a.error>=b.error?a:b)
  }
  let worst=0
  for(const {group,points,error} of items){
    worst=Math.max(worst,Math.sqrt(error))
    group.weight=Math.max(group.weight,Math.sqrt(points.length))
  }
  const weights=groups.reduce((s,g)=>s+g.weight,0)
  const data=Buffer.alloc(width*height*3)
  let x=0,used=0
  for(const g of groups){
    used+=g.weight
    const end=used===weights?width:x+24+4*Math.floor((width-24*groups.length)*g.weight/(4*weights))
    g.x=x+pad;g.span=end-x-2*pad
    const tile=await sharp(join(source.kit,'cane.png')).removeAlpha().resize(g.span,height,{fit:'fill'}).raw().toBuffer()
    for(let y=0;y<height;y++)for(let j=x;j<end;j++){
      const u=(j-g.x+g.span)%g.span
      for(let k=0;k<3;k++)data[(width*y+j)*3+k]=gamma(g.rgb[k]*linear(tile[(g.span*y+u)*3+k]/255))
    }
    x=end
  }
  assert.equal(x,width)
  await sharp(data,{raw:{width,height,channels:3}}).png().toFile(join(dir,'cane.png'))
  for(const {g,points,group,lo,hi} of items)for(const i of points){
    const uv=g.projection
    uv[2*i]=(group.x+group.span*(uv[2*i]-lo)/(hi-lo))/width
    uv[2*i+1]+=lo*.81
  }
  for(const {entry,part,a,projection} of list){
    entry.pigmented=true
    mesh(entry.key,dir,a.POSITION,part.indices,projection,a.NORMAL)
    await inspect(join(dir,entry.file))
  }
  return {pieces:items.length,swatches:groups.length,width,height,pad,worst,
    strips:groups.map(g=>({tint:g.rgb,width:g.span}))}
}
