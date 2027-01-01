// Derive relightable far views directly from the actual game mesh. The field
// of capture directions is a subdivided octahedron. Eight horizontal views
// have most of the useful texels, with two rings of four and two poles.
import {join} from 'node:path'
import {Vector3} from 'three'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {crownTiles} from './crown-tiles.mjs'
import {describe} from './gltf.mjs'
import {clamp} from './math.mjs'
import {rawImage,bleed} from './materials.mjs'

const scalePortal=1.026
export function directions(elevation=Math.PI/4){
  const views=[],triangles=[]
  function add(yaw,elevation){
    const c=Math.cos(yaw),s=Math.sin(yaw),k=Math.cos(elevation),u=Math.sin(elevation)
    const direction=new Vector3(s*k,u,c*k),right=new Vector3(c,0,-s)
    const up=direction.clone().cross(right)
    views.push({direction:direction.toArray(),right:right.toArray(),up:up.toArray()})
  }
  for(let i=0;i<8;i++)add(i*Math.PI/4,0)
  for(const sign of [1,-1])for(let i=0;i<4;i++)add(i*Math.PI/2,sign*elevation)
  add(0,Math.PI/2)
  add(0,-Math.PI/2)
  for(let p=0;p<2;p++)for(let i=0;i<4;i++){
    const a=2*i,b=a+1,c=(a+2)%8,d=8+p*4+i,e=8+p*4+(i+1)%4
    for(const f of [[a,b,d],[b,c,e],[d,b,e],[d,e,16+p]])triangles.push(p?f.reverse():f)
  }
  return {views,triangles}
}
const bytes=Array.from({length:256},(_,i)=>(i/255)**2.2)
const encode=c=>Math.round(255*clamp(c)**(1/2.2))
const byte=c=>Math.round(255*clamp(c))
const dot=(a,x,y,z)=>a[0]*x+a[1]*y+a[2]*z

// Interpolate the actual colour, UV, local normal and depth. Integrate only
// samples that survived the source cutout, so the sky never bleeds into trees.
function project(model,pivot,view,tile,images,dest,n,bounds){
  const [offsetX,offsetY,tw,th]=tile
  const w=n*tw,h=n*th,N=w*h
  const {right:R,up:U,direction:D}=view
  const baked=[]
  let vertical=0,horizontal=0,depth=0
  for(const part of model.parts){
    const {POSITION:p}=part.attributes
    const a=new Float32Array(p.length)
    for(let i=0;i<p.length;i+=3){
      const x=p[i]-pivot[0],y=p[i+1]-pivot[1],z=p[i+2]-pivot[2]
      const dx=a[i]=dot(R,x,y,z),dy=a[i+1]=dot(U,x,y,z),dz=a[i+2]=-dot(D,x,y,z)
      horizontal=Math.max(horizontal,Math.abs(dx))
      vertical=Math.max(vertical,Math.abs(dy))
      depth=Math.max(depth,Math.abs(dz))
    }
    baked.push({part,a})
  }
  const span=[horizontal*scalePortal*2,vertical*scalePortal*2]
  depth*=scalePortal
  const zbuffer=new Float32Array(N).fill(Infinity)
  const lit=new Float32Array(N*6)
  for(const {part,a} of baked){
    const {indices,material,attributes:{TEXCOORD_0:uv,COLOR_0:colour,NORMAL:norm}}=part
    const img=images.get(describe(material).base),texture=img?.data
    const W=img?.info?.width,H=img?.info?.height
    for(let i=0;i<a.length;i+=3){
      a[i]=w*(a[i]/span[0]+.5)
      a[i+1]=h*(.5-a[i+1]/span[1])
    }
    for(let k=0;k<indices.length;k+=3){
      const r=indices[k],s=indices[k+1],t=indices[k+2],i=r*3,j=s*3,m=t*3
      const x=a[i],y=a[i+1],z=a[i+2]
      const x1=a[j],y1=a[j+1],x2=a[m],y2=a[m+1]
      const A=x1-x,B=x2-x,C=y1-y,E=y2-y,det=A*E-B*C
      if(Math.abs(det)<.00001)continue
      const x0=Math.ceil(Math.min(x,x1,x2)-.5),xN=Math.floor(Math.max(x,x1,x2)-.5)
      const y0=Math.ceil(Math.min(y,y1,y2)-.5),yN=Math.floor(Math.max(y,y1,y2)-.5)
      for(let v=y0;v<=yN;v++)for(let u=x0;u<=xN;u++){
        const f=((u+.5-x)*E-(v+.5-y)*B)/det,g=(A*(v+.5-y)-C*(u+.5-x))/det,b=1-f-g
        if(f<0||g<0||b<0)continue
        const c=b*z+f*a[j+2]+g*a[m+2],slot=u+v*w
        if(c>=zbuffer[slot])continue
        let q=0
        if(img){
          const S=b*uv[r*2]+f*uv[s*2]+g*uv[t*2]
          const T=b*uv[r*2+1]+f*uv[s*2+1]+g*uv[t*2+1]
          q=4*(Math.floor((S-Math.floor(S))*W)+Math.floor((T-Math.floor(T))*H)*W)
          if(texture[q+3]<108)continue
        }
        zbuffer[slot]=c
        const o=slot*6
        for(let l=0;l<3;l++){
          const tint=colour?(b*colour[r*4+l]+f*colour[s*4+l]+g*colour[t*4+l])/255:1
          lit[o+l]=(img?bytes[texture[q+l]]:1)*tint
          lit[o+l+3]=b*norm[i+l]+f*norm[j+l]+g*norm[m+l]
        }
        if(dot(D,lit[o+3],lit[o+4],lit[o+5])<0){
          lit[o+3]*=-1;lit[o+4]*=-1;lit[o+5]*=-1
        }
      }
    }
  }
  let covered=0,area=0
  const {pigment,shape,width}=dest
  const sum=new Float64Array(6)
  for(let v=0;v<th;v++)for(let u=0;u<tw;u++){
    const index=((offsetY+v)*width+offsetX+u)*4
    let count=0,z=0
    sum.fill(0)
    for(let j=0;j<n;j++)for(let i=0;i<n;i++){
      const slot=(v*n+j)*w+u*n+i
      if(zbuffer[slot]===Infinity)continue
      count++
      z+=zbuffer[slot]
      for(let l=0;l<6;l++)sum[l]+=lit[slot*6+l]
    }
    if(!count)continue
    // The same woodland goes from deep shadow to sky exposure between
    // buttress and leader. Evaluate in tree space, including views from
    // above. Slightly favour the warmer outside shoots.
    const height=U[1]*(.5-(v+.5)/th)*span[1]+pivot[1]-D[1]*z/count
    const h=clamp((height-bounds[0][1])/(bounds[1][1]-bounds[0][1]))
    const rim=clamp(.24-z/(count*span[0]))
    const ambient=.415+.7*h+.22*rim
    for(let l=0;l<3;l++)pigment[index+l]=encode(sum[l]/count*ambient*(1+(h-.6)*(.11-l*.19)))
    const coverage=count/(n*n)
    // Dense, overlapping needle sprays need the holes between them.
    // Thin, oblique profiles still need subpixel support at the edge.
    pigment[index+3]=byte(dest.needles&&!D[1]?coverage**.72:Math.sqrt(coverage)*1.13)
    // Temper subpixel needle normals toward the rounded envelope. Keep a
    // small upward component even on the windward side of a far crown.
    let x=sum[3]+count*.21*D[0],y=sum[4]+count*(.36+D[1]*.098),zN=sum[5]+count*.21*D[2]
    const len=Math.max(1.e-7,Math.hypot(x,y,zN))
    shape[index]=byte(.5+.5*x/len)
    shape[index+1]=byte(.5+.5*y/len)
    shape[index+2]=byte(.5+.5*zN/len)
    shape[index+3]=byte(.5+.5*z/(count*depth))
    area+=coverage
    covered+=Number(pigment[index+3]>=128)
  }
  return {...view,extent_m:span,depth_m:[-depth,depth],tile,covered,area}
}

export const canopyId=mesh=>mesh.match(/^mesh-([a-z][a-z0-9-]*?-\d+)-/)?.[1]
export async function crownAtlas(source,path,types,{side=128,superSample=3,pivotHeight=2.2}={},draws=[]){
  assert(types.length>=1&&types.length<=12&&types.every(t=>source.registry[t]?.canopy))
  assert(Number.isFinite(pivotHeight)&&pivotHeight>=0)
  assert(Number.isInteger(side)&&side>=64&&side%16===0&&side<=256)
  assert(Number.isInteger(superSample)&&superSample>=1&&superSample<=5)
  const family=types.every(t=>t.startsWith('fir-'))?'fir':'crown'
  const needles=family==='fir'
  const {views,triangles}=directions(needles?Math.PI*.3:Math.PI*.25)
  const columns=types.length>6&&side>144?2:1,rows=Math.ceil(types.length/columns)
  const width=4.75*side*columns,height=2*side*rows
  const pigment=Buffer.alloc(width*height*4),shape=Buffer.alloc(width*height*4,128)
  const dest={pigment,shape,width,needles},tables={},maps=new Map()
  const plans=types.map(species=>{
    const {levels}=source.registry[species],master=levels[0]
    const proxy=draws.find(d=>d.bank&&d.color==='vista'&&canopyId(d.mesh)===species)
    const pixels=proxy?360*proxy.band[0]/(Math.tan(29*Math.PI/180)*proxy.band[2]):side
    // Adjacent geometry has the same spaces between sprays at the switch.
    // Solid caps retain the full folds. A terminal cutout is never a source.
    const level=needles&&proxy&&levels.length>=2?levels.at(-2):master
    // Thrum selects levels by projecting one pivot. A crown midpoint can
    // pass behind a downward looking camera while its trunk is still
    // metres ahead of the player. Keep the common reference near eye level.
    const pivot=[0,Math.min(pivotHeight,(master.bounds[0][1]+master.bounds[1][1])*.5),0]
    return {species,model:source.models[level.name],level,pivot,pixels}
  })
  const tiles=crownTiles(views,plans,width,height,side)
  for(const [index,{species,model,level,pivot}] of plans.entries()){
    for(const {material} of model.parts){
      const base=describe(material).base
      if(base&&!maps.has(base)){
        const tex=await sharp(join(source.kit,base)).ensureAlpha().raw().toBuffer({resolveWithObject:true})
        assert.equal(tex.info.channels,4)
        maps.set(base,tex)
      }
    }
    const table=views.map((v,k)=>{
      const tile=tiles[index*views.length+k]
      return project(model,pivot,v,tile,maps,dest,superSample,level.bounds)
    })
    tables[species]={family,pivot_m:pivot,atlas_extent_px:[width,height],views:table,triangles}
  }
  await rawImage(bleed(pigment,width,2),width,4).png().toFile(join(path,family+'-colour.cutout.png'))
  await rawImage(shape,width,4).png().toFile(join(path,family+'-shape.linear.png'))
  return tables
}
export function attachCrowns(scene,tables,{gain=[.359,.418,.46],shadow=false,blend=0}={}){
  const keep=[],impostors=[]
  const rgb=Array.isArray(gain)?gain:[gain,gain,gain]
  assert(rgb.length===3&&rgb.every(x=>Number.isFinite(x)&&x>=0&&x<=1))
  assert(typeof shadow==='boolean')
  assert(Number.isFinite(blend)&&blend>=0&&blend<=.5,'Choose a crownBlend fraction from 0 to 0.5')
  for(const d of scene.draws){
    const type=canopyId(d.mesh)
    const table=type&&tables[type]
    if(!table||!d.bank){keep.push(d);continue}
    const h=Math.max(...table.views.map(v=>v.extent_m[1]))
    const gainH=h/d.band[0]
    // The projected height and pivot on both sides of the transition must
    // be identical, including the view-dependent denominator.
    const [, ,near,far]=d.band
    d.band=[h,table.pivot_m[1],near*gainH,far*gainH]
    if(d.color!=='vista'){keep.push(d);continue}
    const pixels=360*h/(Math.tan(29*Math.PI/180)*d.band[2])
    const family=table.family??'fir'
    // Measure both sides after device thinning and the common pivot fit.
    // An atlas-only tree uses the upper edge as its admission limit.
    const half=.5*pixels*blend
    impostors.push({species:type,colour:family+'-colour',data:family+'-shape',table,bank:d.bank,threshold:pixels+half,
      ...(blend>0&&{transition:[pixels-half,pixels+half]}),
      tint:[...rgb,1],rough:.85,shadow})
  }
  scene.draws=keep
  scene.impostors=impostors
  return impostors
}

export function prepareCrowns(data){
  if(data.crowns){
    const {tables,...options}=data.crowns
    attachCrowns(data,tables,options)
    delete data.crowns
  }
  return data
}

// Bake an isolated view for crossed cards, far scenery or a texture array. Use the
// same cutout integration and normals as a full crown, preserving its aspect ratio.
export async function crownTile(model,folder,{side=256,view=0,superSample=2}={}){
  assert(Number.isInteger(side)&&side>=32&&side<=512&&(side&(side-1))===0,'Expected a power-of-two side from 32 to 512')
  assert(Number.isInteger(view)&&view>=0&&view<8,'Horizontal view must be in [0,7]')
  assert(Number.isInteger(superSample)&&superSample>=1&&superSample<=3,'Use 1–3 samples per axis')
  const bounds=[[Infinity,Infinity,Infinity],[-Infinity,-Infinity,-Infinity]]
  const images=new Map()
  for(const {attributes:{POSITION:p},material} of model.parts){
    for(let i=0;i<p.length;i++){
      const j=i%3
      bounds[0][j]=Math.min(p[i],bounds[0][j])
      bounds[1][j]=Math.max(p[i],bounds[1][j])
    }
    const base=describe(material).base
    if(base&&!images.has(base)){
      const tex=await sharp(join(folder,base)).ensureAlpha().raw().toBuffer({resolveWithObject:true})
      assert.equal(tex.info.channels,4)
      images.set(base,tex)
    }
  }
  assert(bounds[1][1]>bounds[0][1],'A crown must have height')
  const pivot=bounds[0].map((x,i)=>(x+bounds[1][i])*.5)
  const pigment=Buffer.alloc(side*side*4),shape=Buffer.alloc(pigment.length,128)
  const descriptor=project(model,pivot,directions().views[view],[0,0,side,side],images,
    {pigment,shape,width:side},superSample,bounds)
  assert(descriptor.area>0,'This view has no visible surface')
  return {pigment:bleed(pigment,side,3),shape,descriptor,pivot}
}
