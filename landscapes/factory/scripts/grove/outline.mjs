// Compare exported meshes at game-sized footprints without a graphics device.
// Coverage ignores shading and sidedness. This is a way to find bad LOD
// transitions, not a substitute for inspecting a moving asset in the game.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {library} from './read.mjs'
import {verify,json} from './files.mjs'
import {normalField,inspectNormals,normalTotals} from './normal-field.mjs'
import {describe} from './gltf.mjs'
import {crossings,crossingMethod,shellContacts} from './crossings.mjs'

const angles=[[0,0],[90,0],[45,0],[135,0],[19,-27],[112,-34],[67,29],[156,48],[73,82]]
export const reviewAngles=[...angles,[0,90],[221,-76]]
const round=v=>+v.toFixed(5)
const repeat=v=>v-Math.floor(v)
function raster(data,size,part,p,texture,work,layer){
  const indices=part.indices,uv=part.attributes.TEXCOORD_0
  for(let i=0;i<indices.length;i+=3){
    const a=indices[i]*2,b=indices[i+1]*2,c=indices[i+2]*2
    const x0=p[a],y0=p[a+1],x1=p[b],y1=p[b+1],x2=p[c],y2=p[c+1]
    const dx=x1-x0,dy=y1-y0,sx=x2-x0,sy=y2-y0
    const den=dx*sy-sx*dy
    if(Math.abs(den)<1e-8)continue
    const l=Math.max(0,Math.ceil(Math.min(x0,x1,x2))),r=Math.min(size-1,Math.floor(Math.max(x0,x1,x2)))
    const t=Math.max(0,Math.ceil(Math.min(y0,y1,y2))),bot=Math.min(size-1,Math.floor(Math.max(y0,y1,y2)))
    for(let y=t;y<=bot;y++)for(let x=l;x<=r;x++){
      const index=y*size+x
      if(data[index]&&!layer&&!(work&&texture))continue
      const u=((x-x0)*sy-(y-y0)*sx)/den,v=((y-y0)*dx-(x-x0)*dy)/den
      if(u<0||v<0||u+v>1)continue
      if(texture){
        const {width:w,height:h}=texture.info
        const s=Math.floor(repeat((1-u-v)*uv[a]+u*uv[b]+v*uv[c])*w)
        const q=Math.floor(repeat((1-u-v)*uv[a+1]+u*uv[b+1]+v*uv[c+1])*h)
        if(work)work.tested++
        if(texture.data[q*w+s]<128){
          if(work)work.empty++
          continue
        }
      }
      if(layer&&(layer.dense||!((x|y)&1)))layer.hit(part,x,y,a/2,b/2,c/2,1-u-v,u,v,den<0)
      data[index]=1
    }
  }
}

export function project(parts,images,frame,angle,dim=96,aa=4,work,layer){
  const rad=Math.PI/180,size=dim*aa
  const cz=Math.cos(angle[0]*rad),sz=Math.sin(angle[0]*rad),cp=Math.cos(angle[1]*rad),sp=Math.sin(angle[1]*rad)
  const {center,span}=frame,mid=(size-1)/2,k=size/span
  const pixels=new Uint8Array(size*size)
  if(layer)layer.begin(size,[cp*sz,sp,cp*cz])
  for(const part of parts){
    const pos=part.attributes.POSITION,p=new Float32Array(pos.length/3*2)
    for(let i=0,j=0;i<pos.length;i+=3,j+=2){
      const x=pos[i]-center[0],y=pos[i+1]-center[1],z=pos[i+2]-center[2]
      p[j]=mid+k*(cz*x-sz*z)
      p[j+1]=mid-k*(cp*y-sp*(sz*x+cz*z))
    }
    raster(pixels,size,part,p,images.get(part.material),work,layer)
  }
  const cover=new Uint16Array(dim*dim)
  for(let y=0;y<size;y++)for(let x=0;x<size;x++)if(pixels[y*size+x])cover[Math.floor(y/aa)*dim+Math.floor(x/aa)]++
  return cover
}
export function compare(a,b){
  assert.equal(a.length,b.length)
  let sumA=0,sumB=0,inter=0
  for(let i=0;i<a.length;i++){
    sumA+=a[i];sumB+=b[i];inter+=Math.min(a[i],b[i])
  }
  return {iou:sumA+sumB===0?null:round(inter/(sumA+sumB-inter)),area:sumA?round(sumB/sumA):null}
}
// Flag silhouette islands large enough to look like floating foliage. Ignore
// faint edge samples. Diagonal connections count, small speckle is separate.
// A backlit arm or antler can overlap another in projection. Review the
// worst elevation as well as a moving view before changing a mesh.
export function fragmentation(cover,aa=4,{traceThin=false}={}){
  const w=Math.sqrt(cover.length),full=aa**2,threshold=Math.ceil(.25*full)
  // Keep the 25% area threshold. In a second pass only, follow visible
  // samples of a subpixel stalk between these opaque regions. Never add
  // their coverage to the area and never fill an empty pixel.
  const link=traceThin?1:threshold
  assert(Number.isInteger(w)&&w>0&&Number.isInteger(aa)&&aa>0)
  const seen=new Uint8Array(cover.length),queue=new Int32Array(cover.length)
  let area=0,large=0,other=0,clusters=0,speckle=0
  for(let i=0;i<cover.length;i++){
    if(seen[i]||cover[i]<threshold)continue
    let size=0,n=1
    seen[i]=1;queue[0]=i
    for(let k=0;k<n;k++){
      const index=queue[k],x=index%w
      if(cover[index]>=threshold)size+=cover[index]
      for(let y=index-w;y<=index+w;y+=w){
        if(y<0||y>=cover.length)continue
        for(let j=y-(x>0);j<=y+(x+1<w);j++)if(!seen[j]&&cover[j]>=link){
          seen[j]=1;queue[n++]=j
        }
      }
    }
    area+=size
    if(size<3*full)speckle+=size
    else{
      clusters++
      if(size>large){other=large;large=size}
      else other=Math.max(size,other)
    }
  }
  return {islands:Math.max(0,clusters-1),detached:area?round((area-speckle-large)/area):null,
    secondary:round(other/full),speckle:round(speckle/full),pixels:round(area/full)}
}
function describeLevel(rows,field){
  const data=rows.filter(v=>v[field]!=null)
  if(!data.length)return null
  const worst=data.reduce((a,b)=>a[field]<b[field]?a:b)
  return {mean:round(data.reduce((s,r)=>s+r[field],0)/data.length),min:worst[field],worst:worst.angle,max:Math.max(...data.map(r=>r[field]))}
}
export async function inspectProfiles(kit,ids,models=library(kit.dir,'library'),audit=false,evidence){
  const images=new Map(),assets={},connectivity={},penetration={},contacts={}
  const directions=audit?reviewAngles:angles
  const fields=audit?[normalField(),normalField()]:null
  for(const id of ids){
    const {levels}=kit.registry[id]
    const kept=evidence?.get(id)?.profiles
    if(kept){
      assert.deepEqual(kept.angles,directions)
      assert.equal(kept.connectivity[id].length,levels.length)
      assets[id]=kept.assets[id]
      connectivity[id]=kept.connectivity[id]
      if(kept.penetration[id])penetration[id]=kept.penetration[id]
      if(kept.contacts[id])contacts[id]=kept.contacts[id]
      continue
    }
    const geometry=levels.map(l=>models[l.name].parts)
    await masks(kit.dir,geometry,images)
    if(geometry[0].some(p=>p.material==='stipe')){
      const solid=geometry.filter(parts=>parts.some(p=>p.material==='stipe'))
      contacts[id]=solid.map(parts=>shellContacts(parts))
    }
    const contact=crossings(geometry[0],images)
    if(contact)penetration[id]=contact
    const {center,span}=fit(levels)
    const rows=levels.map(()=>[]),islands=levels.map(()=>[])
    for(const angle of directions){
      let hi,prev
      for(const [i,parts] of geometry.entries()){
        const mask=audit?{tested:0,empty:0}:undefined
        const field=fields?.[i%2]
        const cover=project(parts,images,{center,span},angle,96,4,mask,field)
        const island={angle,...fragmentation(cover)}
        if(field)island.normals=inspectNormals(field,i?fields[(i-1)%2]:null)
        if(mask?.tested)island.mask=mask
        islands[i].push(island)
        if(i===0)hi=cover
        else{
          const row={angle,...compare(hi,cover),previous:compare(prev,cover).iou}
          if(audit){
            let changed=0
            for(let k=0;k<cover.length;k++)changed+=Math.abs(cover[k]-prev[k])
            row.changedMetres2=changed*(span/384)**2
          }
          rows[i].push(row)
        }
        prev=cover
      }
    }
    connectivity[id]=islands.map((views,level)=>({
      level,views,worst:views.reduce((a,b)=>(b.detached??-1)>(a.detached??-1)?b:a),
      mean:describeLevel(views,'detached')?.mean??null
    }))
    assets[id]=levels.slice(1).map(({triangles},j)=>({
      level:j+1,triangles,relativeArea:describeLevel(rows[j+1],'area'),iou:describeLevel(rows[j+1],'iou'),
      transition:describeLevel(rows[j+1],'previous'),views:rows[j+1]
    }))
  }
  return {kit:kit.key,angles:directions,crossingMethod,penetration,contacts,method:'Orthographic mask coverage, repeat UV, alpha 0.5, 96 px bounds, 4x4 samples per pixel. When present, normals use a 192 x 192 depth test per view and face-relative interpolation for two-sided meshes. Islands use 25% coverage, eight neighbours and 3 px of ink.',assets,connectivity}
}

// Apply one scale and origin across all levels and both builds. A re-framed
// view of each version separately would hide size changes and floating feet.
export function fit(levels){
  const all=levels.flatMap(l=>l.bounds)
  const extent=[0,1,2].map(i=>[Math.min(...all.map(x=>x[i])),Math.max(...all.map(x=>x[i]))])
  const center=extent.map(([a,b])=>(a+b)/2),span=Math.hypot(...extent.map(([a,b])=>b-a))*1.01
  assert(Number.isFinite(span)&&span>0)
  return {center,span}
}
export async function masks(dir,geometry,images){
  for(const parts of geometry)for(const {material} of parts){
    if(images.has(material))continue
    const spec=describe(material)
    const image=spec.mask?await sharp(join(dir,spec.base)).extractChannel(3).raw().toBuffer({resolveWithObject:true}):null
    images.set(material,image)
  }
}
export function source(dir){
  const {key}=verify(dir)
  assert(/^kit-[0-9a-f]{20}$/.test(key),'Give the shared kit location from an asset build')
  return {dir,key,registry:json(join(dir,'registry.json')),models:library(dir,'library'),images:new Map()}
}
// A new tier shifts the indices of all later levels. Compare at the same
// nominal distances and expose any lost reach, even where nothing remains.
export function intervals(before,after){
  const end=[...new Set([...before,...after])].sort((a,b)=>a-b)
  return end.map((to,i)=>({from:end[i-1]??0,to,before:before.findIndex(v=>to<=v),after:after.findIndex(v=>to<=v)}))
}
export async function revisions(previous,current,selection){
  const a=source(previous),b=source(current),assets={},fields=[[],[]]
  const all=[...new Set([...Object.keys(a.registry),...Object.keys(b.registry)])].sort()
  const labels=selection?.split(',')??[]
  for(const tag of labels)assert(tag&&all.some(id=>id===tag||id.startsWith(tag+'-')),'Unknown prototype '+tag)
  const names=labels.length?all.filter(id=>labels.some(tag=>id===tag||id.startsWith(tag+'-'))):all
  for(const id of names){
    const old=a.registry[id],now=b.registry[id]
    const frame=fit([...(old?.levels??[]),...(now?.levels??[])])
    async function prepare(src,entry,cache){
      if(!entry)return []
      const models=entry.levels.map(l=>src.models[l.name].parts)
      await masks(src.dir,models,src.images)
      return models.map((parts,i)=>({
        parts,field:cache[i]??=normalField(),counts:{model:entry.levels[i].name,
          vertices:parts.reduce((s,p)=>s+p.attributes.POSITION.length/3,0),
          triangles:parts.reduce((s,p)=>s+p.indices.length/3,0),parts:parts.length}}))
    }
    const l=await prepare(a,old,fields[0]),r=await prepare(b,now,fields[1])
    const bands=intervals(old?.ranges??[],now?.ranges??[]).map(band=>{
      const was=l[band.before]?.counts??null,is=r[band.after]?.counts??null
      return !was||!is?{...band,was,is,reach:was?'lost':'added'}:{...band,was,is,views:[]}
    })
    for(const angle of reviewAngles){
      for(const [src,group] of [[a,l],[b,r]])for(const t of group)
        t.cover=project(t.parts,src.images,frame,angle,128,4,null,t.field)
      for(const {before,after,views} of bands)if(views){
        const left=l[before],right=r[after]
        views.push({angle,...compare(left.cover,right.cover),normals:inspectNormals(right.field,left.field)})
      }
    }
    assets[id]=bands.map(q=>q.views?{...q,iou:describeLevel(q.views,'iou'),
      area:describeLevel(q.views,'area'),normals:normalTotals(q.views)}:q)
  }
  return {before:a.key,after:b.key,angles:reviewAngles,method:'Nominal ranges in metres. Shared orthographic framing, source alpha at 0.5, 128 px bounds, 4x4 samples. At 256 px resolution, count visible normals facing away and changes over 30 degrees on shared coverage across editions. Review lighting, wind and transitions in play.',assets}
}


