// Deterministic multi-angle, bare-wood collar, and part-of-interest macro
// inspection renderer for procedural assets. Reads model.tags.inspect cameras
// (plus automatic multi-elevation whole views and foliage-stripped wood views)
// so reviewers inspect every seam, grain transition, petiole, and organ close up.
import {mkdirSync} from 'node:fs'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {describe} from './gltf.mjs'
import {clamp,point} from './math.mjs'
import {project,fragmentation} from './outline.mjs'
import {axes,closeup,measure,overviews,sheet} from './macro-sheet.mjs'

async function loadTextures(dir,models){
  const cache={}
  for(const model of models){
    for(const surf of model.parts()){
      const {base,mask}=describe(surf.material)
      if(!base||cache[base])continue
      const raw=await sharp(join(dir,base)).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
      cache[base]={data:raw.data,w:raw.info.width,h:raw.info.height,mask:!!mask}
    }
  }
  return cache
}

export function modelBounds(model){
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity]
  for(const s of model.parts()){
    for(let i=0;i<s.p.length;i+=3){
      for(let k=0;k<3;k++){lo[k]=Math.min(lo[k],s.p[i+k]);hi[k]=Math.max(hi[k],s.p[i+k])}
    }
  }
  const center=[(lo[0]+hi[0])*.5,(lo[1]+hi[1])*.5,(lo[2]+hi[2])*.5]
  const span=Math.max(.12,hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2])
  return {lo,hi,center,span}
}

// Perspective software rasterizer with z-buffer and cutout alpha. Colours
// in the GLB modulate linear light. Texture bytes are already sRGB.
const gain=Float32Array.from({length:2049},(_,i)=>(i/1024)**(1/2.2))
const near=.008

// A close camera can straddle a long face of a post or wall. Intersect
// the face with the near plane before projection. Carry coordinates in
// the original triangle so shading still samples the same surface.
function clipFace(a,b,c){
  const polygon=[]
  let prev=c
  for(const p of [a,b,c]){
    if((p.z>=near)!==(prev.z>=near)){
      const [l,h]=p.z<near?[p,prev]:[prev,p]
      const t=(near-l.z)/(h.z-l.z)
      const lerp=k=>l[k]+(h[k]-l[k])*t
      polygon.push({x:lerp('x'),y:lerp('y'),z:near,a:lerp('a'),b:lerp('b'),c:lerp('c')})
    }
    if(p.z>=near)polygon.push(p)
    prev=p
  }
  return polygon
}

export function renderView(model,textures,camPos,target,fovDeg,W=512,H=512,{bg=[231,235,231],onlyMaterials=null,excludeCutouts=false,stats}={}){
  const buf=Buffer.alloc(W*H*3)
  for(let y=0;y<H;y++){
    const g=y/H
    const r=Math.round(bg[0]*(1-.11*g)),gr=Math.round(bg[1]*(1-.095*g)),b=Math.round(bg[2]*(1-.08*g))
    for(let x=0;x<W;x++){const i=(y*W+x)*3;buf[i]=r;buf[i+1]=gr;buf[i+2]=b}
  }
  const zbuf=new Float32Array(W*H).fill(Infinity)
  const eye=point(...camPos)
  const {forward:fwd,right,up}=axes(camPos,target)
  const f=(H*.5)/Math.tan((fovDeg*Math.PI)/360)
  const sun=point(-.56,.84,.39).normalize()

  for(const s of model.parts()){
    const desc=s.paint??describe(s.material)
    if(excludeCutouts&&desc.mask)continue
    if(onlyMaterials&&!onlyMaterials.includes(s.material))continue
    const tex=desc.base?textures[desc.base]:null
    const tint=desc.tint??[1,1,1]
    const nV=s.count
    const px=new Float32Array(nV),py=new Float32Array(nV),pz=new Float32Array(nV)
    for(let i=0;i<nV;i++){
      const dx=s.p[3*i]-eye.x,dy=s.p[3*i+1]-eye.y,dz=s.p[3*i+2]-eye.z
      const cz=dx*fwd.x+dy*fwd.y+dz*fwd.z
      pz[i]=cz
      if(pz[i]>=near){
        px[i]=W*.5+((dx*right.x+dy*right.y+dz*right.z)/cz)*f
        py[i]=H*.5-((dx*up.x+dy*up.y+dz*up.z)/cz)*f
      }
    }
    function corner(i,a,b,c){
      const dx=s.p[3*i]-eye.x,dy=s.p[3*i+1]-eye.y,dz=s.p[3*i+2]-eye.z
      return {x:dx*right.x+dy*right.y+dz*right.z,y:dx*up.x+dy*up.y+dz*up.z,z:pz[i],i,a,b,c}
    }
    for(let t=0;t<s.i.length;t+=3){
      const ia=s.i[t],ib=s.i[t+1],ic=s.i[t+2]
      const za=pz[ia],zb=pz[ib],zc=pz[ic]
      if(za>=near&&zb>=near&&zc>=near){
        draw(ia,ib,ic,px[ia],py[ia],za,px[ib],py[ib],zb,px[ic],py[ic],zc)
      }else if(za>=near||zb>=near||zc>=near){
        const face=clipFace(corner(ia,1,0,0),corner(ib,0,1,0),corner(ic,0,0,1))
        for(const v of face){
          v.x=v.i===undefined?Math.fround(W*.5+(v.x/v.z)*f):px[v.i]
          v.y=v.i===undefined?Math.fround(H*.5-(v.y/v.z)*f):py[v.i]
        }
        for(let j=2;j<face.length;j++){
          const a=face[0],b=face[j-1],c=face[j]
          draw(ia,ib,ic,a.x,a.y,a.z,b.x,b.y,b.z,c.x,c.y,c.z,a,b,c)
        }
      }
    }
    function draw(ia,ib,ic,ax,ay,za,bx,by,zb,cx,cy,zc,A,B,C){
      const x0=Math.max(0,Math.floor(Math.min(ax,bx,cx))),x1=Math.min(W-1,Math.ceil(Math.max(ax,bx,cx)))
      const y0=Math.max(0,Math.floor(Math.min(ay,by,cy))),y1=Math.min(H-1,Math.ceil(Math.max(ay,by,cy)))
      const den=(bx-ax)*(cy-ay)-(cx-ax)*(by-ay)
      if(Math.abs(den)<1e-4||s.frontOnly&&den>0)return
      const iz0=1/za,iz1=1/zb,iz2=1/zc
      for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
        const w1=((x+.5-ax)*(cy-ay)-(y+.5-ay)*(cx-ax))/den
        const w2=((y+.5-ay)*(bx-ax)-(x+.5-ax)*(by-ay))/den
        const w0=1-w1-w2
        if(w0<0||w1<0||w2<0)continue
        const depth=1/(w0*iz0+w1*iz1+w2*iz2)
        const idx=y*W+x
        if(depth>=zbuf[idx])continue
        let b0=w0*iz0*depth,b1=w1*iz1*depth,b2=w2*iz2*depth
        if(A){
          const u=b0,v=b1,w=b2
          b0=u*A.a+v*B.a+w*C.a
          b1=u*A.b+v*B.b+w*C.b
          b2=u*A.c+v*B.c+w*C.c
        }
        if(s.shade){
          s.shade(buf,idx*3,eye,ia,ib,ic,b0,b1,b2,den>0)
          zbuf[idx]=depth
          continue
        }
        let tr=255,tg=255,tb=255
        if(tex){
          const u=b0*s.uv[2*ia]+b1*s.uv[2*ib]+b2*s.uv[2*ic]
          const v=b0*s.uv[2*ia+1]+b1*s.uv[2*ib+1]+b2*s.uv[2*ic+1]
          const a=u*tex.w-.5,b=v*tex.h-.5,tx=Math.floor(a),ty=Math.floor(b)
          const ix=((tx%tex.w)+tex.w)%tex.w,iy=((ty%tex.h)+tex.h)%tex.h
          const p=(iy*tex.w+ix)*4,q=(iy*tex.w+(ix+1)%tex.w)*4
          const r=(((iy+1)%tex.h)*tex.w+ix)*4,t=(((iy+1)%tex.h)*tex.w+(ix+1)%tex.w)*4
          const dx=a-tx,dy=b-ty,data=tex.data
          const channel=k=>(1-dy)*((1-dx)*data[p+k]+dx*data[q+k])+dy*((1-dx)*data[r+k]+dx*data[t+k])
          if(tex.mask&&channel(3)<128)continue
          tr=channel(0);tg=channel(1);tb=channel(2)
        }
        zbuf[idx]=depth
        const nx=b0*s.n[3*ia]+b1*s.n[3*ib]+b2*s.n[3*ic]
        const ny=b0*s.n[3*ia+1]+b1*s.n[3*ib+1]+b2*s.n[3*ic+1]
        const nz=b0*s.n[3*ia+2]+b1*s.n[3*ib+2]+b2*s.n[3*ic+2]
        const nl=Math.hypot(nx,ny,nz)||1
        let ndotl=(nx*sun.x+ny*sun.y+nz*sun.z)/nl
        if(tex?.mask&&ndotl<0)ndotl=-ndotl*.72
        const rim=Math.max(0,(nx*.72+ny*.46-nz*.52)/nl)
        const light=.30+.09*ny/nl+.71*Math.max(0,ndotl)+.36*rim**3
        const color=k=>s.c?(b0*s.c[4*ia+k]+b1*s.c[4*ib+k]+b2*s.c[4*ic+k])/255:tint[k]
        const lit=(k,v)=>Math.min(255,Math.round(v*gain[clamp(Math.round(color(k)*light*1024),0,2048)]))
        const p3=idx*3
        buf[p3]=lit(0,tr);buf[p3+1]=lit(1,tg);buf[p3+2]=lit(2,tb)
      }
    }
  }
  if(stats){
    const width=eye.distanceTo(point(...target))*W/f
    measure(zbuf,W,H,stats,{eye:camPos,point:target,width})
  }
  return buf
}

// Compute silhouette-island fragmentation across multi-elevation views to catch
// floating blossoms, disconnected petals, or unattached sprigs automatically.
export async function checkContinuity(model,textureDir,distance){
  const parts=model.parts().map(p=>p.buffers())
  const images=new Map()
  for(const p of parts){
    const {base,mask}=describe(p.material)
    if(!mask||!base||images.has(p.material))continue
    images.set(p.material,await sharp(join(textureDir,base)).extractChannel(3).raw().toBuffer({resolveWithObject:true}))
  }
  const {center,span}=modelBounds(model)
  const frame={center,span:span*1.12}
  const views=[[0,0],[90,0],[45,28],[135,-24]]
  function sample(pixels){
    const projections=views.map(angle=>{
      const cover=project(parts,images,frame,angle,pixels,4)
      const core=fragmentation(cover,4)
      const traced=core.islands?fragmentation(cover,4,{traceThin:true}):core
      return {angle,...core,traced}
    })
    return {pixels,projections,worstDetached:Math.max(...projections.map(f=>f.detached??0)),
      worstIslands:Math.max(...projections.map(f=>f.islands)),
      detached:Math.max(...projections.map(f=>f.traced.detached??0)),
      islands:Math.max(...projections.map(f=>f.traced.islands))}
  }
  const thumbnail=sample(96)
  if(distance==null)return thumbnail
  assert(Number.isFinite(distance)&&distance>0,'Expected a positive LOD distance')
  // How many pixels does this orthographic frame subtend at the last
  // metre of the tier? A 96 px thumbnail can lose a physical petiole.
  // Retain that observation separately for every model and elevation.
  const height=720,fov=60,focal=height/(2*Math.tan(fov*Math.PI/360))
  const pixels=clamp(Math.round(frame.span*focal/distance),96,height)
  const result=pixels===96?thumbnail:sample(pixels)
  return {projected:result,reference:{height,fov,distance,span:frame.span},thumbnail,
    worstDetached:Math.max(result.detached,thumbnail.detached),
    worstIslands:Math.max(result.islands,thumbnail.islands)}
}

// Draw three complete silhouettes and three details. A missing inspection
// camera gets a measured surface target. Preserve misses in the receipt.
export async function inspectSurfaces(model,textures,outFile,panelSize=512,options={}){
  mkdirSync(join(outFile,'..'),{recursive:true})
  assert(Number.isSafeInteger(panelSize)&&panelSize>=128&&panelSize<=1536,'Choose a panel size of 128–1536 px')
  const bounds=modelBounds(model),full=overviews(model,bounds,options.front)
  const cameras=(model.tags?.inspect??[]).slice(0,3)
  const panels=[],views=[],misses=[]
  const size=panelSize*(panelSize<=768?2:1)
  async function shoot(cam,sample){
    const stats={sample}
    const data=renderView(model,textures,cam.eye,cam.point,cam.fov,size,size,{
      stats,excludeCutouts:!!cam.bareWood,bg:cam.bareWood?[239,232,218]:undefined
    })
    if(!stats.hit||stats.pixels<Math.max(4,size*size*.00015))return false
    if(views.length<3)assert.equal(stats.edge,0,cam.name+' clips the full silhouette')
    panels.push(await sharp(data,{raw:{width:size,height:size,channels:3}})
      .resize(panelSize,panelSize).raw().toBuffer())
    views.push({...cam,hit:stats.hit,coverage:stats.pixels/(size*size),edge:stats.edge})
    return true
  }
  const samples=[[.48,.76],[.29,.43],[.69,.49]]
  for(const [i,cam] of full.entries())
    assert(await shoot(cam,samples[i]),'Empty '+cam.name+' view of '+model.name)
  for(let i=0;i<3;i++){
    const camera=cameras[i]
    if(camera){
      if(await shoot(closeup(camera)))continue
      misses.push(camera.name)
    }
    const {hit,eye}=views[i]
    const name=['Base detail','Upper surface','Rear detail'][i]
    const width=bounds.span*[.26,.19,.32][i]
    assert(await shoot(closeup({name,eye,point:hit,width})),'Empty '+name+' view of '+model.name)
  }
  const triangles=model.parts().reduce((n,s)=>n+s.i.length/3,0)
  await sheet(panels,views,outFile,panelSize,{title:model.name,subtitle:'Mesh inspection',...options,bounds,triangles})
  return {file:outFile,panels:panels.length,views,misses,inspectNames:views.slice(3).map(c=>c.name)}
}

export async function inspectModelSheet(model,textureDir,outFile,panelSize=512,options={}){
  const textures=await loadTextures(textureDir,[model])
  const report=await inspectSurfaces(model,textures,outFile,panelSize,options)
  const continuity=await checkContinuity(model,textureDir,options.distance)
  return {...report,...continuity}
}
