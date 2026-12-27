// Test the *delivered* wood against the player's contact surface. Each
// intersection of a root face and a floor face has affine separation. Its
// maximum outside one circular exclusion is at a vertex or edge/circle cut.
// This catches both high interpolation across a hollow and the first step
// out of a trunk. Ignoring further obstacles gives a conservative upper bound.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {readFileSync} from 'node:fs'
import {fileHash,json,sha} from '../files.mjs'
const lerp=(a,b,t)=>[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t,a[2]+(b[2]-a[2])*t]
function clip(poly,distance){
  if(!poly.length)return poly
  const out=[]
  let a=poly.at(-1),u=distance(a)
  for(const b of poly){
    const v=distance(b)
    if((u>=0)!==(v>=0))out.push(lerp(a,b,u/(u-v)))
    if(v>=0)out.push(b)
    a=b;u=v
  }
  return out
}
export function auditor(nav,floor){
  const {step,size:[nx,nz],origin:[x0,z0],bounds:[l,t,r,b],player}=nav
  assert.equal(floor.length,nx*nz)
  // Wide cells avoid scanning the whole solid list for each face.
  const cells=new Map(),cell=2
  for(const [x,z,u,v,radius] of nav.solids){
    if(x!==u||z!==v)continue
    const radiusM=radius+player.radius
    for(let i=Math.floor((x-radiusM)/cell);i<=Math.floor((x+radiusM)/cell);i++)
      for(let j=Math.floor((z-radiusM)/cell);j<=Math.floor((z+radiusM)/cell);j++){
        const key=i+','+j
        if(!cells.has(key))cells.set(key,[])
        cells.get(key).push([x,z,radiusM])
      }
  }
  const tally={triangles:0,inside:0,intersections:0,tested:0,maxM:0,limitM:player.stepHeight,exceeded:0}
  const scan=(vertices,indices,name='surface',offender)=>{
    let bad=false
    function test(poly,h,x,z,dx,dz,disc,face){
      if(!poly.length)return
      tally.intersections++
      const sample=p=>{
        const gap=p[1]-(h+(p[0]-x)*dx+(p[2]-z)*dz)
        tally.tested++
        if(gap>tally.limitM+1e-6)bad=true
        if(gap>tally.maxM){
          tally.maxM=gap
          tally.at={name,face,point:p}
        }
      }
      if(!disc){for(const p of poly)sample(p);return}
      const [cx,cz,R]=disc
      let a=poly.at(-1)
      for(const q of poly){
        const X=a[0]-cx,Z=a[2]-cz,u=q[0]-a[0],v=q[2]-a[2]
        const A=u*u+v*v,B=X*u+Z*v,C=X*X+Z*Z-R*R
        if(C>=0)sample(a)
        const d=B*B-A*C
        if(d>=0&&A>1e-21){
          for(const k of [(-B-Math.sqrt(d))/A,(-B+Math.sqrt(d))/A])if(k>0&&k<1)sample(lerp(a,q,k))
        }
        a=q
      }
    }
    const at=i=>[vertices[3*i],vertices[3*i+1],vertices[3*i+2]]
    for(let f=0;f<indices.length;f+=3){
      tally.triangles++
      const p=at(indices[f]),q=at(indices[f+1]),s=at(indices[f+2])
      const X=Math.min(p[0],q[0],s[0]),U=Math.max(p[0],q[0],s[0])
      const Z=Math.min(p[2],q[2],s[2]),V=Math.max(p[2],q[2],s[2])
      if(X>r||U<l||Z>b||V<t)continue
      tally.inside++
      const cx=(X+U)*.5,cz=(Z+V)*.5
      let disc=null,best=-Infinity
      for(const o of cells.get(Math.floor(cx/cell)+','+Math.floor(cz/cell))??[]){
        const d=o[2]**2-(cx-o[0])**2-(cz-o[1])**2
        if(d>best){disc=o;best=d}
      }
      let shape=[p,q,s]
      if(disc&&best>0&&shape.every(v=>(v[0]-disc[0])**2+(v[2]-disc[1])**2<disc[2]**2))continue
      if(X<l)shape=clip(shape,v=>v[0]-l)
      if(U>r)shape=clip(shape,v=>r-v[0])
      if(Z<t)shape=clip(shape,v=>v[2]-t)
      if(V>b)shape=clip(shape,v=>b-v[2])
      bad=false
      for(let i=Math.max(0,Math.floor((X-x0)/step));i<=Math.min(nx-2,Math.floor((U-x0)/step));i++)
        for(let j=Math.max(0,Math.floor((Z-z0)/step));j<=Math.min(nz-2,Math.floor((V-z0)/step));j++){
          const x=x0+i*step,z=z0+j*step,k=i+j*nx
          let w=shape
          if(X<x)w=clip(w,v=>v[0]-x)
          if(U>x+step)w=clip(w,v=>x+step-v[0])
          if(Z<z)w=clip(w,v=>v[2]-z)
          if(V>z+step)w=clip(w,v=>z+step-v[2])
          if(!w.length)continue
          const a=floor[k],e=floor[k+1],g=floor[k+nx],c=floor[k+nx+1]
          test(clip(w,v=>v[0]-x-(v[2]-z)),a,x,z,(e-a)/step,(c-e)/step,disc,f/3)
          test(clip(w,v=>v[2]-z-(v[0]-x)),a,x,z,(c-g)/step,(g-a)/step,disc,f/3)
        }
      if(bad){
        tally.exceeded++
        offender?.(indices[f])
      }
    }
  }
  return {scan,tally}
}
export function arrays(file,uv=false,normals=false){
  // Grove writes untransformed metre-space GLBs for each material.
  const src=readFileSync(file),end=20+src.readUInt32LE(12)
  const doc=JSON.parse(src.subarray(20,end)),p=doc.meshes[0].primitives[0]
  assert.equal(doc.meshes.length,1)
  assert.equal(doc.meshes[0].primitives.length,1)
  function read(i,n){
    const a=doc.accessors[i],v=doc.bufferViews[a.bufferView]
    const Type=({5126:Float32Array,5123:Uint16Array,5125:Uint32Array})[a.componentType]
    assert(!v.byteStride&&!a.sparse)
    return new Type(src.buffer,src.byteOffset+end+8+(v.byteOffset??0)+(a.byteOffset??0),a.count*n)
  }
  return [read(p.attributes.POSITION,3),read(p.indices,1),...(uv?[read(p.attributes.TEXCOORD_0,2)]:[]),...(normals?[read(p.attributes.NORMAL,3)]:[])]
}
// Count exposed edges which pass under an intervening ridge. Endpoints
// within 6 mm of the dirt can legitimately be entering it. Measure the
// interior at every floor edge, independently of the growth approximation.
// Conversely a line connecting buried vertices can lift through the soil
// and show a strip of disconnected wood beyond the tip.
export function ridgeLoss(nav,floor,offender){
  const {step,size:[nx,nz],origin:[x0,z0],bounds:[l,t,r,b]}=nav
  const report={edges:0,under:0,deepest:0,buried:0,over:0,highest:0}
  const gap=(x,y,z)=>{
    const i=Math.min(nx-2,Math.floor(x)),j=Math.min(nz-2,Math.floor(z))
    const u=x-i,v=z-j,k=j*nx+i
    return y-floor[k]*(1-Math.max(u,v))-floor[k+nx+1]*Math.min(u,v)-floor[k+(u>v?1:nx)]*Math.abs(u-v)
  }
  function check(v,f,name){
    const count=v.length/3,visible=new Int8Array(count),seen=new Set()
    for(let i=0;i<count;i++){
      const x=v[3*i],z=v[3*i+2]
      if(x>=l&&x<=r&&z>=t&&z<=b){
        const h=gap((x-x0)/step,v[3*i+1],(z-z0)/step)
        visible[i]=h>.006?1:h<-.001?-1:0
      }
    }
    for(let i=0;i<f.length;i+=3)for(let j=0;j<3;j++){
      const a=f[i+j],c=f[i+(j+1)%3]
      if(!visible[a]||visible[c]!==visible[a])continue
      const k=Math.min(a,c)*count+Math.max(a,c)
      if(seen.has(k))continue
      seen.add(k)
      const top=visible[a]>0
      if(top)report.edges++
      else report.buried++
      const x=(v[3*a]-x0)/step,z=(v[3*a+2]-z0)/step,y=v[3*a+1]
      const X=(v[3*c]-x0)/step,Z=(v[3*c+2]-z0)/step,Y=v[3*c+1]
      let deep=0
      function spans(e,h){
        for(let q=Math.floor(Math.min(e,h))+1;q<Math.max(e,h);q++){
          const u=(q-e)/(h-e),p=x+(X-x)*u,s=z+(Z-z)*u,w=y+(Y-y)*u
          const d=-visible[a]*gap(p,w,s)
          if(d>deep){
            deep=d
            const key=top?'deepest':'highest'
            if(d>report[key]){
              report[key]=d
              report[top?'at':'through']={name,edge:[a,c],point:[x0+step*p,w,z0+step*s]}
            }
          }
        }
      }
      spans(x,X);spans(z,Z);spans(x-z,X-Z)
      if(deep>.002){
        offender?.(a,c)
        if(top)report.under++
        else report.over++
      }
    }
  }
  return {check,report}
}
// Count the primary draws against the original triangle budget. An
// alternative substitutes for a primary and can open a different gap.
export function joinMeshes(draws,prefix){
  const main=new Set(),other=new Set()
  for(const {mesh,alternatives} of draws){
    if(!mesh.startsWith(prefix))continue
    for(const name of [mesh,...(alternatives?.levels??[]).map(([m])=>m)]){
      assert(name.startsWith(prefix)&&/^[a-z0-9-]+$/.test(name),'Expected a local joint mesh')
      const set=name===mesh?main:other
      set.add(name+'.glb')
    }
  }
  for(const name of main)assert(!other.has(name),'Ambiguous joint level')
  return [[...main].sort(),[...other].sort()]
}

export function examine(dir,kind='roots'){
  assert(['roots','scarp','holdfast'].includes(kind),'Choose roots, scarp or holdfast')
  const prefix={scarp:'scarp-',roots:'joint-',holdfast:'holdfast-'}[kind]
  const nav=json(join(dir,'walk.json')),file=join(dir,'floor.f32')
  assert.equal(fileHash(file),nav.sha256)
  const bytes=readFileSync(file)
  const floor=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4)
  const src=join(dir,'source'),report=json(join(dir,'projection.json'))
  const [main,alternates]=joinMeshes(json(join(dir,'probe.json')).draws,prefix)
  const inputs=[]
  function inspect(names){
    const {scan,tally}=auditor(nav,floor)
    const crests=kind==='roots'?ridgeLoss(nav,floor):null
    for(const name of names){
      const path=join(src,name)
      inputs.push([name,fileHash(path)])
      const mesh=arrays(path)
      scan(...mesh,name)
      crests?.check(...mesh,name)
    }
    return {...tally,...(crests&&{crests:crests.report})}
  }
  const tally=inspect(main)
  assert(tally.triangles>0)
  const counts={roots:report.stats.rootTriangles,scarp:report.stats.escarpment?.triangles,holdfast:report.stats.holdfast?.triangles}
  // Permanent terrain occlusion removes buried cliff faces after seating.
  const buried=kind==='scarp'?(report.stats.staticDetail?.burial?.triangles??0):0
  assert.equal(tally.triangles+buried,counts[kind])
  return {...tally,...(alternates.length?{alternates:inspect(alternates)}:{}),meshDigest:sha(JSON.stringify(inputs)),floorDigest:nav.sha256}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const result=examine(resolve(process.argv[2]),process.argv[3])
  console.log(JSON.stringify(result))
  if(result.exceeded||result.alternates?.exceeded)process.exitCode=1
}
