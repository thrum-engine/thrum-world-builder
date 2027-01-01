// A game supplies one or more boards along X, and one square timber
// along Y. Cut the boards on the shared mitres, then turn the same
// timber on its side for the two stringers. All hosts get one GLB.
import assert from 'node:assert/strict'
import {requireValue} from './problems.mjs'
import {Document} from './gltf.mjs'
import {basis} from './basis.mjs'
import {asModel} from './read.mjs'
import {decodeProp,propMaterial} from './prop.mjs'
import {attachPoints} from './prop-light.mjs'
import {measure} from './support.mjs'
import {deckPoint} from '../world/deck.mjs'
import {mix} from './math.mjs'

// Batch by paint, including the texture identities and colour space.
// Keep vertices relative to the first station for accurate joins.
function batch(id,[ox,oz]){
  const images=new Map(),parts=new Map(),lights=[]
  function add(model,run,transform){
    const {u,v}=run
    for(const light of model.lights??[]){
      const [x,y,z]=transform(...light.position,0,1,0)
      lights.push({...light,position:[x-ox,y,z-oz]})
    }
    for(const [name,map] of model.maps)images.set(name+'.png',map.data)
    for(const {slot,indices,attributes} of model.geometry){
      const paint=model.paints.get(slot),sides=model.sided.has(slot),material=JSON.stringify([paint,sides])
      if(!parts.has(material))parts.set(material,{p:[],n:[],uv:[],i:[],paint,sides})
      const b=parts.get(material),base=b.p.length/3
      const {POSITION:p,NORMAL:n,TEXCOORD_0:uv}=attributes
      for(let j=0;j<p.length;j+=3){
        const [x,y,z,a,h,c]=transform(p[j],p[j+1],p[j+2],n[j],n[j+1],n[j+2])
        b.p.push(x-ox,y,z-oz)
        const d=Math.hypot(a,h,c)
        assert(d>0,id+' has a zero surface normal')
        b.n.push((a*u-c*v)/d,h/d,(a*v+c*u)/d)
      }
      for(const q of uv)b.uv.push(q)
      for(const q of indices)b.i.push(q+base)
    }
  }
  async function finish(){
    const doc=new Document({wind:false,processPart:p=>{
      if(doc.g.materials[doc.materials.get(p.material)].normalTexture)
        p.attributes.TANGENT=new Float32Array(p.attributes.POSITION.length/3*4)
      return basis(p)
    }})
    const mesh=[]
    for(const [material,{p,n,uv,i,paint,sides}] of parts){
      const surface=propMaterial(doc,paint,key=>doc.texture(key+'.png'),{sides})
      doc.materials.set(material,doc.g.materials.push(surface)-1)
      mesh.push({material,indices:Uint32Array.from(i),attributes:{
        POSITION:Float32Array.from(p),NORMAL:Float32Array.from(n),TEXCOORD_0:Float32Array.from(uv)}})
    }
    doc.add(asModel({name:id,parts:mesh}))
    doc.place(id)
    attachPoints(doc,lights)
    return decodeProp(doc.binary(name=>images.get(name)))
  }
  return {add,finish}
}

// Vertical ray through an authored board. A prop with a tall nail,
// a missing centre or an upside-down top cannot carry an invisible floor.
function elevations(model,rays){
  // Bin the queries. Each triangle intersects only a few samples.
  const cells=new Map()
  for(const ray of rays){
    const key=Math.floor(ray.x)+'/'+Math.floor(ray.z)
    if(!cells.has(key))cells.set(key,[])
    cells.get(key).push(ray)
    ray.y=-Infinity
  }
  for(const {indices,attributes:{POSITION:p}} of model.geometry)for(let i=0;i<indices.length;i+=3){
    const a=indices[i]*3,b=indices[i+1]*3,c=indices[i+2]*3
    const ux=p[b]-p[a],uz=p[b+2]-p[a+2],vx=p[c]-p[a],vz=p[c+2]-p[a+2]
    const det=ux*vz-uz*vx
    if(det>=-1e-12)continue
    const l=Math.floor(Math.min(p[a],p[b],p[c])),r=Math.floor(Math.max(p[a],p[b],p[c]))
    const t=Math.floor(Math.min(p[a+2],p[b+2],p[c+2])),d=Math.floor(Math.max(p[a+2],p[b+2],p[c+2]))
    const visit=ray=>{
      const px=ray.x-p[a],pz=ray.z-p[a+2]
      const u=(px*vz-pz*vx)/det,v=(pz*ux-px*uz)/det
      if(u< -1e-6||v< -1e-6||u+v>1.000001)return
      ray.y=Math.max(ray.y,p[a+1]*(1-u-v)+p[b+1]*u+p[c+1]*v)
    }
    if((r-l+1)*(d-t+1)>rays.length)rays.forEach(visit)
    else for(let j=t;j<=d;j++)for(let k=l;k<=r;k++)cells.get(k+'/'+j)?.forEach(visit)
  }
  return rays
}

function plank(f,model){
  const {size:[w,h,d],centre:[cx,,cz]}=measure(model)
  // A wide landing may use a longer cut of the same stock. Keep the
  // authored vertical gauge independent of that cut when requested.
  const k=f.width/d,vertical=f.thickness===undefined?k:f.thickness/h
  assert(w>0&&h>0&&d>0,f.id+' requires a solid board along X with width along Z')
  const rays=[]
  for(const x of [-.38,0,.38])for(const z of [-.42,0,.42])rays.push({x:cx+x*w,z:cz+z*d})
  for(const {y} of elevations(model,rays))
    assert(Math.abs(y-h)*vertical<=.001,f.id+' needs a flat board top within 1 mm')
  return {model,w,h,k,vertical,cx,cz}
}

// Timber is upright in the source. Align its Y axis with the line from
// one joint to the next, keeping the cross section at the authored scale.
function brace(add,timber,shape,k,[x,y,z],[a,b,c]){
  const {size:[,h],centre:[cx,,cz]}=shape
  const d=Math.hypot(a-x,c-z),span=Math.hypot(d,b-y)
  const u=(a-x)/d,v=(c-z)/d,sin=(b-y)/span,cos=d/span
  add(timber,{u,v},(i,j,m,nx,ny,nz)=>{
    const t=j/h,along=(i-cx)*k,side=(m-cz)*k
    return [mix(x,a,t)+u*along*sin-v*side,mix(y,b,t)-along*cos,mix(z,c,t)+v*along*sin+u*side,
      nx/k*sin+ny*h/span*cos,-nx/k*cos+ny*h/span*sin,nz/k]
  })
}

function handrails(f,add,{post,rail}){
  const {guards:{posts,bodies},guard:{scale=1,radius,rail:{heights,scale:k=1}}}=f
  const upright=measure(post),section=measure(rail)
  const [length,h,d]=section.size,[cx,cy,cz]=section.centre
  assert(upright.radius*scale<=radius&&upright.baseX>0&&upright.baseZ>0,
    f.id+' needs upright guard posts within the declared radius')
  assert(length>0&&h>0&&d>0,f.id+' needs solid rails along X')
  for(const p of posts)add(post,p,(x,y,z,a,b,c)=>
    [p.x+(p.u*x-p.v*z)*scale,p.level-.01+y*scale,p.z+(p.v*x+p.u*z)*scale,a,b,c])
  for(const {start,end,step,id} of bodies){
    const a=posts[start],b=posts[end]
    const dx=b.x-a.x,dz=b.z-a.z,dy=b.level-a.level
    const run=Math.hypot(dx,dz),span=Math.hypot(run,dy)
    const u=dx/run,v=dz/run,sin=dy/span,cos=run/span
    const depth=h*k/(2*cos)
    assert(Math.hypot(h*k*.5*sin,d*k*.5)<=radius,id+' extends beyond the guard radius')
    for(const [i,level] of heights.entries()){
      assert(level-depth>step&&level+depth<=upright.size[1]*scale-.01,
        id+' must clear the steps and finish below the post cap')
      assert(!i||level-heights[i-1]>=2*depth,id+' overlaps the rail below it')
      add(rail,{u,v},(x,y,z,nx,ny,nz)=>{
        const t=.5+(x-cx)/length,r=(y-cy)*k,s=(z-cz)*k
        return [mix(a.x,b.x,t)-u*r*sin-v*s,mix(a.level,b.level,t)+level+r*cos,mix(a.z,b.z,t)-v*r*sin+u*s,
          nx*length/span*cos-ny/k*sin,nx*length/span*sin+ny/k*cos,nz/k]
      })
    }
  }
}

// Under the skew cut the longitudinal scale varies across a board.
// Applying the inverse transpose of that local derivative keeps bevels
// and the normal map continuous at an oblique joint.
export async function makeWalkway(f,boards,timber,maxBytes=Infinity,guards){
  const {id,width,runs,support:{scale=1,inset,spacing}}=f
  const {add,finish}=batch(id,f.points[0])
  const stock=boards.map(b=>plank(f,b))
  const thick=stock[0].h*stock[0].vertical
  assert(thick>=.025&&stock.every(p=>Math.abs(p.h*p.vertical-thick)<.001),
    id+' needs boards of equal thickness at least 25 mm after fitting the width')
  const shape=measure(timber)
  const {size:[w,h,d],centre:[cx,,cz],baseX,baseZ,radius}=shape
  const depth=w*scale,offset=width/2-inset
  assert(h>0&&baseX>0&&baseZ>0&&Math.hypot(baseX,baseZ)*scale<=Math.min(offset,inset)&&
    radius*scale<=Math.min(inset,offset)&&d>0,id+' needs a flat upright timber within the inset of each edge')
  const beam=(r,t)=>r.level-thick+.008+Math.min(0,-r.rise)+t*r.rise*r.count
  const bayCount=r=>Math.ceil((r.length+Math.abs(r.leave-r.enter)*offset)/spacing)
  const baysTotal=runs.reduce((n,r)=>n+bayCount(r),0)
  const braces=f.support.braces?4*baysTotal:0
  const ties=f.support.braces?baysTotal+1:0
  let bytes=timber.meshBytes*(2*(1+runs.length+baysTotal)+braces+ties)
  if(guards)bytes+=f.guards.posts.length*guards.post.meshBytes+
    f.guards.bodies.length*f.guard.rail.heights.length*guards.rail.meshBytes
  for(let i=0;i<f.boards;i++)bytes+=boards[i%boards.length].meshBytes
  requireValue(bytes<=maxBytes,id+' alone requires '+bytes+' mesh bytes before tangent splits. Simplify the timber meshes.',
    'BUDGET_MESH','features/'+id,bytes,maxBytes,'Reduce the timber mesh cost before fitting repeated pieces.',{unit:'bytes'})
  const piles=[]
  let board=0
  for(const [index,r] of runs.entries()){
    const {u,v,level,count,rise,enter,leave,length}=r
    const gap=rise?0:f.boardGap??0
    for(let i=0;i<count;i++){
      const {model,w,h,k,vertical,cx,cz}=stock[board++%stock.length]
      const start=i?gap/2:0,trim=start+(i+1<count?gap/2:0)
      add(model,r,(x,y,z,a,b,c)=>{
        const t=(i+.5+(x-cx)/w)/count,s=(z-cz)*k
        const [px,pz]=deckPoint(r,t,s)
        // Cut a constant distance along the run on both sides of the
        // skew board. Only the longitudinal derivative changes.
        const shift=start-(.5+(x-cx)/w)*trim
        const nx=a*w*count/(length+s*(leave-enter)-count*trim)
        return [trim?px+u*shift:px,level+rise*i+(y-h)*vertical,trim?pz+v*shift:pz,nx,b/vertical,c/k-mix(enter,leave,t)*nx]
      })
    }
    // Turn the pile on its side. On stairs it meets the underside of
    // each horizontal tread at its uphill end.
    for(const side of [-offset,offset])add(timber,r,(x,y,z,a,b,c)=>{
      const t=y/h,s=side+(z-cz)*scale
      const [px,pz]=deckPoint(r,t,s)
      const ny=-a/scale,nx=(b*h-ny*rise*count)/(length+s*(leave-enter))
      return [px,beam(r,t)-depth/2-(x-cx)*scale,pz,nx,ny,c/scale-mix(enter,leave,t)*nx]
    })
    const bays=bayCount(r)
    for(let j=0;j<=bays;j++){
      const t=j/bays
      // Knee braces connect to the pile on each side of a joint, even
      // when the next run owns the pair of piles at a bend.
      if(f.support.braces)for(const side of [-offset,offset]){
        const [x,z]=deckPoint(r,t,side)
        const span=(length+(leave-enter)*side)/bays
        const reach=Math.min(.68,span*.36)
        const drop=Math.min(h*scale*.72,reach+.12)
        for(const sign of [-1,1]){
          if(j+sign<0||j+sign>bays)continue
          const next=t+sign*reach/(span*bays)
          const [a,c]=deckPoint(r,next,side)
          brace(add,timber,shape,scale*.76,[x,beam(r,t)-depth-drop,z],[a,beam(r,next)-depth+.012,c])
        }
      }
      // The next run owns the pair at a turn, under both stringers.
      if(j===bays&&index+1<runs.length)continue
      const top=Math.max(beam(r,t),!j&&index?beam(runs[index-1],1):-Infinity)-depth+.012
      const base=top-h*scale
      if(f.support.braces){
        const ends=[-1,1].map(sign=>{
          const [x,z]=deckPoint(r,t,sign*(offset+depth*.7))
          return [x,top-depth/2,z]
        })
        brace(add,timber,shape,scale,...ends)
      }
      for(const side of [-offset,offset]){
        const [x,z]=deckPoint(r,t,side)
        const foot={x,z,u,v,half:baseX*scale,width:baseZ*scale}
        piles.push({foot,base,top})
        add(timber,r,(a,b,c,nx,ny,nz)=>[x+(u*a-v*c)*scale,base+b*scale,z+(v*a+u*c)*scale,nx,ny,nz])
      }
    }
  }
  if(guards)handrails(f,add,guards)
  const model=await finish()
  const [ox,oz]=f.points[0],[x,y,z]=model.pivot
  const at=[ox+x,y,oz+z]
  // Independently raycast the assembled triangles. This includes the
  // changes of local frame at bends and the final float32 conversion.
  const rays=[],lane=f.guard?width-2*(f.guard.inset+f.guard.radius):width
  for(const [run,r] of runs.entries())for(let i=0;i<r.count;i++)for(const side of [-.4,0,.4]){
    const [a,b]=deckPoint(r,(i+.5)/r.count,side*lane)
    rays.push({x:a-at[0],z:b-at[2],top:r.level+i*r.rise})
    if(f.boardGap&&!r.rise&&i){
      const [x,z]=deckPoint(r,i/r.count,side*lane)
      for(const q of [-.3,0,.3]){
        const d=q*f.boardGap
        rays.push({x:x-at[0]+r.u*d,z:z-at[2]+r.v*d,top:r.level,run,joint:i})
      }
    }
  }
  let maxError=0
  for(const q of elevations(model,rays)){
    const y=q.y+at[1]
    if(q.joint)requireValue(y<q.top-thick/2,id+' has a blocked drainage gap at joint '+q.joint,
      'WALKWAY_JOINT','features/'+id+'/boardGap',q.top-y,thick/2,
      'Inspect the board edges and the timbers below this joint.',{run:q.run,joint:q.joint,unit:'m'})
    else maxError=Math.max(maxError,Math.abs(y-q.top))
  }
  assert(maxError<=.001,id+' assembled board height differs by '+maxError+' m')
  return {model,piles,at,maxError,thickness:thick,braces,ties}
}
