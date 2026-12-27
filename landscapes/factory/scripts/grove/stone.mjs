import {IcosahedronGeometry} from 'three'
import {stoneTiers} from './stone-tier.mjs'
import {Model} from './mesh.mjs'
import {point,random,TAU,polar,mix,clamp,ramp,scale,blend,noise} from './math.mjs'
import {rawImage} from './materials.mjs'
import {join} from 'node:path'
import {hash} from '../world/terrain.mjs'

// The reproducible SDK shingle fixture predates the shared atlas. Keep its
// vertices and UVs byte-identical for the engine team's ingestion tests.
function shingle(variant,level,material){
  const rnd=random('bed',variant)
  const round=variant%3!==2
  const radii=[rnd(.81,1.09),rnd(.37,.74),rnd(.57,.93)]
  const q=rnd(.3,5),k=rnd(.16,.27),cut=polar(q,.88,.475).normalize()
  const geo=new IcosahedronGeometry(1,[round?4:6,2,0][level])
  const p=geo.attributes.position,uv=geo.attributes.uv
  const tree=new Model('rock-'+variant+'-'+level)
  const m=tree.part(material)
  const cache=new Map(),normal=new Map(),dirs=[],idx=[]
  for(let i=0;i<p.count;i++){
    const d=point().fromBufferAttribute(p,i),{x,y,z}=d
    const key=d.toArray().map(a=>Math.round(a*1e5)).join(',')
    const u=uv.getX(i),v=1-uv.getY(i)
    const knot=key+'/'+Math.round(u*1e5)+'/'+Math.round(v*1e5)
    if(!cache.has(knot)){
      const s=1+.096*Math.sin(3*x+z+q)*Math.cos(3*y-x)-.057*Math.sin(4*z+2*y)+
        (round?.022:.046)*Math.sin(8*z+q)*Math.cos(9*x+2*y)
      const a=d.clone().multiplyScalar(s)
      const chip=Math.max(0,a.dot(cut)-(round?.86:.64))
      a.addScaledVector(cut,-chip*(round?.58:.93))
      a.x+=a.y*.21
      a.y+=(Math.sin(q)*a.z)*k
      if(a.y<-.42)a.y=mix(a.y,-.48,.65)
      a.multiply(point(...radii))
      // Baked contact and cool lichen near the crown, independent of wetness.
      const color=scale(blend([.77,.75,.73],[.72,.79,.51],.45*ramp(.55,1,y)*ramp(.42,.86,Math.cos(5*x+q))),.68+.26*y)
      const j=m.vertex(a,d,u*2,v,color)
      cache.set(knot,j);dirs.push(key)
      if(!normal.has(key))normal.set(key,point())
    }
    const index=cache.get(knot)
    idx.push(index)
    if(i%3===2){
      const [ia,ib,ic]=idx
      const [a,b,c]=idx.map(j=>point().fromArray(m.p,3*j))
      const n=b.sub(a).cross(c.sub(a)).normalize()
      for(const j of idx)normal.get(dirs[j]).add(n)
      m.i.push(ia,ib,ic);idx.length=0
    }
  }
  for(let i=0;i<m.count;i++){
    const n=normal.get(dirs[i]).normalize()
    n.toArray(m.n,3*i)
  }
  tree.tags={growth:'bedrock',radii,round,level,variant}
  geo.dispose()
  return tree
}

// The small cooker probe is redistributable without the generated sources.
export async function siltTexture(dir){
  const w=256,rgb=Buffer.alloc(3*w*w)
  for(let i=0;i<w*w;i++){
    const x=i%w,y=Math.floor(i/w),s=TAU*x/w,t=TAU*y/w
    const f=hash(x,y,179)
    const band=Math.sin(6*t+1.4*Math.cos(s*2)+1.2*Math.sin(s+Math.sin(3*t)))
    const v=124+8*band+42*(f-.5)+26*ramp(.93,1,band)+29*ramp(.933,1,f)
    rgb[i*3]=v*1.04;rgb[i*3+1]=v;rgb[i*3+2]=v*.94
  }
  await rawImage(rgb,w).png().toFile(join(dir,'silt.png'))
}

// Slabs shed from the valley walls. Intersect tilted bedding and joint
// planes, round their edges, then preferentially weather weaker bands.
// The atlas inherits fracture depth and bedding from the cut itself.
function jointed(variant){
  const r=random('foliation',variant)
  const [a,b,c,grade,wear]=[
    [1.18,.44,.84,.19,.23],[.96,.97,.85,-.29,.38],
    [1.13,.77,.71,.33,.279],[1.26,.68,.67,-.13,.17]
  ][variant-6]
  const skew=r(-.29,.28),offset=r(-4,4),drift=r(-.22,.19)
  const axis=point(grade,1,skew).normalize()
  const planes=[]
  for(const sign of [-1,1]){
    planes.push([axis.clone().multiplyScalar(sign),r(.65,.94)])
    for(const dir of [point(sign,r(-.15,.17),r(-.31,.31)),point(r(-.18,.36),r(-.24,.16),sign)]){
      planes.push([dir.normalize(),r(.59,.91)])
    }
  }
  for(let i=0;i<16;i++){
    const n=polar(i*2.39996+r(-.48,.48),1,r(-1.6,1.56)).normalize()
    planes.push([n,r(.73,1.18)])
  }
  // A fracture across only one end breaks the bilateral slab outline.
  // Keep the basal plane and a common radial shape across all three tiers.
  const spalls=[
    [[-.93,.56,.52,.685],[.74,.35,-.65,.746]],
    [[.67,.76,.32,.708],[-.21,.85,-.54,.747]],
    [[.77,.52,.64,.585],[-.59,.48,-.77,.711],[.27,.85,-.62,.625]],
    [[-.39,.76,.66,.726],[.92,.51,.22,.763]]
  ][variant-6]
  for(const [x,y,z,offset] of spalls)planes.push([point(x,y,z).normalize(),offset])
  function position(v,record){
    const L=1.07
    let m=1/L
    for(const [n,d] of planes){
      const f=v.dot(n)/d,edge=.096
      m=Math.max(m,f)+.25*edge*Math.max(0,1-Math.abs(m-f)/edge)**2
    }
    const p=v.clone().multiplyScalar(1/m),u=p.dot(axis)
    const [x,y,z]=p.toArray()
    const sample=(k,i)=>noise((x-.581*z)*k,(y+.284*x+.79*z)*k,variant*76+i)-.5
    const stripe=u+.042*sample(4,17)+.019*sample(11,11)
    const crack=(1-ramp(.005,.069,Math.abs(stripe-.128)))*(1-ramp(-.32,.37,x))
    const grain=.52*sample(3,8)+.22*sample(9,124)+.088*sample(19,5)
    const lamina=.078*Math.sin(stripe*31+offset)+.037*Math.sin(stripe*77+offset)
    const crown=ramp(-.08,.46,u),fracture=.64*sample(2.4,94)+.36*sample(6.7,158)
    const flake=ramp(.04,.32,fracture)*ramp(-.11,.17,u)
    const eroded=1+wear*(grain+lamina-.35*crack)+.136*fracture*crown-.081*flake
    if(record)Object.assign(record,{bed:stripe,crack,flake,band:lamina/Math.max(.001,wear)})
    p.multiplyScalar(eroded)
    p.x=a*(p.x+drift*p.y)
    p.z*=c
    p.y=b*(p.y+.09*(p.x/c)*Math.sin(variant))
    if(p.y<-.28)p.y=-.28+(p.y+.28)*.55
    return p
  }
  return {position,radii:[a,b,c],offset}
}

function cobble(variant){
  const rnd=random('bed',variant)
  const round=variant%3!==2
  const radii=[rnd(.81,1.09),rnd(.37,.74),rnd(.57,.93)]
  const q=rnd(.3,5),k=rnd(.16,.27),cut=polar(q,.88,.475).normalize()
  function position(d){
    const {x,y,z}=d
    const s=1+.096*Math.sin(3*x+z+q)*Math.cos(3*y-x)-.057*Math.sin(4*z+2*y)+
      (round?.022:.046)*Math.sin(8*z+q)*Math.cos(9*x+2*y)
    const a=d.clone().multiplyScalar(s)
    const chip=Math.max(0,a.dot(cut)-(round?.86:.64))
    a.addScaledVector(cut,-chip*(round?.58:.93))
    a.x+=a.y*.21
    a.y+=(Math.sin(q)*a.z)*k
    if(a.y<-.42)a.y=mix(a.y,-.48,.65)
    a.multiply(point(...radii))
    return a
  }
  return {position,radii,round}
}

export function stone(variant,level,material='riverstone',tile){
  if(material==='silt')return shingle(variant,level,material)
  return fracture(variant,level,tile)
}

export function stoneLayout(ids){
  if(ids.length===1)return {side:ids[0]<6?512:1024,tiles:{[ids[0]]:[0,0,1]}}
  if(ids.length<=4)return {side:ids.every(k=>k<6)?1024:2048,tiles:Object.fromEntries(ids.map((k,i)=>[k,[i%2*.5,(i>>1)*.5,.5]]))}
  const tiles={}
  for(const id of ids){
    if(id===7||id===9)tiles[id]=[id===7?0:.5,0,.5]
    else {
      const k=id<6?id:id===6?6:7
      tiles[id]=[(k%4)*.25,(2+(k>>2))*.25,.25]
    }
  }
  return {tiles,side:2048}
}

// Quarter-sine sampling distributes the octahedron more uniformly than
// projecting latitude rings. Neither pole collapses a long stripe of texels.
// All three tiers occupy the same square, including the hidden underside.
export function fracture(variant,level,tile=[0,0,1]){
  const high=specimen(variant,tile)
  return level?stoneTiers(high)[level]:high
}
function ray(x,y,z,n){
  return point(...[x,y,z].map(a=>Math.sin(a*Math.PI/(2*n)))).normalize()
}

// A second set of directions between the finest samples captures corners
// of the analytic cut. Keep that envelope stable when remeshing the render
// tiers so a distant level cannot reseed the bank or move a collider.
export function stoneSupport(variant){
  if(variant<6)return []
  const {position}=jointed(variant),points=[],n=5
  for(const a of [-1,1])for(const b of [-1,1])for(const c of [-1,1]){
    for(let i=0;i<=n;i++)for(let j=0;j<=n-i;j++){
      const p=position(ray(a*i,b*(n-i-j),c*j,n))
      points.push(p.x,p.y,p.z)
    }
  }
  return points
}
function specimen(variant,tile){
  const level=0,smooth=variant<6
  const {position,radii,round}=smooth?cobble(variant):jointed(variant)
  const n=smooth?(round?8:12):24
  const records=new Map(),faces=[]
  const vertex=(x,y,z)=>{
    const key=x+'/'+y+'/'+z
    if(!records.has(key)){
      const dir=ray(x,y,z,n)
      const layer={}
      records.set(key,{dir,p:position(dir,layer),layer,neighbours:new Set(),links:[],n:point(),corners:new Map()})
    }
    return records.get(key)
  }
  for(const ix of [-1,1])for(const iz of [-1,1])for(const above of [-1,1]){
    const get=(i,j)=>{
      const v=vertex(ix*i,above*(n-i-j),iz*j)
      const u=ix*(above===1?i:n-j),t=iz*(above===1?j:n-i)
      return {v,u,t}
    }
    const reverse=ix*iz*above>0
    const add=(a,b,c)=>{
      const x=a.v.p,y=b.v.p,z=c.v.p
      const N=y.clone().sub(x).cross(z.clone().sub(x)).normalize()
      if(reverse){const temp=c;c=b;b=temp;N.negate()}
      for(const {v} of [a,b,c]){v.n.add(N);v.links.push(N)}
      a.v.neighbours.add(b.v);b.v.neighbours.add(c.v);c.v.neighbours.add(a.v)
      faces.push({N,group:[a,b,c]})
    }
    for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
      const a=get(i,j),b=get(i+1,j),c=get(i,j+1)
      add(a,b,c)
      if(i+j<n-1)add(b,get(i+1,j+1),c)
    }
  }
  const tree=new Model('rock-'+variant+'-'+level)
  const m=tree.part('riverstone')
  for(const v of records.values()){
    const n=v.n.normalize()
    const rough=1-Math.min(...v.links.map(d=>n.dot(d)))
    v.grain=1-.31*clamp(rough*1.6)
    // The local bevels are geometry. A separate crease on a single
    // corner breaks lighting and the triplanar bake along that triangle.
    // Share one normal across incidental edges and UV chart boundaries,
    // keeping every incident face in its forward hemisphere.
    if(!smooth&&rough>.74){
      for(let i=0;i<8;i++){
        let changed=false
        for(const f of v.links){
          const d=f.dot(n)
          if(d<.26){
            n.addScaledVector(f,.29-d).normalize()
            changed=true
          }
        }
        if(!changed)break
      }
      if(v.links.some(f=>f.dot(n)<.18))n.copy(v.p).normalize()
    }
  }
  const tint=smooth?[.91,.893,.84]:[[.85,.813,.71],[.652,.705,.75],[.746,.787,.718],[.78,.687,.601]][variant-6]
  // Concavity and local wear are production data for the painter only.
  // Compute on welded adjacency before a texture seam duplicates a vertex.
  if(!smooth){
    for(const v of records.values()){
      let turn=0
      for(const q of v.neighbours){
        const edge=q.p.clone().sub(v.p).normalize()
        turn+=edge.dot(q.n)-edge.dot(v.n)
      }
      v.layer.turn=turn/v.neighbours.size
    }
    m.bedding=[]
  }
  const [left,top,size]=tile
  const pad=.021
  for(const {N,group} of faces)for(const {v,u,t} of group){
    const key=u+'/'+t
    const {p,n:smoothed,corners}=v,hard=smooth&&N.dot(smoothed)<.706
    if(!corners.has(key)||hard){
      const normal=hard?N.clone().lerp(smoothed,.36).normalize():smoothed
      const stain=.713+.257*ramp(-.26,.27,p.y)
      const light=v.grain*stain*(.87+.22*ramp(.04,.77,normal.y))
      const uv=k=>size*(.5+(.5-pad)*k/n)
      const j=m.vertex(p,normal,left+uv(u),top+uv(t),scale(tint,light))
      if(m.bedding)m.bedding.push(v.layer)
      m.i.push(j)
      if(!hard)corners.set(key,j)
    }else m.i.push(corners.get(key))
  }
  const near=position(point(.75,.48,.38).normalize())
  tree.tags={growth:smooth?'water worn cobble':'eroded jointed rock',level,variant,radii,round,closed:true,shells:1,tile,inspect:[
    {name:'crest',point:position(point(0,1,0)).toArray(),width:.61,yaw:-36,pitch:78,requires:['riverstone']},
    {name:'fracture',point:near.toArray(),width:.56,yaw:57,pitch:26,requires:['riverstone']},
    {name:'bed',point:position(point(.14,-1,.27).normalize()).toArray(),width:.69,yaw:41,pitch:-64,requires:['riverstone']}]}
  return tree
}

