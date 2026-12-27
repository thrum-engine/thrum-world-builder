// Extend a game's ecosystem beyond the collision survey. Sample the actual
// ring triangles, including the decimated spans, so the roots follow what
// is drawn. The same candidate survives retessellation and sector changes.
import assert from 'node:assert/strict'
import {random,noise,clamp,mix,ramp,TAU} from './math.mjs'
import {cohorts,localAge} from './cohorts.mjs'
import {instanceKey} from './probe.mjs'
export function woodline(scene,registry,{pos,indices}){
  const forest=scene.hinterland?.woods
  if(!forest)return []
  const {world,stream}=scene
  const {width,length,origin:[ax,az]}=world.grid
  const names=stream.names.filter(key=>{
    const row=registry[key]
    return row?.canopy&&row.role!=='snag'&&row.ranges.at(-1)>200&&row.height>8
  })
  if(!names.length)return []
  const {spacing=7.6,reach=290,density=.91,treeline=125}=forest
  assert(spacing>=4&&spacing<=80&&reach>=16&&reach<=900&&treeline>0&&density>=0&&density<=1)
  const history=cohorts(world.seed,spacing,forest.cohorts)
  const ranked=names.toSorted((a,b)=>registry[a].height-registry[b].height)
  const tiles=new Map()
  const dist=(x,z)=>Math.hypot(x-clamp(x,ax,ax+width),z-clamp(z,az,az+length))
  const row=(i,j)=>{
    const key=i+'/'+j
    if(!tiles.has(key)){
      const sample=random(world.seed,'upland',key)
      const x=(i+sample(.046,.954))*spacing,z=(j+sample(.046,.954))*spacing
      const d=dist(x,z)
      const p=d>3&&d<reach?{key,x,z,sample,d}:null
      tiles.set(key,p)
    }
    return tiles.get(key)
  }
  for(let k=0;k<indices.length;k+=3){
    const a=indices[k]*3,b=indices[k+1]*3,c=indices[k+2]*3
    const x=pos[a],z=pos[a+2],x1=pos[b],z1=pos[b+2],x2=pos[c],z2=pos[c+2]
    if(Math.min(dist(x,z),dist(x1,z1),dist(x2,z2))>reach+spacing*2)continue
    const u=x1-x,v=z1-z,s=x2-x,t=z2-z,area=u*t-s*v
    if(Math.abs(area)<1e-8)continue
    const i0=Math.floor(Math.min(x,x1,x2)/spacing),i1=Math.floor(Math.max(x,x1,x2)/spacing)
    const j0=Math.floor(Math.min(z,z1,z2)/spacing),j1=Math.floor(Math.max(z,z1,z2)/spacing)
    for(let i=i0;i<=i1;i++)for(let j=j0;j<=j1;j++){
      const p=row(i,j)
      if(!p||p.height!=null)continue
      const a1=((p.x-x)*t-(p.z-z)*s)/area,a2=(u*(p.z-z)-v*(p.x-x))/area
      if(a1<0||a2<0||a1+a2>1)continue
      const h1=pos[b+1]-pos[a+1],h2=pos[c+1]-pos[a+1]
      p.height=pos[a+1]+a1*h1+a2*h2
      p.grade=Math.hypot(h1*t-h2*v,u*h2-s*h1)/Math.abs(area)
    }
  }
  const sites=[]
  for(const p of tiles.values()){
    if(!p||p.height==null)continue
    const {x,z,height,sample:r,key,grade,d}=p
    const stage=(world.river.datum??0)-z*world.river.fall
    const shade=noise(x/29,z/29,world.seed+128)
    const elevation=height-stage+15*(noise(x/51,z/51,world.seed+349)-.5)
    const alpine=ramp(.72*treeline,treeline*1.08,elevation)
    const probability=density*ramp(.36,1.93,height-stage)*ramp(1.43,.59,grade)*ramp(.84,.24,alpine)
      *ramp(reach,reach*.72,d)*ramp(.16,.47,shade)
    const patch=history(x,z)
    if(r()>probability*patch.space||probability===0)continue
    // Older, sheltered groups break through the regrowth. The far ring
    // still uses only crowns that survive at this representation's range.
    const roll=r(),age=localAge(patch,roll,.62)
    const name=patch.strength?ranked[Math.min(ranked.length-1,Math.floor(age*ranked.length))]:
      names[Math.floor(roll*names.length)]
    const growth=mix(1,mix(.68,1.09,ramp(0,.71,age)),patch.strength)
    const scale=clamp(r(.72,1.23)*mix(.77,1.12,shade)*(1-.47*alpine)*growth,.37,1.37)
    const id='outcrop/'+key
    sites.push({id,key:instanceKey(id),x,z,y:height-.23*scale,asset:name,scale:[scale,scale,scale],
      yaw:r(0,TAU),tilt:[0,0],tone:r(.61,.91),range:r(.85,1.02),outside:true})
  }
  return sites.sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0)
}

