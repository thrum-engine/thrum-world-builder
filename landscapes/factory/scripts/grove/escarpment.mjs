// Expose a fractured bed at the world's existing geological anchors. The
// standing stone fits inside each published exclusion. Loose debris outside
// it is low enough to step over, even across a break in the hillside.
import {join} from 'node:path'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {beds,ledge,contact} from './bedrock.mjs'
import {joints} from './jointing.mjs'
import {random,noise,polar,point,arr,mix,clamp,ramp,TAU} from './math.mjs'

const rises=[1.54,2.1,3.54,1.12]
const slot=(i,t)=>(i+.04+.92*t)*.25
function vertex(buf,p,u,v){
  const n=buf.positions.length/3
  buf.positions.push(p.x,p.y,p.z)
  buf.uv.push(u,v)
  return n
}

// Split the normals at each fracture. A facet is continuous vertically,
// with one thin spall at the lip and a darker, sheltered skirt.
function block(buf,rings,r,chip=false){
  const rim=rings.at(-1).ring,n=rim.length
  buf.cuts.push([buf.positions.length/3,n,rings.length])
  for(let i=0;i<n;i++){
    const j=(i+1)%n,band=Math.floor(r(0,4))
    const start=r(.05,.46),span=r(.36,.51)
    for(let k=0;k<rings.length;k++){
      const {ring,v}=rings[k]
      const a=vertex(buf,ring[i],slot(band,start),v)
      vertex(buf,ring[j],slot(band,start+span),v)
      if(k)buf.indices.push(a-2,a,a-1,a,a+1,a-1)
    }
  }
  const c=rim.reduce((p,q)=>p.add(q),point()).divideScalar(n)
  const radius=Math.max(...rim.map(p=>c.distanceTo(p)))
  const b=Math.floor(r(0,4)),v=chip?r(.28,.62):r(.09,.27)
  const first=buf.positions.length/3
  for(const p of rim)vertex(buf,p,slot(b,.5+.456*(p.x-c.x)/radius),v+.065*(p.z-c.z)/radius)
  for(let k=2;k<n;k++)buf.indices.push(first,first+k,first+k-1)
}
function slope(h,x,z,d){
  const u=(h(x+d,z)-h(x-d,z))/(2*d),v=(h(x,z+d)-h(x,z-d))/(2*d)
  return {u,v,grade:Math.hypot(u,v)}
}
function pillars(tile,p,solid,ground,weather,yaw){
  const {x,z,radius:R}=solid
  const cells=joints(p.key,R*.57,.262)
  const width=Math.max(...cells.flatMap(({centre,corners})=>corners.map(v=>v.clone().add(centre).length())))
  const scale=R*.954/width
  const seeded=random('ledge',p.key)
  const rise=rises[Number(p.asset.slice(7))]*p.scale[1]*seeded(.65,1.03)
  const lean=polar(p.yaw+seeded(-.3,.3),seeded(.016,.052)*R)
  const blade=polar(yaw+Math.PI+seeded(-.4,.4),1/R)
  let count=0
  for(const [j,{centre,corners}] of cells.entries()){
    const r=random('prism',p.key,j)
    const offset=centre.multiplyScalar(scale)
    const foot=point(x+offset.x,0,z+offset.z)
    const h=ground(foot.x,foot.z)
    const step=j?clamp(.65+.58*offset.dot(blade)+r(-.36,.34)-.2*weather,.08,1.04):r(.78,1.04)
    const top=Math.max(h+R*r(.12,.28),p.y+rise*step)
    const rim=corners.map(v=>v.multiplyScalar(scale*r(.918,.997)))
    const bottom=Math.min(h,...rim.map(v=>ground(foot.x+v.x,foot.z+v.z)))-R*.36
    const dip=polar(p.yaw+r(-1.5,1.5),r(.09,.46))
    const heights=rim.map(v=>Math.max(bottom+R*.21,top+dip.dot(v)+R*r(-.051,.045)))
    const height=top-bottom
    const rings=[]
    function layer(t,span,jitter,v,wear=0){
      const ring=rim.map((q,i)=>{
        const reduction=wear*r(.18,1.23)
        const a=foot.clone().addScaledVector(q,span+r(-jitter,jitter)-reduction).addScaledVector(lean,t)
        a.y=mix(bottom,heights[i],t)
        return a
      })
      rings.push({ring,v})
    }
    layer(0,1.017,.02,.97)
    const lip=Math.min(R*r(.031,.153)/height,.216)
    if(height>R*1.14){
      const t=r(.33,.69),v=mix(.96,.04,t)
      layer(t-.033,.981,.037,v+.033)
      layer(t,.908,.063,v)
      layer(t+.027,.982,.032,v-.027)
    }
    layer(1-lip,.955,.042,.041+lip)
    layer(1,.928,.031,.04,r(.13,.48))
    block(tile,rings,r)
    count++
  }
  return count
}

// The floor is triangular between grid samples. If a plane lies below all
// the enclosing grid vertices it also lies below every triangle between
// them. Use that bound on the cap of each fragment rather than intersecting
// a path-specific proxy. All of the high stone stays inside the obstacle.
function shard(tile,x,z,radius,az,r,ground,grid,stepHeight){
  const {step,origin:[ox,oz]}=grid
  const {u,v}=slope(ground,x,z,radius*.79)
  const tangent=(a,b)=>u*(a-x)+v*(b-z)
  const n=Math.floor(r(4,7)),ratio=r(.47,1),rot=az+r(-.48,.48)
  const along=polar(rot),across=polar(rot+TAU/4)
  const offsets=arr(n,i=>{
    const a=TAU*(i+r(-.22,.22))/n,d=radius*r(.64,1)
    return point().addScaledVector(along,d*Math.cos(a)).addScaledVector(across,d*ratio*Math.sin(a))
  })
  let min=Infinity
  const xmin=Math.floor((x-radius-ox)/step),xmax=Math.ceil((x+radius-ox)/step)
  const zmin=Math.floor((z-radius-oz)/step),zmax=Math.ceil((z+radius-oz)/step)
  for(let i=xmin;i<=xmax;i++)for(let j=zmin;j<=zmax;j++){
    const a=ox+i*step,b=oz+j*step
    min=Math.min(min,ground(a,b)-tangent(a,b))
  }
  const lift=Math.min(stepHeight*.884,radius*r(.36,.91))
  if(min+lift<ground(x,z)+.022)return false
  const base=offsets.map(q=>{
    const a=x+q.x,b=z+q.z
    return point(a,Math.min(min+tangent(a,b),ground(a,b))-radius*.34,b)
  })
  const cap=offsets.map(q=>{
    const s=r(.47,.89),a=x+s*q.x,b=z+s*q.z
    return point(a,min+tangent(a,b)+lift*r(.43,1),b)
  })
  block(tile,[{ring:base,v:.95},{ring:cap,v:r(.32,.68)}],r,true)
  return true
}
function spill(tile,p,solid,ground,yaw,weather,grid,stepHeight,density){
  const {x,z,radius:R}=solid,r=random('spill',p.key)
  const count=Math.floor(density*(8+weather*9)*r(.68,1.37))
  let total=0
  for(let i=0;i<count;i++){
    const angle=yaw+(i<5?r(-2.87,2.87):r(-1,1))
    const extension=i<5?r(.62,1.19):1+r(.05,1)**2*2.7
    const reach=R*extension
    const radius=R*r(.14,.55)/Math.sqrt(extension)
    if(shard(tile,x+reach*Math.cos(angle),z+reach*Math.sin(angle),radius,angle,r,ground,grid,stepHeight))total++
  }
  return total
}

export function outcrops(source,ground,options={}){
  const {scene:{solids,patch,game,ground:{step}},instances}=source
  const {talus=1}=options
  const bed=source.plates?.meta??options.bed
  if(options.bed&&source.plates)assert((options.bed.pitch??.81)===bed.pitch&&(options.bed.strike??18)===bed.strike,
    'The renderer and the terrain must use the same bed. Change ground.plates and rebuild.')
  if(bed)assert(typeof bed==='object'&&Number.isFinite(bed.pitch??.81)&&(bed.pitch??.81)>=.51&&(bed.pitch??.81)<=2&&Number.isFinite(bed.strike??18),'Bed pitch must be 0.51 to 2 m with a finite strike')
  assert(Number.isFinite(talus)&&talus>=0&&talus<=3,'Talus density must be 0 to 3')
  const [l,t,bx,bz]=patch,grid={step,origin:[l,t]}
  const map=new Map(solids.map(s=>[s.id,s]))
  const ids=new Set(),tiles=new Map(),stamps=[]
  function tileFor(x,z){
    const name='scarp-'+Math.floor(x/24)+'-'+Math.floor(z/24)
    if(!tiles.has(name))tiles.set(name,{name,positions:[],indices:[],uv:[],cuts:[]})
    return tiles.get(name)
  }
  let columns=0,fragments=0,shelves=0,blocks=0
  for(const p of instances){
    if(!/^column-[0-3]$/.test(p.asset)||!p.id.startsWith('column/'))continue
    if(p.x<l||p.z<t||p.x>=bx||p.z>=bz)continue
    const solid=map.get(p.id)
    if(!solid||!solid.radius||solid.endX!=null)continue
    assert(!ids.has(p.id),'Duplicate outcrop '+p.id)
    ids.add(p.id)
    const tile=tileFor(p.x,p.z)
    const {u,v,grade}=slope(ground,p.x,p.z,.49)
    const yaw=grade<.051?p.yaw:Math.atan2(-v,-u)
    const weather=ramp(.12,1.47,grade)
    const cracked=bed&&random('shelter',p.key)()<ramp(.165,.789,grade)*(.93-.36*Number(p.asset==='column-2'))
    if(cracked){
      shelves++
      blocks+=ledge(tile,p,solid,ground,weather,yaw,rises[Number(p.asset.slice(7))]*p.scale[1],block)
    }else columns+=pillars(tile,p,solid,ground,weather,yaw)
    fragments+=spill(tile,p,solid,ground,yaw,weather,grid,game.player.stepHeight,talus)
    stamps.push({...solid,u:Math.cos(yaw),v:Math.sin(yaw)})
  }
  const field=contact(stamps)
  const plates=(ids.size||source.plates)&&bed?beds(source,ground,grid,game.player.stepHeight,field,tileFor,block,bed):0
  const triangles=[...tiles.values()].reduce((s,t)=>s+t.indices.length/3,0)
  return {tiles,ids,field,stats:{anchors:ids.size,columns,shelves,blocks,fragments,plates,triangles,tiles:tiles.size}}
}

// Four independent cuts from the game's stone plates. V follows exposed
// height. Only sheltered staining and mineral variation belong here, so
// the moving sun can still shade each face in the renderer.
export async function stonePlate(kit,dir){
  const n=1024
  const get=id=>sharp(join(kit,id+'.jpg')).removeAlpha().resize(n,n).raw().toBuffer()
  const [stone,fracture,lichen]=await Promise.all(['basalt','gneiss','moss'].map(get))
  const rgb=Buffer.alloc(n*n*3)
  const tint=[[.78,.85,.93],[.91,.95,.98],[.79,.79,.78],[.97,.94,.85]]
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    const band=x>>8,k=3*(y*n+x)
    const v=y/n,drain=noise(x*.065,y*.008,321),grain=noise(x*.027,y*.026,861)
    const stain=ramp(.36,.98,v+.26*(drain-.4)+.24*(grain-.4))
    const moss=ramp(.71,.95,.47*drain+.47*grain+.39*v)
    const scale=(1.1-.43*stain)*(.82+.26*grain+.11*drain)
    for(let c=0;c<3;c++){
      const cut=mix(stone[k+c],fracture[k+c],.35+.48*grain)
      const colour=mix(cut*tint[band][c],lichen[k+2-c]*1.17,.73*moss)
      rgb[k+c]=Math.round(clamp(scale*colour,0,255))
    }
  }
  await sharp(rgb,{raw:{width:n,height:n,channels:3}}).jpeg({quality:93,chromaSubsampling:'4:4:4'}).toFile(join(dir,'scarp.jpg'))
}
