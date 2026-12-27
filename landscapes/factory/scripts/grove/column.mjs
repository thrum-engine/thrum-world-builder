// A broken exposure of one cooling front. The joint network, fall lines,
// transverse fractures and wear are shared by all levels of detail.
import {Model} from './mesh.mjs'
import {UP,point,polar,random,mix,scale,TAU,plus,line,clamp,ramp} from './math.mjs'
import {joints} from './jointing.mjs'

const widths=[.593,.497,.626,.556]
const rises=[1.54,2.1,3.54,1.12]
const rim=(c,k)=>c[(k+c.length)%c.length]
const along=(v,dir,amount)=>line(v,dir,Math.min(.368,amount/dir.distanceTo(v)))

// Each worn edge has a narrow bevel, some chipped much wider than others.
// All points remain strictly inside their Voronoi cell.
function worn(corners,seed,level){
  if(level>0)return corners
  return corners.flatMap((p,k)=>{
    const r=random('spall',seed,k)
    const size=r()<.31?r(.045,.127):r(.006,.032)
    return [along(p,rim(corners,k-1),size*r(.47,1.24)),along(p,rim(corners,k+1),size*r(.52,1.09))]
  })
}

function surfaces(stone,cell,variant,id,level,height,lean){
  const key=variant+'-'+id
  const {centre,corners}=cell,edges=worn(corners,key,level)
  const r=random('erosion',key)
  const slant=polar(r(0,TAU),Math.min(r(.19,.77),height*1.46))
  const crust=r(.928,.996),base=-1.24
  const chip=corners.map(()=>r()<.21?r(.47,.68):r(.79,.987))
  const cold=scale([.78,.837,.884],r(.73,1.12))
  const top=edges.map((v,k)=>height+slant.dot(v)+random(key,'rim',level?k:k>>1)(-.048,.063))
  // Continuous, slightly dipping cross joints cut through the shaft at
  // unequal intervals. A tightly inset lip keeps them visible in silhouette.
  const profile=[[0,.981,.29]]
  let fractures=0
  for(let h=r(-.51,.06);h<height-.345;h+=r(.39,.886)){
    const groove=random('groove',key,fractures++),span=height-base
    const t=(h-base)/span,depth=groove(.751,.939)
    const dir=polar(groove(0,TAU),groove(.064,.239)/span)
    const cut={t,dir,face:polar(groove(0,TAU),groove(2.42,4.08)),base:groove(-.42,1.31)}
    if(level===2||level===1&&depth>.837)continue
    profile.push([t-groove(.034,.091)/span,groove(.915,.993),.97,cut],
      [t,depth,.24,cut],[t+groove(.028,.062)/span,groove(.89,.986),.92,cut])
  }
  if(level!==2){
    profile.push([1-.128/(height-base),.978,.99])
    if(!level)profile.push([1-.066/(height-base),.949,1.13])
  }
  profile.push([1,1,1.36])
  const n=edges.length
  function place(u,h){
    return plus(plus(centre,u),lean,h).addScaledVector(UP,h)
  }
  const rings=profile.map(([t,f,g,cut])=>edges.map((edge,k)=>{
    const corner=level?k:k>>1
    const teeth=random('dent',key,corner,cut?.t)
    // The groove can end partway around a single piece, leaving a tool-
    // thin mark instead of running all the way through every pillar.
    const wear=cut?ramp(-.44,1.12,cut.base+edge.dot(cut.face)+teeth(-.27,.39)):1
    const dip=cut?cut.dir.dot(edge)+teeth(-.027,.023)/(height-base):0
    const h=mix(base,top[k],t+dip)
    const spall=t===1?(level===2?mix(.96,chip[corner],.45):chip[corner]):1
    const rough=random('rough',key,corner,t)
    const radius=crust*mix(.977,f,wear)*spall*(t===0||t===1?1:rough(.953,1))
    const point=place(edge.clone().multiplyScalar(radius),h)
    const tint=scale(cold,mix(.92,g,wear)*rough(.78,1.1)*clamp(1.16+h*.39,.56,1))
    return {point,tint}
  }))
  const enter=r(0,1),v=r(0,1),period=r(1.03,1.37)
  const run=[0]
  for(let k=0;k<n;k++)run.push(run[k]+edges[k].distanceTo(rim(edges,k+1)))
  const repeat=Math.max(1,Math.round(run[n]/period))
  // Split normals at polygon corners. Preserve each horizontal shelf's
  // real face normal, so fracture grooves still read without a normal map.
  for(let k=0;k<n;k++){
    const i=(k+1)%n
    const u0=enter+run[k]*repeat/run[n],u1=enter+run[k+1]*repeat/run[n]
    for(let j=1;j<rings.length;j++){
      const a=rings[j-1][k],b=rings[j][k],c=rings[j][i],d=rings[j-1][i]
      const f=point().subVectors(b.point,a.point).cross(point().subVectors(d.point,a.point)).normalize()
      const g=point().subVectors(d.point,c.point).cross(point().subVectors(b.point,c.point)).normalize()
      const avg=plus(f,g).normalize()
      const index=stone.vertex(a.point,f,u0,v-a.point.y/period,a.tint)
      stone.vertex(b.point,avg,u0,v-b.point.y/period,b.tint)
      stone.vertex(c.point,g,u1,v-c.point.y/period,c.tint)
      stone.vertex(d.point,avg,u1,v-d.point.y/period,d.tint)
      stone.quad(index,index+1,index+2,index+3)
    }
  }
  function seal(upper){
    const ring=rings.at(upper?-1:0),middle=place(point(),upper?height:base)
    const normal=upper?point(-slant.x,1+slant.dot(lean),-slant.z).normalize():UP.clone().negate()
    function add(p,color){return stone.vertex(p,normal,.5+p.x/period,.5+p.z/period,color)}
    const start=add(middle,scale(cold,upper?1.26:.29))
    for(const {point:p,tint} of ring)add(p,tint)
    for(let k=0;k<n;k++){
      const a=start+1+k,b=start+1+(k+1)%n
      if(upper)stone.i.push(start,b,a)
      else stone.i.push(start,a,b)
    }
  }
  seal(true);seal(false)
  return {top:place(point(),height).toArray(),fractures}
}


export function column(variant,level){
  const model=new Model('column-'+variant+'-'+level)
  const stone=model.part('basalt')
  const r=random('basalt',variant)
  const height=rises[variant],lean=polar(r(0,TAU),r(.035,.157))
  const cells=joints(variant,widths[variant])
  const fall=polar(r(0,TAU),r(.31,.77))
  const pillars=cells.map((cell,j)=>{
    const relief=cell.centre.dot(fall)
    const step=j?r(.4,1)+relief:1
    const rise=height*clamp(step,.16,1)
    return surfaces(stone,cell,variant,j,level,rise,lean)
  })
  model.tags={growth:'columnar jointing',closed:true,variant,level,count:cells.length,pillars,inspect:[
    {name:'cap',point:pillars[0].top,width:1.04,pitch:62,yaw:147,requires:['basalt']},
    {name:'base',point:[0,-1.16,0],width:2.33,pitch:-64,yaw:32,requires:['basalt']},
    {name:'fracture',point:[0,.48*height,0],width:1.71,pitch:-15,yaw:-34,requires:['basalt']}
  ]}
  return model
}
