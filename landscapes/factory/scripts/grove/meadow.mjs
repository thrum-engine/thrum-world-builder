// A near layer of small tillers. The same light and soil that raised the
// trees here decide whether grass runs, dries to straw or fails to start.
// A station in the world has a persistent rank independent of view and order.
import {join} from 'node:path'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {clamp,ramp,mix,noise,random,seed,TAU} from './math.mjs'
import {artDirection} from './zones.mjs'
import {openLand,seedbed} from './land.mjs'
import {clastBody} from './stone-hull.mjs'
import {nearestEdge} from './neighbours.mjs'
import {json,save,sha} from './files.mjs'
export function groundInputs(dir,source,walk){
  const {habitat:g,land}=source.scene.ground
  const atBed=land&&openLand(source.area,land,readFileSync(join(source.area,land.file)))
  const environment=readFileSync(join(source.area,g.file))
  assert.equal(environment.length,g.nx*g.nz*4)
  const {spec}=json(join(source.site,'inputs.json'))
  const {size:[w,h],origin:[l,t],step}=walk
  // One slice of the environment vectors, including the soil's own wear
  // map. Store enough context to reconstruct lost page data independently.
  const bytes=Buffer.alloc(w*h*4)
  const at=(x,z,c)=>{
    const u=clamp((x-g.origin[0])/g.step,0,g.nx-1),v=clamp((z-g.origin[1])/g.step,0,g.nz-1)
    const i=Math.min(g.nx-2,Math.floor(u)),j=Math.min(g.nz-2,Math.floor(v))
    const a=4*(i+j*g.nx)+c,b=a+4*g.nx
    return Math.round(mix(mix(environment[a],environment[a+4],u-i),
      mix(environment[b],environment[b+4],u-i),v-j))
  }
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const x=l+i*step,z=t+j*step,k=4*(i+w*j)
    const [soil,worn,loose]=source.detail.cover(x,z)
    bytes[k]=at(x,z,0);bytes[k+1]=at(x,z,1)
    const base=.68*soil+.32*(255-loose)
    bytes[k+2]=worn
    bytes[k+3]=Math.round(atBed?seedbed(atBed(x,z),.11)*(123+.518*base):base)
  }
  // A tree's safety radius leaves a round bald spot around tilted slabs.
  // Shallow herbs can root up to the exposed edge after the rock settles.
  const plants=[],stones=[]
  for(const p of source.instances){
    const type=p.asset.split('-')[0]
    if(type==='rock'&&Math.max(...p.scale)>=.124&&source.registry[p.asset]?.hull){
      if(p.x<l-3||p.x>l+step*w+3||p.z<t-3||p.z>t+step*h+3)continue
      const body=clastBody(p,source.registry[p.asset].hull,source.ground,0)
      if(body)stones.push(body)
      continue
    }
    const crown=({glass:.107,salal:.066,fern:.063,tuft:.028,flower:.034,rock:.07})[type]
    if(crown&&p.x>l-1&&p.z>t-1&&p.x<l+step*w+1&&p.z<t+step*h+1)
      plants.push([p.x,p.z,crown*p.scale[0]])
  }
  const meta={sha256:sha(bytes),plants,stones,seedbed:!!atBed,ash:source.scene.canopy==='parasol',zones:spec.zones??[],
    reserve:spec.reserved??[],channels:['moisture','sunlight','wear','soil']}
  save(join(dir,'habitat.json'),meta)
  writeFileSync(join(dir,'habitat.rgba'),bytes)
}
export function localHabitat(walk,meta,data){
  const {size:[w,h],origin:[l,t],step}=walk
  assert(data.length===w*h*4&&sha(data)===meta.sha256,'Damaged planting guide')
  const art=artDirection(meta.zones)
  const close=(x,z)=>{
    const u=clamp((x-l)/step,0,w-1),v=clamp((z-t)/step,0,h-1)
    const i=Math.min(w-2,Math.floor(u)),j=Math.min(h-2,Math.floor(v))
    const read=c=>{
      const a=4*(i+j*w)+c,b=a+4*w
      return mix(mix(data[a],data[a+4],u-i),mix(data[b],data[b+4],u-i),v-j)/255
    }
    return [read(0),read(1),read(2),read(3)]
  }
  return {close,ash:meta.ash,stones:meta.stones,seedbed:meta.seedbed,art,reserve:meta.reserve,plants:meta.plants}
}
function competition(walk,habitat){
  const bins=new Map(),key=(x,z)=>Math.floor(x)+'/'+Math.floor(z)
  const [l,t,w,b]=walk.bounds
  function radius(x,z,a,c,r){
    const R=r+.02
    const l0=Math.floor(Math.max(l,Math.min(x,a)-R)),t0=Math.floor(Math.max(t,Math.min(z,c)-R))
    const right=Math.floor(Math.min(w,Math.max(x,a)+R)),bottom=Math.floor(Math.min(b,Math.max(z,c)+R))
    const u=a-x,v=c-z,segment={x,z,u,v,rr:R*R,inv:1/(u*u+v*v||1)}
    for(let i=l0;i<=right;i++)for(let j=t0;j<=bottom;j++){
      const index=key(i,j)
      if(!bins.has(index))bins.set(index,[])
      bins.get(index).push(segment)
    }
  }
  for(const row of walk.solids??[])radius(...row)
  for(const row of [habitat?.plants,habitat?.reserve])for(const [x,z,r] of row??[])radius(x,z,x,z,r)
  return (x,z)=>{
    for(const s of bins.get(key(x,z))??[]){
      const dx=x-s.x,dz=z-s.z,q=clamp((dx*s.u+dz*s.v)*s.inv)
      if((dx-q*s.u)**2+(dz-q*s.v)**2<s.rr)return true
    }
    return false
  }
}
// Short runners spread in loose colonies. Shared centres and seed streams
// lock their outlines across crops. Stretched patches follow contours and
// leave windows onto the soil, even where an entire bank is favourable.
export function colonies(root){
  const pitch=.69,cells=new Map()
  function centre(i,j){
    const key=i+','+j
    if(!cells.has(key)){
      const r=random(root,'colony',i,j)
      cells.set(key,{x:(i+r())*pitch,z:(j+r())*pitch,span:r(.19,.52),aspect:r(.43,.88),tone:r(-.23,.19)})
    }
    return cells.get(key)
  }
  return (x,z,dx,dz)=>{
    const a=Math.floor(x/pitch),b=Math.floor(z/pitch)
    const len=Math.hypot(dx,dz)||1
    let fill=0,tone=0
    for(let i=a-1;i<=a+1;i++)for(let j=b-1;j<=b+1;j++){
      const c=centre(i,j),u=x-c.x,v=z-c.z
      const up=(u*dx+v*dz)/len
      const d=(u*u+v*v+up*up*(1/(c.aspect*c.aspect)-1))/(c.span*c.span)
      if(d<1&&1-d>fill){fill=1-d;tone=c.tone}
    }
    return {fill,tone}
  }
}
export function meadow(walk,height,config,habitat,emit){
  const {grass=0,woodland=0,seed:root=0}=config
  assert(Number.isFinite(woodland)&&woodland>=0&&woodland<=2,'Choose a woodland density from zero to two')
  assert(Number.isFinite(grass)&&grass>=0&&grass<=2,'Choose a grass density from zero to two')
  if(!grass&&!woodland)return
  const [a,b,c,d]=walk.bounds
  const k=seed(root,'meadow'),under=seed(root,'woodland'),blocked=competition(walk,habitat)
  const ash=habitat?.ash,cell=.092,colonise=colonies(k)
  const edge=habitat?.stones?.length?nearestEdge(habitat.stones,.57):null
  const [stage,fall]=walk.water??[-12,0]
  for(let j=Math.floor(b/cell)-1;j*cell<d+cell;j++)for(let i=Math.floor(a/cell)-1;i*cell<c+cell;i++){
    const r=random(k,i,j)
    const x=cell*(i+r(-.42,1.42)),z=cell*(j+r(-.42,1.42))
    if(x<a||x>=c||z<b||z>=d)continue
    const y=height(x,z),above=y-stage+z*fall
    if(above<.062||blocked(x,z))continue
    const stone=edge?.(x,z)
    if(stone&&stone.distance<.022)continue
    const [water,sun,worn,soil]=habitat?.close(x,z)??[.68,.56,0,.62]
    if(worn>.95||habitat?.seedbed&&soil<.052)continue
    const density=habitat?.art.density('tuft',x,z)??1
    if(density<=0)continue
    const wet=clamp(.65*water+.51*ramp(1.47,.12,above))
    const warp=noise(x*.73,z*.68,k+2)-.5
    const bank=ramp(.055,.34,above+.138*warp)*ramp(1.6,.68,above+.26*warp)
    const zone=noise(x*.31+1.01*warp,z*.29-.32*warp,k+10)
    const brush=noise(x*1.15+.49*z+warp,z*1.89,k+26)
    const grain=noise(x*4.32,z*3.58,k+47)
    const run=noise(6*x+2.5*z+2.4*warp,3.8*z+x,k+181)
    const clumps=ramp(.365,.705,.39*zone+.375*brush+.13*grain+.105*run)
    const vigor=clamp(.13+.52*sun+.52*wet+.25*soil-.12*Number(!!ash))
    const survival=ramp(.06,.211,above)*ramp(.953,.118,worn)*(habitat?.seedbed?ramp(.027,.39,soil):1)
    const chance=(.029+.94*clumps**1.62)*(.32+.881*ramp(.19,.62,run))*(.21+.90*vigor**1.8+.28*bank)*survival
    const ticket=r()
    if(!woodland&&!stone&&ticket>1.82*chance*grass*density)continue
    const dx=(height(x+.096,z)-height(x-.096,z))/.192
    const dz=(height(x,z+.096)-height(x,z-.096))/.192
    const slope=Math.hypot(dx,dz)
    const shoulderMask=ramp(.15,.55,slope)
    const {fill,tone}=shoulderMask>0?colonise(x+.038*warp,z+.05*(grain-.5),dx,dz):{fill:0,tone:0}
    // Debris rests in sheltered seams. Some tongues extend along the
    // exposed contour. The far side of the boulder can stay scoured.
    const facing=stone?((x-stone.x)*dx+(z-stone.z)*dz)/(slope*Math.hypot(x-stone.x,z-stone.z)+.0001):0
    const seam=stone?(1-ramp(.09,.57,stone.distance))*ramp(.16,.84,.59*brush+.41*run+.31*facing):0
    const group=ramp(.028,.71,fill+.29*(grain-.5)+.72*seam)
    const spacing=mix(1,.185+1.62*group,shoulderMask)+.49*seam
    if(!grass||ticket>chance*grass*density*ramp(.835,.34,slope)*spacing){
      // Short rushes can colonise a cool bank that cannot support tall
      // grasses. Compete for the same stations, with a separate lottery
      // so this layer cannot displace existing meadow or alter its shape.
      if(!woodland||slope<=.24||slope>=1.31||above<.3)continue
      const shade=ramp(.83,.19,sun),humus=ramp(.21,.76,.61*water+.39*soil)
      const shoulder=ramp(.24,.74,slope)*ramp(1.31,.91,slope)*ramp(.3,.72,above)
      const fertility=(.22+.78*shade)*(.18+.82*humus)
      const seep=noise(.81*x+warp,.95*z+.27*warp,under+3)
      const mat=ramp(.266,.776,.39*seep+.28*brush+.19*grain+.14*run)
      const pocket=(.059+.585*mat**1.51)*(.43+.83*run)
      const t=random(under,i,j)
      if(t()>=woodland*density*survival*shoulder*fertility*pocket*(.055+3.45*group+1.2*seam))continue
      const height=t(.04,.64),width=t(.51,1),phase=t()
      // Broader sedges hold their value between the last visible blades
      // and the cover on the soil. Keep the same stations, silhouette cap
      // and upload size as a short mat. Dry exposed colonies stay small.
      const band=ash?0:humus*ramp(.28,.86,group)*ramp(.17,.61,soil)
      const radius=Math.min(.46,t(.046,.149)*(.72+.46*mat+.32*grain)*(.62+.52*humus)*(.56+.63*group)*(1+.47*band))
      const angle=Math.atan2(-dz,-dx)+t(-1.73,1.64)
      const tint=clamp(.17+tone+.44*(1-humus)+.48*sun+.37*(grain-.5)+.19*(seep-.5)+t(-.245,.19))
      const material=12+(ash?6:0)+Math.floor(Math.min(.999,tint)*6)
      emit({x,y:y-.0024-.056*radius,z,radius,angle,dx,dz,height:height+.19*band,width,phase,material},1)
      continue
    }
    const tall=clamp(.81*clumps+.37*bank+.35*grain-.41)
    // Limit the tallest flares to the ground page's validated 46 cm size.
    const radius=Math.min(.46,r(.56,1.16)*(.079+.269*tall)*(.51+.57*vigor)*mix(1,.63+.51*group,shoulderMask))
    const dry=clamp(.21+tone*shoulderMask+.41*sun-.39*wet+.32*zone+.31*(grain-.5)+.28*(run-.5)+r(-.16,.155))
    const material=12+(ash?6:0)+Math.floor(Math.min(.999,dry)*6)
    // Shed a little height downslope. Every blade meets a common centre
    // under the triangulated surface, even on a change of grade.
    const angle=r(0,TAU),phase=r(),length=r(.14,1),width=r(.19,.94)
    emit({x,y:y-.004-.063*radius,z,radius,angle,dx,dz,height:length,width,phase,material},1)
  }
}
