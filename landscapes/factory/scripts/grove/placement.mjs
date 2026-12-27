import {layoutFor} from './layout.mjs'
// Locations for the game's own prefabs and spawn points, in metres.
// The world can say where there is room for a herd to drink. The game
// owns the animals, their behaviour, persistence and navigation.
import assert from 'node:assert/strict'
import {readFileSync,copyFileSync} from 'node:fs'
import {join} from 'node:path'
import {fileHash,json,publish,save,stamp,tools,verify} from './files.mjs'
import {mineralFooting} from './mineral-footing.mjs'
import {terrainAccess} from './read.mjs'
import {footing} from './ramble.mjs'
import {section,sample} from './survey.mjs'
import {relation,nearestParent,nearestEdge} from './neighbours.mjs'
import {openLand} from './land.mjs'
import {rooting} from './rooting.mjs'
import {siteRules,observe,surveyPatch,suitability,failure} from './siting.mjs'
import {climateAt} from './field.mjs'
import {cellAt,cellKey} from './pages.mjs'
import {random,rounded,TAU} from './math.mjs'

const validID=s=>typeof s==='string'&&/^[a-z][a-z0-9-]{0,62}$/.test(s)
const point=s=>Number.isFinite(s.x)&&Number.isFinite(s.z)
const compare=(a,b)=>a.id===b.id?0:a.id<b.id?-1:1
const inside=([l,t,r,b],x,z)=>l<=x&&x<r&&t<=z&&z<b

export function rule(s){
  const {schema,id,asset,spacing,radius,filters={},pins=[],omit=[],avoid=[],face='random',density=1,waterAccess}=s
  assert(schema===1&&validID(id)&&typeof asset==='string'&&asset.trim(),'Give this layer an ID and a game asset reference')
  for(const name of Object.keys(s))assert(['schema','id','asset','spacing','radius','filters','pins','omit','avoid','face','density','waterAccess','patch','prefer','forms','near'].includes(name),'Unknown placement field '+name)
  assert(Number.isFinite(spacing)&&spacing>=.5&&Number.isFinite(radius)&&radius>0&&2*radius<=spacing,'Give spacing in metres, at least twice the footprint radius')
  assert(Number.isFinite(density)&&density>=0&&density<=1,'Candidate density must be 0–1')
  assert(['water','trail','downhill','parent','random'].includes(face),'Choose which direction to face')
  if(waterAccess!==undefined){
    assert(face==='water'&&waterAccess&&typeof waterAccess==='object','Water access requires a water-facing site')
    const {approach,reach,depth,drop,wadingDepth}=waterAccess
    assert(Object.keys(waterAccess).every(k=>['approach','reach','depth','drop','wadingDepth'].includes(k)),'Unknown water access field')
    assert(Number.isFinite(approach)&&approach>0&&Number.isFinite(reach)&&reach>radius,'Give a dry approach length and reach past the footprint')
    assert([depth,drop].every(v=>Array.isArray(v)&&v.length===2&&v.every(Number.isFinite)&&v[0]>=0&&v[1]>=v[0]),'Give nonnegative depth and drop ranges in metres')
    if(wadingDepth!==undefined)assert(Number.isFinite(wadingDepth)&&wadingDepth>0&&wadingDepth>=depth[0],'Give a positive wadingDepth in metres that can reach the requested depth')
  }
  assert([pins,omit,avoid].every(Array.isArray))
  const ids=new Set()
  for(const name of [...pins.map(p=>p.id),...omit]){
    assert(typeof name==='string'&&name.startsWith(id+'/')&&/^[a-z0-9-]+\/[a-z0-9-]+(?:\/[a-z0-9-]+)?$/.test(name)&&!ids.has(name),'Expected one decision per site in '+id)
    ids.add(name)
  }
  for(const p of pins)assert(point(p)&&Number.isFinite(p.yaw??0),'Give map X, Z and optional yaw for a pin')
  for(const a of avoid)assert(point(a)&&Number.isFinite(a.radius)&&a.radius>0,'A game keep-out needs X, Z and a radius')
  return {id,asset,spacing,radius,filters,pins,omit,avoid,face,density,waterAccess,near:relation(s.near,face),...siteRules(s)}
}

export function obstacles(solids,radius){
  const nearest=nearestEdge(solids,radius)
  const hit=(x,z)=>{
    const edge=nearest(x,z,true)
    return edge&&edge.distance<radius?edge.source:undefined
  }
  const blocked=(x,z)=>Boolean(hit(x,z))
  blocked.hit=hit
  return blocked
}

export function fit(env,spec){
  const blocks=[...env.solids,...spec.avoid]
  const probe=surveyPatch(env,spec,spec.patch?.clear?obstacles(blocks,0):null)
  const lookup=spec.near&&nearestParent(env.solids,spec.near)
  const choices=[...spec.forms,{asset:spec.asset}]
  const attempts=choices.map(({asset,radius=spec.radius,filters})=>{
    const conditions=[...Object.entries(spec.filters),...Object.entries(filters??{})]
    return tryForm(env,blocks,{...spec,radius,asset},conditions)
  })
  return (point,trace)=>{
    const parent=lookup?.(point.x,point.z)
    if(lookup&&(!parent||parent.distance<spec.near.range[0])){
      if(trace)trace.push({outcome:'near',expected:spec.near,found:parent??null})
      return 'near'
    }
    let patch
    const read=probe?()=>patch??=probe(point.x,point.z):null
    let result
    for(const tryOne of attempts){
      const log=trace?{}:null
      const value=tryOne(point,read,log,parent)
      if(trace)trace.push({...log,outcome:typeof value==='string'?value:'fits'})
      if(typeof value==='object')return value
      result=value
    }
    return result
  }
}

function tryForm(env,blocks,spec,conditions){
  const {world,height}=env
  const {radius,asset,filters,face,forms,prefer}=spec
  const {origin:[l,t],width,length}=world.grid
  const blocked=obstacles(blocks,radius)
  const contact=spec.waterAccess?waterEdge(world,height,blocks,spec,env.footGrid):null
  const dry=world.river.enabled===false
  // Use the same spacing across the interior as the perimeter. A flat rim
  // can surround a gully, a flooded hollow or the crown of a buried slab.
  const rings=Math.ceil(radius/.35)
  return ({id,x,z,yaw},patch,trace,parent)=>{
    if(trace)Object.assign(trace,{asset,radius})
    if(x-radius<l||z-radius<t||x+radius>=l+width||z+radius>=t+length)return 'edge'
    const hit=blocked.hit(x,z)
    if(hit&&!trace)return 'occupied'
    if(hit)trace.blocker=hit.id??{x:hit.x,z:hit.z,radius:hit.radius}
    const {dx,dz,y,row,value}=observe(env,radius,x,z)
    let min=y,max=y
    for(let j=1;j<=rings;j++){
      const r=radius*(j/rings),n=Math.max(8,Math.ceil(TAU*r/.35))
      for(let i=0;i<n;i++){
        const a=i*TAU/n,px=x+r*Math.sin(a),pz=z+r*Math.cos(a)
        const foot=height(px,pz)
        min=Math.min(min,foot);max=Math.max(max,foot)
        if(!dry)value.aboveWater=Math.min(value.aboveWater,foot-section(world,pz).stage)
      }
    }
    value.rise=max-min
    if(parent)value.distance=parent.distance
    const flooded=!dry&&!filters.aboveWater&&value.aboveWater<0
    if(!trace&&flooded)return 'water'
    if(patch)Object.assign(value,patch())
    assert(Object.values(value).every(Number.isFinite),'No terrain sample at '+id)
    const reason=failure(value,conditions,trace)
    const quality=suitability(value,prefer)
    if(trace)Object.assign(trace,{values:value,suitability:quality})
    if(hit)return 'occupied'
    if(flooded)return 'water'
    if(reason)return reason
    const n=Math.hypot(dx,1,dz)
    const route=face==='trail'&&world.paths?.length?layoutFor(world).nearest(x,z):null
    const heading=face==='parent'?Math.atan2(parent.x-x,z-parent.z):face==='downhill'?Math.atan2(-dx,dz):
      route&&(world.trail.enabled===false||route.edge<Math.abs(row.path-x)-world.trail.width/2)?Math.atan2(route.x-x,z-route.z):
      face==='water'||face==='trail'?Math.sign((face==='water'?row.center:row.path)-x)*Math.PI/2:
        random(world.seed,id,'face')(-Math.PI,Math.PI)
    const candidate={id,x,z,y:rounded(y),normal:[-dx/n,1/n,-dz/n].map(x=>rounded(x,6)),
      yaw:yaw??rounded(heading*180/Math.PI,3)}
    if(parent)Object.assign(candidate,{parent:parent.id,distance:rounded(parent.distance,5)})
    if(forms.length)Object.assign(candidate,{asset,radius})
    if(quality!==undefined)candidate.suitability=rounded(quality,6)
    if(!contact)return candidate
    if(value.aboveWater<0)return 'water'
    return contact(candidate,yaw,Math.atan2(-dx,dz))??'access'
  }
}

// A deterministic local maximum in each conflict neighbourhood. A rejected
// candidate still competes, so an edit cannot cascade beyond one spacing.
export function distributeSites(env,input,bounds,countsWithin){
  const spec=rule(input),{id,spacing,density,pins,omit}=spec
  const {grid:{width,length,origin:[ax,az]},seed}=env.world
  const rect=bounds??[ax,az,ax+width,az+length]
  const [l,t,r,b]=rect
  assert(rect.length===4&&rect.every(Number.isFinite)&&l<r&&t<b&&l>=ax&&t>=az&&r<=ax+width&&b<=az+length,'Choose a rectangle inside the survey')
  const evaluate=fit(env,spec)
  const sites=[],accepted=[],grid=new Map(),skip=new Set(omit),rejected={}
  const clashes=(a,b)=>Math.hypot(a.x-b.x,a.z-b.z)<spacing
  for(const p of pins){
    const kept=evaluate(p)
    assert(typeof kept==='object','Pin '+p.id+' conflicts with '+kept)
    assert(!accepted.some(q=>clashes(p,q)),'Pinned sites overlap at '+p.id)
    accepted.push(kept);skip.add(p.id)
    if(inside(rect,p.x,p.z))sites.push({...kept,pinned:true})
  }
  const pitch=spacing*.61
  const count=reason=>{rejected[reason]=(rejected[reason]??0)+1}
  // The halo is expressed in world units. Cropping a delivery never
  // changes an interior decision, even on a negative grid coordinate.
  for(let i=Math.floor((l-spacing)/pitch);i*pitch<r+spacing;i++)
    for(let j=Math.floor((t-spacing)/pitch);j*pitch<b+spacing;j++){
      const key=id+'/'+i+'/'+j
      if(skip.has(key))continue
      const rnd=random(seed,key,'site'),x=rounded((i+rnd(.02,.98))*pitch,4),z=rounded((j+rnd(.02,.98))*pitch,4)
      if(rnd()>=density)continue
      const local=inside(rect,x,z)
      const report=local&&(!countsWithin||inside(countsWithin,x,z))
      if(accepted.some(q=>clashes(q,{x,z}))){if(report)count('pin');continue}
      const q=evaluate({id:key,x,z})
      if(typeof q==='string'){if(report)count(q);continue}
      const rank=q.suitability===undefined?rnd():.8*q.suitability+.2*rnd()
      grid.set(i+','+j,{q,i,j,local,report,rank})
    }
  for(const {q,i,j,local,report,rank} of grid.values()){
    if(!local)continue
    let blocked=false
    for(let a=i-2;!blocked&&a<=i+2;a++)for(let c=j-2;c<=j+2;c++){
      const other=grid.get(a+','+c)
      if(other&&(other.rank>rank||other.rank===rank&&compare(q,other.q)>0)&&clashes(q,other.q)){blocked=true;break}
    }
    if(blocked){if(report)count('spacing')}
    else sites.push(q)
  }
  return {sites:sites.sort(compare),rejected,bounds:rect}
}

function settingsFor(input){
  if(input.layers===undefined){
    const settings=rule(input)
    assert(!settings.near?.layer,'Use a plan with the parent layer listed first')
    return settings
  }
  assert(input.schema===1&&validID(input.id)&&Array.isArray(input.layers)&&input.layers.length&&
    Object.keys(input).every(k=>['schema','id','layers'].includes(k)),'Expected a placement plan with named layers')
  const ids=new Set()
  const layers=input.layers.map(row=>{
    const current=rule({schema:1,...row})
    assert(!ids.has(current.id),'Repeated placement layer '+current.id)
    assert(!current.near?.layer||ids.has(current.near.layer),'List the parent layer first for '+current.id)
    ids.add(current.id)
    return current
  })
  return {id:input.id,layers}
}

// Solve the layers in order, reserving their actual footprints. A change
// propagates only to later neighbours. Work backwards from the delivery
// window to include their search, competition and approach margins.
function extents(world,layers,bounds){
  const {width,length,origin:[x,z]}=world.grid
  const domain=[x,z,x+width,z+length],rect=bounds??domain
  const [l,t,r,b]=rect
  assert(rect.length===4&&rect.every(Number.isFinite)&&l<r&&t<b&&l>=x&&t>=z&&r<=x+width&&b<=z+length,'Choose a rectangle inside the survey')
  const windows=[]
  let margin=0
  for(let i=layers.length-1;i>=0;i--){
    const {spacing,radius,forms,near,patch,pins,waterAccess}=layers[i]
    const size=Math.max(radius,...forms.map(f=>f.radius??radius))
    // Earlier footprints can overlap an expanded window from outside.
    const d=margin?margin+size+.001:0
    windows[i]=[Math.max(x,l-d),Math.max(z,t-d),Math.min(x+width,r+d),Math.min(z+length,b+d)]
    // Validate even distant pins against every earlier layer.
    const access=waterAccess?Math.max(waterAccess.approach,waterAccess.reach)+size+.12:0
    margin=pins.length?Infinity:d+spacing+Math.max(size,access,near?.range[1]??0,patch?.clear?patch.radius:0)
  }
  return {rect,windows}
}

function solve(env,input,settings,bounds,inspect){
  if(!settings.layers)return distributeSites(env,input,bounds)
  const {layers}=settings
  const {rect,windows}=extents(env.world,layers,bounds)
  const solids=env.solids.slice(),domain={...env,solids},sites=[],rejected=Object.create(null)
  for(const [i,s] of layers.entries()){
    if(inspect?.(domain,s,i))break
    const result=distributeSites(domain,{schema:1,...input.layers[i]},windows[i],rect)
    rejected[s.id]=result.rejected
    for(const q of result.sites){
      const site={...q,layer:s.id,asset:q.asset??s.asset,radius:q.radius??s.radius}
      solids.push(site)
      if(inside(rect,q.x,q.z))sites.push(site)
    }
  }
  return {sites,rejected,bounds:rect}
}

export function arrange(env,input,bounds){
  return solve(env,input,settingsFor(input),bounds)
}

function productsFor(base,id){
  const products=join(base,'products'),build=json(join(products,id+'.json'))
  assert(build.id===id&&/^site-[a-f0-9]{20}$/.test(build.site)&&/^area-[a-f0-9]{20}$/.test(build.area))
  return {build,area:join(products,build.area),site:join(products,build.site)}
}

function openSurvey({area,site,build},withSolids=true,inspect=false){
  assert.equal(verify(site).region,build.area)
  assert.equal(verify(area).key,build.area)
  const scene=json(join(site,'scene.json'))
  const {world,layout,ground:{habitat:h,land:field,formation},canopy,protected:held}=scene
  const climate=readFileSync(join(area,'habitat.rgba'))
  assert.equal(climate.length,h.nx*h.nz*4)
  const habitat=(x,z)=>climateAt(climate,h,x,z)
  const land=field&&openLand(area,field,readFileSync(join(area,'land.rgba')),field.footprints?json(join(area,'formation.json')):undefined)
  const {height,page,data}=terrainAccess(area,world,layout)
  const solids=[]
  if(withSolids)for(const [name,v] of Object.entries(layout.index))if(v.solids)solids.push(...page(name).meta.solids)
  const coarse=(x,z)=>sample(data,world,x,z)
  const earlier=inspect&&formation?.terrain?mineralFooting({area,scene,ground:height,detail:{page}}).height:undefined
  const footGrid={origin:world.grid.origin,step:scene.ground.step}
  return {world,layout,height,coarse,earlier,habitat,land,solids,canopy,held,footGrid}
}

export function explainPoint(env,x,z,layer,which){
  const {world:{grid:{width,length,origin:[ax,az]}},coarse,land,canopy}=env
  assert(point({x,z})&&inside([ax,az,ax+width,az+length],x,z),'Choose X and Z within the map')
  const result={x,z,ground:observe(env,0,x,z).value}
  if(env.earlier){
    // These are actual fitted elevation samples, distinct from the estimated
    // soil available to roots. Erosion can make the last difference negative.
    const mineral=env.earlier(x,z),surface=result.ground.elevation
    result.history={survey:coarse(x,z),mineral,surface,vegetationDelta:surface-mineral}
  }
  if(canopy&&land&&coarse){
    const grade=Math.hypot(coarse(x+.5,z)-coarse(x-.5,z),coarse(x,z+.5)-coarse(x,z-.5))
    const {centre,...site}=rooting(land,canopy)(x,z,grade)
    result.growth={canopy,source:'Estimated on the survey before planting. A ceiling in metres, subject to competition, exclusions and saved edits.',...site}
  }
  if(layer){
    const parsed=settingsFor(layer)
    function inspect(domain,spec){
      if(which&&which!==spec.id)return
      const attempts=[]
      const candidate=fit(domain,spec)({id:spec.id+'/probe',x,z},attempts)
      const row={id:spec.id,scope:'Local fit before competition',attempts}
      if(typeof candidate==='string')row.rejected=candidate
      else row.site=candidate
      if(parsed.layers)result.layers.push(row)
      else result.layer=row
      return Boolean(which)
    }
    if(parsed.layers){
      result.layers=[]
      assert(!which||parsed.layers.some(v=>v.id===which),'Unknown layer '+which)
      const bounds=[x,z,Math.min(x+.01,ax+width),Math.min(z+.01,az+length)]
      solve(env,layer,parsed,bounds,inspect)
    }else{
      assert(!which||parsed.id===which,'Unknown layer '+which)
      inspect(env,parsed)
    }
  }
  return JSON.parse(JSON.stringify(result,(_,v)=>typeof v==='number'?rounded(v,5):v))
}

export function why(base,id,x,z,layer,which){
  const survey=productsFor(base,id)
  const env=openSurvey(survey,Boolean(layer),true)
  return {world:id,area:survey.build.area,...explainPoint(env,x,z,layer,which)}
}

export async function place(base,id,spec,bounds,{map=false}={}){
  const settings=settingsFor(spec),survey=productsFor(base,id),{build}=survey
  const key=stamp([build.area,settings,bounds??null,...['placement.mjs','ramble.mjs','siting.mjs','neighbours.mjs','formation.mjs','patch.mjs','land.mjs','site-stream.mjs','field.mjs','read.mjs','survey.mjs','math.mjs','pages.mjs',
    '../world/habitat.mjs','../world/terrain.mjs','../../viewers/grove/relief.js'].map(n=>fileHash(join(tools,n)))])
  const out=join(base,'placement',id,settings.id+'-'+key)
  let env
  const result=await publish(out,async dir=>{
    env=openSurvey(survey)
    const {layout}=env
    const report=solve(env,spec,settings,bounds)
    const groups=new Map(),files={},cells=[]
    for(const s of report.sites){
      const k=cellKey(...cellAt(layout,s.x,s.z))
      if(!groups.has(k))groups.set(k,[])
      groups.get(k).push(s)
    }
    for(const k of [...groups.keys()].sort()){
      const {x,z,w,h}=layout.index[k],items=groups.get(k)
      const file='cell-'+k+'.json'
      save(join(dir,file),items)
      files[file]=fileHash(join(dir,file))
      cells.push({key:k,bounds:[x,z,x+w,z+h],count:items.length,file,sha256:files[file]})
    }
    const binding=({id,asset,radius,forms,waterAccess,near})=>({id,asset,radius,waterAccess,near,
      alternatives:forms.length?forms.map(f=>f.asset):undefined})
    const header=settings.layers?{schema:2,id:settings.id,layers:settings.layers.map(binding)}:{schema:1,...binding(settings)}
    save(join(dir,'index.json'),{...header,world:id,area:build.area,bounds:report.bounds,space:'metres, Y up, XZ half-open, yaw in degrees from -Z toward +X',cells})
    files['index.json']=fileHash(join(dir,'index.json'))
    copyFileSync(join(tools,'site-stream.mjs'),join(dir,'sites.mjs'))
    files['sites.mjs']=fileHash(join(dir,'sites.mjs'))
    const counts=new Map()
    for(const s of report.sites){
      const asset=s.asset??settings.asset
      counts.set(asset,(counts.get(asset)??0)+1)
    }
    return {key,area:build.area,layer:settings.id,assets:Object.fromEntries(counts),sites:report.sites.length,cells:cells.length,rejected:report.rejected,files}
  })
  const {layer,sites,assets,cells,rejected}=result
  const review=map?await (await import('./site-map.mjs')).siteMap(out,()=>env??openSurvey(survey,false),result):undefined
  return {out,layer,sites,assets,cells,rejected,review}
}

// For an interaction, being near a stream is insufficient. Search around
// the local fall line for a usable contact and a clear way to back out.
// The approach is sampled support, never a promise of global pathfinding.
function waterEdge(world,height,solids,{waterAccess,radius,filters},grid){
  const {approach,reach,depth,drop,wadingDepth}=waterAccess
  const {origin:[l,t],width,length}=world.grid
  const edge=(x,z)=>x<l+radius||x>=l+width-radius||z<t+radius||z>=t+length-radius
  const between=(v,[a,b])=>v>=a&&v<=b
  const stage=z=>section(world,z).stage
  const step=Math.min(.11,radius*.45),back=Math.ceil(approach/step),forward=Math.ceil(reach/step)
  // Radius covers the diagonal gaps between adjacent disk samples too.
  const blocked=obstacles(solids,Math.hypot(radius,step*.5))
  const maxGrade=filters.grade?.[1]??1
  const wade=wadingDepth===undefined?null:(x,z)=>stage(z)-height(x,z)<=wadingDepth
  const bearings=[0]
  for(let i=1;i<=12;i++){
    bearings.push(i*Math.PI/12)
    if(i<12)bearings.push(-i*Math.PI/12)
  }
  return (candidate,yaw,down)=>{
    const {x,y,z}=candidate
    function test(degrees){
      const theta=degrees*Math.PI/180,u=Math.sin(theta),v=-Math.cos(theta)
      const qx=x+reach*u,qz=z+reach*v,ax=x-approach*u,az=z-approach*v
      if(edge(qx,qz)||edge(ax,az))return
      const surface=stage(qz),wet=surface-height(qx,qz)
      if(wet<=0||!between(wet,depth)||!between(y-surface,drop))return
      // The bank cannot rise between the standing place and the water.
      for(let i=1;i<=forward;i++){
        const d=reach*i/forward,a=x+d*u,b=z+d*v
        if(blocked(a,b)||height(a,b)>y+.06)return
      }
      const last=[y,y,y]
      for(let i=0;i<=back;i++){
        const d=approach*i/back,a=x-d*u,b=z-d*v
        if(blocked(a,b))return
        for(let j=0;j<3;j++){
          const side=(j-1)*radius,px=a-side*v,pz=b+side*u,h=height(px,pz)
          if(h<stage(pz)||i&&Math.abs(h-last[j])>maxGrade*approach/back)return
          last[j]=h
        }
        if(Math.abs(last[0]-last[2])>2*radius*maxGrade)return
      }
      // Reaching across a submerged ledge is fine for a drink. Walking
      // there also needs continuous support and a shallow way back.
      if(wade&&(world.river.enabled===false||!footing(height,[ax,az],[qx,qz],radius,maxGrade,grid,wade)))return
      return {...candidate,yaw:degrees,access:{from:[ax,last[1],az].map(n=>rounded(n,6)),
        target:[qx,surface,qz].map(n=>rounded(n,6)),depth:rounded(wet,6)}}
    }
    if(yaw!=null)return test(yaw)
    for(const angle of bearings){
      const heading=rounded(((down+angle)*180/Math.PI+540)%360-180,3)
      const point=test(heading)
      if(point)return point
    }
  }
}

// A query makes offers. It never relocates or inserts a saved object.
// Verify the requested form against the pre-canopy ground, then check
// that there is still room in the current game.
function treeProbe(env,{tree,form,scale=1}){
  assert(form?.canopy&&tree.startsWith(env.canopy+'-')&&env.land&&env.coarse,'Choose an available canopy model in this world')
  assert(Number.isFinite(scale)&&scale>0,'Choose a positive scale')
  const trunk=form.radius*scale*1.16,top=form.height*scale
  const blocked=obstacles(env.solids,trunk)
  const capacity=rooting(env.land,env.canopy)
  const {coarse}=env
  function test({x,z}){
    const hit=blocked.hit(x,z)
    if(hit)return {rejected:'occupied',blocker:hit.id}
    const {value}=observe(env,trunk,x,z)
    if(value.trail<=0)return {rejected:'trail'}
    if(value.aboveWater<=0)return {rejected:'water'}
    const grade=Math.hypot(coarse(x+.5,z)-coarse(x-.5,z),coarse(x,z+.5)-coarse(x,z-.5))
    const q=capacity(x,z,grade)
    if(q.plate||q.rock?.distance<trunk)return {rejected:'stone',blocker:q.plate??q.rock.id}
    const {limit,limiting,survival}=q
    if(!survival||limit<top)return {rejected:limiting,limit,height:top}
    return {x,z,y:value.elevation,asset:tree,scale,height:top,limit,limiting,soilDepth:q.centre.soilDepth}
  }
  return {name:tree,test,spacing:Math.max(2*trunk,.67)}
}

// Compute all predecessors just once, with the usual edge halos. A
// proposal can displace an automatic peer. Same-layer pins have priority.
function layerProbe(env,{layer,which},bounds){
  const spec=settingsFor(layer)
  let probe
  function consider(domain,s){
    if(which&&s.id!==which)return
    const evaluate=fit(domain,s)
    const pin=obstacles(s.pins.map(p=>({...p,radius:0})),s.spacing)
    function test(p){
      const blocker=pin.hit(p.x,p.z)
      if(blocker)return {rejected:'pin',blocker:blocker.id}
      const result=evaluate(p)
      if(typeof result==='string')return {rejected:result}
      const {id,...site}=result
      return {asset:s.asset,radius:s.radius,...site}
    }
    probe={test,name:s.id,spacing:Math.max(.56,2*s.radius)}
    return true
  }
  if(spec.layers){
    assert(which,'Choose one layer from this plan')
    solve(env,layer,spec,bounds,consider)
  }else consider(env,spec)
  assert(probe,'Unknown layer '+which)
  return probe
}

export function nearby(env,x,z,within,target){
  const {grid:{width,length,origin:[ax,az]}}=env.world
  const extent=[ax,az,ax+width,az+length]
  assert(point({x,z})&&inside(extent,x,z),'Choose X and Z within the map')
  assert(Number.isFinite(within)&&within>0,'Choose a positive search distance in metres')
  const bounds=[Math.max(ax,x-within),Math.max(az,z-within),Math.min(x+within,ax+width),Math.min(z+within,az+length)]
  const {name,test,spacing}=target.tree?treeProbe(env,target):layerProbe(env,target,bounds)
  const rings=Math.min(48,Math.max(2,Math.ceil(within/.19))),step=within/rings
  const refused={},options=[]
  let requested,tested=0
  for(let k=0;k<=rings;k++){
    const count=k?Math.ceil(TAU*k):1,phase=(k%2)*.5
    for(let i=0;i<count;i++){
      const a=TAU*(i+phase)/count
      const u=k?rounded(x+step*k*Math.cos(a),4):x,v=k?rounded(z+step*k*Math.sin(a),4):z
      if(!inside(extent,u,v)||Math.hypot(u-x,v-z)>within+.00008)continue
      const q=test({id:name+'/probe',x:u,z:v})
      if(!k)requested=q
      tested++
      if(q.rejected)refused[q.rejected]=(refused[q.rejected]??0)+1
      else options.push({...q,shift:Math.hypot(u-x,v-z)})
    }
  }
  const score=q=>q.shift-.21*within*(q.suitability??0)
  options.sort((a,b)=>score(a)-score(b)||a.x-b.x||a.z-b.z)
  const choices=[]
  for(const q of options){
    if(choices.some(p=>Math.hypot(q.x-p.x,q.z-p.z)<spacing))continue
    choices.push(q)
    if(choices.length===4)break
  }
  const result={for:name,x,z,within,step,tested,refused,requested,choices,
    scope:'Sampled local fit among existing solids and earlier layers. Verify gameplay and the rebuilt world before accepting. No edits made.'}
  return JSON.parse(JSON.stringify(result,(_,v)=>typeof v==='number'?rounded(v,5):v))
}

export function seek(base,id,x,z,within,target){
  const survey=productsFor(base,id),{build}=survey
  const env=openSurvey(survey)
  if(target.tree){
    assert(/^kit-[a-f0-9]{20}$/.test(build.kit))
    const dir=join(base,'products',build.kit)
    assert.equal(verify(dir).key,build.kit)
    target={...target,form:json(join(dir,'registry.json'))[target.tree]}
  }
  return {world:id,area:build.area,...nearby(env,x,z,within,target)}
}

