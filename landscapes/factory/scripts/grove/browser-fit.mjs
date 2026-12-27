// A fallback should spend its pixels where they are visible. A boulder
// uses one tile out of a whole set of stones. A nearby plant may have a
// full atlas to itself. Thin branches and the floor also survive scrutiny.
import assert from 'node:assert/strict'
import {requireValue} from './problems.mjs'
import {fitProfile,charge} from './surface-audit.mjs'
import {ATLAS_GROUPS} from './species-registry.mjs'
const priority={
  'alluvium':5.1,'alluvium-normal':4.2,'bark':4.46,'bark-normal':2.37,
  'scarp':3.94,'basalt':3.88,'stipe':4.25,'fork':3.97,'lamella':3.58,'pileus':3.89,'wax':3.1,
  'fine-soil':4.3,'fir':4.41,'sword':3.9,'vista':4.45,'maplefall':2.48,
  'willowfall':2.44,'maple':2.33,'verge':2.15,'willow':2.06,
  'blade-botanical':.474,'petal-botanical':1.87,'sorrel-botanical':1.32,
  'heartwood':1.14,'gneiss':1.3,'gneiss-normal':3.38,'basalt-normal':3.38,'cane':1.13,'culm':1.13,'salal':2.79,'sward':2.57,'underleaf':2.31,'drift':2.5,'windbreak':2.33,'moss':1.9,
  'pnw-leaves':3.85,'pnw-forbs':3.45,'pnw-bark':3.65,'pnw-bark-normal':2.35
}
export function identify(name){
  return name.replace(/(\.cutout|\.linear)?(\.map)?\.(jpg|png)$/,'')
}
function dynamicPriority(id){
  if(Object.hasOwn(priority,id))return priority[id]
  for(const group of Object.values(ATLAS_GROUPS)){
    if(group?.file&&identify(group.file)===id){
      return group.priority??(group.cutout?3.55:3.65)
    }
  }
  return undefined
}
export function boundProducts(files,draws){
  const textures=new Set(),meshes=new Set()
  for(const row of draws){
    if(row.mesh)meshes.add(row.mesh)
    for(const [mesh] of row.alternatives?.levels??[])meshes.add(mesh)
    for(const id of [row.color,row.mask,row.normal,row.orm,row.emissive,row.colour,row.data])if(id)textures.add(id)
  }
  const names=[]
  for(const f of files){
    if(f.endsWith('.glb')){
      if(meshes.delete(f.slice(0,-4)))names.push(f)
    }else if(textures.delete(identify(f)))names.push(f)
  }
  assert(!textures.size&&!meshes.size,'Missing bound resources '+[...textures,...meshes].slice(0,6).join(', '))
  return names
}
export function webFit(images,limit,quality=false){
  const budget=limit-images.length*16384
  requireValue(budget>0,'No browser texture budget after alignment','BUDGET_TEXTURE','browser/textureMiB',images.length*16384,
    limit,'Reduce the number of images to reserve alignment and upload space.',{unit:'bytes'})
  // Direction tables store integer tile boundaries. Shrinking just the
  // images here would move every crown onto a different view. Choose the
  // source atlas resolution when projecting the scene, before cooking.
  const fixed=images.filter(i=>['fir-colour','fir-shape','crown-colour','crown-shape'].includes(identify(i.name)))
  const pinned=fixed.reduce((n,i)=>n+charge(i.width,i.height,'RGBA8'),0)
  requireValue(pinned<=budget,'Reduce crown atlas size for this device','BUDGET_TEXTURE','browser/crowns',pinned,budget,
    'Reduce crown atlas size before projecting a new scene.',{unit:'bytes'})
  const textures=images.filter(i=>!fixed.includes(i)).map(item=>{
    const id=identify(item.name)
    // A vertex reads one texel. The master has one constant colour per
    // 4 x 4 compression block, so the portable profile can store a single
    // texel per block. Prove the equivalence on the delivered bytes.
    const p=dynamicPriority(id)??(id.endsWith('-breeze')?.12:/motion/.test(id)?.94:id.startsWith('bed-')?1.49:
      /botanical/.test(id)?1.67:/normal/.test(id)?1.41:1.55)
    return {...item,priority:p}
  })
  if(quality)return progressive(textures,fixed,pinned,budget)
  const plan=fitProfile(textures,budget-pinned,'RGBA8')
  for(const image of fixed)plan.levels[image.name]=0
  plan.limit=budget
  plan.total+=pinned
  plan.first+=pinned
  const between={}
  // Mip rounding can make peripheral terrain sharper than nearby tiles
  // (320 stays 320 when the central 512 steps down to 256). Respect the
  // original density order and spend the difference on visible foliage.
  const plates=textures.filter(t=>/^bed-\d+\.png$/.test(t.name)&&t.width===t.height)
  const widths=new Map()
  for(const {name,width} of plates){
    widths.set(width,Math.min(width>>plan.levels[name],widths.get(width)??Infinity))
  }
  let ceiling=Infinity
  for(const {name,width} of plates.sort((a,b)=>b.width-a.width)){
    const reduced=width>>plan.levels[name]
    ceiling=Math.min(ceiling,widths.get(width))
    if(reduced>ceiling){
      between[name]=[ceiling,ceiling]
      plan.total-=charge(reduced,reduced,'RGBA8')-charge(ceiling,ceiling,'RGBA8')
    }
  }
  // Improve strongly weighted silhouettes first, in blocks suitable for
  // all three cook formats.
  for(const image of textures.slice().sort((a,b)=>b.priority-a.priority)){
    const {name,priority:p}=image
    const k=plan.levels[name]
    if(!k||p<3.7||!name.endsWith('.cutout.png'))continue
    const w=image.width>>k,h=image.height>>k
    if(Math.min(w,h)<256||w%64||h%64)continue
    const before=charge(w,h,'RGBA8')
    for(const scale of [1.5,1.25]){
      const cost=charge(w*scale,h*scale,'RGBA8')-before
      if(plan.total+cost>budget)continue
      between[name]=[w*scale,h*scale]
      plan.total+=cost
      break
    }
  }
  // Both sides of a stem join use the same angular coordinate. Filtering
  // only the gill strip horizontally leaves a line of mismatched fibres.
  // Match their width when affordable and still halve the strip length.
  const stem=textures.find(v=>v.name==='stipe.jpg')
  const gill=textures.find(v=>v.name==='lamella.jpg')
  if(stem&&gill){
    const shift=plan.levels[gill.name],width=stem.width>>plan.levels[stem.name]
    const w=gill.width>>shift,h=gill.height>>shift
    const cost=charge(width,h,'RGBA8')-charge(w,h,'RGBA8')
    if(width>w&&width<=gill.width&&plan.total+cost<=budget){
      plan.total+=cost
      between[gill.name]=[width,h]
    }
  }
  // A plateau in terrain resolution can leave several MiB available.
  // Restore complete mip levels on narrow plant charts and the foreground
  // rock and root detail. Do not disturb the integer wind or crown lookup.
  for(const id of ['wax','basalt-normal','stipe-normal','culm','blade-botanical']){
    const image=textures.find(v=>identify(v.name)===id)
    if(!image||between[image.name])continue
    const {name,width:w,height:h}=image
    const level=plan.levels[name]
    if(!level||level<1||w<256||h<256)continue
    const target=level-1
    const cost=charge(w>>target,h>>target,'RGBA8')-charge(w>>level,h>>level,'RGBA8')
    if(plan.total+cost>budget)continue
    plan.total+=cost
    plan.levels[name]=target
  }
  return {...plan,between}
}

export function equalWeights(source,result,step){
  const n=1<<step
  const {width:w,height:h}=source.info
  const {width,height}=result.info
  assert(w===width*n&&h===height*n&&step<=2,'Wind lookup dimensions changed')
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const a=source.info.channels*(x+y*w)
    const b=result.info.channels*((x>>step)+(y>>step)*width)
    if(source.data[a]!==result.data[b]||source.data[a+1]!==result.data[b+1])
      throw Error('Wind lookup changed at texel '+x+', '+y)
  }
  return w*h
}

// The current draw probe reports base and detail textures together. The
// crown probe has its own count. Wind masks are in the publication but
// missing from both counters. Charge unique IDs even across usage roles.
export function textureUse(draws,images,plan,mode='RGBA8'){
  const uses=new Map(),table={material:0,crown:0,motion:0}
  const mark=(id,role)=>{if(id&&!uses.has(id))uses.set(id,role)}
  for(const d of draws)for(const id of [d.color,d.normal,d.orm,d.emissive])mark(id,'material')
  for(const d of draws){mark(d.colour,'crown');mark(d.data,'crown')}
  for(const d of draws)mark(d.mask,'motion')
  for(const {name,width,height} of images){
    const type=uses.get(identify(name))
    if(!type)continue
    uses.delete(identify(name))
    const shift=plan?.levels[name]??0
    const [w,h]=plan?.between?.[name]??[width>>shift,height>>shift]
    table[type]+=charge(w,h,mode)
  }
  assert(!uses.size,'Incomplete texture inventory')
  return table
}
export function residentEstimate(draw,table){
  const reported=draw.drawResidency?.textures??null
  const crown=draw.impostorBytes??null
  const result={reported,crown}
  if(!table||reported==null)return result
  const {material,motion}=table
  // Keep the measurements separate. If the engine adds a unified counter,
  // don't add the atlases or the masks again.
  const expected=material+table.crown+motion
  const observed=reported+(crown??0)
  const unified=reported>=expected
  const pending=observed<expected
  return {...result,expected,motionPayload:motion,estimate:unified?reported:
    Math.max(expected,observed+(pending?motion:0))}
}


// Use one deterministic reduction order for the full range of budgets.
// A larger ceiling simply stops earlier. That prevents a new ground mip
// from taking detail away from a tree when the player raises quality.
function progressive(textures,fixed,pinned,limit){
  const mode='RGBA8',groups=new Map(),levels={},between={}
  const plate=q=>/^bed-\d+\.png$/.test(q.name)
  const cost=size=>charge(size[0],size[1],mode)
  const first=pinned+textures.reduce((n,t)=>n+charge(t.width,t.height,mode),0)
  for(const image of textures){
    const {name,width:w,height:h}=image
    const id=identify(name)
    // The two sides of the living collar share an angular coordinate.
    // Deliver both at the same width, including fractional reductions.
    const key=plate(image)?'terrain':/^(stipe|lamella)$/.test(id)?'stem':id
    const sizes=[[w,h]]
    if(id.endsWith('-breeze')){
      for(let i=1;i<=2&&!(w%(1<<i)||h%(1<<i));i++)sizes.push([w>>i,h>>i])
    }else if(!name.includes('.linear.')&&Math.min(w,h)>=128){
      // Every step is sampled from the original in linear light. Prefer
      // multiples of 16 for block compression, preserving aspect exactly.
      for(let den=16;Math.min(w,h)*8/den>=64;den*=2){
        for(let i=15;i>=8;i--){
          const a=w*i/den,b=h*i/den
          if(a%16||b%16)continue
          sizes.push([a,b])
        }
      }
    }else{
      // Packed data and tangent normals need the real mip filter.
      for(let d=2;!(w%d||h%d)&&Math.min(w,h)/d>=64;d*=2)sizes.push([w/d,h/d])
    }
    const group=groups.get(key)??{key,priority:0,items:[]}
    group.priority=Math.max(group.priority,image.priority)
    group.items.push({name,sizes,index:0})
    groups.set(key,group)
  }
  const ladder=[...groups.values()].sort((a,b)=>a.key<b.key?-1:a.key>b.key?1:0)
  for(const row of fixed)levels[row.name]=0
  let total=first
  while(total>limit){
    let best,score=Infinity
    for(const g of ladder){
      const size=i=>i.sizes[i.index][0]
      const max=Math.max(...g.items.map(size))
      const leaders=g.items.filter(i=>size(i)===max)
      if(leaders.some(i=>i.index+1>=i.sizes.length))continue
      const next=Math.max(...g.items.map(i=>i.sizes[i.index+(size(i)===max?1:0)][0]))
      if(g.key==='terrain'&&leaders.some(i=>i.sizes[i.index+1][0]<next)){
        // Coarser ground plates can start at a non-power-of-two width.
        // Align the centre to that width before shrinking either again.
        for(const i of leaders)if(i.sizes[i.index+1][0]<next)i.sizes.splice(i.index+1,0,[next,next])
      }
      const [w,h]=leaders[0].sizes[leaders[0].index]
      const price=g.priority/Math.sqrt(w*h)
      if(price<score){score=price;best=leaders}
    }
    requireValue(best,'The minimum texture set is too large for this profile','BUDGET_TEXTURE','browser/textureMiB',
      total,limit,'Use fewer maps or reduce the study area.',{unit:'bytes'})
    for(const entry of best){
      const {sizes,index:k}=entry
      total-=cost(sizes[k])-cost(sizes[k+1])
      entry.index++
    }
  }
  for(const {items} of ladder)for(const {name,index,sizes} of items){
    const [w,h]=sizes[index],[x,y]=sizes[0]
    const step=Math.ceil(Math.log2(x/w))
    levels[name]=step
    if(w*(1<<step)!==x||h*(1<<step)!==y)between[name]=[w,h]
  }
  return {levels,between,limit,total,first,mode}
}
