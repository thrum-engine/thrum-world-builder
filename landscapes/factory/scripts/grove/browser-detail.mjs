// The play area, physics and source pages belong to the game. Only the
// projection changes. Identical multipliers on all adjoining bands prevent
// accidental holes at their joins. Sort order is preserved for every part.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {json} from './files.mjs'
import {fit} from './outline.mjs'
const patterns={
  quality:{},
  // Fraction of purely decorative plants to retain, near band multiplier,
  // optional final reach multiplier. A collider never depends on the draw.
  balanced:{
    sorrel:[.7,.67,.67],tuft:[.81,.81,.81],litter:[.7,.79,.79],salal:[1,.8,.86],
    rock:[1,.78,1],willow:[1,.81,.98],maple:[1,.73,.96],fern:[1,.83,.94],fir:[1,.79,1]
  },
  lean:{
    sorrel:[.38,.54,.48],tuft:[.57,.72,.69],litter:[.45,.65,.62],salal:[1,.67,.8],
    rock:[1,.64,.97],willow:[1,.62,.94],maple:[1,.55,.94],fern:[.93,.7,.88],fir:[1,.69,1]
  }
}
// Quality spends triangles where the last silhouette change would be
// legible. Work in the same 720p / 58 degree reference as the Thrum
// adapter. At higher resolution each switch then moves farther away.
// Live render scale is fixed for this profile in the example game.
const visibility={
  // family     final height in pixels, height at last simplification
  tuft:[5,21],sorrel:[7.5,23],salal:[10,36],fern:[8,33],glass:[8,29],
  rock:[8,40],flower:[7,27],stump:[12,47]
}
// A low, broad stone can disappear with a much larger footprint than
// a tall, sparse tuft at the same projected height. Use the actual
// exported silhouettes (including cutouts) from every inspection angle.
// Impostors have their own final band and must meet the mesh exactly.
export function exitAreas(registry,profiles){
  const areas=new Map()
  for(const [id,{levels,canopy}] of Object.entries(registry)){
    if(canopy)continue
    const views=profiles.connectivity[id]
    assert(views?.length===levels.length,'Missing visibility evidence for '+id)
    const metres=fit(levels).span/96
    for(const [i,l] of levels.entries()){
      const area=Math.max(...views[i].views.map(s=>s.pixels))*metres*metres
      assert(Number.isFinite(area)&&area>0,'Invalid coverage for '+l.name)
      areas.set(l.name,area)
    }
  }
  return areas
}

export function detailAreas(kit,variant){
  if(variant!=='quality')return
  return exitAreas(json(join(kit,'registry.json')),json(join(kit,'profiles.json')))
}

const focal=360/Math.tan(29*Math.PI/180)
function qualityRanges(family,rows,areas,limit){
  const px=visibility[family]
  const end=rows.reduce((a,b)=>a.band[3]>=b.band[3]?a:b)
  const name=/^mesh-([a-z0-9]+-\d+-\d+)(?:-|$)/.exec(end.mesh)?.[1]
  const area=areas?.get(name)??0
  if(!px&&!area)return d=>d
  const ends=Array.from(new Set(rows.map(d=>d.band[3]))).sort((a,b)=>a-b)
  const h=rows[0].band[0],pixels=h*360/Math.tan(29*Math.PI/180)
  const exit=Math.max(pixels/(px?.[0]??Infinity),focal*Math.sqrt(area/limit))
  const result=new Map([[0,0]])
  let previous=0
  for(const [i,d] of ends.entries()){
    const last=ends.length-i
    // Keep an articulated grass stand through the first metres. A crossed
    // proxy there can replace a ribbon by a wall of colour in a single step.
    const extra=last===1?exit:last===2&&px&&family!=='rock'?pixels/px[1]:0
    const base=last>1&&family==='tuft'?d*1.14:d
    previous=Math.max(extra,base,previous+.001)
    result.set(d,previous)
  }
  return d=>result.get(d)??d
}
function sample(bytes,start){
  // Instance keys are persistent SHA prefixes. Variation is independent of
  // play area, level, player position, edit order and material grouping.
  return bytes.readUInt32LE(start)/4294967296
}
export function webDetail(input,bytes,variant='full',areas,exitPixels=48){
  const references=rows=>rows.reduce((n,d)=>n+(d.bank?.[1]??0),0)
  assert(bytes.length%28===0,'Short plant record')
  const before=references(input)
  if(variant==='full')return {draws:input,bytes,summary:{variant,before,after:before}}
  assert(Object.hasOwn(patterns,variant),'Expected full, quality, balanced or lean')
  assert(Number.isFinite(exitPixels)&&exitPixels>=1,'Expected a positive pixel area for a final silhouette')
  const rules=patterns[variant],groups=new Map()
  for(const d of input){
    if(!d.bank||!d.band){assert(!d.bank);continue}
    const [start,n]=d.bank
    assert(Number.isSafeInteger(start)&&Number.isSafeInteger(n)&&start>=0&&n>=1&&(start+n)*28<=bytes.length)
    const group=groups.get(start)??{rows:[],count:0}
    group.rows.push(d)
    group.count=Math.max(group.count,n)
    groups.set(start,group)
  }
  const output=Buffer.alloc(bytes.length)
  let cursor=0
  const remain=new Map()
  for(const [start,{rows,count}] of groups){
    const type=rows[0].mesh.split('-')[1]
    assert(rows.every(d=>d.mesh.split('-')[1]===type),'Ambiguous plant key')
    const [keep,gain,horizon]=rules[type]??[1,1,1]
    const end=Math.max(...rows.map(d=>d.band[3]))
    const select=variant==='quality'?qualityRanges(type,rows,areas,exitPixels):null
    const offset=cursor
    const prefix=new Uint32Array(count+1)
    for(let i=0;i<count;i++){
      const index=(start+i)*28
      if(sample(bytes,index)<keep){
        assert(cursor*28<bytes.length)
        bytes.copy(output,28*cursor++,index,index+28)
      }
      prefix[i+1]=cursor-offset
    }
    for(const d of rows){
      const [h,p,low,high]=d.band
      // A stretched tier must include the same sites as the following
      // one if its radius outgrows the packed projection margin.
      const n=prefix[select&&select(high)>2.25*high?count:d.bank[1]]
      if(!n)continue
      const band=select?[h,p,select(low),select(high)]:[h,p,low*gain,high*(high===end?horizon:gain)]
      assert(band[2]<band[3])
      // At this tier sub-pixel meadow shadows cost more than the detail
      // they describe. Larger understory always remains a caster.
      const shadow=d.shadow&&!(h<.97&&type==='tuft'&&low>0)
      remain.set(d,{...d,band,bank:[offset,n],shadow})
    }
  }
  const draws=input.flatMap(d=>!d.bank?d:(remain.get(d)??[]))
  const summary={variant,before,after:references(draws),sites:bytes.length/28,retained:cursor}
  return {draws,bytes:output.subarray(0,cursor*28),summary}
}

// Inspection only. Clear live vegetation obscuring the recorded plant,
// keeping the same LOD ranges, physical terrain and all rigid surfaces.
// A packed range may be shared or truncated across materials, LODs and
// impostors. Map both endpoints through one prefix sum.
export function cutaway(scene,detail){
  const selection=scene.review?.cutaway
  if(!selection)return
  const {key,radius,closest=false}=selection
  assert(typeof closest==='boolean','Choose whether to fix the subject at its nearest available tier')
  assert(typeof key==='string'&&/^\d{1,20}$/.test(key)&&Number.isFinite(radius)&&radius>0&&radius<=16,
    'Select a traced key and a cutaway radius up to 16 m')
  const {bytes}=detail,n=bytes.length/28,needle=BigInt(key)
  assert(Number.isSafeInteger(n))
  const live=new Uint8Array(n)
  const runs=[...scene.draws,...scene.impostors??[]]
  for(const d of runs){
    if(!d.bank||/^mesh-(rock|column|stump)-/.test(d.mesh))continue
    const [start,count]=d.bank
    assert(Number.isSafeInteger(start)&&Number.isSafeInteger(count)&&start>=0&&count>0&&start+count<=n)
    live.fill(1,start,start+count)
  }
  let x,z,chosen=-1
  for(let i=0;i<n;i++){
    if(!live[i]||bytes.readBigUInt64LE(i*28)!==needle)continue
    assert(chosen<0,'Ambiguous cutaway key')
    chosen=i;x=bytes.readFloatLE(i*28+8);z=bytes.readFloatLE(i*28+16)
  }
  assert(chosen>=0,'Plant missing in this delivery or removed by the selected detail profile')
  // Closest is a diagnostic control. At a steep viewing angle a projected
  // pivot can go behind the eye while geometry is still in view. Separate
  // one plant from the ordinary bands and leave all other selection intact.
  const focus=closest?scene.draws.filter(d=>d.bank&&chosen>=d.bank[0]&&chosen<d.bank[0]+d.bank[1]):[]
  const low=Math.min(...focus.map(d=>d.band?.[2]??0))
  if(closest)assert(focus.length,'No drawable geometry on this plant')
  const remap=new Uint32Array(n+1),copy=Buffer.alloc(bytes.length)
  let end=0
  for(let i=0;i<n;i++){
    const p=i*28
    if(i===chosen?!closest:!live[i]||Math.hypot(bytes.readFloatLE(p+8)-x,bytes.readFloatLE(p+16)-z)>=radius){
      bytes.copy(copy,28*end++,p,p+28)
    }
    remap[i+1]=end
  }
  const rebase=list=>list.flatMap(d=>{
    if(!d.bank)return [d]
    const [j,count]=d.bank,length=remap[j+count]-remap[j]
    return length?[{...d,bank:[remap[j],length]}]:[]
  })
  scene.draws=rebase(scene.draws)
  if(scene.impostors)scene.impostors=rebase(scene.impostors)
  if(closest){
    const bank=[end,1]
    bytes.copy(copy,end*28,chosen*28,chosen*28+28)
    end++
    for(const {band,...d} of focus)if((band?.[2]??0)===low)scene.draws.push({...d,bank})
  }
  detail.bytes=copy.subarray(0,end*28)
  detail.draws=scene.draws
  scene.review.cutaway={key,radius,removed:n-end,groundCover:false,diagnostic:true,
    ...(closest?{closest:true,near:low,meshes:scene.draws.filter(d=>d.bank?.[0]===end-1).map(d=>d.mesh)}:{})}
  detail.summary.cutaway=scene.review.cutaway
}

// A view set is a camera-controlled experiment. Runtime adaptation would
// make one side blurrier simply because it has more vegetation to render.
// Keep adaptation for live play, ordinary inspections and timed walks.
export function browserScale({percent=100,adaptive=false},fixedViews=false){
  assert([50,67,75,85,100].includes(percent),'Invalid browser resolution')
  assert(!adaptive||percent===100,'Choose either adaptive or a fixed browser render percentage')
  return {percent,adaptive:Boolean(adaptive&&!fixedViews)}
}

// A session can try a smaller texture set on the same distribution. Let
// the game decide the ceiling, even for an external review settings file.
export function browserBudget(device,settings){
  assert(device,'Add a chrome device to grove.json for this game')
  if(settings?.textureMiB===undefined)return device
  const {textureMiB}=settings
  assert(Number.isSafeInteger(textureMiB)&&textureMiB>0&&textureMiB<=device.textureMiB,
    'Browser texture budget must be a positive whole MiB within the game allowance')
  return {...device,textureMiB}
}
