// Compare the previous and current choice of geometry at the SAME eye.
// The visible delta is given by the identity of the nearest site, after
// testing against everything unchanged. No colour or lighting heuristic.
import {join,resolve,relative} from 'node:path'
import {existsSync} from 'node:fs'
import {publish,json,stamp,fileHash,save} from './files.mjs'
import {recordedPath} from './continuity.mjs'
import {registry,captureKey,switches} from './workload.mjs'
import {requireValue} from './problems.mjs'

const round=n=>+n.toFixed(4)
const byPixels=(a,b)=>b.pixels-a.pixels
const empty=()=>({pixels:0,gain:0,loss:0,kept:0})
const tier=names=>!names.length?'none':names[0].startsWith('crown-')?'crown':/^mesh-[a-z0-9]+-\d+-(\d+)-/.exec(names[0])?.[1]??'rigid'

export function difference({old,next,common,ids,w,h}){
  let pixels=0
  const delta=new Map()
  function count(key,i,field){
    let d=delta.get(key)
    if(!d){
      d={...ids.get(key),...empty(),bounds:[w,h,0,0]}
      delta.set(key,d)
    }
    d[field]++
    if(field==='kept')return
    const a=d.bounds,x=i%w,y=Math.floor(i/w)
    if(x<a[0])a[0]=x
    if(y<a[1])a[1]=y
    if(x>a[2])a[2]=x
    if(y>a[3])a[3]=y
    d.pixels++
  }
  for(let i=0;i<w*h;i++){
    const depth=common.depth[i]
    const before=old.depth[i]>depth?old.owner[i]:0
    const after=next.depth[i]>depth?next.owner[i]:0
    if(before===after){
      if(after)count(after,i,'kept')
      continue
    }
    pixels++
    if(before)count(before,i,'loss')
    if(after)count(after,i,'gain')
  }
  const changes=[...delta.values()].filter(d=>d.pixels).sort(byPixels)
  return {pixels,changes}
}

const note='At each submitted pose the two passes use the same camera and render size. Only geometry selection changes. Count pixels whose nearest placement changed, including source cutouts, distant crowns reconstructed from their direction and depth atlas, and depth from other geometry. Two changing sites that exchange a pixel receive a loss and a gain. The frame total counts that pixel once. At rest without colour, wind, shadows, filtering, jitter, streamed debris, grass blades, fog or water. These estimates locate cuts for visual review. Times use the recorded motion clock.'
function peak(rows,d){
  if(rows.length>=12&&rows.at(-1).pixels>=d.pixels)return
  rows.push(d);rows.sort(byPixels)
  if(rows.length>12)rows.pop()
}
// A sightline can name a plant that never appears among the top cuts.
// Validate the full 64-bit key against the examined delivery first. A
// missing plant must not look like a successful zero-pixel comparison.
export function trackSite(scene,records,site){
  if(site===undefined)return
  requireValue(typeof site==='string'&&/^(0|[1-9]\d{0,19})$/.test(site)&&BigInt(site)<(1n<<64n),
    'Expected a decimal placement key','INVALID_ARGUMENT','--site',site,null,
    'Use a plant key from trace or switches.json. Draw ordinals are local to one scene.')
  const key=BigInt(site),slots=[]
  for(let i=0;i<records.length;i+=28)if(records.readBigUInt64LE(i)===key)slots.push(i/28)
  const bound=d=>d.bank&&slots[0]>=d.bank[0]&&slots[0]<d.bank[0]+d.bank[1]
  requireValue(slots.length===1&&(scene.draws.some(bound)||scene.impostors?.some(bound)),
    'Expected one active placement in the examined scene','SITE_UNAVAILABLE','--site',site,null,
    'Check the placement key, world, retained delivery and device detail settings.')
  return {site,pixels:0,events:0,peak:null}
}

export async function evaluate(take,path,site){
  const {scene,folder,source}=take
  const reg=registry(scene,folder,source)
  const tracked=trackSite(scene,reg.records,site)
  await reg.inventory()
  const byFamily={},timeline=[],peaks=[],cache={old:{},next:{},common:{}}
  let total=0
  for(let i=1;i<path.length;i++){
    const s=path[i],p=path[i-1]
    if(i%120===0)console.error('Compared '+i+' of '+(path.length-1)+' frame pairs')
    const {w,h,...views}=switches(scene,reg,s,p,cache)
    const {pixels,changes}=difference({...views,w,h})
    const t={frame:s.frame,previous:p.frame,second:round(s.second),w,h,rescale:p.height!==h}
    if(tracked){
      const event=changes.find(c=>c.site===site)
      t.sitePixels=event?.pixels??0
      if(event){
        tracked.events++
        tracked.pixels+=event.pixels
        if(!tracked.peak||event.pixels>tracked.peak.pixels)tracked.peak={...t,...event}
      }
    }
    total+=pixels
    timeline.push({...t,pixels,sites:changes.length})
    if(pixels)peak(peaks,{...t,pixels,first:changes[0]})
    for(const c of changes){
      const o=byFamily[c.family]??={...empty(),events:0,peaks:[],levels:{}}
      const kind=tier(c.from)+'-'+tier(c.to)
      const band=o.levels[kind]??={...empty(),events:0,max:0}
      if(c.pixels>band.max){
        band.max=c.pixels
        band.peak={...t,...c}
      }
      for(const score of [o,band]){
        score.events++
        for(const field of ['pixels','loss','gain','kept'])score[field]+=c[field]
      }
      peak(o.peaks,{...t,...c})
    }
  }
  return {byFamily,peaks,timeline,frames:path.length,changed:total,tracked}
}

export async function switchReport(base,dir,against,range,site){
  const {world,delivery,take,path,source,recording,selection}=recordedPath(base,dir,against,range)
  const motion=relative(join(base,'checks',world,'_'),resolve(source))
  const key=stamp([captureKey(take,['switches','crown-samples']),recording,delivery,path,motion,selection,site])
  const foliageReplay=take.scene.foliageReplay??'planar'
  const method=note+(foliageReplay==='planar'?' Uses legacy camera depth and render scale.':
    ' Uses radial distance at a fixed 720-pixel reference height, dithered mesh transitions and terminal fading. Held views show the isolated endpoints, which can differ much more than two adjacent frames.')
  const out=join(base,'checks',world,'switches-'+key),cached=existsSync(out)
  await publish(out,async d=>{
    const report=await evaluate(take,path,site)
    const {byFamily,peaks}=report,files={}
    save(join(d,'switches.json'),{world,delivery,recording,foliageReplay,selection,note:method,...report})
    files['switches.json']=fileHash(join(d,'switches.json'))
    const focus=report.tracked?.peak
    const frames=[...new Set([...(focus?[focus]:[]),...peaks.slice(0,6),...Object.values(byFamily).map(o=>o.peaks[0])].map(e=>e.frame))]
    if(frames.length){
      save(join(d,'views.json'),{world,motion,recording,frames:frames.slice(0,60)})
      for(const [family,{peaks:[p]}] of Object.entries(byFamily)){
        if(!/^[a-z][a-z0-9-]+$/.test(family))continue
        for(const [side,meshes] of [['before',p.from],['after',p.to]]){
          const name=family+'-'+side+'.json'
          save(join(d,name),{world,motion,recording,frames:[p.frame],hold:{site:p.site,meshes}})
          files[name]=fileHash(join(d,name))
        }
      }
      files['views.json']=fileHash(join(d,'views.json'))
    }
    return {key,files}
  })
  const {byFamily,peaks,frames,changed,tracked}=json(join(out,'switches.json'))
  const families=Object.entries(byFamily).map(([name,{pixels,events,peaks:[p]}])=>
    ({name,pixels,events,peak:p.pixels,frame:p.frame})).sort(byPixels)
  return {out,cached,world,frames,changed,selection,tracked,foliageReplay,families,peaks:peaks.slice(0,3),note:method}
}

