// Compare the result a player interacts with. A changed page digest can just
// mean a material or a prototype index was added. Compare stable IDs and
// packed transforms, bounded by one pair of pages at a time.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {json,fileHash,save} from './files.mjs'
import {history} from './stand-review.mjs'
import {stride} from './stream.mjs'
import {loadPage} from './read.mjs'

const label=id=>({id,added:0,removed:0,changed:0,unchanged:0,examples:[]})
// Report the actual edit to a placement. A small adjustment in the soil
// and moving a plant to another bank both change the raw record.
const fields=[['x',0],['height',4],['z',8],['yaw',12],['scaleX',16,4096],['scaleY',18,4096],
  ['scaleZ',20,4096],['tiltX',22,16384],['tiltZ',24,16384],['tone',26,128],['range',27,128]]
export function edits(old,a,now,b,was,next){
  const list=[]
  for(const [name,k,scale] of fields){
    const read=(bytes,i)=>!scale?bytes.readFloatLE(i):scale===4096?bytes.readUInt16LE(i)/scale:
      scale===16384?bytes.readInt16LE(i)/scale:bytes[i]/scale
    const x=read(old,a+k),y=read(now,b+k)
    if(!Object.is(x,y))list.push([name,y-x])
  }
  if(was!==next)list.push(['variant'])
  if(old.readUInt16LE(a+30)!==now.readUInt16LE(b+30))list.push(['reserved'])
  if(old.readBigUInt64LE(a+32)!==now.readBigUInt64LE(b+32))list.push(['key'])
  return list
}
function note(o,changes,id){
  const values=o.fields??={}
  for(const [name,d] of changes){
    const r=values[name]??={count:0}
    r.count++
    if(d==null)continue
    if(r.maxAbs==null||Math.abs(d)>r.maxAbs){r.maxAbs=Math.abs(d);r.site=id}
    r.min=Math.min(d,r.min??d);r.max=Math.max(d,r.max??d)
  }
}
function snapshot(dir){
  const data=json(join(dir,'manifest.json'))
  const {stream,layout}=data
  function page(id){
    if(id==='horizon'){
      const ids=json(join(dir,'placement-ids.json'))
      return {meta:{ids},points:readFileSync(join(dir,'placements.bin'))}
    }
    return loadPage(dir,layout.index[id])
  }
  const record=data.ground?.formation
  let old
  if(record?.ids){
    const path=join(dir,'formation-ids.json')
    assert.equal(fileHash(path),record.ids,'Changed mineral membership')
    old=new Set(json(path))
    assert.equal(old.size,record.count,'Repeated or missing mineral ID')
  }
  return {dir,layout,names:stream.names,ground:data.ground,page,old}
}
export function compare(before,after,{populations=false}={}){
  const a=snapshot(before),b=snapshot(after)
  assert.deepEqual([a.layout.origin,a.layout.size],[b.layout.origin,b.layout.size],'Different page grids')
  const rows=new Map(),all=label('total')
  const variants=populations?[{},{}]:undefined
  const packed=a.old&&b.old?label('formation'):undefined
  function account(action,asset,id){
    const kind=asset.split('-')[0]
    if(!rows.has(kind))rows.set(kind,label(kind))
    const row=rows.get(kind)
    row[action]++;all[action]++
    if(packed){
      const was=action!=='added'&&a.old.has(id),is=action!=='removed'&&b.old.has(id)
      if(was||is){
        const what=was&&is?action:was?'removed':'added'
        packed[what]++
        if(what!=='unchanged'&&packed.examples.length<4)packed.examples.push({action:what,id})
      }
    }
    if(action!=='unchanged'&&row.examples.length<4)row.examples.push({action,id})
    return row
  }
  const bytes=v=>Buffer.from(v.buffer,v.byteOffset,v.byteLength)
  const pages=Object.keys(a.layout.index).sort()
  assert.deepEqual(pages,Object.keys(b.layout.index).sort(),'Different world extent')
  let matchingHeightPages=0,matchingGroundPages=0,unchangedPages=0
  for(const key of ['horizon',...pages]){
    const p=a.page(key),q=b.page(key)
    const old=bytes(p.points),now=bytes(q.points)
    if(key!=='horizon'){
      if(bytes(p.heights).equals(bytes(q.heights)))matchingHeightPages++
      if(bytes(p.surface).equals(bytes(q.surface)))matchingGroundPages++
    }
    const asset=(src,names,k)=>names[src.readUInt16LE(k+28)]
    if(populations){
      // Older editions may not have recorded prototype counts. Recover
      // both sides while these same pages are already resident for diff.
      function tally(list,buffer,names){
        for(let i=0;i<buffer.length;i+=stride){
          const id=asset(buffer,names,i)
          assert(id,'Unknown variant in placement page')
          list[id]=(list[id]??0)+1
        }
      }
      tally(variants[0],old,a.names)
      tally(variants[1],now,b.names)
    }
    const remaining=new Map(p.meta.ids.map((id,i)=>[id,i*stride]))
    assert.equal(p.meta.ids.length,remaining.size)
    let change=false
    for(const [i,id] of q.meta.ids.entries()){
      const k=i*stride,prev=remaining.get(id),next=asset(now,b.names,k)
      if(prev==null){account('added',next,id);change=true;continue}
      remaining.delete(id)
      const same=asset(old,a.names,prev)===next&&
        old.compare(now,k,k+28,prev,prev+28)===0&&
        old.compare(now,k+30,k+stride,prev+30,prev+stride)===0
      if(!same)change=true
      const row=account(same?'unchanged':'changed',next,id)
      if(!same){
        const changes=edits(old,prev,now,k,asset(old,a.names,prev),next)
        assert(changes.length,'Unclassified placement difference')
        note(row,changes,id);note(all,changes,id)
      }
    }
    for(const [id,index] of remaining)account('removed',asset(old,a.names,index),id)
    if(!change&&!remaining.size&&key!=='horizon')unchangedPages++
  }
  const strata=history(before,after,a.ground,b.ground)
  if(packed){
    assert.equal(packed.unchanged+packed.changed+packed.removed,a.old.size,'Older features missing in the first delivery')
    assert.equal(packed.unchanged+packed.changed+packed.added,b.old.size,'Older features missing in the second delivery')
    strata.packed=packed
  }
  return {before,after,...(populations?{populations:variants}:{}),history:strata,matchingSurvey:fileHash(join(a.dir,'heights.f32'))===fileHash(join(b.dir,'heights.f32')),
    pages:pages.length,matchingHeightPages,matchingGroundPages,unchangedPages,totals:all,
    families:Object.fromEntries([...rows.entries()].sort(([a],[b])=>a<b?-1:1)),
    notes:'Moves across page boundaries count as a removal and an addition. A prototype revision with the same name is a separate asset change.'}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [a,b,file]=process.argv.slice(2)
  assert(a&&b,'Provide two area directories and optional report.json')
  const report=compare(a,b)
  if(file)save(file,report)
  console.log(JSON.stringify(report.totals))
}
