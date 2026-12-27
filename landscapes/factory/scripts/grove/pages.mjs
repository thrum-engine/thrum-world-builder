import {decode,stride} from './stream.mjs'

// Shared wire format, metres and Y up. Metadata uses UTF-8. Numeric arrays
// are little endian. One guard sample around each edge supports centred normals.
const magic=0x32565247 // GRV2
export function pack(meta,points,heights,surface){
  const json=new TextEncoder().encode(JSON.stringify(meta))
  const size=16+4*Math.ceil(json.length/4)
  const a=new Uint8Array(size+points.byteLength+heights.byteLength+surface.byteLength)
  const v=new DataView(a.buffer)
  for(const [i,n] of [magic,json.length,points.byteLength,heights.length].entries())v.setUint32(4*i,n,true)
  a.set(json,16);a.set(points,size)
  a.set(new Uint8Array(heights.buffer,heights.byteOffset,heights.byteLength),size+points.byteLength)
  a.set(surface,size+points.byteLength+heights.byteLength)
  return a
}
export function unpack(bytes){
  const view=new DataView(bytes)
  if(view.getUint32(0,true)!==magic)throw Error('Unknown world page')
  const n=view.getUint32(4,true),m=view.getUint32(8,true),h=view.getUint32(12,true)
  const start=16+Math.ceil(n/4)*4
  if(start+m+8*h!==bytes.byteLength||m%stride!==0)throw Error('Truncated world page')
  const meta=JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,16,n)))
  if(meta.ids.length!==m/stride||meta.nx*meta.nz!==h)throw Error('Page count mismatch')
  const heights=new Float32Array(bytes,start+m,h)
  const surface=new Uint8Array(bytes,start+m+4*h,4*h)
  const points=new Uint8Array(bytes,start,m)
  const records=(names,first=0,count=meta.ids.length)=>{
    const from=start+stride*first
    if(first<0||first+count>meta.ids.length)throw Error('Invalid cell span')
    const rows=decode(bytes.slice(from,from+count*stride),names)
    rows.forEach((p,i)=>{p.id=meta.ids[first+i]})
    return rows
  }
  return {meta,points,heights,surface,records}
}
export const cellKey=(a,b)=>a+'-'+b
export function cellAt(layout,x,z){
  const {size,origin,columns,rows}=layout
  const i=Math.floor((x-origin[0])/size),j=Math.floor((z-origin[1])/size)
  return [Math.max(0,Math.min(columns-1,i)),Math.max(0,Math.min(rows-1,j))]
}
export function windowKeys(layout,x,z,radius=2){
  const [a,b]=cellAt(layout,x,z)
  const cells=[]
  for(let i=Math.max(0,a-radius);i<=Math.min(a+radius,layout.columns-1);i++){
    for(let j=Math.max(0,b-radius);j<=Math.min(b+radius,layout.rows-1);j++){
      const d=(layout.origin[0]+(i+.5)*layout.size-x)**2+(layout.origin[1]+(j+.5)*layout.size-z)**2
      cells.push({key:cellKey(i,j),d})
    }
  }
  return cells.sort((p,q)=>p.d-q.d).map(c=>c.key)
}
// Admission is atomic. Keep the 5x5 active cells until a whole new window is
// ready. Observed motion may warm a leading row, never change the placement.
// Independent epochs keep slow network replies from winning a later teleport.
export function resident(layout,fetchCell,hooks={}){
  const cells=new Map(),pending=new Map(),ready=new Map()
  const metrics={requests:0,bytes:0,evicted:0,admitted:0,peak:0,failed:0,aborted:0,
    peakStaged:0,warmed:0,hits:0,activeRaw:0,peakActiveRaw:0,peakStagedRaw:0}
  let epoch=0,center=null,target=null,busy=false,warming=null
  let lastX=NaN,lastZ=NaN
  const keyAt=(x,z)=>cellKey(...cellAt(layout,x,z))
  const raw=list=>Array.from(list).reduce((a,b)=>a+layout.index[b].raw,0)
  function trim(keys){
    for(const [key,request] of pending)if(!keys.has(key)){
      pending.delete(key);request.abort.abort();metrics.aborted++
    }
    for(const key of ready.keys())if(!keys.has(key))ready.delete(key)
  }
  function get(key){
    if(cells.has(key))return cells.get(key)
    if(ready.has(key)){metrics.hits++;return ready.get(key)}
    if(pending.has(key))return pending.get(key).promise
    const info=layout.index[key]
    metrics.requests++
    const abort=new AbortController()
    const promise=Promise.resolve().then(()=>fetchCell(info,key,abort.signal)).then(value=>{
      if(value.meta.key!==key)throw Error('Wrong page delivered for '+key)
      metrics.bytes+=info.bytes
      return value
    }).finally(()=>{if(pending.get(key)?.promise===promise)pending.delete(key)})
    pending.set(key,{promise,abort})
    return promise
  }
  function predict(x,z){
    const dx=x-lastX,dz=z-lastZ,d=Math.hypot(dx,dz)
    lastX=x;lastZ=z
    if(!center||busy||!(d>.0001&&d<2))return
    const ahead=Math.min(layout.size*.25,6)
    const a=x+dx*ahead/d,b=z+dz*ahead/d
    const id=keyAt(a,b)
    if(id===warming||id===center)return
    warming=id
    const keys=new Set(windowKeys(layout,a,b).filter(k=>!cells.has(k)))
    trim(keys)
    for(const key of keys){
      if(ready.has(key))continue
      Promise.resolve(get(key)).then(page=>{
        if(warming!==id||cells.has(key))return
        ready.set(key,page);metrics.warmed++
        metrics.peakStaged=Math.max(metrics.peakStaged,ready.size)
        metrics.peakStagedRaw=Math.max(metrics.peakStagedRaw,raw(ready.keys()))
      }).catch(()=>{}) // speculative misses are retried on actual demand
    }
  }
  const OK=Promise.resolve(true)
  function ensure(x,z){
    const id=keyAt(x,z)
    if(id===target&&busy)return busy
    if(id===center){
      if(busy){epoch++;target=center;busy=false;warming=null;trim(new Set())}
      predict(x,z)
      return OK
    }
    const token=++epoch
    const keys=windowKeys(layout,x,z)
    target=id;warming=null
    trim(new Set(keys))
    busy=Promise.all(keys.map(get)).then(pages=>{
      if(epoch!==token)return false
      const next=new Map(keys.map((key,i)=>[key,pages[i]]))
      for(const [key,old] of cells)if(!next.has(key)){
        hooks.remove?.(key,old);metrics.evicted++
      }
      const added=keys.filter(key=>!cells.has(key))
      cells.clear();ready.clear()
      for(const [key,page] of next)cells.set(key,page)
      for(const key of added){hooks.add?.(key,cells.get(key));metrics.admitted++}
      center=id;lastX=x;lastZ=z
      metrics.peak=Math.max(metrics.peak,cells.size)
      metrics.activeRaw=raw(keys)
      metrics.peakActiveRaw=Math.max(metrics.peakActiveRaw,metrics.activeRaw)
      hooks.changed?.()
      return true
    }).catch(error=>{
      if(epoch!==token)return false
      metrics.failed++;target=null;throw error
    }).finally(()=>{if(epoch===token)busy=false})
    return busy
  }
  return {cells,ensure,metrics,has:(x,z)=>cells.has(keyAt(x,z)),staged:()=>ready.size,
    page:(x,z)=>cells.get(keyAt(x,z)),get busy(){return !!busy},get center(){return center}}
}
