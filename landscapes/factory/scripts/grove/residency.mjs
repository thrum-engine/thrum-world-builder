// A deliberately conservative reservation simulation. No engine allocations
// are inferred from the size of a JPEG or from a compressed store record.
import assert from 'node:assert/strict'
import {requireValue} from './problems.mjs'
import {charge} from './surface-audit.mjs'

const align=(n,d)=>Math.ceil(n/d)*d
const MiB=1<<20
function mipRows(width,height,mode){
  const block=mode==='RGBA8'?1:4,size=block===1?4:16
  const rows=[]
  for(let mip=0;;mip++){
    const pitch=size*Math.ceil(width/block),count=Math.ceil(height/block)
    rows.push({mip,pitch:align(pitch,256),rows:count,payload:pitch*count})
    if(width===1&&height===1)return rows
    width=Math.max(width>>1,1);height=Math.max(height>>1,1)
  }
}
// Up-front admission keeps a complete old set and reserves a disjoint
// destination, including leaves and all unrelated application textures.
// A level change never separates a periodic triple or the registered maps.
export function planResidency(items,device,mode){
  const limit=Math.floor(device.textureMiB*MiB),upload=Math.floor(device.uploadMiBPerFrame*MiB)
  assert(limit>0&&upload>=256&&['RGBA8','ASTC4x4','BC7'].includes(mode))
  const groups=new Map(),level={}
  for(const item of items){
    const {name,group,width,height}=item
    assert([width,height].every(x=>Number.isSafeInteger(x)&&x>0&&x<=16384)&&group)
    if(!groups.has(group)){
      level[group]=0
      groups.set(group,{group,rows:[],priority:item.priority??1,width,height})
    }
    const g=groups.get(group)
    assert(width===g.width&&height===g.height&&!g.rows.includes(name))
    g.rows.push(name)
  }
  assert(new Set(items.map(i=>i.name)).size===items.length)
  const amount=(g,n)=>g.rows.length*align(charge(g.width>>n,g.height>>n,mode),16384)
  let steady=0
  for(const g of groups.values())steady+=amount(g,0)
  const original=steady
  while(2*steady>limit){
    let target,score=Infinity,save
    for(const g of groups.values()){
      const n=level[g.group]
      if(Math.min(g.width,g.height)>>n<=64)continue
      const gain=amount(g,n)-amount(g,n+1)
      if(!gain)continue
      // Maximise fidelity per byte. Deliberately keep fine cutout edges,
      // bark, gravel and readable soil detail before broad masks.
      const cost=g.priority/(Math.max(g.width,g.height)>>n)
      if(cost<score){score=cost;target=g.group;save=gain}
    }
    requireValue(target,'Even the minimum images cannot admit a complete replacement set',
      'BUDGET_TEXTURE','delivery/textureMiB',2*steady,limit,'Reduce map count to fit both generations during replacement.',{unit:'bytes'})
    steady-=save
    level[target]++
  }
  const frames=[]
  let peak=0,payload=0,staging=0
  for(const item of items){
    const n=level[item.group]
    const rows=mipRows(item.width>>n,item.height>>n,mode)
    for(const {mip,pitch,rows:count,payload:bytes} of rows){
      requireValue(pitch<=upload,'A row exceeds the frame budget','BUDGET_UPLOAD','delivery/uploadMiBPerFrame',pitch,upload,
        'Reduce image width to fit one aligned row in a frame.',{unit:'bytes',image:item.name})
      payload+=bytes;staging+=pitch*count
      for(let row=0;row<count;){
        if(!frames.length||frames.at(-1).bytes+pitch>upload)frames.push({bytes:0,copies:[]})
        const batch=frames.at(-1),size=Math.min(count-row,Math.floor((upload-batch.bytes)/pitch))
        batch.copies.push({name:item.name,mip,row,count:size,pitch})
        batch.bytes+=size*pitch
        peak=Math.max(peak,batch.bytes)
        row+=size
      }
    }
  }
  assert(steady>=payload&&peak<=upload)
  return {mode,limit,original,payload,alignment:16384,steady,overlap:steady*2,free:limit-2*steady,upload,peak,
    staging,level,frames,assumptions:'One separate allocation per image rounded to 16 KiB, two complete sets. Row staging aligned to 256 bytes. Texture content only. Engine padding and allocation lifetimes need native validation.'}
}
