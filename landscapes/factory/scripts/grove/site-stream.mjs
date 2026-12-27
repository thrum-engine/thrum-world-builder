// Standalone browser or game-server utility. Newest interest set wins.
// The game decides what to do with arrivals and which states to persist.
const insist=(ok,message)=>{if(!ok)throw Error(message)}
async function sha(bytes){
  const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))
  return Array.from(digest,b=>b.toString(16).padStart(2,'0')).join('')
}
const distance=([x,z],[l,t,r,b])=>Math.hypot(Math.max(l-x,0,x-r),Math.max(t-z,0,z-b))
const rect=a=>Array.isArray(a)&&a.length===4&&a.every(Number.isFinite)&&a[0]<a[2]&&a[1]<a[3]
export function siteStream(index,read){
  const {schema,id,asset,world,area,cells}=index
  const plan=schema===2
  insist(id&&world&&area&&Array.isArray(cells)&&(schema===1&&asset||plan&&Array.isArray(index.layers)&&index.layers.length),'Invalid placement index')
  const layers=new Map()
  if(plan)for(const layer of index.layers){
    insist(layer.id&&layer.asset&&!layers.has(layer.id),'Invalid placement layer')
    layers.set(layer.id,{...layer,order:layers.size})
  }
  const known=new Set()
  for(const c of cells){
    insist(/^cell-\d+-\d+\.json$/.test(c.file)&&!known.has(c.file)&&rect(c.bounds)&&
      Number.isSafeInteger(c.count)&&c.count>0&&/^[a-f0-9]{64}$/.test(c.sha256),'Invalid placement cell')
    known.add(c.file)
  }
  let live=new Map(),epoch=0,active=new Map()
  const pending=new Map()
  async function load(c){
    const bytes=await read(c.file)
    insist(await sha(bytes)===c.sha256,'Changed placement cell '+c.file)
    const sites=JSON.parse(new TextDecoder().decode(bytes))
    insist(Array.isArray(sites)&&sites.length===c.count,'Invalid placement count')
    const [l,t,r,b]=c.bounds
    for(const s of sites){
      const source=plan?layers.get(s.layer):index
      insist(source&&typeof s.id==='string'&&s.id.startsWith(source.id+'/')&&[s.x,s.y,s.z,s.yaw].every(Number.isFinite)
        &&l<=s.x&&s.x<r&&t<=s.z&&s.z<b,'Invalid site '+s.id)
      if(plan||source.alternatives){
        insist((s.asset===source.asset||source.alternatives?.includes(s.asset))&&Number.isFinite(s.radius)&&s.radius>0,'Invalid form '+s.id)
      }
      if(source.near){
        insist(typeof s.parent==='string'&&Number.isFinite(s.distance)&&(!source.near.layer||s.parent.startsWith(source.near.layer+'/')),'Invalid parent '+s.id)
      }
      if(source.waterAccess){
        const {from,target,depth}=s.access??{}
        insist([from,target].every(p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite))&&Number.isFinite(depth)&&depth>0,'Missing water access '+s.id)
        Object.freeze(from);Object.freeze(target);Object.freeze(s.access)
      }
      Object.freeze(s.normal);Object.freeze(s)
    }
    return sites
  }
  async function update(players,radius,margin=0){
    insist(Number.isFinite(radius)&&radius>=0&&Number.isFinite(margin)&&margin>=0&&Array.isArray(players)&&
      players.every(p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)),'Use XZ pairs and distances in metres')
    const token=++epoch
    const eyes=players.map(p=>[...p])
    const selected=cells.filter(c=>eyes.some(p=>distance(p,c.bounds)<=radius+(live.has(c.file)?margin:0)))
    const rows=await Promise.all(selected.map(async c=>{
      if(live.has(c.file))return live.get(c.file)
      if(!pending.has(c.file))pending.set(c.file,load(c).finally(()=>pending.delete(c.file)))
      return pending.get(c.file)
    }))
    if(token!==epoch)return {stale:true}
    const next=new Map(),arrive=[],leave=[]
    for(const sites of rows)for(const s of sites){
      if(!eyes.some(([x,z])=>Math.hypot(s.x-x,s.z-z)<=radius+(active.has(s.id)?margin:0)))continue
      insist(!next.has(s.id),'Duplicate placement '+s.id)
      next.set(s.id,s)
      if(!active.has(s.id))arrive.push(s)
    }
    for(const [id,s] of active)if(!next.has(id))leave.push(s)
    if(plan){
      const order=s=>layers.get(s.layer).order
      arrive.sort((a,b)=>order(a)-order(b))
      leave.sort((a,b)=>order(b)-order(a))
    }
    live=new Map(selected.map((c,i)=>[c.file,rows[i]]))
    active=next
    return {stale:false,arrive,leave,count:active.size,cells:live.size}
  }
  return {id,asset,world,area,update,layers:index.layers}
}
export async function openSites(url=new URL('./index.json',import.meta.url)){
  const read=async file=>{
    const response=await fetch(file)
    insist(response.ok,'Unavailable placement data '+response.status)
    return response
  }
  const response=await read(url)
  const data=await response.json()
  return siteStream(data,async name=>(await read(new URL(name,response.url))).arrayBuffer())
}
