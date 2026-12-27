// Static leaf fall follows the rendered bank even on a renderer that only
// supports yaw on an instanced blade. Keep the high-frequency curl and stem
// intersection from the artist's mesh. The live plant is never deformed.
import {join} from 'node:path'
import {spatialBatches} from './spatial-batches.mjs'
import {instanceKey} from './probe.mjs'
import assert from 'node:assert/strict'

export const fallenBlade=asset=>asset==='litter-2'?'verge':/^litter-(9|10|11)$/.test(asset)?'maple':null

export function conform(part,placement,datum,ground,target,curve=0){
  const {x,yaw,z,scale:[sx,sy,sz]}=placement
  const {positions:p,normals:n,uv,indices}=target
  const {POSITION:v,NORMAL:vn,TEXCOORD_0:tex}=part.attributes
  const c=Math.cos(yaw),s=Math.sin(yaw),step=.052,first=p.length/3
  const gx=(ground(x+step,z)-ground(x-step,z))/(step*2)
  const gz=(ground(x,z+step)-ground(x,z-step))/(step*2)
  for(let i=0;i<v.length;i+=3){
    const u=Math.fround(x+c*sx*v[i]+s*sz*v[i+2])
    const w=Math.fround(z+c*sz*v[i+2]-s*sx*v[i])
    const y=ground(u,w)+(v[i+1]-datum)*sy
    p.push(u,Math.fround(y),w)
    // Inverse transpose of the yaw, scale and local height shear.
    const a=vn[i]/sx,b=vn[i+1]/sy,d=vn[i+2]/sz
    const nx=a*c+d*s-b*(gx-2*curve*(u-x)),nz=d*c-a*s-b*(gz-2*curve*(w-z))
    const len=Math.hypot(nx,b,nz)
    assert(len>1e-8&&Number.isFinite(y))
    n.push(nx/len,b/len,nz/len)
  }
  for(const idx of part.indices)indices.push(first+idx)
  uv.push(...tex)
}

// The preview has a fixed area and a finite mesh allowance. Bound additional
// geometry explicitly. Large surveys retain shared prototypes and contacts.
function partBounds(p,first,index,count){
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity]
  for(let i=first;i<p.length;i++){
    const v=p[i],k=i%3
    lo[k]=Math.min(lo[k],v)
    hi[k]=Math.max(hi[k],v)
  }
  return {lo,hi,first:first/3,end:p.length/3,index,count,cost:count/3}
}
function separate(pool,clusters){
  if(clusters===1)return pool
  return pool.flatMap(q=>spatialBatches(q.parts,clusters,768).map(parts=>{
    const out={positions:[],indices:[],normals:[],uv:[],blade:q.blade,parts:[]}
    for(const {first,end,index,count,slot} of parts){
      out.parts.push({count,slot})
      const offset=out.positions.length/3-first
      for(let j=index;j<index+count;j++)out.indices.push(offset+q.indices[j])
      out.positions.push(...q.positions.slice(3*first,3*end))
      out.normals.push(...q.normals.slice(3*first,3*end))
      out.uv.push(...q.uv.slice(2*first,2*end))
    }
    return out
  }))
}
export function leafSurface(leaves,models,ground,dir,mesh,material,clusters=1,rest){
  assert(Number.isSafeInteger(clusters)&&clusters>=1&&clusters<=64,'Expected 1 to 64 drift batches per material and tile')
  const draws=[]
  const stats={leaves:leaves.length,triangles:0,vertices:0,groups:0,maxContactError:0}
  const tiles=new Map()
  const lookup={records:[],batches:{}}
  const fit={wood:0,mineral:0,olderLeaves:0,adjusted:0,turned:0,raised:0,bent:0,slid:0,remaining:0,peakRise:0,maxSoilGap:0,maxSlip:0}
  for(const {p:placement,name} of leaves){
    const m=models[name]
    const seating=rest?.get(placement.key)
    if(seating){
      fit.wood+=seating.wood
      fit.mineral+=seating.mineral
      fit.olderLeaves+=seating.leaves
      fit.adjusted++
      fit.remaining+=seating.after
      fit.turned+=Number(!!seating.turn)
      fit.raised+=Number(seating.peak>0)
      fit.slid+=Number(seating.slip>0)
      fit.bent+=Number(seating.curve>0)
      fit.maxSlip=Math.max(fit.maxSlip,seating.slip)
      fit.peakRise=Math.max(fit.peakRise,seating.peak)
      fit.maxSoilGap=Math.max(fit.maxSoilGap,seating.gap)
    }
    const p=seating?.pose??placement,bed=seating?.bed??ground
    const [[a,datum,b]]=m.tags.joints
    // Keep an offline address for every blade and stalk. Draws remain
    // batched and the player never needs the lookup in memory.
    const slot=lookup.records.push({id:p.id,key:p.key,asset:p.asset,
      root:[p.x,bed(p.x,p.z),p.z],yaw:p.yaw,scale:p.scale,
      ...(seating?{anchor:[placement.x,placement.z],bend:seating.curve,
        lift:seating.peak,gap:seating.gap,turn:seating.turn,slip:seating.slip}:{}),
    })-1
    assert(a===0&&b===0&&m.tags.joints.length===1)
    const tile='drift-'+Math.floor((p.x+50)/100)+'-'+Math.floor((p.z+50)/100)
    for(const part of m.parts){
      const blade=['maple','verge'].includes(part.material)?part.material:null
      const key=tile+(blade?'-leaf-'+blade:'-stem')
      const pool=tiles.get(key)??[]
      if(!pool.length||pool.at(-1).positions.length+part.attributes.POSITION.length>54000*3){
        pool.push({positions:[],indices:[],normals:[],uv:[],blade,parts:[]})
      }
      const q=pool.at(-1)
      const start=q.positions.length,index=q.indices.length
      conform(part,p,datum,bed,q,seating?.curve)
      q.parts.push({...partBounds(q.positions,start,index,part.indices.length),slot})
      if(blade){
        let near=Infinity
        for(let j=start;j<q.positions.length;j+=3){
          const x=q.positions[j],y=q.positions[j+1],z=q.positions[j+2]
          near=Math.min(near,Math.hypot(x-p.x,z-p.z,y-bed(x,z)))
        }
        stats.maxContactError=Math.max(stats.maxContactError,near)
      }
      tiles.set(key,pool)
    }

  }
  if(rest)stats.fit=fit
  for(const [key,pool] of tiles)for(const [i,q]of separate(pool,clusters).entries()){
    const name=key+'-'+i
    let end=0
    lookup.batches[name]=q.parts.map(({count,slot})=>[end+=count/3,slot])
    assert.equal(end*3,q.indices.length)
    stats.vertices+=q.positions.length/3
    stats.triangles+=mesh(name,join(dir,'source'),q.positions,q.indices,new Float32Array(q.uv),new Float32Array(q.normals))
    const pigment=q.blade==='maple'?[.752,.537,.431,1]:[.86,.766,.679,1]
    const shade=q.blade?material(name,q.blade,pigment,.818):material(name,'ivory',[.205,.067,.028,1],.872)
    const row={...shade,shadow:false}
    // A still identity instance gives the renderer the true frustum bounds,
    // with no pivot-based distance switch even when straddling the eye.
    if(q.blade||clusters>1)Object.assign(row,{cutout:!!q.blade,mask:'still',wind:[0,0],
      instances:[{key:instanceKey('drape/'+name),root:[0,0,0],scale:1,yaw:0}]})
    draws.push(row)
  }
  stats.groups=draws.length
  return {draws,stats,lookup}
}

// Preserve each small catch's yaw and fit the sparse, three-dimensional
// layer to real floor samples. The common fine material supplies the rest.
// Reserve a bounded number of quads for this fallback. The order depends
// on stable placement IDs alone, never a camera or a path.
export function needleSurface(groups,models,ground,dir,mesh,material){
  const stats={catches:groups.length,needles:0,triangles:0,vertices:0,groups:0,maxContactError:0}
  const tiles=new Map(),draws=[]
  const limit=4*1024*1024
  let used=0
  for(const {p,name} of groups.slice().sort((a,b)=>a.p.key<b.p.key?-1:a.p.key>b.p.key?1:0)){
    const part=models[name].parts[0],{POSITION:v}=part.attributes
    assert.equal(part.material,'straw')
    assert.equal(v.length%12,0)
    const cost=v.length/3*32+4*part.indices.length
    if(used+cost>limit)continue
    used+=cost
    const tile='needledrop-'+Math.floor(p.x/32)+'-'+Math.floor(p.z/32)
    const pool=tiles.get(tile)??[]
    if(!pool.length||pool.at(-1).positions.length+v.length>54000*3){
      pool.push({positions:[],indices:[],normals:[],uv:[]})
    }
    const q=pool.at(-1),start=q.positions.length
    conform(part,p,0,ground,q)
    for(let i=start;i<q.positions.length;i+=12){
      let min=Infinity
      for(let j=i;j<i+12;j+=3){
        const [x,y,z]=q.positions.slice(j,j+3)
        min=Math.min(min,y-ground(x,z))
      }
      stats.maxContactError=Math.max(stats.maxContactError,Math.abs(min))
      stats.needles++
    }
    tiles.set(tile,pool)
  }
  for(const [key,pool] of tiles)for(const [i,q]of pool.entries()){
    const name=key+'-'+i
    stats.vertices+=q.positions.length/3
    stats.triangles+=mesh(name,join(dir,'source'),q.positions,q.indices,new Float32Array(q.uv),new Float32Array(q.normals))
    draws.push({...material(name,'cone',[.419,.362,.27,1],.864),shadow:false})
  }
  stats.groups=draws.length
  stats.layoutBytes=used
  return {draws,stats}
}

