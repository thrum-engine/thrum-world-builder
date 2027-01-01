import test from 'node:test'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {mkdtempSync,mkdirSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import sharp from 'sharp'
import {growSpecies,SHARED_HELPERS} from './archetypes.mjs'
import {withGameSpecies} from './game-species.mjs'
import {Document} from './gltf.mjs'
import {readLibrary} from './read.mjs'
import {grow,spec,atlasGroups} from './species/mangrove.mjs'
import {topology} from './topology.mjs'
import {bearing} from './production.mjs'
import {supportArches} from './support-arches.mjs'
import {shootMesh} from './shoot-atlas.mjs'
import {Surface} from './mesh.mjs'
import {point} from './math.mjs'

const bank={seed:'bank',sockets:[point(0,1,0),point(.2,1.8,.2)],reach:1.6,
  radius:.17,count:9,fan:{heading:.26},floor:(x,z)=>.09*x+.032*z}

test('adding daughter roots preserves the arch, taper and bearing of each primary root',()=>{
  const main=ribs=>ribs.filter(r=>!r.depth)
  for(const detail of [0,1,2]){
    const bare=main(supportArches({...bank,detail,forks:0}))
    const withForks=supportArches({...bank,detail,forks:2})
    assert(withForks.length>bare.length)
    for(const [i,rib] of main(withForks).entries()){
      // The coarsest tier can add a ring at a daughter's attachment.
      assert.deepEqual(rib.path.at(-1),bare[i].path.at(-1))
      assert.deepEqual(rib.knee,bare[i].knee)
      for(const [k,p] of bare[i].path.entries()){
        const index=rib.path.findIndex(v=>v.equals(p))
        assert(index>=0)
        assert.equal(rib.radii[index],bare[i].radii[k])
      }
    }
  }
})

test('close stilt forks turn gradually without moving a socket or a bearing',()=>{
  const [near,middle,far]=[0,1,2].map(detail=>supportArches({...bank,detail,forks:2}))
  assert(near.some(r=>r.depth===2))
  for(const [i,{path,depth,parent}] of near.entries()){
    if(!depth)continue
    for(let j=1;j<path.length-1;j++){
      const a=path[j].clone().sub(path[j-1]),b=path[j+1].clone().sub(path[j])
      assert(a.angleTo(b)<Math.PI/6,'A sharp elbow remains in side root '+i)
    }
    for(const tier of [near,middle,far]){
      assert(tier[parent].path.some(p=>p.equals(path[0])))
      assert(tier[i].path.at(-1).equals(path.at(-1)))
    }
  }
})

const shape=m=>{
  const doc=new Document()
  doc.add(m)
  return createHash('sha256').update(Buffer.concat(doc.chunks)).digest('hex')
}
const scratch=t=>{
  const dir=mkdtempSync(join(tmpdir(),'mangrove-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  return dir
}

test('mangrove roles share the stock atlas and regenerate independently of slot or enumeration',async t=>{
  const root=scratch(t),id='tidalred'
  const dir=join(root,'world','species')
  mkdirSync(dir,{recursive:true})
  const recipe={
    id,template:'mangrove',variants:[0,1,2],family:{seed:'outer-cay',leafLength:.14,tidemark:.22},
    forms:[{role:'fringe',seed:25},{role:'fringe',seed:84},{role:'pioneer',seed:18,sweep:0}]
  }
  async function members(){
    writeFileSync(join(dir,id+'.mjs'),'export const spec='+JSON.stringify(recipe))
    return withGameSpecies(root,[id],()=>recipe.variants.map(v=>shape(growSpecies(id,v,1))))
  }
  const first=await members()
  assert.equal(new Set(first).size,3)
  recipe.forms.reverse()
  first.reverse()
  assert.deepEqual(await members(),first)
  recipe.forms[1].seed=12
  const next=await members()
  assert.notEqual(next[1],first[1])
  assert.equal(next[0],first[0])
  assert.equal(next[2],first[2])
  recipe.forms[1].roots=2.7
  await assert.rejects(members,/roots/)
  delete recipe.forms[1].roots
  recipe.family.leefLength=.1
  await assert.rejects(members,/leefLength/)
})

function drift(bounds,reference){
  const spans=box=>box[1].map((x,i)=>x-box[0][i])
  return Math.max(...spans(bounds).map((w,i)=>Math.abs(w/spans(reference)[i]-1)))
}
test('all bearings including outer toes stay grounded on a sloping bank at every tier',()=>{
  const floor=(x,z)=>.085*x+.062*z
  // The widest toe of this seed used to disappear at playable distance.
  const source={...spec,family:{seed:7,tidemark:.58,density:.67}}
  for(const v of spec.variants){
    let feet,bounds
    for(const tier of [0,1,2]){
      const env={supportFloor:floor,leanBoost:1.32,boughScale:()=>1.11}
      const m=grow(source,v,tier,env,SHARED_HELPERS)
      const stats=new Document().add(m)
      assert.equal(m.tags.junctions.unverified,0)
      feet??=m.tags.supports
      bounds??=stats.bounds
      assert.equal(m.tags.supports.length,feet.length)
      assert.deepEqual(m.tags.supports,feet)
      assert(drift(stats.bounds,bounds)<.07,m.name+' footprint drift')
      assert(m.tags.growth.primaryFeet.length>spec.forms[v].roots)
      const wood=m.part(spec.woodMat)
      const buried=[]
      for(let j=0;j<wood.count;j++){
        const x=wood.p[3*j],y=wood.p[3*j+1],z=wood.p[3*j+2]
        if(floor(x,z)-y<.39)continue
        buried.push([x,y,z])
        assert.equal(wood.wind[4*j]+wood.wind[4*j+1]+wood.wind[4*j+2],0,m.name+' buried wood moves')
      }
      for(const [i,[x,y,z]] of feet.entries()){
        // The trunk has a buried rim. Every stilt closes on the point
        // used by the seat test, even when the soil barely covers it.
        const tolerance=i===0?.15:1e-5
        assert(buried.some(([a,b,c])=>Math.hypot(a-x,b-y,c-z)<tolerance),m.name+' missing buried geometry')
        assert(floor(x,z)-y>=.5399,m.name+' unburied bearing')
      }
    }
  }
  // An in-situ boughScale of 1 is the identity even on a large tree.
  assert.equal(shape(growSpecies('mangrove',2,1,{boughScale:()=>1})),shape(growSpecies('mangrove',2,1)))
})

test('exposed leaf pairs and shaded shoots keep the same crest, motion and bearings in new growth',()=>{
  const env={boughScale:(x,y,z,dx)=>dx>0?.77:1.03,supportFloor:(x,z)=>.054*x-.08*z}
  function crest(m){
    let high=-Infinity,tip
    for(const {p,wind} of m.parts())for(let j=1;j<p.length;j+=3)if(p[j]>high){
      high=p[j]
      const start=(j-1)/3*4
      tip=[...p.slice(j-1,j+2),...wind.slice(start,start+4)].map(Math.fround)
    }
    return tip
  }
  for(const [n,v] of [[11,1],[35,0],[35,1],[52,2],[69,2],[116,1],[182,2],[237,1]]){
    const source={...spec,family:{...spec.family,seed:'tide-'+n,density:[.8,1,1.25][n%3]},
      forms:spec.forms.map(f=>({...f,reach:f.reach*(n%2?.91:1.04),height:f.height*(n%2?1.06:.92)}))}
    const full=grow(source,v,0,env,SHARED_HELPERS)
    for(const tier of [1,2]){
      const m=grow(source,v,tier,env,SHARED_HELPERS)
      assert.deepEqual(crest(m),crest(full),m.name+' seed '+n)
      assert.deepEqual(m.tags.supports,full.tags.supports)
      assert.equal(m.tags.junctions.unverified,0)
    }
  }
})

test('close tide rings cannot turn the inside of a stilt through the next ring',()=>{
  const env={boughScale:(x,y,z,dx)=>dx>0?.77:1.03,supportFloor:(x,z)=>.054*x-.08*z}
  for(const [n,v] of [[14,1],[24,2],[66,1],[142,2]]){
    const source={...spec,family:{...spec.family,seed:'tide-'+n,density:[.8,1,1.25][n%3]},
      forms:spec.forms.map(f=>({...f,reach:f.reach*1.04,height:f.height*.92}))}
    const model=grow(source,v,0,env,SHARED_HELPERS)
    const doc=new Document()
    doc.add(model)
    const packed=readLibrary(doc.g,Buffer.concat(doc.chunks))[model.name]
    const t=topology(packed)
    assert.equal(t.degenerate+t.shading.opposing+t.shading.inverted,0,'tide-'+n)
    bearing(model.name,packed.parts)
    assert.equal(model.tags.junctions.unverified,0)
    assert.deepEqual(model.tags.supports,grow(source,v,2,env,SHARED_HELPERS).tags.supports)
  }
})

function windKey(a,i){
  return a.POSITION.subarray(3*i,3*i+3).join('/')+'-'+a._WIND.subarray(4*i,4*i+4).join('/')
}

// Measure the actual row ends. Some blades at the crest retain all folds
// and the last edge of a small two-row blade has no middle vertex.
function coverage(uv,base,age,tier,atlas,name,seen){
  const n=atlas.info.width,side=n/2,ox=(age%2)*side,oy=(age>>1)*side
  const rows=[]
  let at=2*(base-1)
  while(rows.length<5){
    const y=uv[at+1]*n
    const end=uv[at+5]===uv[at+1]?at+4:at+2
    assert.equal(uv[at+3],uv[at+1])
    assert(!rows.length||y<rows.at(-1).y)
    if(end===at+2)assert(tier===2&&rows.length===1&&y===oy+6.5)
    rows.push({y,l:uv[at]*n,r:uv[end]*n})
    if(y===oy+6.5)break
    at=end+2
  }
  assert.equal(rows.at(-1).y,oy+6.5)
  assert(rows.length===5||rows.length===[5,3,2][tier])
  const profile=JSON.stringify(rows)
  if(seen.has(profile))return
  seen.add(profile)
  for(let y=oy;y<oy+side;y++){
    let left=n,right=-1
    for(let x=ox;x<ox+side;x++)if(atlas.data[y*n+x]>=128){
      left=Math.min(left,x+.5)
      right=Math.max(right,x+.5)
    }
    if(right<left)continue
    const row=rows.findIndex((a,i)=>i>0&&a.y<=y+.5)
    assert(row>0,name+' blade misses tip')
    const a=rows[row-1],b=rows[row],t=(a.y-y-.5)/(a.y-b.y)
    assert(t>=0&&a.l+(b.l-a.l)*t<=left&&a.r+(b.r-a.r)*t>=right,name+' clipped leaf outline')
  }
}

test('trimmed inner shoots leave a filter margin around every opaque leaf',async t=>{
  const {file}=await atlasGroups['mangrove-leaves'].compile(scratch(t))
  const {info,data}=await sharp(file).extractChannel(3).raw().toBuffer({resolveWithObject:true})
  const n=info.width
  const frame={along:point(0,1,0),across:point(1,0,0),normal:point(0,0,1)}
  for(const tier of [1,2]){
    const s=new Surface(spec.foliageMat)
    shootMesh(s,point(0,0,0),frame,1,[1,1,1],[.5,.4,0,.7],tier,.08,.28,.19,.8,{top:3})
    const uv=s.uv,step=uv.length/2
    const y0=n*uv[1],y1=n*uv[step+1]
    // The five stalk texels below the pin are the foot's bleed margin.
    assert.equal(y0,n-8)
    for(let y=n/2;y<y0;y++)for(let x=n/2;x<n;x++)if(data[y*n+x]>=128){
      const f=(y0-y-.5)/(y0-y1)
      assert(f>=0&&f<=1)
      const edge=i=>n*(uv[i]+f*(uv[step+i]-uv[i]))
      assert(edge(0)+1<=x+.5&&edge(step-2)-1>=x+.5,'cropped shoot at '+[x,y])
    }
  }
})

// Inspect the GLB payload after byte quantisation. Equal start position and
// all four identical wind bytes pin the leaf to the wood for every gust.
function contacts(model,atlas){
  const {name,parts,tags}=model
  const wood=parts.find(p=>p.material===spec.woodMat).attributes
  const foliage=parts.find(p=>p.material===spec.foliageMat).attributes
  const stem=new Set(),joins=new Set(),beats=new Set()
  const ages=new Set(),tips=new Set(),profiles=new Set()
  let roots=0,flex=0,flutter=0
  for(let i=0;i<wood.POSITION.length/3;i++){
    stem.add(windKey(wood,i))
    if(wood.POSITION[i*3+1]<=.0001){
      assert.equal(wood._WIND[4*i]+wood._WIND[4*i+1]+wood._WIND[4*i+2],0,name+' moving foot')
      tips.add(wood.POSITION.subarray(3*i,3*i+3).join(','))
      roots++
    }
    flex=Math.max(flex,wood._WIND[i*4+1])
  }
  for(const p of tags.supports.slice(1))
    assert(tips.has(p.map(Math.fround).join(',')),name+' open stilt at '+p)
  // Narrow stalks on two-sided midrib pigment end on its centre line.
  // Check real opaque vertices separately from the blades they carry.
  for(let i=0;i<foliage.POSITION.length/3;i++){
    const u=foliage.TEXCOORD_0[2*i],v=foliage.TEXCOORD_0[2*i+1]
    if(u!==.75||v!==Math.fround(.965))continue
    const n=atlas.info.width
    assert(atlas.data[Math.floor(v*n)*n+Math.floor(u*n)]>=128)
    stem.add(windKey(foliage,i))
  }
  for(let i=0;i<foliage.POSITION.length/3;i++){
    const shake=foliage._WIND[4*i+2]
    flutter=Math.max(flutter,shake)
    const u=foliage.TEXCOORD_0[2*i],v=foliage.TEXCOORD_0[2*i+1]
    if(shake||u>.5&&v>.5)continue // inner spray
    const age=Math.floor(u*2)+Math.floor(v*2)*2
    coverage(foliage.TEXCOORD_0,i,age,tags.lod,atlas,name,profiles)
    ages.add(age)
    const key=windKey(foliage,i)
    assert(stem.has(key),name+' missing matching stalk apex')
    joins.add(key)
    beats.add(foliage._WIND[4*i+3])
    const x=Math.floor(u*atlas.info.width),y=Math.floor(v*atlas.info.height)
    assert(atlas.data[y*atlas.info.width+x]>=128,name+' transparent leaf base')
  }
  assert.equal(ages.size,3)
  assert.equal(joins.size,tags.growth.leaves)
  assert(roots>tags.supports.length&&flex>55&&flutter>110&&beats.size>16,name+' weak motion')
  return joins
}

test('mangrove never moves the attachments it retains and fits the family mesh reservation',async t=>{
  const dir=scratch(t)
  const {file}=await atlasGroups['mangrove-leaves'].compile(dir)
  const mask=await sharp(file).extractChannel(3).raw().toBuffer({resolveWithObject:true})
  const doc=new Document(),stats=new Map()
  for(const v of spec.variants)for(const level of [0,1,2]){
    const model=growSpecies(spec.id,v,level)
    const levelStats=doc.add(model)
    stats.set(model.name,levelStats)
  }
  const near=spec.variants.reduce((total,v)=>total+stats.get('mangrove-'+v+'-0').bytes,0)
  const triangles=level=>spec.variants.reduce((n,v)=>n+stats.get('mangrove-'+v+'-'+level).triangles,0)
  assert(triangles(1)<=11100&&triangles(2)<=3250,'excessive stem or leaf detail at distance')
  assert(near<=spec.estMeshKiB*1024,'mangrove outgrew its SDK palette estimate')
  assert(doc.size<=spec.libraryMeshKiB*1024,'mangrove outgrew its nine-model kit')
  for(const mesh of doc.g.meshes)for(const prim of mesh.primitives){
    const w=doc.g.accessors[prim.attributes._WIND]
    assert.equal(w.count,doc.g.accessors[prim.attributes.POSITION].count)
    assert.deepEqual([w.componentType,w.type,w.normalized],[5121,'VEC4',true])
  }
  const read=readLibrary(doc.g,Buffer.concat(doc.chunks))
  for(const v of spec.variants){
    let reference,previous,bounds
    for(const level of [0,1,2]){
      const model=read['mangrove-'+v+'-'+level],cost=stats.get(model.name)
      bearing(model.name,model.parts)
      const topo=topology(model)
      assert.equal(topo.degenerate+topo.uvZero+topo.shading.inverted+topo.shading.opposing+topo.inconsistentWind,0,model.name)
      assert.equal(model.tags.junctions.unverified,0)
      const joins=contacts(model,mask)
      if(level===0){reference=joins;bounds=cost.bounds}
      else{
        assert(drift(cost.bounds,bounds)<.075,model.name)
        assert(cost.triangles<previous.triangles&&cost.bytes<previous.bytes)
        for(const at of joins)assert(reference.has(at),model.name+' drifted attachment')
      }
      previous=cost
    }
  }
})

