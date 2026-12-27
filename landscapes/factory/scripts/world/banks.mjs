import {hash,sample,section} from './terrain.mjs'
import {cellSize,key} from './habitat.mjs'
import {readFileSync,writeFileSync,mkdirSync,existsSync} from 'node:fs'
import {join} from 'node:path'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const digest=bytes=>createHash('sha256').update(bytes).digest('hex')
const round=x=>Math.round(x*10000)/10000

export function populate(r,d,c) {
  const {step,origin:[x0,z0],width,length}=r.grid
  const [west,north,east,south]=c.bounds
  assert(c.bounds.every(v=>Number.isInteger(v/cellSize))&&west<east&&north<south)
  assert(west>=x0&&east<=x0+width&&north>=z0&&south<=z0+length)
  const ground=(x,z)=>sample(d,r,x,z)
  const cells={},solids=[],sites=[],counts={}
  for(let x=west;x<east;x+=cellSize)for(let z=north;z<south;z+=cellSize)
    cells[key(x,z)]=[]
  const add=p=>{
    cells[key(p.x,p.z)].push(p)
    counts[p.kind]=(counts[p.kind]||0)+1
  }
  for(const v of c.sites){
    assert(cells[key(v.x,v.z)] && ground(v.x,v.z)+r.river.fall*v.z>0)
    sites.push({...v,cell:key(v.x,v.z)})
  }
  for(const log of c.logs){
    const [x,z]=log.start, [endX,endZ]=log.end
    assert(cells[key(x,z)]&&cells[key(endX,endZ)]&&log.radius>0)
    const p={id:c.id+'/log/'+log.id,kind:'log',x,z,y:ground(x,z)+log.radius*.72,
      endX,endZ,endY:ground(endX,endZ)+log.radius*.72,radius:log.radius}
    assert(!solids.some(q=>q.id===p.id))
    solids.push(p)
  }
  // Deterministic, coarse objects precede finer particles. Reject overlapping
  // neighbours across cell edges in world space before partitioning the results.
  const bins=new Map()
  const bin=(x,z)=>Math.floor(x)+','+Math.floor(z)
  function occupied(x,z,radius){
    for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++){
      const list=bins.get(bin(x+i,z+j))
      if(list?.some(p=>Math.hypot(p.x-x,p.z-z)<(radius+p.size)*.83))return true
    }
    return false
  }
  for(const [kind,freq,salt] of [['cobble',1,10],['cobble',5,20],['fern',1,30],['sedge',2,40],['twig',2,50]]){
    assert(c.density[kind]>=0&&c.density[kind]<=3)
    for(let i=west*freq;i<east*freq;i++)for(let j=north*freq;j<south*freq;j++){
      const rand=n=>hash(i,j,c.seed+salt+n)
      const x=round((i+.06+.88*rand(0))/freq),z=round((j+.06+.88*rand(1))/freq)
      const ix=Math.round((x-x0)/step),iz=Math.round((z-z0)/step)
      const packed=d.surface[ix+iz*d.nx],cls=packed&255
      if(kind==='cobble'&&cls!==2)continue
      if(kind!=='cobble'&&cls===3)continue
      const y=ground(x,z),above=y+z*r.river.fall
      const row=section(r,z),trail=Math.abs(x-row.path)-r.trail.width/2
      const patch=hash(Math.floor(x/2),Math.floor(z/2),c.seed)
      const fertility=((packed>>>8)&255)/255
      let size,chance
      if(kind==='cobble'){
        if(above<-.48||above>.75)continue
        size=freq===1?.12+.35*rand(3)**3:.023+.098*rand(3)**2
        chance=(freq===1?.23:.58)*(.55+.75*patch)*(above>.48?.5:1)
      }else if(kind==='fern'){
        size=.28+.38*rand(3)
        chance=.63*fertility*(.18+patch)
      }else if(kind==='sedge'){
        size=.13+.33*rand(3)
        chance=above>.28&&above<1.6?.66*patch:fertility*.4*patch
      }else{
        size=.07+.26*rand(3)
        chance=cls===0?.12:.49*fertility
      }
      if(rand(2)>=chance*c.density[kind])continue
      if(kind!=='cobble'&&(above<.17||(kind!=='twig'&&trail<size)))continue
      if(kind==='cobble'&&occupied(x,z,size))continue
      if(kind==='cobble'&&size>.32&&[...sites,...r.views].some(v=>Math.hypot(x-v.x,z-v.z)<1))continue
      const p={id:[c.id,salt,i,j].join('/'),kind,x,y:round(y),z,size:round(size),angle:round(rand(4)*Math.PI*2),
        variant:Math.floor(rand(5)*6),tone:round(rand(6)),wet:round(Math.max(0,Math.min(1,1-above/.32)))}
      add(p)
      if(kind==='cobble'){
        const b=bin(x,z)
        if(!bins.has(b))bins.set(b,[])
        bins.get(b).push(p)
        if(size>.32)solids.push({id:p.id,kind,x,z,endX:x,endZ:z,radius:p.size*.83})
      }
    }
  }
  return {cells,sites,solids,counts}
}
export function bakeBanks(b,file){
  const {folder,report:{recipe:r,nx,nz,revision}}=b
  const load=(f,Type)=>{
    const bytes=readFileSync(join(folder,f))
    assert.equal(digest(bytes),b.report.hashes[f])
    return new Type(bytes.buffer.slice(bytes.byteOffset+28,bytes.byteOffset+bytes.length))
  }
  const config=JSON.parse(readFileSync(file))
  const {cells,...summary}=populate(r,{nx,nz,h:load('ground.bin',Float32Array),surface:load('surface.bin',Uint32Array)},config)
  const payloads=Object.entries(cells).map(([name,items])=>[name,JSON.stringify(items)])
  const tiles=Object.fromEntries(payloads.map(([k,data])=>[k,digest(data)]))
  const body={version:1,world:config.id,fall:r.river.fall,revision,cellSize,...summary,tiles}
  const id=digest(JSON.stringify(body)).slice(0,16)
  const path=join(folder,'banks',id)
  mkdirSync(path,{recursive:true})
  const manifest={...body,id}
  for(const [k,text] of [...payloads,['manifest',JSON.stringify(manifest,null,2)]]){
    const target=join(path,k+'.json')
    if(!existsSync(target))writeFileSync(target,text,{flag:'wx'})
    else assert.equal(digest(readFileSync(target)),digest(text),'Habitat cache mismatch')
  }
  return {manifest,path}
}
