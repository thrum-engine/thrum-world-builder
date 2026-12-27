// Extract one instance and five actual player poses. All other plants,
// water, wind and post effects are absent in both arms of the comparison.
import {join,resolve} from 'node:path'
import {readFileSync,readdirSync,mkdirSync,copyFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {json,save} from '../files.mjs'
import {instanceKey} from '../probe.mjs'
import {cook} from '../thrum.mjs'
const [from,film,to,exe,asset,id,at]=process.argv.slice(2)
const dir=resolve(to),source=join(dir,'source')
mkdirSync(source,{recursive:true})
const probe=json(join(from,'probe.json')),movie=json(join(film,'thrum.json'))
const raw=readFileSync(join(from,'plants.bin')),key=instanceKey(id)
const draws=probe.draws.filter(d=>d.mesh.startsWith('mesh-'+asset+'-0-'))
assert(draws.length)
const files=readdirSync(join(from,'source')),names=new Set()
const [first,n]=draws[0].bank
let item
for(let j=first;j<first+n;j++){
  const i=j*28
  if(raw.readBigUInt64LE(i).toString()!==key)continue
  const [x,y,z,scale,yaw]=Array.from({length:5},(_,k)=>raw.readFloatLE(i+8+k*4))
  item={key,root:[x,y,z],scale,yaw}
}
assert(item,'Instance outside the near draw band')
for(const d of draws){
  delete d.bank
  d.instances=[item];d.wind=[0,0]
  for(const name of [d.mesh,d.color,d.normal,d.mask].filter(Boolean)){
    const file=files.find(v=>v.startsWith(name+'.'))
    assert(file,'Missing '+name)
    names.add(file)
  }
}
const shots=[],rows=[]
for(const i of [-2,-1,0,1,4].map(t=>Number(at)+t)){
  const {eye,at:aim,fov}=movie.shots[i]
  const depth=eye.reduce((acc,v,k)=>acc+(item.root[k]+(k===1?draws[0].band[1]*item.scale:0)-v)*(aim[k]-v),0)
  rows.push({frame:i,depth})
  shots.push({name:'walk'+i,eye,at:aim,fov})
}
for(const file of names)copyFileSync(join(from,'source',file),join(source,file))
const count=names.size-draws.length
const pub=cook({dir,expected:draws.length+3*count,textureCount:count,meshCount:draws.length},resolve(exe),false)
const spec={extent:probe.extent,fps:30,settle:7,interval:2,temporal:'spatial',
  sun:[336,2.25],exposure:-.73,grove:{indexed:true},draws,shots}
save(join(dir,'band.json'),spec)
for(const d of draws)delete d.band
save(join(dir,'fixed.json'),spec)
save(join(dir,'pivot.json'),{id,asset,rows,head:pub.head})
console.log(id,pub.head,rows)
