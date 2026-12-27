// Read the actual engine mesh, instance banks and triangulated walk surface.
// Cover every inner level and every yaw in the free-roam area. A rim is
// the family of edges below half the deepest vertex at rest. This is a
// conservative issue finder, not a test of moving blades or distant cards.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {readFileSync} from 'node:fs'
import {Matrix4,Vector3} from 'three'
import {rimHeight} from '../grounding.mjs'
import {floorAt} from '../reach.mjs'
import {arrays} from './root-clearance.mjs'
import {json,sha} from '../files.mjs'

const bodies={tuft:['culm','blade'],salal:['cane','blade'],fern:['blade'],flower:['petal'],
  sorrel:['sorrel'],willow:['cane'],maple:['cane'],glass:['wax']}
export function lowEdges(v,f,flowers=false,pointed=false){
  let low=Infinity
  for(let i=1;i<v.length;i+=3)low=Math.min(low,v[i])
  assert(low<0,'Expected a buried foot')
  const map=new Map()
  for(let i=0;i<f.length;i+=3)for(let k=0;k<3;k++){
    const a=3*f[i+k],b=3*f[i+(k+1)%3]
    if(Math.max(v[a+1],v[b+1])>low*.5)continue
    const l=Array.from(v.slice(a,a+3)),r=Array.from(v.slice(b,b+3))
    const id=[l.join('/'),r.join('/')].sort().join(',')
    if(!map.has(id))map.set(id,[l,r])
  }
  if(flowers){
    // Bent basal leaves can curl under the stem. Find the tight, closed
    // ring of an emerging stem, not a blade that hangs below the pivot.
    const short=[...map.values()].filter(([a,b])=>Math.hypot(...a.map((x,i)=>x-b[i]))<.009)
    const linked=new Map()
    for(const edge of short)for(const v of edge)linked.set(v.join('/'),(linked.get(v.join('/'))??0)+1)
    const roots=short.filter(e=>e.every(v=>linked.get(v.join('/'))===2))
    assert(roots.length,'Missing stem foot')
    return roots
  }
  if(pointed){
    // A reduced ribbon can end in a single vertex. Sample each such
    // planted point, even when other stems in the mesh have a full rim.
    const connected=new Set([...map.values()].flat().map(x=>x.join('/')))
    for(const i of f){
      if(v[3*i+1]>low*.5)continue
      const p=Array.from(v.slice(3*i,3*i+3)),key=p.join('/')
      if(!connected.has(key))map.set(key,[p,p])
    }
  }
  assert(map.size,'No edges at base')
  return [...map.values()]
}

export function plantContact(dir,{sceneFile=join(dir,'probe.json'),bankFile=join(dir,'plants.bin')}={}){
  const scene=json(sceneFile),nav=json(join(dir,'walk.json'))
  const buf=readFileSync(join(dir,'floor.f32')),bank=readFileSync(bankFile)
  assert.equal(bank.length%28,0,'Partial plant instance')
  assert.equal(sha(buf),nav.sha256)
  const floor=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4)
  assert.equal(floor.length,nav.size[0]*nav.size[1])
  const height=(x,z)=>floorAt(nav,floor,x,z)
  const [l,t,r,b]=nav.bounds
  const tested=new Set(),exposed=new Set(),levels=new Map(),reports={}
  for(const d of scene.draws){
    if(!d.bank)continue
    const [,kind,variant,tier,material]=d.mesh.split('-')
    // Tilted rosettes have a closed bulb with a single basal pole.
    if(kind==='glass'||!bodies[kind]?.includes(material))continue
    const name=kind+'-'+variant,level=name+'-'+tier
    const row=reports[kind]??={positions:0,levels:0,samples:0,uncertain:0,exposed:0,worst:null}
    assert(/^mesh-[a-z]+-\d+-\d+-[a-z0-9-]+$/.test(d.mesh),'Expected a local plant mesh')
    if(!levels.has(d.mesh))levels.set(d.mesh,lowEdges(...arrays(join(dir,'source',d.mesh+'.glb')),kind==='flower',kind==='tuft'))
    const edges=levels.get(d.mesh)
    const matrix=new Matrix4(),v=new Vector3()
    const [start,count]=d.bank
    assert(Number.isSafeInteger(start)&&Number.isSafeInteger(count)&&start>=0&&count>=0&&(start+count)*28<=bank.length,'Missing plant instances')
    for(let i=0;i<count;i++){
      const index=start+i,j=index*28
      const x=bank.readFloatLE(j+8),y=bank.readFloatLE(j+12),z=bank.readFloatLE(j+16)
      if(x<l||x>r||z<t||z>b)continue
      const scale=bank.readFloatLE(j+20),yaw=-bank.readFloatLE(j+24)*Math.PI/180
      matrix.makeRotationY(yaw).scale(v.setScalar(scale)).setPosition(x,y,z)
      const {high,at,tests}=rimHeight(edges,matrix,nav,height)
      row.levels++
      row.samples+=tests
      if(!tested.has(index)){row.positions++;tested.add(index)}
      if(high>-.0002)row.uncertain++
      if(high>.0002&&!exposed.has(index)){row.exposed++;exposed.add(index)}
      if(!row.worst||high>row.worst.metres){
        row.worst={metres:high,at,key:String(bank.readBigUInt64LE(j)),level,material,origin:[x,y,z]}
      }
    }
  }
  return reports
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  for(const dir of process.argv.slice(2))console.log(JSON.stringify({dir,report:plantContact(dir)}))
}

