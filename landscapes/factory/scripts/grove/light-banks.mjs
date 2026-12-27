// The pre-SDK foliage pipeline accepts one tint per draw. Preserve the same
// plants and representation boundaries. Split only selected batches into a
// few material groups which can share a mesh, all textures and wind phases.
import {clamp} from './math.mjs'
import {openness} from './aperture.mjs'
import assert from 'node:assert/strict'

const leafy=new Set(['fir','maple','willow','tuft','sorrel','fern','salal','flower','litter'])
const needles=new Set(['fir','vista'])
const levels={
  // A far crown includes sunlit upper growth. Ground contact should not
  // darken all of its needles just because the low branches are in shade.
  fir:[[.78,.85,.96],[1.24,1.19,1.03]],
  wood:[[.71,.78,.88],[1.22,1.05,.91]],
  exposed:[[.5,.63,.77],[1.49,1.49,1.09]],
  salal:[[.746,.814,.861],[1.08,1.04,1.02]],
  fine:[[.41,.51,.69],[1.04,1.09,.94],[1.6,1.54,1.03]]
}
export function splitBanks(input,bytes,field,scheme='understory'){
  assert(['pockets','understory','all','three'].includes(scheme))
  const banks=new Map(),output=Buffer.from(bytes),replacement=new Map()
  assert.equal(bytes.length%28,0)
  for(const d of input){
    if(!d.bank)continue
    const [start,n]=d.bank
    assert(Number.isInteger(start)&&Number.isInteger(n)&&n>0&&start>=0&&28*(start+n)<=bytes.length)
    const type=d.mesh.split('-')[1]
    if(scheme==='pockets'&&!['salal','tuft','fern'].includes(type))continue
    if(!leafy.has(type)||scheme==='understory'&&['fir','willow','litter'].includes(type))continue
    const group=banks.get(start)??{draws:[],count:0,type}
    assert.equal(type,group.type)
    group.draws.push(d);group.count=Math.max(group.count,n)
    banks.set(start,group)
  }
  const summary={scheme,before:input.length,groups:0,split:0,counts:[0,0,0]}
  const [left,top,span]=field.encoding
  for(const [start,{draws,count,type}] of banks){
    const fir=type==='fir',tiers=scheme==='three'&&!fir?3:2
    const groups=Array.from({length:tiers},()=>[])
    for(let i=0;i<count;i++){
      const b=28*(i+start),x=bytes.readFloatLE(b+8),z=bytes.readFloatLE(b+16)
      const edge=clamp(Math.min(x-left,z-top,left+span-x,top+span-z)/8)
      // Stable ecological variation is independent of streaming order.
      const id=bytes.readUInt32LE(b)/4294967296
      const light=openness(field,x,z)*edge+(1-edge)*.23+(id-.5)*.136
      const bin=tiers===2?Number(light>(fir?.188:.302)):Number(light>.193)+Number(light>.484)
      groups[bin].push(i)
      summary.counts[bin]++
    }
    summary.groups++
    if(groups.filter(g=>g.length).length>1)summary.split++
    let cursor=start
    for(const [j,group] of groups.entries()){
      if(!group.length)continue
      const first=cursor
      for(const i of group){
        const src=(start+i)*28
        bytes.copy(output,28*cursor++,src,src+28)
      }
      for(const d of draws){
        // Original banks are nested prefixes. A stable partition preserves
        // every prefix, even if a distant draw reaches more plants.
        let a=0,b=group.length
        while(a<b){
          const k=(a+b)>>1
          if(group[k]<d.bank[1])a=k+1
          else b=k
        }
        if(!a)continue
        const tones=fir?needles.has(d.color)?levels.fir:levels.wood:tiers===3?levels.fine:type==='salal'&&['salal','verge','underleaf'].includes(d.color)?levels.salal:levels.exposed
        const tint=d.tint.map((c,k)=>k===3?c:clamp(c*tones[j][k]))
        const list=replacement.get(d)??[]
        list.push({...d,tint,bank:[first,a]})
        replacement.set(d,list)
      }
    }
    assert.equal(cursor,start+count)
  }
  const draws=input.flatMap(d=>replacement.get(d)??[d])
  const references=rows=>rows.reduce((s,d)=>s+(d.bank?.[1]??0),0)
  assert.equal(references(draws),references(input))
  return {draws,bytes:output,summary:{...summary,after:draws.length}}
}
