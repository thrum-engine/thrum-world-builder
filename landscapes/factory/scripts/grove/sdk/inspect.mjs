// Connect a picked logical ID to the actual packed pose, not a regenerated
// seed. A root may have turned to stay in the mud after the canopy was grown.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {local} from '../project.mjs'
import {previous} from './managed.mjs'

export function locateInPage(bytes,key,grid) {
  assert.equal(bytes.toString('ascii',0,4),'TPL1')
  let index=0
  for(let offset=4;offset<bytes.length;index++){
    assert(offset+21<=bytes.length,'Missing instance header')
    const start=offset+21,end=start+bytes[offset+20]
    assert(end>start&&end<=bytes.length,'Missing instance ID')
    if(bytes.toString('utf8',start,end)===key) {
      const [x,y,z,yaw,scale]=Array.from({length:5},(_,i)=>bytes.readInt32LE(offset+4*i)/1e4)
      return {id:key,index,at:[x+grid.x,y,z+grid.z],local:[x,y,z],yaw,scale}
    }
    offset=end
  }
  return null
}

export function selection(root,world,id) {
  const {report,files}=previous(root)
  const scene=report?.worlds.find(s=>s.id===world)
  assert(scene,'Run grove sdk for '+world)
  const {staging,terrain:{grid}}=scene
  if(Object.hasOwn(staging.anchors,id)){
    const item=staging.items.find(row=>row.id===id)
    const actor=staging.actors.find(row=>row.id===id)
    const machine=staging.machines?.find(m=>m.id===id)
    const foundation=staging.foundations.find(row=>row.id===id)
    return {world,kind:item?'item':actor?'actor':machine?'machine':'anchor',id,...staging.anchors[id],
      model:item?.model,actor,foundation,machine,berth:staging.moorings.find(row=>row.id===item?.berth)}
  }
  for(const name of Object.keys(files)) {
    if(!name.startsWith('assets/world/'+world+'/')||!/-p\d+\.data\.bin$/.test(name))continue
    const pose=locateInPage(readFileSync(local(root,name)),id,grid)
    if(!pose)continue
    const asset=name.split('/').at(-1).replace(/-p\d+\.data\.bin$/,'')
    const group=scene.groups.find(row=>row.asset===asset)
    let wind
    if(group?.wind){
      let share=255
      if(group.wind.bytes){
        const page=name.replace(/\.data\.bin$/,'-wind.data.bin')
        assert(Object.hasOwn(files,page),'No recorded wind survey for '+name)
        const bytes=readFileSync(local(root,page))
        assert(pose.index<bytes.length,'Missing wind exposure for '+id)
        share=bytes[pose.index]
      }
      wind={along:group.wind.along,exposure:share/255}
    }
    return {world,kind:'plant',asset,file:name,...pose,
      ...(wind?{wind}:{}),
      ...(group?.distant?{levels:[group.level,...group.distant.map(m=>m.level)]}:{}),
      ...(group?.kit?{kit:group.kit,member:group.member,lod:group.level,patch:id.split('/')[1]}:{}),contact:group?.contact?.changed.find(row=>row.id===id)}
  }
  assert.fail('No delivered ID '+id+' in '+world+'. Check the current pixel or its review receipt.')
}
