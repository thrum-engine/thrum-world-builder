// Lay down the largest stones before the surrounding forest competes for
// light or soil. Use each game's own mineral palette and seating process.
import assert from 'node:assert/strict'
import {random,clamp} from './math.mjs'
import {formation} from './formation.mjs'

export function outcrop(f,{seed,registry,variants,bank,free,place}){
  assert(variants?.length,f.id+' needs rock variants in understory.rock')
  const [x,z]=f.center,origin=bank(x,z)
  const slabs=variants.filter(i=>i>=6)
  const small=variants.filter(i=>i<6)
  const pieces=slabs.length?slabs:variants
  const key='scree/boulders/'+f.id
  const r=random(seed,key)
  // Bedding follows the contour unless the map gives a strike. A few
  // detached blocks roll into the lee and expose a different face.
  const strike=f.yaw!=null?f.yaw*Math.PI/180:
    origin.slope>.07?Math.atan2(origin.dx,-origin.dz):r(0,Math.PI)
  const cos=Math.cos(strike),sin=Math.sin(strike),deposits=[]
  function settle(id,x0,z0,s,ids,chip){
    const roll=random(seed,id,'shape')
    const asset='rock-'+ids[Math.floor(roll()*ids.length)]
    const sy=s*roll(.83,1.29),sz=s*roll(.74,1.16)
    const [bound]=formation([{id,asset,x:x0,z:z0,scale:[s,sy,sz]}],registry)
    const reach=bound?.radius??1.6*s
    if(Math.hypot(x0-x,z0-z)+reach>f.radius||!free(x0,z0,reach))return
    const k=bank(x0,z0)
    if(k.dy<-.26||k.slope>(chip?.82:1.04)||k.clearance<reach+.12)return
    if(deposits.some(p=>Math.hypot(x0-p.x,z0-p.z)<.81*(reach+p.reach)))return
    const turn=chip?.96:.32
    const yaw=strike+(roll()<.5?Math.PI:0)+roll(-turn,turn)
    const placed=place(id,asset,x0,z0,s,yaw,{sy,sz,loose:true,range:clamp(Math.sqrt(s)*1.18,.5,1.55),
      y:k.y-s*(roll(.025,.107)+.17*k.slope),tone:roll(.74,1.1),
      tilt:[-.38*k.dz+roll(-.16,.16),.38*k.dx+roll(-.16,.16)]})
    if(placed)deposits.push({x:x0,z:z0,reach,s})
    return placed
  }
  for(let i=0;i<f.count;i++){
    const id=key+'/'+i,q=random(seed,id)
    const s=i===0?f.scale:f.scale*q(.49,.91)*(1-.29*i/f.count)
    let accepted
    for(let j=0;j<96&&!accepted;j++){
      const a=q(0,2*Math.PI),d=!i&&!j?0:f.radius*Math.sqrt(q())
      const u=Math.cos(a)*d,v=Math.sin(a)*d*(j<48?.58:1)
      accepted=settle(id,x+u*cos-v*sin,z+v*cos+u*sin,s,pieces,false)
    }
    assert(accepted,f.id+' fits '+i+' of '+f.count+' boulders. Enlarge the radius, reduce the scale or move away from protected ground.')
  }
  // Each parent sheds smaller fragments on its downhill side. Loose
  // rubble can be skipped. All requested large stones must have a seat.
  for(let i=0;i<f.count;i++){
    const p=deposits[i],k=bank(p.x,p.z)
    const down=k.slope>.04?Math.atan2(-k.dz,-k.dx):strike+(i%2?Math.PI:0)
    for(let j=0;j<12;j++){
      const id=key+'/'+i+'/talus/'+j,q=random(seed,id)
      const s=p.s*q(.065,.31)
      if(s<.046)continue
      const a=down+q(-1.85,1.85),d=p.reach*q(.94,1.91)
      settle(id,p.x+d*Math.cos(a),p.z+d*Math.sin(a),s,small.length?small:variants,true)
    }
  }
}
