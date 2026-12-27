import test from 'node:test'
import assert from 'node:assert/strict'
import {Euler,Matrix4,Vector3 as Point} from 'three'
import {clusterBase,clusterGap} from './emergence.mjs'
import {rimHeight} from './grounding.mjs'
import {floorAt} from './reach.mjs'
import {sward} from './verge.mjs'
import {flower} from './flowers.mjs'
import {sorrel} from './sorrel.mjs'

const grid={origin:[-1,-1],size:[17,17],step:.125}
const h=Float32Array.from({length:289},(_,i)=>Math.sin(i*.132+1)*.177+Math.sin(i*.418)*.134)
const height=(x,z)=>floorAt(grid,h,x,z)

test('dips between vertices and stationary stems on other tiers count toward plant contact',()=>{
  function root(x){
    const part={material:'culm',indices:[0,1,2],attributes:{
      POSITION:[x,-.03,0,-x,-.03,0,.7,-.42,.78],_WIND:[0,0,0,32,0,0,0,32,0,8,2,32]}}
    return {parts:[part]}
  }
  const levels=[{name:'near'},{name:'middle'},{name:'card'}]
  const models={near:root(.01),middle:root(.135),card:{parts:[{material:'sward'}]}}
  const base=clusterBase('tuft-3',{levels},models)
  assert.deepEqual(base,clusterBase('tuft-3',{levels:[...levels].reverse()},models))
  assert.equal(base.xyz.length,12)
  assert.equal(base.pairs.length,4)
  assert.equal(clusterBase('tuft-1',{levels},models),undefined)
  const pose={x:0,y:0,z:0,yaw:0,tilt:[0,0],scale:[1,1,1]}
  const trench=x=>-Math.max(0,.1-Math.abs(x))
  assert(Math.abs(clusterGap(base,pose,grid,trench)-.07)<1e-10)
})
test('cluster bases match a separate matrix and edge sampler across slopes and scales',()=>{
  for(const [kind,id,make,n] of [['flower',1,flower,4],['tuft',5,sward,2],['sorrel',0,sorrel,4]]){
    const levels=Array.from({length:n},(_,i)=>make(id,i))
    const models=Object.fromEntries(levels.map(m=>[m.name,{parts:m.parts().map(p=>p.buffers())}]))
    const base=clusterBase(kind+'-'+id,{levels},models)
    const {xyz,pairs}=base
    assert(xyz.length>=15&&pairs.length>=8)
    if(kind==='flower')assert(xyz.every((x,i)=>i%3!==1||x>-.021),'A drooping leaf is not a planted stalk')
    const pt=i=>xyz.slice(i,i+3)
    const edges=Array.from({length:pairs.length/2},(_,i)=>[pt(pairs[i*2]),pt(pairs[i*2+1])])
    for(let i=0;i<32;i++){
      const tilt=[Math.cos(i*.48)*.4,Math.sin(i)*.27],yaw=i*.678
      const pose={tilt,yaw,scale:[1.18,.79,1.66],x:.5*Math.sin(i),y:-.043,z:.61*Math.cos(i*.67)}
      const matrix=new Matrix4().makeRotationFromEuler(new Euler(tilt[0],yaw,tilt[1],'ZXY'))
        .scale(new Point(...pose.scale)).setPosition(pose.x,pose.y,pose.z)
      const current=clusterGap(base,pose,grid,height)
      assert(Math.abs(current-rimHeight(edges,matrix,grid,height).high)<1e-10)
      pose.y-=Math.max(0,current+.002)
      assert(clusterGap(base,pose,grid,height)<-.001999)
    }
  }
})

