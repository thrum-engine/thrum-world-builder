import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {Cave} from '../web/lab/mouth/cave.js'

function aperture(gap,shift,angle=0){
  const n=33,m=11,span=.025
  const side=(count,i)=>(2*i/(count-1)-1)*span
  const S=new Float32Array(2*m*4)
  const skin=[0,1].map(l=>Array.from({length:m},(_,i)=>{
    const v=l*m+i
    S.set([side(m,i),gap*(.5-l),.01,.5*l],4*v)
    return [v]
  }))
  const turn=new T.Matrix3().setFromMatrix4(new T.Matrix4().makeRotationY(angle))
  const move=new T.Vector3(.001*angle,0,0)
  const c=Object.create(Cave.prototype)
  const now=[0,1].map(l=>Array.from({length:n},(_,i)=>new T.Vector3(side(n,i),gap*(.5-l),.01)))
  const face={rest:S,at(v,d){d[0]=shift*(v>=m?1:-1)}}
  c.lips={face,jaw:{turn,move},now,gap0:new Float32Array(n)}
  c.skin=skin
  const rim=Array.from({length:2*m},()=>new T.Vector3()),bulge=rim.map(v=>v.clone())
  c.stand(rim,bulge)
  return {rim,bulge,turn,move}
}
test('the opening that shades a crown follows the same posed point in three dimensions',()=>{
  const delta=.002,a=.13
  const {rim,bulge,turn,move}=aperture(.011,delta,a)
  const p=new T.Vector3(delta,-.0055,.01)
  const actual=p.clone().applyMatrix3(turn).add(move).lerp(p,.5)
  for(const band of [rim,bulge]){
    assert.ok(band[16].distanceTo(actual)<1e-8)
    assert.ok(Math.abs(band[5].x+delta)<1e-8)
  }
})
test('a contact pose uses the seal while skin slides on either side',()=>{
  const {rim}=aperture(0,.002)
  for(let i=0;i<11;i++)assert.equal(rim[i].distanceTo(rim[21-i]),0)
})


// A longitudinal section with two samples on the same shallow slope.
// Moving the leading sample a micron cannot move the contour six mm.
function section(dz,gap=.008){
  const cave=Object.create(Cave.prototype)
  const rest=new Float64Array([0,.004,.012,0, .002,.010,.018+dz,0,
    0,-.004,.012,0, .002,-.010,.018+dz,0])
  cave.skin=[0,1].map(l=>Array.from({length:11},()=>[2*l,2*l+1]))
  const now=[0,1].map(l=>Array.from({length:33},()=>new T.Vector3(0,(.5-l)*gap,.011)))
  const face={rest,at(){}},jaw={turn:new T.Matrix3(),move:new T.Vector3()}
  cave.lips={face,jaw,now,gap0:new Float32Array(33)}
  const rim=Array.from({length:22},()=>new T.Vector3()),bulge=rim.map(v=>v.clone())
  cave.stand(rim,bulge)
  return {rim,bulge}
}

test('two nearly equal supports do not swap the entire lip depth',()=>{
  const a=section(-1e-6),b=section(1e-6)
  for(const k of [5,16]){
    assert.ok(a.bulge[k].distanceTo(b.bulge[k])<3e-6)
    const p=a.bulge[k],sign=k===5?1:-1
    assert.ok(p.distanceTo(new T.Vector3(.001,.007*sign,.015))<3e-6)
  }
})
test('an unchanged outer lip keeps its contour as the inner seal opens',()=>{
  const a=section(0,0),b=section(0)
  assert.ok(a.rim[5].equals(a.rim[16]))
  for(const k of [5,16])assert.ok(a.bulge[k].distanceTo(b.bulge[k])<1e-8)
})

