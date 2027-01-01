import test from 'node:test'
import assert from 'node:assert/strict'
import {gzipSync} from 'node:zlib'
import {createHash} from 'node:crypto'
import * as T from 'three'
import {Surface} from '../web/lab/surface.js'
import {Touch} from '../web/lab/touch.js'
import {responseFor} from '../web/lab/load.js'

test('a full body uses only the response for its UV order, including a subarray of the glTF',async()=>{
  const uv=new Float32Array([0,0,.25,.75,0,.125,1,0,1,1]).subarray(2,8)
  const item=new T.BufferAttribute(uv,2), data=new Uint8Array([5,19,255])
  const key=createHash('sha256').update(uv).digest('hex')
  const fetcher=async url=>{
    if(url!=='/lab/playground/touch-'+key+'.bin')return new Response(null,{status:404})
    return new Response(gzipSync(data))
  }
  assert.deepEqual(await responseFor(item,fetcher),data)
  const bad=async data=>responseFor(item,async()=>new Response(new Uint8Array(data)))
  assert.equal(await bad([4,5]),null)
  assert.equal(await bad([4,127,12]),null)
  assert.equal(await bad([0,0,0]),null)
  assert.equal(await responseFor(null,fetcher),null)
  assert.equal(await responseFor(item,async()=>new Response('<html>',{headers:{'content-type':'text/html'}})),null)
  item.setX(1,.5)
  assert.equal(await responseFor(item,fetcher),null)
})

// Two independent sites and one triangle crossing the lining, all carried by Head.
function fixture(give=new Uint8Array([20,20,20,7,7,7,255])){
  const skin={count:7,position:new Float32Array(21),index:[0,1,2,3,4,5,0,3,6],skinIndex:new Uint16Array(28),
    place:()=>({x:0,y:0,z:0}),uvAt:()=>[0,0],moved(){},spread(h,r,f){for(const i of this.index.slice(3*h.tri,3*h.tri+3))f(i,0,1);return [0,0,0]}}
  const q=new Touch({T,surface:skin,give,skeleton:{bones:[{name:'Head'}]},uniforms:{},deform(){},patch(){}})
  const take=tri=>q.take(0,{tri,b1:.3,b2:.2,x:0,y:0,z:0,nx:0,ny:0,nz:1},{direction:new T.Vector3(0,0,-1)})
  const advance=seconds=>{for(let i=0;i<Math.round(60*seconds);i++)q.step(1/60)}
  const travel=v=>{const p=new Float32Array(21);q.move(v,p,3*v);return 1000*Math.hypot(...p)}
  return {q,take,advance,travel}
}

test('the same pressure and drag distinguish regions and release cleanly',()=>{
  const {q,take,advance,travel}=fixture()
  take(0);advance(.55)
  const cheek=travel(0)
  assert.ok(cheek>7)
  assert.ok(travel(3)<cheek*.4)
  assert.equal(travel(6),0)
  q.drag(0,new T.Vector3(.025,0,0));advance(.35)
  const pulled=travel(0)
  assert.ok(pulled>15 && travel(3)===0)
  q.drop(0);advance(1)
  assert.ok(travel(0)<.05)
  take(1);advance(.55)
  assert.ok(travel(3)<cheek*.4 && travel(3)>2)
  q.drag(0,new T.Vector3(.025,0,0));advance(.35)
  assert.ok(travel(3)<pulled*.6 && travel(3)>3)
  assert.equal(travel(6),0)
  q.drop(0);advance(5) // includes the blush, which outlasts the motion
  assert.equal(q.live,false)
  assert.ok(q.grip.every(x=>x===0))
})

test('interpolate three corners and preserve the bone fallback on other meshes',()=>{
  const {q}=fixture()
  assert.ok(Math.abs(q.giveAt({tri:2,b1:.5,b2:.2})-.011875)<1e-8)
  const legacy=fixture(null)
  legacy.take(0);legacy.advance(.55)
  assert.equal(legacy.q.hands[0].give,.012)
  const was=legacy.travel(0)
  legacy.take(1);legacy.advance(.55)
  assert.equal(was,legacy.travel(3))
})

test('head and camera motion cannot change a stationary press into a drag',()=>{
  const {q,take,advance}=fixture(), h=q.hands[0], camera=new T.PerspectiveCamera(20,1.25,.01,4)
  camera.position.set(.2,0,.4)
  camera.lookAt(0,0,0)
  camera.updateMatrixWorld()
  take(1)
  q.stage.surface.place=()=>({x:-.021,y:.014,z:.003})
  q.follow(0,camera,0,0)
  advance(.17)
  assert.equal(h.kind,'press')
  assert.ok(h.pull.length()<1e-8)
  const at=h.point.clone().project(camera)
  q.follow(0,camera,.09,-.03)
  const travel=h.point.clone().project(camera).sub(at)
  assert.ok(travel.distanceTo(new T.Vector3(.09,-.03,0))<1e-8)
  assert.equal(h.kind,'pull')
})

test('the physical solver and the stage never add two broad pulls, even on a skipped worker frame',()=>{
  const {q,take,advance,travel}=fixture()
  q.solved=()=>true
  take(0);advance(.35)
  assert.ok(travel(0)>1 && travel(0)<=1.61)
  q.drag(0,new T.Vector3(.03,0,0));advance(.2)
  assert.ok(q.hands[0].point.x>.02)
  assert.ok(travel(0)<1.61)
  q.drop(0);advance(.12)
  assert.ok(travel(0)<.5)
})

test('linings follow their own rim without transferring a pinch to the facing surface',()=>{
  // The return path lies 2 mm above the opposite skin at the end of
  // a 6 cm fold. The rim crosses a texture seam and the lining starts there.
  const xyz=[],index=[],n=61
  for(let i=0;i<2*n;i++)for(let j=0;j<2;j++)xyz.push(Math.min(i,2*n-1-i)*.001,.001*j,i<n?0:.002)
  const twin=xyz.length/3, at=2*(n-1)
  xyz.push(...xyz.slice(at*3,at*3+3))
  for(let i=0;i<2*n-1;i++){
    const a=2*i,b=a+1,c=a+2,d=a+3
    index.push(a,b,c,c,b,d)
  }
  index[6*(n-1)]=twin
  const mesh=new Surface({position:new Float32Array(xyz),index:new Uint32Array(index)})
  const soft=new Float32Array(mesh.count).fill(.007,0,2*n)
  soft[twin]=soft[at]
  const limits={give:.007,soft,most:.00875,strain:.7}
  const profile=i=>{
    const gate=new Float32Array(mesh.count)
    mesh.spread({tri:i*2,b1:.25,b2:.25},.033,(v,d,w)=>{gate[v]=w},limits)
    return gate
  }
  const end=profile(1)
  assert.ok(end[2]>.99)
  assert.equal(end[4*n-4],0)
  const edge=profile(n-3)
  assert.equal(edge[twin],edge[at])
  assert.ok(edge[2*n]>.85 && edge[2*n]<edge[at])
  soft[at]=soft[twin]=.003
  const held=profile(n-5)
  assert.ok(held[at]<.44)
  assert.ok(held[at+2]>0)
  for(let i=0;i<index.length;i+=3)for(let k=0;k<3;k++){
    const a=index[i+k],b=index[i+(k+1)%3]
    const len=Math.hypot(...[0,1,2].map(j=>xyz[3*a+j]-xyz[3*b+j]))
    assert.ok(Math.abs(held[a]-held[b])*limits.most<=limits.strain*len+1e-8,`${a}:${held[a]} to ${b}:${held[b]} over ${len}`)
  }
})

test('the lining alone cannot start a pinch, including on an already used hand',()=>{
  const {q,take,advance}=fixture()
  take(1);advance(.35)
  q.soft.fill(0)
  take(0);advance(.35)
  assert.ok(!q.hands[0].on)
  assert.equal(q.uniforms.handRest.value[0].w,0)
  assert.equal(q.grip.some(x=>x>0),false)
})
