import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {steps} from '../web/lab/hair/lay.mjs'
import {shaved} from '../web/lab/load.js'

// One portrait from the front, a cell to a millimetre: skin in the middle, hair from 20 mm on to either side.
const wide=121,high=161,left=-60,top=60
function head(name){
  const map=new Uint8Array(3*wide*high)
  for(let b=0;b<high;b++)for(let a=0;a<wide;a++)if(Math.abs(a+left)>=20)map[3*(b*wide+a)+2]=255
  const skin=[];for(let x=-40;x<=40;x++)for(let y=-100;y<=60;y++)skin.push(x,y,0)
  return {map,skin_:new Float32Array(skin),lines:[{name,at:0,wide,high,cell:1,left,top,centre:[0,0,0],right:[1,0,0],up:[0,1,0],toward:[0,0,1],near:0}],middle:[0,0,0],away:()=>null}
}
const lock=(x,z=8)=>Array.from({length:9},(_,j)=>[x,50-10*j,z])
function laid(name,locks){
  const L={...head(name),points:9,count:locks.length,place:new Float32Array(locks.flat(2)),along:new Float32Array(locks.flatMap(()=>[0,10,20,30,40,50,60,70,80])),load:new Float32Array(9*locks.length).fill(1)}
  const said=steps.bare(L,{only:[name]});return {said,x:c=>Array.from({length:9},(_,j)=>L.place[3*(9*c+j)])}
}

test('a lock that hangs before skin a portrait shows bare goes out to the hair, and stays where it grows',()=>{
  const {said,x}=laid('hair_front',[lock(12),lock(-14),lock(35)])
  assert.ok(said.over_skin[0]>60&&said.over_skin[1]<10,JSON.stringify(said))
  assert.equal(x(0)[0],12);assert.equal(x(1)[0],-14) // the roots
  assert.ok(x(0).slice(6).every(v=>v>19.4));assert.ok(x(1).slice(6).every(v=>v<-19.4)) // each to its own side
  assert.deepEqual(x(2),lock(35).map(p=>p[0]),'what lies over hair already is left alone')
})

test('a lock behind her is no hair before her face',()=>{
  const {x}=laid('hair_front_west',[lock(12,-30)])
  assert.deepEqual(x(0),lock(12).map(p=>p[0]))
})

test('locks that end near one another run together to a point, and nothing else moves',()=>{
  const J=21,line=(x,z,end)=>Array.from({length:J},(_,j)=>[x,40-(40-end)*j/(J-1),z]),locks=[line(0,0,-160),line(9,0,-150),line(-7,5,-140),line(80,0,-150),line(3,0,10)]
  const along=l=>l.map(p=>40-p[1]),L={...head('x'),points:J,count:locks.length,place:new Float32Array(locks.flat(2)),along:new Float32Array(locks.flatMap(along)),load:new Float32Array(J*locks.length).fill(1)}
  const was=L.place.slice(),said=steps.tress(L),at=(c,j)=>[0,1,2].map(a=>L.place[3*(c*J+j)+a]),far=(c,j)=>Math.hypot(at(c,j)[0]-at(0,J-1)[0],at(c,j)[2]-at(0,J-1)[2])
  assert.equal(said.joined,2);assert.ok(far(1,J-1)<2.5&&far(2,J-1)<2.5,JSON.stringify([far(1,J-1),far(2,J-1)]))
  for(const c of [1,2])for(let j=0;j<8;j++)assert.deepEqual(at(c,j),[...was.subarray(3*(c*J+j),3*(c*J+j)+3)],'only the last centimetres')
  for(const c of [0,3,4])for(let j=0;j<J;j++)assert.deepEqual(at(c,j),[...was.subarray(3*(c*J+j),3*(c*J+j)+3)],'the one that leads, one far away and one that ends high up')
})

test('beside pictures of the shaved head the face has the form of the shaved head',async()=>{
  const n=2,b=new ArrayBuffer(4+28*n);new Uint32Array(b,0,1)[0]=n;new Uint32Array(b,4,n).set([1,3]);new Float32Array(b,4+4*n,3*n).set([0,0,.002,.001,0,0]);new Float32Array(b,4+16*n,3*n).set([0,0,0,1,0,0])
  const own=globalThis.fetch,g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(new Float32Array(12),3));g.setAttribute('normal',new T.BufferAttribute(new Float32Array([0,0,1,0,0,1,0,0,1,0,0,1]),3))
  const scene=new T.Group(),body=new T.Mesh(g);body.name='Body';scene.add(body)
  try{
    globalThis.fetch=async()=>new Response(b,{headers:{'content-type':'application/octet-stream'}});assert.equal(await shaved(scene,'/x/'),2)
    const p=g.attributes.position.array,q=g.attributes.normal.array
    assert.ok(Math.abs(p[5]-.002)<1e-7&&Math.abs(p[9]-.001)<1e-7&&p[0]===0&&p[6]===0)
    assert.ok(Math.abs(q[9]-Math.SQRT1_2)<1e-6&&Math.abs(q[11]-Math.SQRT1_2)<1e-6,'normals stay as long as they were')
    globalThis.fetch=async()=>new Response(b.slice(0,20),{headers:{'content-type':'application/octet-stream'}});await assert.rejects(shaved(scene,'/x/'),/damaged/)
    globalThis.fetch=async()=>new Response('<html>',{headers:{'content-type':'text/html'}});assert.equal(await shaved(scene,'/x/'),0,'no such file: nothing to take back')
  }finally{globalThis.fetch=own}
})
