import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {Fingers} from '../web/lab/hair/fingers.js'

const bone=(x=0)=>({bone:{matrixWorld:new T.Matrix4().makeTranslation(x,0,0)},unbind:new T.Matrix4()})
const made=()=>{
  const sticks=[],said=[],guides={count:2,points:2,bones:[bone(),bone(1)],view:()=>Float32Array.of(0,0,0,0, 0,-.1,0,0, 0,0,-.5,0, 0,-.1,-.5,0),
    touch(i,s){sticks[i]=s?{from:s.from.toArray(),to:s.to.toArray(),radius:s.radius}:null;said.push(i)},restyle(){said.push('style')}}
  return {guides,sticks,said,fingers:new Fingers(guides,{
    tuck:{axis:[1,0,0],neck:0,strokes:[{points:[[0,0,0],[0,0,-.1],[0,-.1,-.1]],half:.05,radius:.01,cling:.5,seconds:1,waits:.5}]},
    back:{axis:[1,0,0],neck:1,strokes:[{points:[[0,0,0],[0,0,-.2]],half:.1,radius:.02,cling:.3,seconds:1,waits:0},{points:[[0,.1,0],[0,.1,-.2]],half:.1,radius:.02,cling:.3,seconds:1,waits:0}]}})}
}
const near=(a,b,what)=>a.forEach((v,i)=>assert.ok(Math.abs(v-b[i])<1e-6,`${what}: ${a} against ${b}`))

test('a finger goes its way with the head, waits at the end and leaves',async()=>{
  const {fingers,sticks}=made();let done=false
  const way=fingers.play('tuck').then(()=>{done=true})
  fingers.step(1e-9);near(sticks[0].from,[-.05,0,0],'it begins at the beginning');near(sticks[0].to,[.05,0,0],'and lies along its axis')
  fingers.step(.5);near(sticks[0].from,[-.05,0,-.1],'half the time is half the way')
  fingers.step(.6);near(sticks[0].from,[-.05,-.1,-.1],'at the end it waits')
  await Promise.resolve();assert.equal(done,false)
  fingers.step(.5);assert.equal(sticks[0],null);await way;assert.equal(done,true)
})

test('two at once, each on its own bone',()=>{
  const {fingers,sticks}=made()
  fingers.play('tuck','back','nobody knows this one');fingers.step(1e-9)
  near(sticks[0].from,[-.05,0,0],'with the head');near(sticks[1].from,[.9,0,0],'with the neck');assert.equal(sticks.length,2)
})

test('the second stroke begins when the first is over and the hair has fallen',()=>{
  const {fingers,sticks}=made();let done=false
  fingers.play('back').then(()=>{done=true})
  fingers.step(1e-9);fingers.step(1.01);assert.equal(sticks[0],null)
  fingers.step(.1);assert.equal(sticks[0],null,'not yet')
  fingers.step(.1+1e-6);near(sticks[0].from,[.9,.1,0],'from the beginning of the other')
  fingers.step(1);assert.equal(fingers.running[0],null)
})

test('the comb goes into the nearest hair beneath the pointer',()=>{
  const {fingers,sticks}=made(),ray=(x,y)=>({origin:new T.Vector3(x,y,1),direction:new T.Vector3(0,0,-1)})
  assert.equal(fingers.take(ray(.1,0)),false,'there is no hair there')
  assert.equal(fingers.take(ray(0,0)),true)
  fingers.drag(ray(0,0));assert.equal(sticks.length,3)
  assert.ok(sticks.every(s=>s.from[2]>0&&s.to[2]<0),'through the nearer of the two guides')
  for(let i=1;i<40;i++)fingers.drag(ray(.005*i,0))
  const row=sticks.map(s=>s.from);assert.ok(Math.abs(row[0][1]-row[2][1])>.03&&Math.abs(row[0][0]-row[2][0])<.002,'its teeth stand square to where it goes')
  fingers.drop();assert.deepEqual(sticks,[null,null,null])
})

test('styling it again lets go of everything first',()=>{
  const {fingers,sticks,said}=made()
  fingers.play('tuck');fingers.step(.1);fingers.style()
  assert.equal(sticks[0],null);assert.equal(said.at(-1),'style')
})
