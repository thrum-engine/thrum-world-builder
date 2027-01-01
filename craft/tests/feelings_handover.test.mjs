import test from 'node:test'
import assert from 'node:assert/strict'
import {Feelings} from '../web/lab/feelings.js'

function actor(){
  const actions=[]
  const life={habit:1,t:13,letGo(){},blink(){actions.push('blink')},sigh(){actions.push('sigh')},lookAt(){actions.push('look')}}
  const feelings=new Feelings(life,()=>.8)
  feelings.feel('Anger')
  const anger=feelings.on.get('Anger')
  anger.age=1
  anger.level=1
  anger.look={yaw:15}
  anger.glance={yaw:12}
  return {feelings,actions,anger}
}

test('a recorded performance takes over the face without adding gestures',()=>{
  const {feelings,actions,anger}=actor()
  feelings.giveWay()
  assert.equal(anger.level,1)
  assert.equal(anger.gone,0)
  assert.equal(anger.glance,null)
  assert.equal(anger.look,null)
  feelings.step(1/60,13)
  assert.ok(anger.level>0&&anger.level<1)
  const took=anger.gone
  feelings.giveWay()
  assert.equal(anger.gone,took)
  assert.deepEqual(actions,[])
})

test('returning to calm normally still releases a sigh and blink',()=>{
  const {feelings,actions}=actor()
  feelings.feel(null)
  assert.deepEqual(actions,['look','sigh','blink'])
})

test('the same feeling can be selected again after a line',()=>{
  const {feelings,actions}=actor()
  feelings.giveWay()
  feelings.feel('Anger')
  assert.equal(feelings.on.get('Anger').gone,-1)
  feelings.feel(null)
  assert.deepEqual(actions,['look','sigh','blink'])
})
