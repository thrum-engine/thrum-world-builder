import test from 'node:test'
import assert from 'node:assert/strict'
import {box} from './machines/site.mjs'
import {checkMachines,sweptBounds,withinSlab} from './machines/envelope.mjs'

const almost=(a,b)=>assert(Math.abs(a-b)<1e-8, a+' != '+b)
const rotor={body:'base',parts:[{model:'arm',socket:'shaft',joint:'crank',rotation:[0,0,0,1]}],
  joints:[{id:'crank',socket:'shaft',type:'revolute',axis:[1,0,0]}],sockets:{shaft:[0,1,0]}}
const bounds=name=>name==='base'?[[-1,0,-.3],[1,.5,.3]]:[[0,.1,.4],[.3,.3,.5]]
test('a handle traces a full circle, including points between cardinal stops',()=>{
  const [a,b]=sweptBounds(rotor,bounds)
  const r=Math.hypot(.3,.5)
  assert.deepEqual(a.slice(0,2),[-1,0])
  almost(a[2],-r)
  almost(b[1],1+r)
  almost(b[2],r)
  assert.throws(()=>sweptBounds({...rotor,joints:[]},bounds),/rotary/)
  const joint={...rotor.joints[0],axis:[0,1,1]}
  assert.throws(()=>sweptBounds({...rotor,joints:[joint]},bounds),/axis/)
})

test('an oblique shaft covers every rest-box corner throughout the turn',()=>{
  const axis=[.36,.48,.8]
  const [a,b]=sweptBounds({...rotor,joints:[{...rotor.joints[0],axis}]},bounds)
  // Rotate a corner independently with Rodrigues’ formula.
  const [x,y,z]=axis
  for(const u of [0,.3])for(const v of [.1,.3])for(const w of [.4,.5]){
    const dot=x*u+y*v+z*w,cross=[y*w-z*v,z*u-x*w,x*v-y*u]
    for(let i=0;i<200;i++){
      const angle=Math.PI*i/100
      const p=[u,v,w].map((n,k)=>rotor.sockets.shaft[k]+n*Math.cos(angle)+
        cross[k]*Math.sin(angle)+axis[k]*dot*(1-Math.cos(angle)))
      p.forEach((value,k)=>assert(value>=a[k]-1e-8&&value<=b[k]+1e-8))
    }
  }
})

test('a high banner can overhang the crank, but a crossing edge or falling object cannot',async()=>{
  const one=vertices=>({attributes:{POSITION:vertices},indices:[0,1,2]})
  const mast=one([0,-1,-.1, 0,-1,.1, .6,5,.1])
  const scarf=one([-3,4,0, 3,4,0, 0,5,0])
  const model={pivot:[0,0,0],geometry:[mast,scarf]}
  const shape=withinSlab('mast',model,[4,0,4],90,[0,1])
  almost(shape.x,4+1/60)
  almost(shape.z,3.85)
  almost(shape.w,.05)
  const flag={geometry:[scarf],pivot:[0,0,0]}
  assert.equal(withinSlab('flag',flag,[0,0,0],0,[0,1]),undefined)
  assert(withinSlab('flag',flag,[0,-5,0],0,[.1,1],.2))
  const winch={id:'drum',low:0,high:1,margin:.1,shape:box('drum',4,4,1,1)}
  const other={id:'mast',low:-1,high:5,shape}
  await assert.rejects(checkMachines([winch],[other]),e=>
    e.diagnostic.code==='MACHINE_CLEARANCE'&&e.diagnostic.path==='drum/mast')
  await checkMachines([winch],[{...other,low:1}])
  await checkMachines([winch],[{...other,shape:{...shape,x:5}}])
})
