import test from 'node:test'
import assert from 'node:assert/strict'
import {joints,exposure,weatheredBed} from './jointing.mjs'
import {column} from './column.mjs'
import {topology,textureStretch} from './topology.mjs'
import {footprint,seatFoot,gaps} from './foot.mjs'

test('cooling cells share a front and each lowered prism remains sealed',()=>{
  for(let i=0;i<4;i++){
    const centres=joints(i,.6)
    for(const {centre,corners} of centres){
      assert(corners.length>=4&&corners.length<=8)
      for(const q of corners)for(const other of centres)
        assert(q.clone().add(centre).distanceTo(other.centre)>=q.length()-1e-8)
    }
    const forms=[0,1,2].map(n=>column(i,n))
    for(const model of forms){
      assert.deepEqual(model.tags.pillars,forms[0].tags.pillars)
      const part=model.parts()[0].buffers()
      const report=topology({name:model.name,parts:[part],tags:model.tags})
      assert.equal(report.components,centres.length)
      assert.equal(report.shading.opposing,0)
      assert(textureStretch(part).p95Bound<2)
      const floor=(x,z)=>.48*x-.39*z+.061*Math.cos(z*5)+.043*Math.sin(x*11)
      const pose={asset:'column-'+i,y:0,x:0,z:0,tilt:[-.2,.11],yaw:.87,scale:[1,1,1]}
      const contacts=footprint(pose.asset,part.attributes.POSITION)
      pose.y-=seatFoot(pose,contacts,floor)
      assert(Math.max(...gaps(pose,contacts,floor))<0)
    }
    const [high,mid,far]=forms.map(m=>m.parts()[0].i.length/3)
    assert(high<3300&&mid<high*.37&&far<mid*.45)
  }
})
test('rock exposure follows height and is independent of page order',()=>{
  const a=exposure(781,{strike:15,dip:5,interval:7})
  const b=exposure(781,{strike:15,dip:5,interval:7,erosion:1})
  const cells=Array.from({length:400},(_,i)=>[i%20-10,Math.floor(i/20)-10,4,.65])
  const first=cells.map(q=>a(...q))
  assert.deepEqual(cells.slice().reverse().map(q=>a(...q)).reverse(),first)
  assert(first.some(({intensity})=>intensity>1))
  assert(first.some(({intensity})=>intensity<.13))
  assert(first.every(({exposed},i)=>b(...cells[i]).exposed<=exposed))
  assert(first.some(({intensity},i)=>a(cells[i][0],cells[i][1],7,.65).intensity>intensity+.7))
  assert.throws(()=>exposure(3,{interval:0}),/interval/)
})


test('jointed relief changes high ground continuously and leaves low or gentle banks alone',()=>{
  const cut=weatheredBed(46,{strike:44,dip:8})
  const grid=Array.from({length:192},(_,i)=>[i*.125,4-i*.19,i*.168+1,1.14,.29,.12])
  const first=grid.map(p=>cut(...p))
  assert.deepEqual(grid.slice().reverse().map(p=>cut(...p)).reverse(),first)
  assert(first.some(y=>y>.1)&&first.some(y=>y<-.1))
  assert(first.every(y=>Math.abs(y)<.48))
  assert(grid.every(([x,z,y,g,u,v])=>cut(x,z,y,.29,u,v)===0&&cut(x,z,.13,g,u,v)===0))
  assert.throws(()=>weatheredBed(1,{relief:-1}),/relief/)
})
