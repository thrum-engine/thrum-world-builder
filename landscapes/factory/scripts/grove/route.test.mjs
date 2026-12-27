import test from 'node:test'
import assert from 'node:assert/strict'
import {delta,reservoir} from './delta.mjs'
import {shape} from './earthworks.mjs'
import {line} from './route.mjs'
import {bake,finishes} from './structures.mjs'
const grid={origin:[-256,-288],width:512,length:576,step:1}
const seed=38207,base=reservoir(grid,seed)
const build=(d=delta())=>shape(d.course,d.handling,grid,base,seed+909)
const near=(x,y)=>assert(Math.abs(x-y)<1e-6,x+' != '+y)

test('curvature, grade, acceleration, braking and schedule close at the lap boundary',()=>{
  const {course,handling:h}=delta()
  const {rows,seconds,length}=line(course,h)
  assert(seconds>38&&seconds<42&&length>1300)
  for(const key of ['x','y','z','tx','tz','speed'])near(rows[0][key],rows.at(-1)[key])
  for(let i=1;i<rows.length;i++){
    const a=rows[i-1],b=rows[i],ds=b.s-a.s
    assert(ds>0&&ds<=2+1e-6&&b.seconds>a.seconds)
    const accel=(b.speed**2-a.speed**2)/(2*ds)
    assert(accel<=h.accelMps2+1e-6&&accel>=-h.brakeMps2-1e-6)
    assert(a.speed>=h.minMps&&a.speed<=h.topMps)
    assert(Math.abs(a.curve*a.speed*a.speed)<=h.lateralMps2+1e-6)
    if(a.phase==='land')assert(Math.abs(a.grade)<=h.maxGrade)
    near(Math.hypot(a.tx,a.tz),1)
    assert(a.tx*b.tx+a.tz*b.tz>.995)
    assert(Math.abs(ds-Math.hypot(a.x-b.x,a.z-b.z))<.002)
  }
})
test('ballistic takeoff and recovery meet, and the vehicle changes the required span',()=>{
  const {course,handling}=delta()
  const {drops:[d],rows}=line(course,handling)
  const {gravityMps2:g,recoveryMps2:a}=handling
  const vy=(d.apexM-d.offset)*g/d.speed
  near(d.v0+d.airS*(vy-.5*g*d.airS),d.landingY+.5*a*d.catchS**2)
  near(vy-d.airS*g,-d.sinkMps)
  near(d.catchS*a,d.sinkMps)
  const end=rows.find(p=>p.phase==='outlet')
  near(end.y,d.landingY)
  near(end.grade,0)
  for(const r of rows.filter(r=>['flight','catch','ramp'].includes(r.phase)))near(r.speed,d.speed)
  const lowerGravity=line(course,{...handling,gravityMps2:8})
  assert(lowerGravity.drops[0].airborneM>d.airborneM)
})
test('invalid width, grades, overlapping corners and a short runout fail before mesh generation',()=>{
  for(const [mutate,re] of [
    [d=>d.course.width=3.5,/room to pass/],
    [d=>d.course.points[2].id='lift',/duplicate/],
    [d=>d.handling.lateralMps2=.2,/infeasible|speed/],
    [d=>d.course.points[5].radius=365,/overlapping/],
    [d=>d.course.points[5].y=83,/Grade/],
    [d=>d.course.jumps[0].offset=165,/of straight/],
    [d=>d.course.jumps[0].rampM=1,/Ramp too short/],
    [d=>d.course.jumps[0].offset=26,/approach/i]
  ]){
    const d=delta()
    mutate(d)
    assert.throws(()=>line(d.course,d.handling),re)
  }
})
test('the 22 m edit moves the cut and clearance locally and preserves all occupied plots',()=>{
  const source=base.slice(),d=delta(),before=build(d)
  d.course.jumps[0].offset+=22
  const after=build(d)
  assert.deepEqual(base,source)
  assert.deepEqual(after.plots,before.plots)
  assert(after.plots.some(p=>p.fixed&&p.id==='lighthouse'))
  const a=before.track.drops[0],b=after.track.drops[0]
  near(Math.hypot(a.x-b.x,a.z-b.z),22)
  assert.notEqual(after.key,before.key)
  assert.equal(after.local(64,160,192,218),before.local(64,160,192,218))
  assert.notEqual(after.local(-180,-32,-86,65),before.local(-180,-32,-86,65))
  const changed=after.h.filter((v,i)=>v!==before.h[i]).length
  assert(changed>200&&changed<.06*after.h.length)
  for(const p of after.track.rows)assert(after.blocked(p.x,p.z,.12))
  assert(after.plots.every(p=>after.blocked(p.x,p.z)))
  d.course.landmarks[0].x=a.x
  d.course.landmarks[0].z=a.z
  assert.throws(()=>build(d),/locked landmark at lighthouse/)
})
test('portable structure layers keep nearby trim separate from the collision surfaces',()=>{
  const works=build()
  const models=bake(works,grid,works.h,seed+909)
  const names=new Set()
  let triangles=0
  for(const m of models){
    assert(m.parts().length&&(!m.tags.detail||m.tags.cutoff>20))
    for(const s of m.parts()){
      assert(Object.hasOwn(finishes,s.material))
      names.add(s.material)
      assert(s.p.every(Number.isFinite)&&s.n.every(Number.isFinite)&&s.uv.every(Number.isFinite))
      assert(s.i.length%3===0&&s.i.every(i=>i>=0&&i<s.count))
      for(let j=0;j<s.n.length;j+=3)near(Math.hypot(s.n[j],s.n[j+1],s.n[j+2]),1)
      triangles+=s.i.length/3
    }
  }
  for(const id of ['windows','deck','basalt','chute','foam','ice'])assert(names.has(id))
  assert(triangles>10000&&triangles<200000)
})

test('a standing lake is bounded by the basin and joins every spillway',async()=>{
  const {cascades}=await import('./viaduct.mjs')
  const {chartFootprint}=await import('./exhibit.mjs')
  const {facets}=await import('./thrum-structures.mjs')
  const d=delta(),world={grid,seed,trail:{side:1,width:1,offset:2400},river:{width:159,depth:5,fall:0,course:[[-288,-51],[288,-154]]}}
  const a=build(d)
  const [box,step]=chartFootprint(world,a.h,[-160,-32,-86,64])
  assert(step>=.5&&step<=1)
  for(let i=0;i<a.h.length;i++){
    if(a.h[i]>=0)continue
    const x=grid.origin[0]+i%(grid.width+1),z=grid.origin[1]+Math.floor(i/(grid.width+1))
    assert(x>box[0]&&x<box[2]&&z>box[1]&&z<box[3])
  }
  const jets=cascades(a.track)
  assert.equal(jets.length,3)
  for(const j of jets){
    const [x,h,z]=j.impact
    assert(a.blocked(x,z))
    const y=a.h[Math.round(x+256)+Math.round(z+288)*513]
    assert(y<h&&j.lip[1]>h)
  }
  d.course.jumps[0].offset+=22
  const b=build(d)
  cascades(b.track).forEach(({impact:[x,,z]},i)=>near(Math.hypot(x-jets[i].impact[0],z-jets[i].impact[2]),22))
  const models=bake(a,grid,a.h,seed+909)
  const count=models.flatMap(m=>m.parts()).reduce((v,p)=>v+p.i.length,0)
  assert.equal(facets(models).reduce((v,p)=>v+p.i.length,0),count)
})

test('a hillside projection keeps the actual meander in reach and skips a dry water chart',async()=>{
  const {chartFootprint,bed}=await import('./exhibit.mjs')
  const world={grid,seed,trail:{side:1,width:1,offset:24},river:{width:24,depth:2,fall:.003,course:[[-288,-51],[288,-154]]}}
  const h=new Float32Array((grid.width+1)*(grid.length+1)).fill(35)
  const sites=[[-80,-14],[-120,33],[-88,41]]
  for(const [x,z] of sites)h[(z+288)*513+x+256]=-3
  const footprint=chartFootprint(world,h,[168,-32,240,64])
  assert.deepEqual(footprint,[[-127,-122,-73,92],.5])
  assert.deepEqual(footprint,chartFootprint(world,h,[-160,-32,-86,64]))
  const override=[-174,-3,-102,96]
  assert.deepEqual(chartFootprint(world,h,[168,-32,240,64],override),[override,.5])
  assert.deepEqual(chartFootprint(world,h,[168,-32,240,64],override,.25),[override,.25])
  assert.deepEqual(chartFootprint(world,h,[168,-32,240,64],undefined,.25),[footprint[0],.25])
  for(const step of [0,null,.3,Infinity,'0.25'])
    assert.throws(()=>chartFootprint(world,h,override,undefined,step),/waterStep/)
  assert.throws(()=>chartFootprint(world,h,override,[-200,-200,200,200],.25),/waterBounds/)
  assert.equal(bed({scene:{world},ground:()=>30},null,...footprint),null)
  // Even a wet sample only in the dry two-cell safety margin is insufficient.
  assert.equal(bed({scene:{world},ground:x=>x<-126?-1:30},null,...footprint),null)
})

