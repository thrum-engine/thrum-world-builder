import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {Matrix4} from 'three'
import {footEdges,rimHeight,seatTrunk,canopyProbe} from './grounding.mjs'
import {floorAt} from './reach.mjs'
import {limb,Surface,sectionWidths} from './mesh.mjs'
import {growFir,treeMesh} from './fir.mjs'
import {point} from './math.mjs'
import {topology} from './topology.mjs'
import {family,json} from './files.mjs'

test('fluted shafts taper to a lighter ring without seams, holes or stray end-cap vertices',()=>{
  const path=[point(0,-.8,0),point(),point(.05,.3,.04),point(.09,.8,.04),point(.22,2.1,.08)]
  for(const factor of [2,3,4]){
    const wood=new Surface('bark'),sides=12,rings=3
    // Exercise appended tubes as well as a surface that starts at index zero.
    for(const offset of [0,5]){
      const head=wood.count
      limb(wood,path.map(q=>q.clone().add(point(offset,0,0))),[.62,.59,.48,.41,.30],sides,{
        cap:'both',pith:true,contour:true,flare:{factor,rings},flute:(t,d,a)=>1+(.09-.05*t)*Math.sin(4*a),
        wind:t=>[0,t*t,0,.4],repeats:2,taperUV:true
      })
      let j=head
      for(const [i] of path.entries()){
        const end=j+(i<rings?factor:1)*sides
        for(const v of [wood.p,wood.n])assert.deepEqual(v.slice(3*j,3*j+3),v.slice(3*end,3*end+3))
        assert.equal(wood.uv[end*2]-wood.uv[j*2],2)
        assert.equal(wood.uv[end*2+1],wood.uv[j*2+1])
        j=end+1
      }
    }
    const report=topology({name:'joined tube',parts:[wood.buffers()],tags:{shells:2}})
    assert.equal(report.shading.opposing,0)
    assert.equal(report.triangles,4*sides*(rings*factor+path.length-rings))
  }
  for(const flare of [{rings:5,factor:2},{rings:1,factor:2.5},{rings:0,factor:2}]){
    assert.throws(()=>limb(new Surface('bark'),path,[],8,{flare}),/whole base rings/)
  }
})

test('in a grazing view the fir flare shading follows the wood at a bounded mesh cost',()=>{
  const profile=json(join(family,'recipes/fir.json'))
  for(let id=0;id<profile.forms.length;id++){
    const g=growFir(profile,id)
    const b=treeMesh(g,0,{fan:[.5,0,1,1],bough:[0,0,.5,1]}).surfaces.bark
    const read=(k,v=b.p)=>point().fromArray(v,k*3)
    const widths=[]
    let j=0
    // Recover the ring widths and seam pairs from the actual mesh.
    for(let i=0;i<g.stem.length;i++){
      let k=j+1
      while(k<j+80&&!read(k).equals(read(j)))k++
      assert(k<j+80)
      assert(read(k,b.n).equals(read(j,b.n)))
      widths.push(k-j)
      j=k+1
    }
    const shaft=widths.at(-1),extra=widths.reduce((sum,w)=>sum+w-shaft,0)
    assert(shaft<=24&&extra<=220)
    const limit=widths.slice(1,7).reduce((sum,w,i)=>sum+w+widths[i],0)
    let worst=0
    for(let f=0;f<3*limit;f+=3){
      const ids=b.i.slice(f,f+3),[a,e,t]=ids.map(k=>read(k))
      const face=e.sub(a).cross(t.sub(a))
      const normal=ids.reduce((n,k)=>n.add(read(k,b.n)),point())
      worst=Math.max(worst,normal.angleTo(face)*180/Math.PI)
    }
    assert(worst<17,'fir '+id+' root flare differs by '+worst+' degrees')
  }
})

test('a base can cross a hollow with both ends underground, including across the cell diagonal',()=>{
  const floor=Float32Array.of(0,1,1,0),nav={origin:[0,0],step:1,size:[2,2]}
  const height=(x,z)=>floorAt(nav,floor,x,z)
  const pose=new Matrix4()
  for(const segment of [[[0,.5,1],[1,.5,0]],[[1,.5,0],[0,.5,1]]]){
    const q=rimHeight([segment],pose,nav,height)
    assert.equal(q.low,-.5)
    assert.equal(q.high,.5)
    assert.deepEqual(q.at,[.5,.5,.5])
    assert.equal(q.tests,3)
  }
  const bank=Float32Array.of(3,0,2,3,0,2)
  const incline={origin:[-.5,1],step:.5,size:[3,2]}
  const q=rimHeight([[[-.5,.25,1.25],[.5,.75,1.25]]],pose,incline,(x,z)=>floorAt(incline,bank,x,z))
  assert.equal(q.high,.5)
  assert.deepEqual(q.at,[0,.5,1.25])
})

test('the weakest solid tier sets one stable trunk elevation, preserving a good placement',()=>{
  const ground=(_,z)=>z,nav={origin:[-4,-4],step:.25}
  const p={asset:'fir-6',id:'fir/0/1',scale:[2,.7,1],tilt:[0,0],yaw:Math.PI/2,x:0,y:0,z:0}
  const levels=[[[[-.25,-2,0],[.25,-2,0]]],null,[[[-.5,-1,0],[.5,-1,0]]]]
  const y=seatTrunk(p,levels,nav,ground)
  assert(Math.abs(y+.306)<1e-10)
  assert.equal(p.y,0)
  assert.equal(seatTrunk({...p,y},levels,nav,ground),y)
  assert.equal(seatTrunk(p,levels,nav,()=>0),0)
  assert.throws(()=>seatTrunk(p,[null],nav,ground),/Missing solid/)
})

test('seam duplicates close the actual snag base and distant cards do not get counted as trunks',()=>{
  const profile=json(join(family,'recipes/fir.json'))
  const snag=growFir(profile,6),b=treeMesh(snag,3,{}).surfaces.bark.buffers()
  const edges=footEdges(b.attributes.POSITION,b.indices)
  const degrees=new Map()
  for(const e of edges)for(const v of e){
    const k=v.join('/')
    degrees.set(k,(degrees.get(k)??0)+1)
  }
  assert.equal(edges.length,6)
  assert([...degrees.values()].every(n=>n===2))
  const card={material:'vista'},registry={'fir-6':{canopy:true,levels:[{name:'near'},{name:'far'}]}}
  const shape={models:{near:{parts:[b]},far:{parts:[card]}},registry,ground:()=>0,scene:{ground:{origin:[0,0],step:.25}}}
  const {check,reports}=canopyProbe(shape)
  const p={asset:'fir-6',id:'fir/1/1',x:0,z:0,y:0,yaw:0,tilt:[0,0],scale:[1,1,1]}
  check(p);check({...p,y:8})
  assert.equal(reports.fir.levels,2)
  assert.equal(reports.fir.exposed,1)
  assert.equal(reports.fir.suspended,1)
  assert.deepEqual(reports.fir.tiers,[{tested:2,exposed:1}])
})


test('a hillside review looks down onto the joint even on a very steep bank',async()=>{
  const {approach}=await import('./footing.mjs')
  const target={pivot:[0,0,0],extent:.24,at:[0,-.7,.3],rawGap:.65}
  for(const ground of [(x,z)=>-z*5+Math.sin(4*x)*.09,()=>0]){
    const shots=approach(target,ground)
    assert(shots.some(({eye,at})=>eye[1]<at[1]))
    const top=shots.find(q=>q.name==='overhead')
    assert(top.eye[1]>top.at[1]+2)
    for(const {eye:[x,y,z],at} of shots){
      assert(y>ground(x,z)+.08)
      for(let k=1;k<32;k++){
        const s=k/32
        assert((y-at[1])*s+at[1]>ground(at[0]+s*(x-at[0]),at[2]+s*(z-at[2])))
      }
    }
  }
})


test('an obscured overhead view can move below a cap while preserving a steep sight line',async()=>{
  const {approach}=await import('./footing.mjs')
  const target={pivot:[0,0,0],extent:.28,at:[0,-.7,.3],rawGap:.65}
  const camera=hidden=>approach(target,()=>0,1.65,hidden).find(v=>v.name==='overhead')
  const clear=camera(()=>false),cap=camera((x,y,z)=>y>2.65)
  assert(clear.eye[1]>2.65)
  assert(cap.eye[1]<2.65)
  assert.equal(cap.obstruction,0)
  assert.deepEqual(cap.at,clear.at)
  assert(cap.eye[1]-cap.at[1]>Math.hypot(cap.eye[0]-cap.at[0],cap.eye[2]-cap.at[2])*2)
})

test('the game opening observes the same joint from solid, unoccupied terrain',async()=>{
  const {lookout}=await import('./footing.mjs')
  const target={pivot:[0,0,0],extent:.22}
  // A low clearance can stop the capsule while letting the camera see past it.
  const safe=(x,z)=>z>1.5&&x>1?2:.21
  const player={radius:.3,eyeHeight:1.55}
  const river={fall:0,datum:0}
  const look=(field,space=safe)=>lookout(field,space,player,river,[-5,-5,5,5],target)
  const {eye,obstruction}=look(()=>1)
  assert(safe(eye[0],eye[2])>player.radius)
  assert.equal(eye[1],2.55);assert.equal(obstruction,0)
  assert.throws(()=>look(()=>1,()=>0),/safe opening/)
  assert.throws(()=>look(()=>-2),/safe opening/)
  assert.throws(()=>look((x,z)=>x*1.2+20),/safe opening/)
})


test('adaptive limbs keep each cap, seam and shared ring through unrelated vertex counts',()=>{
  const sizes=[.062,.037,.028,.014,.006,.003,.001]
  const error=.0022
  const path=sizes.map((_,i)=>point(.023*i,.14*i,.009*Math.sin(i)))
  const widths=sectionWidths(sizes,error,3,14)
  assert(new Set(widths).size>=5)
  for(const [i,n] of widths.entries()){
    assert(n>=3&&n<=14&&sizes[i]*(1-Math.cos(Math.PI/n))<=error)
    if(i)assert(n<=widths[i-1])
  }
  for(const hi of [7,9,14])for(const lo of [3,4,5]){
    const wood=new Surface('bark')
    const widths=sectionWidths(sizes,error,lo,hi)
    limb(wood,path,sizes,hi,{radialError:error,minSides:lo,cap:'both',pith:true,contour:true,
      repeats:3,taperUV:true,wind:t=>[0,.25*t,0,.276]})
    let k=0
    for(const n of widths){
      assert.deepEqual(wood.p.slice(k*3,k*3+3),wood.p.slice((k+n)*3,(k+n)*3+3))
      assert.equal(wood.uv[(k+n)*2]-wood.uv[k*2],3)
      assert.equal(wood.uv[(k+n)*2+1],wood.uv[k*2+1])
      k+=n+1
    }
    const report=topology({name:'adaptive branch',parts:[wood.buffers()],tags:{shells:1}})
    assert.equal(report.triangles,widths.reduce((sum,w)=>sum+2*w,0))
    assert.equal(report.shading.opposing+report.degenerate+report.uvZero+report.inconsistentWind,0)
  }
  assert.throws(()=>sectionWidths(sizes,0,3,11))
  assert.throws(()=>sectionWidths(sizes,error,2,11))
  assert.throws(()=>sectionWidths([1,0],error,3,11))
})


test('a folded UV seam or a new triangle order leaves the exact same root contact signature',()=>{
  const points=[0,-1,0,1,-1,0,1,-1,1,0,-1,1,0,1,0,1,-1,1]
  const a=footEdges(points,[0,1,4,1,2,4,2,3,4,3,0,4])
  const b=footEdges(points,[4,3,5,4,1,0,0,3,4,5,1,4,4,2,3])
  assert.equal(a.length,4)
  assert.deepEqual(a,b)
  const moved=[...points]
  moved[0]=.007
  assert.notDeepEqual(footEdges(moved,[0,1,4,1,2,4,2,3,4,3,0,4]),b)
})

