import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,mkdirSync,readFileSync,rmSync,writeFileSync} from 'node:fs'
import {Matrix4,Vector3 as V} from 'three'
import {substrate} from './substrate.mjs'
import {glass} from './rosette.mjs'
import {footprint} from './foot.mjs'
import {spread,pitchVectors,seatCrown} from './inclination.mjs'
import {slopeBatches} from './slope-batches.mjs'
import {mesh} from './exhibit.mjs'
import {arrays} from './integration/root-clearance.mjs'
import {strips} from './cuticle.mjs'

test('the highest support can be part of a translated, pitched and scaled rock',()=>{
  const floor=(x,z)=>-.2*x+.045*z
  const scene=substrate(floor)
  let calls=0
  function rock(){
    calls++
    return [[-1,0,-1, 1,0,-1, 1,0,1, -1,0,1],[0,2,1,0,3,2]]
  }
  for(const height of [.93,1.26,.55]){
    const matrix=new Matrix4().makeRotationZ(Math.PI/6)
      .scale(new V(.47,1.25,2.1)).setPosition(-3,height,1.5)
    scene.place('ledge','shelf',rock,matrix)
  }
  assert.equal(calls,1)
  const hit={}
  for(const z of [-.5,0,2,3.55])for(const x of [-.34,.1,.36]){
    const calc=scene.height(-3+x,z,undefined,hit)
    assert.equal(hit.kind,'ledge')
    assert(Math.abs(calc-(1.26+x*Math.tan(Math.PI/6)))<1e-6)
  }
  assert.equal(scene.height(-2.2,2,undefined,hit),floor(-2.2,2))
  assert.equal(hit.kind,'ground')
})
test('a broad lower crown grows away from a bank while the entire shoulder stays below the grade',()=>{
  const ring=(r,y)=>Array.from({length:18},(_,i)=>[Math.cos(i*Math.PI/9)*r,y,Math.sin(i*Math.PI/9)*r])
  const roots=ring(.085,-.04),model=spread(ring(.55,.079).flat(),roots)
  const forms=[0,20,39].map(a=>model.form(a*Math.PI/180))
  for(let k=0;k<8;k++){
    const a=k*Math.PI/4,p={x:31,z:-17,yaw:.61+k,scale:.82}
    const grade=(x,z)=>((x-p.x)*Math.cos(a)+(z-p.z)*Math.sin(a))*.76+.15
    const fit=seatCrown(p,model,forms,grade)
    assert(fit.initial>.2&&fit.max<.001)
    assert.equal(fit.size,1)
    assert.equal(fit.index,2)
    assert.deepEqual(fit,seatCrown(p,model,forms,grade))
    const {base}=forms[fit.index],rot=new Matrix4().makeRotationY(fit.yaw)
    for(let i=0;i<base.length;i+=3){
      const offset=new V().fromArray(base,i).multiplyScalar(p.scale).applyMatrix4(rot)
      assert(fit.y+offset.y<grade(p.x+offset.x,p.z+offset.z))
    }
    const flat=seatCrown(p,model,forms,()=>.3)
    assert.equal(flat.index,0)
    assert.equal(flat.yaw,p.yaw)
    assert.equal(flat.size,1)
  }
})
test('leaned Thrum batches preserve stable identifiers in every short and long tier, with identical UVs',t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-slope-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const folder=join(dir,'source')
  mkdirSync(folder)
  const list=[0,1,2].map(level=>{
    const part=glass(0,level).parts()[0].buffers()
    return {part,a:part.attributes}
  })
  strips(list)
  const registry={'glass-0':{foot:footprint('glass-0',list[0].a.POSITION)}}
  const draws=list.map(({part,a,coat},i)=>{
    const name='mesh-glass-0-'+i+'-wax'
    mesh(name,folder,a.POSITION,part.indices,coat,a.NORMAL)
    return {mesh:name,bank:[1,[4,6,9][i]],band:[.9,.26,i,3+i]}
  })
  const stream=Buffer.alloc(28*11),path=join(dir,'plants.bin')
  for(let i=0;i<11;i++){
    stream.writeBigUInt64LE(9123456789100000000n+BigInt(i),i*28)
    for(const [k,v] of [i*3,0,.2,1,35+i].entries())stream.writeFloatLE(v,28*i+8+4*k)
  }
  const floor=(x,z)=>Math.round(x/3)%2?.81*z:0
  writeFileSync(path,stream)
  const report=slopeBatches(dir,draws,[],registry,floor,mesh)
  assert.equal(report.solved,9)
  assert(report.meshes>0)
  const after=readFileSync(path)
  assert.deepEqual(after.subarray(0,28),stream.subarray(0,28))
  assert.deepEqual(after.subarray(-28),stream.subarray(-28))
  for(let i=0;i<3;i++){
    const got=[]
    for(const d of draws.filter(d=>d.band[2]===i)){
      const [a,n]=d.bank
      for(let j=0;j<n;j++){
        const key=after.readBigUInt64LE((a+j)*28)
        got.push(Number(key-9123456789100000000n))
        assert.equal(after.readFloatLE((a+j)*28+8),got.at(-1)*3)
      }
      const [p,,uv,normal]=arrays(join(folder,d.mesh+'.glb'),true,true)
      assert.deepEqual(uv,list[i].coat)
      if(!d.mesh.includes('-lean'))continue
      const angle=report.angles[+d.mesh.at(-1)]*Math.PI/180
      assert.deepEqual(p,pitchVectors(list[i].a.POSITION,angle))
      assert.deepEqual(normal,pitchVectors(list[i].a.NORMAL,angle))
    }
    assert.deepEqual(got.sort((a,b)=>a-b),Array.from({length:[4,6,9][i]},(_,k)=>k+1))
  }
})

test('small plants can avoid a ledge inside their seed disc without displacing fixed anchors',()=>{
  const ring=(r,y)=>Array.from({length:18},(_,i)=>[Math.cos(i*Math.PI/9)*r,y,Math.sin(i*Math.PI/9)*r])
  const model=spread(ring(.11,.026).flat(),ring(.016,-.0093))
  const forms=[0,20,39].map(a=>model.form(a*Math.PI/180))
  const row={x:0,z:0,yaw:.07,scale:1}
  const wall=x=>x>.05?.14:0
  const fixed=seatCrown(row,model,forms,wall)
  assert.equal(fixed.move,0)
  assert(fixed.max>.006&&fixed.max<.026)
  const space=.084,free=seatCrown(row,model,forms,wall,space)
  assert(free.x<0&&free.move>0)
  assert(free.move+free.size*space<=space)
  assert.equal(free.max,0)
  assert.deepEqual(free,seatCrown(row,model,forms,wall,space))
  assert.deepEqual(fixed,seatCrown(row,model,forms,wall))
})


test('attachment roots follow a raised grade without reaching across discontinuities or adding an obstacle',async()=>{
  const {footholds}=await import('./holdfast.mjs')
  const bounds=[-2,-2,2,2],step=.23
  const ground=(x,z)=>.4*x-.17*z
  const ledge=(x,z,hit)=>{
    if(hit)hit.kind='wood'
    return ground(x,z)+(x<.138?.134:.58)
  }
  const p={key:'12345678901',x:0,z:.06,h:.035,yaw:.5,y:.127,angle:.39}
  const run=()=>{
    const sink=footholds(bounds,step),parts=[]
    sink.add(p,ledge,ground)
    sink.add({...p,z:4},ledge,ground)
    sink.add({...p,x:.3},ledge,ground)
    sink.add(p,ground,ground)
    const stats=sink.emit((...items)=>parts.push(items))
    assert.equal(stats.sites,1)
    assert(stats.roots>=3&&stats.roots<=5)
    assert.equal(parts.length,1)
    const [name,pos,idx,uv,normals]=parts[0]
    assert(name.startsWith('holdfast-'))
    assert.equal(idx.length,3*stats.triangles)
    assert.equal(uv.length*3,pos.length*2)
    assert.equal(normals.length,pos.length)
    assert.equal(uv.every(Number.isFinite),true)
    let top=-Infinity,bottom=Infinity
    for(let i=0;i<pos.length;i+=3){
      const [x,y,z]=pos.slice(i,i+3)
      assert(x<.15)
      assert(y<=ground(x,z)+step-.019)
      assert(Math.abs(Math.hypot(...normals.slice(i,i+3))-1)<1e-5)
      const gap=y-ledge(x,z)
      top=Math.max(top,gap)
      bottom=Math.min(bottom,gap)
    }
    assert(top>.001&&bottom<-.0002)
    return parts
  }
  assert.deepEqual(run(),run())
})


test('only identical physical inputs reuse crown poses across the textured projections',async t=>{
  const {poseShelf}=await import('./slope-batches.mjs')
  const dir=mkdtempSync(join(tmpdir(),'grove-pose-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const folder=join(dir,'source'),cache=join(dir,'cache')
  mkdirSync(folder)
  const put=(name,text)=>writeFileSync(join(dir,name),text)
  put('floor.f32','floor')
  put('plants.bin','seeds')
  put('source/mesh-glass-1-0-wax.glb','plant')
  put('source/joint-0.glb','root')
  const draws=[{mesh:'mesh-glass-1-0-wax',color:'wax',bank:[0,1]},{mesh:'joint-0'}]
  const reserves=new Map([['q',.16]])
  const enter=()=>poseShelf({dir,cache,terrain:['bank'],draws,angles:[0,20],reserves})
  const first=enter(),pose={yaw:.25,size:.75}
  assert.deepEqual(first.pose('q',()=>pose),pose)
  first.finish()
  draws[0].color='other'
  assert.deepEqual(enter().pose('q',()=>assert.fail('Ran the same fit twice')),pose)
  const original=first.key
  draws[1].matrix=[.4]
  assert.notEqual(enter().key,original)
  delete draws[1].matrix
  reserves.set('q',.12)
  assert.notEqual(enter().key,original)
  reserves.set('q',.16)
  for(const [name,value] of [['plants.bin','seeds'],['floor.f32','floor'],['source/joint-0.glb','root'],['source/mesh-glass-1-0-wax.glb','plant']]){
    put(name,value+'!')
    assert.notEqual(enter().key,original)
    put(name,value)
    assert.equal(enter().key,original)
  }
  const file=join(cache,original+'.json')
  writeFileSync(file,readFileSync(file,'utf8').replace('0.25','0.23'))
  assert.throws(enter,/Changed crown poses/)
})

