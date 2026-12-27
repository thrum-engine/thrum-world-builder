import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,rmSync} from 'node:fs'
import sharp from 'sharp'
import {apron} from './apron.mjs'
import {ridges} from '../../viewers/grove/ridges.js'
import {surfaceNormals} from './exhibit.mjs'
import {section} from './survey.mjs'
import {clamp,noise,ramp,mix} from './math.mjs'
import {fileHash} from './files.mjs'
import {blockBytes,groundTint,groundTiles} from './plates.mjs'
import {controls,uplands,transition,uplandPaint,shelterField,snowLight} from './uplands.mjs'
import {mountainChart,paintFaces,padChart} from './mountain-chart.mjs'

const world={seed:639,grid:{origin:[-32,-32],step:1,width:64,length:64},
  trail:{side:1,width:1,offset:210,enabled:false},
  river:{enabled:false,datum:-3,depth:0,width:0,fall:0,course:[[-32,0],[32,0]]}}
const bounds=[-16,-16,16,16]
const whole=(array,a,b)=>array.every(n=>n>=a&&n<=b)
const maps={gneiss:[120,94,83],duff:[144,112,81],moss:[83,132,52],gravel:[110,110,110]}
const inputs=()=>Object.fromEntries(Object.entries(maps).map(([k,v])=>[k,Buffer.alloc(512*512*3,Buffer.from(v))]))
const snow={line:52,fade:12,hold:.52}

test('the chart carries height and normals from the actual mesh without diagonal holes or duplicate samples',()=>{
  const positions=[0,5,0,1,7,0,0,9,1,1,11,1],indices=[0,2,3,0,3,1]
  const uv=[0,0,1,0,0,1,1,1],normals=surfaceNormals(positions,indices)
  const side=32,mask=new Uint8Array(side*side)
  const visit=(index,x,y,z,nx,up,nz)=>{
    assert(Math.abs(y-(5+2*x+4*z))<1e-6)
    assert(Math.abs(nx/up+2)<1e-6&&Math.abs(nz/up+4)<1e-6)
    assert.equal(index/3,Math.floor(z*side)*side+Math.floor(x*side))
  }
  assert.equal(paintFaces({positions,indices,uv,normals},side,mask,visit),1024)
  assert.equal(paintFaces({positions,indices,uv,normals},side,mask,visit),0)
  assert(mask.every(v=>v===1))
})

test('chart padding extends the nearest rock colour through a hole, the outer rows and the mip border',()=>{
  const n=7,mask=new Uint8Array(n*n),rgb=Buffer.alloc(3*n*n)
  for(const [x,z,r] of [[1,2,21],[5,2,64],[2,4,91],[3,4,77]]){
    mask[z*n+x]=1;rgb.set([r,32,144],3*(z*n+x))
  }
  padChart(rgb,mask,n)
  assert(rgb.every((v,i)=>i%3===0?v>0:v===(i%3===1?32:144)))
  assert.deepEqual([0,2,4,6].map(x=>rgb[3*x]),[21,21,64,64])
  assert.equal(rgb.at(-3),77)
})

test('the snowline follows elevation and upward slope and never paints a path at the centre of the detailed terrain',()=>{
  const settings=controls({turf:1,snow},world)
  const paint=uplandPaint(world,settings,inputs())
  const sample=(y,nx,up,nz)=>{
    const colour=Buffer.alloc(3),frost=paint(colour,0,2,y,4,nx,up,nz)
    return {frost,colour}
  }
  const low=sample(1,0,1,0),high=sample(83,0,1,0),wall=sample(83,1,0,0)
  assert.equal(high.frost,1)
  assert(high.colour.every(n=>n>=199))
  assert.equal(wall.frost,0)
  assert.equal(low.frost,0)
  assert.deepEqual(sample(83,1,0,0),wall)
  const blend=transition(bounds,paint,settings)
  const full=Buffer.alloc(3),near=Buffer.alloc(3)
  paint(full,0,16,8,2,0,1,0)
  blend(near,0,16,8,2,0,0,0,0)
  assert.deepEqual(full,near)
  blend(near,0,0,110,4,0,0,0,1)
  assert.deepEqual(full,near)
  blend(near,0,0,110,4,0,0,0,0)
  assert.notDeepEqual(full,near)
})

test('unbanded rock reaches the walkable side of a cliff without recolouring level ground or a worn trail',()=>{
  const seen=[]
  const blend=transition(bounds,(...p)=>seen.push(p.slice(2)),controls({},world))
  const rgb=Buffer.alloc(3)
  blend(rgb,0,0,3,-4,.17,0,.25,0)
  blend(rgb,0,0,2,-4,-1.36,0,2,1)
  assert.equal(seen.length,0)
  blend(rgb,0,0,2,-4,-1.36,0,2,0)
  blend(rgb,0,0,2,-4,-1.36,0,2,.75)
  assert.deepEqual(seen.map(p=>p.at(-1)),[1,.25])
  const [x,y,z,nx,up,nz]=seen[0]
  assert.deepEqual([x,y,z],[0,2,-4])
  assert(Math.abs(nx/up-2)<1e-6&&nz===0)
})

test('survey shelter cancels planar slopes, treats ridges and gullies oppositely and fades across the weld',()=>{
  const land=fn=>Float32Array.from({length:65**2},(_,q)=>fn(q%65-32,Math.floor(q/65)-32))
  const slope=shelterField(world.grid,land((x,z)=>53+2*x-.5*z))
  const trough=land((x,z)=>Math.abs(x-.5*z)),copy=trough.slice()
  const sheltered=shelterField(world.grid,trough)
  const exposed=shelterField(world.grid,land((x,z)=>44-Math.abs(x-.5*z)))
  assert.deepEqual(trough,copy)
  assert(sheltered(0,0)>.6&&exposed(0,0)<-.6)
  for(let i=-38;i<=38;i+=.25){
    assert.equal(slope(.5*i,i),0)
    assert.equal(sheltered(.5*i,i)+exposed(.5*i,i),0)
    assert(Math.abs(sheltered(.5*i,i))<=ramp(0,8,Math.ceil(32-Math.abs(i)))+1e-6)
  }
  assert.throws(()=>shelterField(world.grid,[]),e=>e.diagnostic?.path==='projection/uplands/weathering')
})

test('shelter retains snow but leaves vertical rock and worn trails visible',()=>{
  const read=(side,weathering=1)=>{
    const heights=Float32Array.from({length:65**2},(_,k)=>52+side*Math.abs(k%65-32))
    const options=controls({snow,weathering},world)
    const paint=uplandPaint(world,options,inputs(),heights)
    const buf=Buffer.alloc(3)
    const frost=paint(buf,0,0,52,0,.8,.6,0)
    assert.equal(paint(buf,0,0,78,0,1,0,0),0)
    buf.fill(117)
    transition(bounds,paint,options)(buf,0,0,58,0,-1,0,1.4,1)
    assert.deepEqual(buf,Buffer.alloc(3,117))
    return frost
  }
  assert.equal(read(1,0),read(-1,0))
  assert(read(1)-read(-1)>.7)
})

test('the wider range for snow preserves linear soil reflectance and the join through every byte value',()=>{
  const decode=n=>n<=10?n/(255*12.92):((n/255+.055)/1.055)**2.4
  for(const packed of [true,false]){
    const tint=groundTint(packed)
    assert.deepEqual(snowLight(tint,0),{tint})
    for(const amount of [.5,1]){
      const {tint:next,expose}=snowLight(tint,amount)
      assert.equal(next[3],1)
      const grey=Array.from({length:256},(_,i)=>{
        const rgb=Buffer.alloc(3,i)
        expose(rgb,0,0)
        return rgb
      })
      for(let f=0;f<3;f++){
        assert(next[f]>tint[f])
        for(let i=0;i<256;i++){
          assert(Math.abs(decode(i)*tint[f]-decode(grey[i][f])*next[f])<.0044)
          if(i)assert(grey[i][f]>=grey[i-1][f])
        }
      }
      const settings=controls({turf:.62,snow,weathering:amount},world)
      const h=new Float32Array(65*65).fill(54)
      const paint=uplandPaint(world,settings,inputs(),h),blend=transition(bounds,paint,settings)
      const far=Buffer.alloc(3),near=Buffer.alloc(3)
      for(const y of [10,51,83]){
        expose(far,0,paint(far,0,16,y,2,0,1,0))
        expose(near,0,blend(near,0,16,y,2,0,0,0,0))
        assert.deepEqual(near,far)
      }
      assert(near[2]>grey[255][2])
      near.fill(122)
      assert.equal(blend(near,0,0,83,2,0,0,0,1),0)
      assert.deepEqual(near,Buffer.alloc(3,122))
    }
  }
})

test('only ground tiles carrying snow change their tint and packed surface tags survive the bake',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-snow-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  for(const [role,[r,g,b]] of Object.entries(maps)){
    const tile=sharp({create:{width:24,height:24,channels:3,background:{r,g,b}}})
    for(const suffix of ['','.normal'])await tile.jpeg().toFile(join(dir,role+suffix+'.jpg'))
  }
  const origin=[-32,-32],meta={origin,nx:2,nz:2,step:64}
  const height=(x,z)=>x>6?90:3
  const page={meta,sample:height,surface:Buffer.alloc(16,Buffer.from([76,11,45,230]))}
  const source={scene:{world,layout:{origin,size:64},ground:{step:1}},detail:{page:()=>page},
    instances:[],kit:dir,maps:{textures:{}},registry:{}}
  const settings=controls({snow,weathering:1},world)
  const h=new Float32Array(65*65).fill(54)
  source.uplands=transition(bounds,uplandPaint(world,settings,inputs(),h),settings)
  const render=async packed=>{
    const {draws}=await groundTiles({source,dir,packed,centres:[[0,0]],relief:height,grid:()=>2,
      bounds:[-16,-8,16,8],pixels:2*128*128})
    const files=draws.map(d=>join(dir,d.color+(packed?'.png':'.jpg')))
    return {tints:draws.map(d=>d.tint),images:files.map(fileHash),
      tags:packed?await sharp(files[1]).extractChannel('alpha').raw().toBuffer():null}
  }
  for(const packed of [true,false]){
    const tint=groundTint(packed),light=snowLight(tint,1)
    delete source.snowLight
    const before=await render(packed)
    source.snowLight=light
    const after=await render(packed)
    assert.deepEqual(before.tints,[tint,tint])
    assert.deepEqual(after.tints,[tint,light.tint])
    assert.equal(before.images[0],after.images[0])
    assert.notEqual(before.images[1],after.images[1])
    assert.deepEqual(before.tags,after.tags)
  }
})

test('uplands use regional material and snow controls with bounded dimensions',()=>{
  for(const [key,options] of [['side',{side:4000}],['snow/hold',{snow:{...snow,hold:3}}],
    ['snow/line',{snow:{}}],['snow/fade',{snow:{...snow,fade:0}}],['turf',{turf:-1}],
    ['snow/scale',{snow:{line:44,scale:2}}],['bands',{bands:4}],['rock',{rock:'silt'}],['weathering',{weathering:1.1}]]){
    assert.throws(()=>controls(options,world),e=>e.diagnostic?.path==='projection/uplands/'+key)
  }
  const options=controls({side:2048},{transects:{beds:{strength:.83}}})
  assert.equal(options.bands,.83)
  assert(blockBytes(options.side,options.side)<5.34*1024**2)
})

test('distant weld, colour bake, snow coverage and replay use the same chart independent of the camera',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-uplands-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  for(const [name,[r,g,b]] of Object.entries(maps))
    await sharp({create:{width:8,height:8,channels:3,background:{r,g,b}}}).jpeg().toFile(join(dir,name+'.jpg'))
  const sample=(x,z)=>Math.abs(x)*.92+Math.abs(z)*.42
  const heights=Float32Array.from({length:65*65},(_,i)=>sample(i%65-32,Math.floor(i/65)-32))
  const outer=apron(world,bounds,sample,{edgeStep:.5})
  const range=ridges(world,heights,{section,noise,ramp,mix,clamp},{height:60})
  const chart=mountainChart(world.grid,outer,range,512)
  for(const coords of [chart.apron,chart.ridges])assert(whole(coords,.007,.993))
  const border=new Map()
  for(let i=0;i<range.pos.length;i+=3){
    const x=range.pos[i],z=range.pos[i+2]
    if(Math.max(Math.abs(x),Math.abs(z))===32)border.set(x+','+z,chart.ridges.slice(i/3*2,i/3*2+2))
  }
  let joins=0
  for(let i=0;i<outer.positions.length;i+=3){
    const x=outer.positions[i],z=outer.positions[i+2]
    if(Math.max(Math.abs(x),Math.abs(z))!==32)continue
    assert.deepEqual(chart.apron.slice(i/3*2,i/3*2+2),border.get(x+','+z));joins++
  }
  assert(joins>50)
  const args={world,dir,kit:dir,outer,range,bounds,normals:surfaceNormals,heights,tint:groundTint(true),
    options:{side:512,snow:{line:23,hold:.4},bands:.6,weathering:.96}}
  const {stats,light}=await uplands(args),file=join(dir,'uplands.jpg')
  assert(light.tint[0]>.8)
  assert(stats.apron>90000&&stats.ridges>100000&&stats.snow>5000)
  const original=fileHash(file)
  const next=await uplands({...args,world:{...world,views:[{name:'Opening',x:3,z:8}]}})
  assert.deepEqual(stats,next.stats)
  assert.equal(fileHash(file),original)
  await assert.rejects(uplands({...args,outer:null}),/apron/)
})
