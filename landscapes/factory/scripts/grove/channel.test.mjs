import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {json,tools} from './files.mjs'
import {section} from './survey.mjs'
import {channel} from './sdk/channel.mjs'

const demo=join(tools,'../../examples/flood/world')
const controls=json(join(demo,'stand.json')).hydrology
const valley=()=>json(join(demo,'river.json'))
const grid={width:385,cell:.46875,x:0,z:0,side:180}

test('the SDK water course follows Grove bends and local gauge heights within a tenth cell',()=>{
  const world=valley()
  world.river.datum=11.125
  const source=channel(world,grid,controls)
  assert(source.startsWith('level.pour(Water::channel(['))
  assert(source.endsWith('], -0.18, 0.0, 1.9).width(12.0));'))
  const points=Array.from(source.matchAll(/vec3\(([^)]+)\)/g),m=>m[1].split(',').map(Number))
  assert(points.length>10&&points.length<=256)
  assert.deepEqual(points[0],[-14,13.555,-90])
  assert.deepEqual(points.at(-1),[4,8.695,90])
  for(let j=0,k=1;j<grid.width;j++){
    const z=grid.z-grid.side/2+j*grid.cell
    while(z>points[k][2])k++
    const a=points[k-1],b=points[k]
    assert(a[2]<b[2]&&b[1]<=a[1])
    const t=(z-a[2])/(b[2]-a[2])
    const {center,stage}=section(world,z)
    assert(Math.abs(a[0]+t*(b[0]-a[0])-center)<.1*grid.cell+2e-6)
    assert(Math.abs(a[1]+t*(b[1]-a[1])-stage)<2e-6)
  }
})

test('the square SDK skirt extends edge stations without projecting new meanders',()=>{
  const world=valley()
  const source=channel(world,{width:201,cell:1,x:0,z:0,side:200},controls)
  assert(source.includes('vec3(-14.0, 2.7, -100.0)'))
  assert(source.includes('vec3(4.0, -2.7, 100.0)'))
  assert.throws(()=>channel(world,grid,{...controls,surge:.1}),/water stages/)
  assert.throws(()=>channel(world,grid,{...controls,kind:'coast'}),/needs a river/)
  world.river.fall=-.01
  assert.throws(()=>channel(world,grid,controls),/descending/)
  world.river.enabled=false
  assert.throws(()=>channel(world,grid,controls),/needs a river/)
})

test('an offset project keeps absolute water elevations and terrain-local XZ positions',()=>{
  const world=valley()
  world.grid.origin=[928,110]
  world.river.course=world.river.course.map(([z,x])=>[z+200,x+1000])
  const source=channel(world,{...grid,x:1000,z:200},controls)
  assert(source.includes('vec3(-14.0, -2.97, -90.0)'))
  assert(source.includes('vec3(4.0, -7.83, 90.0)'))
})

test('a survey too complex for the SDK is never silently straightened',()=>{
  const world=valley()
  world.river.course=Array.from({length:385},(_,i)=>[-90+i*grid.cell,10*(i%2)])
  assert.throws(()=>channel(world,grid,controls),/256 channel stations/)
})

test('a visual horizon continues the grade beyond the edge and keeps every playable station intact',()=>{
  const world=valley()
  const points=s=>s.match(/vec3\([^)]+\)/g)
  const normal=points(channel(world,grid,controls))
  const extended=points(channel(world,grid,controls,{distance:178}))
  assert.deepEqual(extended.slice(1,-1),normal)
  assert.equal(extended[0],'vec3(-14.0, 3.645, -135.0)')
  assert.equal(extended.at(-1),'vec3(4.0, -3.645, 135.0)')
})
