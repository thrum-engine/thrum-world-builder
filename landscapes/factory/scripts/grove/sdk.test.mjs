import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {existsSync,mkdtempSync,mkdirSync,readFileSync,rmSync,symlinkSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {sha} from './files.mjs'
import {previous,publishGame} from './sdk/managed.mjs'
import {authoring,referenceLocks} from './sdk/dependencies.mjs'
import {pack,gridFor} from './sdk/compile.mjs'
import {seat,delivered} from './sdk/seat.mjs'
import {prune} from './sdk/staging.mjs'
import {validateProduction} from './sdk/validate.mjs'
import {soundBerth,riding} from './sdk/mooring.mjs'
import {symbol} from './sdk/syntax.mjs'

const house='src/rules/world.rs'
const soil='assets/world/west/soil.map.png'
const other='assets/world/west/places.data.bin'

function game(t) {
  const root=mkdtempSync(join(tmpdir(),'grove-sdk-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  return root
}

test('rebuild creates, replaces and retires only managed assets and preserves edits',t=>{
  const root=game(t),report={key:'A'},out=new Map([[house,'one'],[soil,Buffer.from('two')]])
  assert.equal(publishGame(root,out,report,{dryRun:true}).created.length,2)
  assert.equal(existsSync(join(root,house)),false)
  publishGame(root,out,report)
  assert.deepEqual(previous(root).report,report)
  assert.equal(publishGame(root,out,report).unchanged,2)
  const update=new Map([[house,'three'],[other,'four']])
  writeFileSync(join(root,other),'handmade')
  assert.throws(()=>publishGame(root,update,report),/unmanaged/)
  assert.equal(readFileSync(join(root,other),'utf8'),'handmade')
  rmSync(join(root,other))
  assert.deepEqual(publishGame(root,update,report),{created:[other],changed:[house],removed:[soil],unchanged:0})
  assert.equal(existsSync(join(root,soil)),false)
  writeFileSync(join(root,house),'human edit')
  assert.throws(()=>publishGame(root,update,report),/local edit/)
  assert.equal(readFileSync(join(root,house),'utf8'),'human edit')
})

test('linked destinations, a forged path or modified receipt stop delivery',t=>{
  const root=game(t)
  const dest=join(root,'assets')
  mkdirSync(join(root,'original'))
  symlinkSync(join(root,'original'),dest,'dir')
  assert.throws(()=>publishGame(root,new Map([[soil,'no']]),{}),/linked/)
  rmSync(dest)
  assert.throws(()=>publishGame(root,new Map([['assets/world/../art.png','no']]),{}),/Unexpected/)
  publishGame(root,new Map([[house,'old']]),{})
  writeFileSync(join(dest,'world','.grove.json'),'{"digest":"none","content":{}}')
  assert.throws(()=>previous(root),/receipt/)
})

test('delivery cache covers declarative inputs and opts out for local generator code',t=>{
  const root=game(t)
  mkdirSync(join(root,'world'))
  writeFileSync(join(root,'grove.json'),'{}')
  const file=join(root,'world','east.json'),plans=[{file}]
  writeFileSync(file,'{}')
  const a=authoring(root,plans,'one')
  assert.equal(a,authoring(root,plans,'one'))
  assert.notEqual(a,authoring(root,plans,'two'))
  writeFileSync(file,'{"id":"east"}')
  assert.notEqual(a,authoring(root,plans,'one'))
  writeFileSync(file,'{"file":"../elsewhere.json"}')
  assert.equal(authoring(root,plans,'one'),null)
  writeFileSync(file,'{}')
  writeFileSync(join(root,'world','details.mjs'),'throw Error("never run")')
  assert.equal(authoring(root,plans,'one'),null)
})

test('reference locks pin the manifest and each view independently',t=>{
  const root=game(t),site=join(root,'world/refs/arch')
  mkdirSync(site,{recursive:true})
  const bytes=Buffer.from('fixture')
  const name='west.png',hash=sha(bytes)
  writeFileSync(join(site,name),bytes)
  const lock=JSON.stringify({id:'arch',schema:1,kind:'references',locked:true,license:'reference-only',
    views:[{file:name,sha256:hash}],files:{[name]:hash}})
  const p=join(site,'manifest.json')
  writeFileSync(p,lock)
  const pins={arch:sha(lock)}
  assert.equal(referenceLocks(root,pins)[0].views,1)
  writeFileSync(join(site,name),'stale')
  assert.throws(()=>referenceLocks(root,pins),/Changed view/)
  writeFileSync(p,lock+' ')
  assert.throws(()=>referenceLocks(root,pins),/Review the new lock/)
})

const row={id:'reed/Å/15',x:10.315,y:-.04,z:2,yaw:-Math.PI/2,scale:[.85,.85,.85]}
test('packed placements preserve IDs, local metres, yaw sign and scale',()=>{
  const grid=gridFor({origin:[-4,-6],width:32,length:16},2)
  const data=pack([row],grid)
  assert.equal(data.toString('utf8',0,4),'TPL1')
  assert.deepEqual(Array.from({length:5},(_,i)=>data.readInt32LE(4+i*4)/1e4),[-1.685,-.04,0,-90,.85])
  assert.equal(data[24],Buffer.byteLength(row.id))
  assert.equal(data.toString('utf8',25),row.id)
  assert.throws(()=>pack([row,row],grid),/Duplicate/)
  for(const id of ['','\0','å'.repeat(97)])assert.throws(()=>pack([{...row,id}],grid),/name/)
  for(const name of ['type','self','9a','a;',''])assert.throws(()=>symbol(name))
})

test('splayed supports use the game triangle, turn before sinking and never move a locked placement',()=>{
  const grid={width:3,x:0,z:0,cell:1}
  const h=Buffer.alloc(36)
  h.writeInt32LE(-9000,5*4)
  const sample=delivered(grid,h)
  assert.equal(sample(.2,.8),0)
  assert(Math.abs(sample(.8,.2)+.54)<1e-5)
  const p={...row,x:0,z:0,y:0,yaw:0,scale:[1,1,1]}
  const feet=[[.8,-.25,0],[0,-.25,.1]]
  const rows=[p],report=seat(rows,feet,sample,grid,new Set())
  assert(report.shallowest>0&&report.changed.length===1)
  assert.equal(rows[0].y,p.y)
  assert.notEqual(rows[0].yaw,p.yaw)
  assert.throws(()=>seat([p],feet,sample,grid,new Set([p.id])),/Held placement/)
  assert.throws(()=>seat([p],feet,()=>-1,grid,new Set()),/too short/)
  const source={instances:[p],scene:{protected:[p.id]},registry:{}}
  assert.throws(()=>prune(source,[],{at:()=>255}),/conflicts with paving/)
})

test('moorings require a deep connected bed over the rotated footprint, sockets ride with the hull',()=>{
  const grid={cell:.5,bounds:[-8,-8,8,8]}
  const kit={hull_m:[2,6],draft_m:.7,clear_depth_m:1}
  const site={controls:{kind:'coast'},sample:()=>({mean:0,low:-.5,flood_threshold:-2})}
  const anchor={at:[2,-3,1],yaw:90}
  const berth=soundBerth('cutter',anchor,kit,site,grid,()=>-2)
  assert.equal(berth.minimum,1.5)
  assert.equal(berth.samples,65)
  assert.equal(berth.at[1],0)
  assert(riding(berth,[3,2,1],p=>p).includes('arm: vec3(1.0, 2.0, 0.0)'))
  assert.throws(()=>soundBerth('cutter',anchor,kit,site,grid,x=>x>4.9?-1:-2),/connected water/)
  const basin={...site,sample:()=>({mean:0,low:-.5,flood_threshold:2})}
  assert.throws(()=>soundBerth('cutter',anchor,kit,basin,grid,()=>-3),/connected water/)
})

test('production rejects typos and zero sized variant rows before building',()=>{
  const item={id:'quay',kit:'dock',member:'stall',at:[2,5],row:{count:3,step:[3,0,0],members:['stall','tent']}}
  const settings={schema:1,worlds:{estuary:{props:[item]}}}
  validateProduction(settings)
  item.row.members=[]
  assert.throws(()=>validateProduction(settings),/members/)
  delete item.row.members
  item.at={anchor:'wharf',scale:1.5}
  assert.throws(()=>validateProduction(settings),/scale/)
})
