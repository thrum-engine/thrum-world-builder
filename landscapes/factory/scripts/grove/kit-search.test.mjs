import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {mkdirSync,mkdtempSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join,resolve} from 'node:path'
import test from 'node:test'
import {BoxGeometry} from 'three'
import {fileHash,json,repo,save,tools} from './files.mjs'
import {Document} from './gltf.mjs'
import {kitFiles,rebuildAssetsIndex,resolveKit} from './kit-library.mjs'
import {describeKitSearch,kitSearchSchema,searchKits} from './kit-search.mjs'
import {resolveRoom} from './kit-room.mjs'
import {asModel} from './read.mjs'
import {furnish} from './sdk/staging.mjs'
import {stock} from './sdk/stock.mjs'
import {validateProduction} from './sdk/validate.mjs'

function scratch(t){
  const root=mkdtempSync(join(tmpdir(),'kit-query-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  return root
}

// Tiny test geometry keeps the suite independent of the shared LFS checkout.
function fixture(t){
  const root=scratch(t)
  function add(biome,id,kind,semantics,sizes){
    const dir=join(root,'assets',biome,id)
    mkdirSync(dir,{recursive:true})
    for(const [key,dimensions] of Object.entries(sizes)){
      const doc=new Document({wind:false})
      const mesh=new BoxGeometry(...dimensions)
      doc.g.materials.push({pbrMetallicRoughness:{baseColorFactor:[1,.7,.5,1]}})
      doc.material=()=>0
      doc.add(asModel({name:key,parts:[{material:'wood',indices:mesh.index.array,attributes:{
        POSITION:mesh.attributes.position.array,NORMAL:mesh.attributes.normal.array,TEXCOORD_0:mesh.attributes.uv.array}}]}))
      doc.place(key)
      doc.glb(join(dir,key+'.glb'),dir)
    }
    for(const name of ['preview.png','LICENSE'])writeFileSync(join(dir,name),'fixture')
    save(join(dir,'manifest.json'),{schema:2,id,label:id,kind,biome,version:'1.0.0',license:'MIT',
      entry:Object.keys(sizes)[0]+'.glb',files:kitFiles(dir),fingerprint:'a'.repeat(24),
      rights:{stock:{}},budgets:{},semantics})
  }
  add('urban','display','family',{members:{
    tea:{model:'tea.glb',zone:'market',footprint_m:[2.28,1.077],sockets:{vendor:[0,0,-1],lamp:[1,2,0]}},
    crate:{model:'crate.glb',sockets:{stack:[0,.5,0]}}
  }},{tea:[2.6,2.4,1.35],crate:[.6,.5,.5]})
  add('wetland','launch','vehicle',{physics:{clearDepth:.38,draft:.2},sockets:{helm:[0,0,1]}},{launch:[2,1.5,4]})
  add('wetland','cart','vehicle',{sockets:{right:[1,0,0],left:[-1,0,0]},parts:['left','right'].map(socket=>({
    socket,model:'wheel.glb',rotation:[0,0,Math.SQRT1_2,Math.SQRT1_2]
  }))},{cart:[2,1,3],wheel:[.6,.2,.6]})
  rebuildAssetsIndex(root)
  return root
}

test('all fit and socket conditions must be true of one member',t=>{
  const root=fixture(t),search=q=>searchKits(root,q)
  const [hit]=search({zone:'market',sockets:['vendor','lamp'],max_footprint_m:[2.3,null]}).results
  assert.equal(hit.member,'tea')
  assert.deepEqual(hit.size_m,[2.6,2.4,1.35])
  assert.equal(hit.manifestSHA256,fileHash(join(root,hit.manifest)))
  assert.equal(search({sockets:['vendor','stack']}).total,0)
  assert.equal(search({zone:'market',max_size_m:[2.3,null,null]}).total,0,'lot and outer box differ')
  assert.equal(search({low_tide_m:.379}).total,0)
  assert.equal(search({low_tide_m:.38}).results[0].id,'launch')
  const [cart]=search({id:'cart'}).results
  assert.deepEqual(cart.size_m,[2.2,1,3],'include both rotated wheels')
  assert.equal(cart.triangles,36)
  assert.equal(search({scope:'part'}).results[0].member,'wheel')
  assert.equal(search({kind:'vehicle',max_triangles:12}).total,1)
  assert.equal(search({min_opening_m:[1,null]}).total,0,'missing measurements cannot match a bound')
})

test('page order, CLI and schema are stable. Reject typo, traversal, non-finite, empty and reversed filters',t=>{
  const root=fixture(t)
  const call=(...args)=>JSON.parse(execFileSync(process.execPath,[join(tools,'kit-search.mjs'),...args]))
  const page=call('search','--assets',root,'--json','{"offset":1,"limit":2}')
  assert.deepEqual(page.results,searchKits(root).results.slice(1,3))
  assert.equal(page.total,4)
  assert.equal(describeKitSearch().criteria,kitSearchSchema)
  assert.deepEqual(call('describe'),describeKitSearch())
  for(const q of [{sokets:['lamp']},{id:'../launch'},{sockets:[]},{sockets:['helm','helm']},
    {low_tide_m:Infinity},{low_tide_m:'1.2'},{min_size_m:[null,null,null]},{access:true},{limit:101},
    {max_size_m:[1,null,null],min_size_m:[2,null,null]}])assert.throws(()=>searchKits(root,q))
  writeFileSync(join(root,'assets/urban/display/tea.glb'),'changed')
  assert.throws(()=>searchKits(root,{id:'display'}),/Changed kit/)
})

// Explicit opt-in checks the actual stock a game would consume and refuses
// stale/missing kits. No developer's library is read implicitly in CI.
if(process.env.THRUM_TEST_KITS){
  const root=resolve(process.env.THRUM_TEST_KITS)
  test('published urban and wetland search examples, measured doors, rig sockets and soil aliases',()=>{
    const ids=q=>searchKits(root,q).results.map(row=>row.member)
    assert.deepEqual(ids({biome:'urban',kind:'family',sockets:['vendor','lamp'],max_size_m:[2.6,null,1.35]}),
      ['stall','stall-sailcloth','stall-tea'])
    assert.deepEqual(ids({access:'enterable',max_footprint_m:[6.4,5.6],min_opening_m:[1.2,2]}),
      ['ferryhouse','ferryhouse-raised','ferryhouse-unmarked','quayside'])
    assert.deepEqual(ids({foundation:'piles'}),['ferryhouse-raised','ferryhouse-unmarked'])
    assert.deepEqual(ids({biome:'wetland',kind:'being',sockets:['RIGHT_HAND'],rig_family:'hm08_54'}),
      ['boatman','docker','guide','warden'])
    assert.deepEqual(ids({low_tide_m:1.2}),['cutter','skiff'])
    assert.deepEqual(ids({kind:'soil',surface:'mud'}),['tidal-peat'])
    assert.deepEqual(ids({kind:'soil',surface:'stone'}),['quaystone'])
    assert.equal(searchKits(root,{member:'rock-0'}).results[0].scene,'rock-0-0')
  })

  test('SDK stages the checked market row and socket tree over a synthetic deep-water berth',async t=>{
    const production=json(join(repo,'examples/frontages/quay-market.json'))
    validateProduction(production)
    const site=scratch(t),world={grid:{step:1,origin:[-32,-32],width:64,length:64}}
    const controls={kind:'coast',low:-.5,mean:0,high:.625,surge:1.5,freeboard:.4}
    const layer=n=>new Float32Array(65*65).fill(n)
    const fields={wet_fraction:layer(1),flood_threshold:layer(-3),high_water:layer(.625),
      surge_water:layer(1.5),drift:layer(.4),scour:layer(.03),accretion:layer(.01)}
    const source={h:layer(-3),fields,hydrologyReport:{controls}}
    const physical={world,spec:{hydrology:controls},source}
    save(join(site,'inputs.json'),{world,spec:physical.spec})
    const grid={bounds:[-32,-32,32,32],x:0,z:0,cell:1}
    const stock={kit:id=>{
      const {manifest}=resolveKit(root,id)
      return {manifest,model:key=>{assert(Object.hasOwn(manifest.files,key));return key}}
    }}
    const scene={game:{player:{stepHeight:.23}}}
    const {report}=await furnish({site,physical,scene,ground:()=>-3},grid,production.worlds.quay,stock)
    assert.deepEqual(report.anchors.east.at,[3,2,7])
    assert.equal(report.lamps,5,'three counter lamps, festoon and schooner lamp')
    assert.equal(report.items.filter(i=>i.berth==='lark').length,5)
    assert.equal(report.moorings[0].minimum,2.5)
  })

  test('room measurements agree with the SDK after the floor is lifted to storm height',async t=>{
    const plan=json(join(repo,'../craft/examples/rooms/keeper.json'))
    const production=json(join(repo,'examples/frontages/keepers-office.json'))
    const assembly=resolveRoom(root,production,plan)
    const site=scratch(t),outputs=new Map()
    save(join(site,'inputs.json'),{world:{features:[{id:plan.building.id,center:[14,-10]}]},spec:{}})
    const scene={game:{player:{stepHeight:.23}}}
    const grid={bounds:[-32,-32,32,32],x:0,z:0,cell:1}
    const {report}=await furnish({site,scene,ground:()=>1.93},grid,production.worlds[plan.world],stock(outputs,{},root))
    assert.equal(report.items.length,plan.fixtures.length)
    assert.equal(report.lamps,1)
    for(const prop of assembly.props){
      const {id,at:[x,y,z],yaw}=prop
      const instance=report.items.find(i=>i.id===id)
      assert.deepEqual(instance.at,[14+x,1.93+y,-10+z])
      assert.equal(instance.yaw,yaw)
      assert.equal(instance.solid,false)
    }
    assert.equal(assembly.props.find(p=>p.id==='tide-lamp').light.intensity,320)
    assert.deepEqual(searchKits(root,{id:'shelter',pivot:'wall',zone:'weather'}).results.map(row=>row.member),
      ['barometer'])
    assert.throws(()=>resolveRoom(root,production,{...plan,fixtures:['absent']}),/Missing mounted fixture/)
    assert.throws(()=>resolveRoom(root,production,{...plan,fixtures:[...plan.fixtures,...plan.fixtures]}),/unique/)
  })
}
